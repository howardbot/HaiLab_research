"""Independent first-latency raw events, selection and sampled physics audit.

Never runs a network. All first-event statistics come from raw integer steps or
the original MAT event clock. Physical checks are explicitly sampled.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

import audit_mechanistic_factorial as frozen
import audit_mechanistic_weakstate as weak_audit
import audit_mechanistic_resourcebalance as resource_audit
import audit_mechanistic_resourcebalance_model as physics
from audit_mechanistic_adaptation import sha,close,exact,rates,dispersion,fano_w1
from audit_mechanistic_crossarea import rebin,read_result,physical
from paired_area_followup import load
import mechanistic_factorial_score as scoring
import mechanistic_crossarea_timing as timing

ROOT=frozen.ROOT
OUT=ROOT/'results/mechanistic_firstlatency_audit'
THRESHOLDS=np.arange(1,101)*.005
MARGINS=dict(mmd=.001,cross_r_error=.02,covariance_error=.05,peak_time_error_ms=2.5,
             peak_amplitude_error=.04,postpeak_error=.04,first_legacy_mae=.0005,first_no_spike_mae=.005)
FIRST_FIELDS=('first_early_mae','first_legacy_mae','first_full_mae','first_no_spike_mae','first_cond25_mae')


def definitions():
    values=[dict(name='off',arrival_shift_s=[0.,0.],baseline_sd_pa=0.)]
    for name,shift in (('cip_minus4',[-.004,0.]),('cip_plus4',[.004,0.]),('v3a_minus4',[0.,-.004]),('v3a_plus4',[0.,.004])):
        values.append(dict(name=name,arrival_shift_s=shift,baseline_sd_pa=0.))
    return values+[dict(name=f'baseline_sd{sd:g}',arrival_shift_s=[0.,0.],baseline_sd_pa=sd) for sd in (20.,40.,60.,80.)]


def weights(condition,group,raw):
    result=np.zeros(len(raw))
    for c in np.unique(condition):
        groups=np.unique(group[condition==c])
        for g in groups:
            take=(condition==c)&(group==g)
            result[take]=raw[take]/sum(raw[take])/len(groups)/len(np.unique(condition))
    close(result.sum(),1.,'balanced first-spike weights',atol=1e-13)
    return result


def real_first(names,data):
    first=np.full((len(data['source_rows']),len(data['area'])),np.inf);counts=np.zeros_like(first,dtype=int);offset=0
    for name in names:
        session=load(name);assert session['sha256']==data['sources'][name]
        for i,row in enumerate(data['source_rows']):
            anchor=session['ev'][118][row]
            for unit,events in enumerate(session['spikes'][row]):
                ticks=np.rint((events-anchor)*30000).astype(np.int64);ticks=ticks[(ticks>=0)&(ticks<15000)]
                counts[i,offset+unit]=len(ticks)
                if len(ticks):first[i,offset+unit]=min(ticks)/30000
        offset+=len(session['labels'])
    assert offset==len(data['area'])
    return first,counts


def event_first(result,nobs):
    first=np.full((int(result['n_trials']),nobs),np.inf);counts=np.zeros_like(first,dtype=np.int64)
    take=(result['spike_unit']<nobs)&(result['spike_time_s']>=0)&(result['spike_time_s']<.5)
    tr=result['spike_trial'][take];unit=result['spike_unit'][take];t=result['spike_time_s'][take]
    np.minimum.at(first,(tr,unit),t);np.add.at(counts,(tr,unit),1)
    return first,counts


def cdf(first,area,row_weights):
    answer=np.zeros((2,100))
    for a in (0,1):
        unit=np.flatnonzero(area==a)
        for k,t in enumerate(THRESHOLDS):
            answer[a,k]=sum(row_weights[r]*np.count_nonzero(first[r,unit]<=t+1e-12)/len(unit) for r in range(len(first)))
    return answer


def first_metrics(simulated,real):
    error=abs(simulated-real);legacy=[4,9,14,19,29,39,59,99]
    values=dict(first_early_mae=error[:,:,:30].mean((1,2)),first_legacy_mae=error[:,:,legacy].mean((1,2)),
                first_full_mae=error.mean((1,2)),first_no_spike_mae=error[:,:,-1].mean(1))
    with np.errstate(divide='ignore',invalid='ignore'):
        real_cond=(real[:,5:30]-real[:,4,None])/(1-real[:,4,None])
        sim_cond=(simulated[:,:,5:30]-simulated[:,:,4,None])/(1-simulated[:,:,4,None])
        values['first_cond25_mae']=abs(sim_cond-real_cond).mean((1,2))
    return {**{name:float(value.mean()) for name,value in values.items()},**{'graph_'+name:value for name,value in values.items()}}


def choose(rows,target):
    guarded=weak_audit.independent_guards(rows,target)
    for row in guarded:
        for field,margin in MARGINS.items():row[field+'_within_margin']=bool(np.isfinite([row[field],guarded[0][field]]).all() and row[field]<=guarded[0][field]+margin+1e-10)
        row['eligible']=bool(row['relative_rate_guard_pass'] and row['fano_valid'] and row['fano_guard_pass'] and row['dependency_valid']
                             and row['shape_valid'] and all(row[field+'_within_margin'] for field in MARGINS) and np.isfinite(row['first_early_mae']))
    eligible=[i for i,row in enumerate(guarded) if row['eligible']]
    return guarded,(min(eligible,key=lambda i:guarded[i]['first_early_mae']) if eligible else 0),not bool(eligible)


def context(pair,fold,experiment):
    ctx=resource_audit.context(pair,fold,experiment)
    path=ROOT/'results/simulation_network/mechanistic_resourcebalance'/f'{ctx["tag"]}_fold{fold}_fit.npz'
    manifest=json.loads((path.parent/'manifest.json').read_text());assert sha(path)==manifest['output_fit_sha256'][path.name]
    with np.load(path,allow_pickle=False) as z:
        u=float(z['exc_u'][1]);archive=Path(str(z['archive_paths'][1]));assert sha(archive)==str(z['archive_sha256'][1])
        balance=physics.independent_balance(ctx['p'],ctx['pulses'],ctx['mechanism'],ctx['saved']['rise_tau_s'],u)
        close(z['resource_area_gains'][1],balance['gain_by_area'],'frozen resource area compensation')
        close(z['resource_common_gain'][1],balance['common_gain'],'frozen common compensation')
    ctx.update(prior_path=path,parent_archive=archive,balance=balance,actual_mechanism=replace(ctx['mechanism'],exc_u=u),
               pair_index=pair,fold=fold)
    ctx['first'],ctx['unit_counts']=real_first(ctx['names'],ctx['data']);ctx['real_cdf']={}
    for key,mask in (('inner',ctx['val']),('train',ctx['train']),('outer',ctx['test'])):
        d=ctx['data'];w=weights(d['condition'][mask],d['group'][mask],d['weights'][mask])
        ctx['real_cdf'][key]=cdf(ctx['first'][mask],d['area'],w)
    return ctx


def network_for(base,balance,sd):
    result,_=physics.expected_network(base,balance);current=result['baseline_current_pa'].copy()
    random=np.random.default_rng(int(base['graph_seed'])+88100001)
    for a in (0,1):
        take=base['readout_indices'][base['observed_area']==a];n=len(take)
        ranks=(np.arange(n)-(n-1)/2)/np.sqrt((n*n-1)/12)
        current[take]+=sd*random.permutation(ranks)
    result['baseline_current_pa']=current
    return result,current-base['baseline_current_pa']


def compare(actual,expected,label):
    for key,value in expected.items():
        assert key in actual,(label,key)
        if value is None:assert actual[key] is None
        elif isinstance(value,(bool,np.bool_,str)):assert actual[key]==value,(label,key)
        else:close(actual[key],value,label+'/'+key)


def shifted_profiles(z,ctx,setting):
    pulses=tuple(tuple(tuple(v) for v in area) for area in json.loads(z['pulses_by_area_json'].item()))
    assert json.loads(z['parent_pulses_by_area_json'].item())==[[list(v) for v in area] for area in ctx['pulses']]
    output=[];p=ctx['p'];m=ctx['actual_mechanism'];taus=ctx['saved']['rise_tau_s']
    for a in (0,1):
        shift=setting['arrival_shift_s'][a]
        assert len(pulses[a])==len(ctx['pulses'][a])
        for new,old in zip(pulses[a],ctx['pulses'][a]):
            close(new[0]-old[0],shift,'declared onset shift',atol=1e-12)
            close(new[1],old[1],'preserved pulse duration',atol=1e-12)
        profile=physics.independent_profile(p,pulses[a],m,float(taus[a]),m.exc_u)
        times=profile['times'];command=np.zeros(len(times));steps=round(shift/p.dt_s)
        limit=max(on+duration for on,duration in ctx['pulses'][a])+abs(shift)+2*p.dt_s
        grid=p.start_s+np.arange(int(np.ceil((limit-p.start_s)/p.dt_s))+2)*p.dt_s
        indices=np.arange(len(times))
        for onset,duration in ctx['pulses'][a]:
            first,end=np.searchsorted(grid,[onset,onset+duration],side='left')+steps
            command+=((indices>=first)&(indices<end)).astype(float)
        exact(profile['stimulus'],command,'independent START command shift')
        output.append(profile)
    exact(z['input_profile_times_s'],output[0]['times'],'input state grid')
    for key in ('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive'):
        close(z['input_profile_'+key],np.column_stack([p[key] for p in output]),'shifted independent '+key,atol=2e-13)
    return output


def summarize(counts,cdfs,reports,ctx,split,conditions,groups,raw_weights):
    area=ctx['saved']['area'];mask=ctx['val' if split=='inner' else ('test' if split=='outer' else 'train')];d=ctx['data']
    stats=[dispersion(value,conditions,groups,raw_weights,area) for value in counts]
    target=dispersion(d['binned_counts'][mask],d['condition'][mask],d['group'][mask],d['weights'][mask],area)
    rate_rows=np.array([rates(value,area,raw_weights) for value in counts])
    row=dict(kernel_score=float(np.mean([r['score'] for r in reports])),kernel_scores=np.array([r['score'] for r in reports]),
             mmd=float(np.mean([r['mmd'] for r in reports])),mean_rates=rate_rows.mean(0),
             fano_valid=bool(all(np.isfinite(s['fano']).all() for s in stats)),
             fano_distance=float(np.mean([fano_w1(target['fano'],s['fano'],area) for s in stats])))
    dependency=weak_audit.summarize_covariance([s['covariance'] for s in stats],target['covariance'])
    shape=physics.independent_shape(np.asarray(counts),d['binned_counts'][mask],area,raw_weights,d['weights'][mask])
    row.update(dependency);row.update(shape);row.update(first_metrics(np.asarray(cdfs),ctx['real_cdf'][split]))
    return row,stats,rate_rows


def audit_raw(path,ctx):
    experiment=ctx['experiment'];path=Path(path);inner=path.parent.name=='inner_raw';p=ctx['p'];saved=ctx['saved'];area=saved['area'];nu=len(area)
    journal=path.with_name(path.name.replace('_raw.npz','_journal.json'));record=json.loads(journal.read_text())
    assert record['output_sha256']==sha(path) and record['provenance']==experiment.checkpoint_provenance(ctx['prior_path'])
    sampled=not inner or (ctx['pair_index']==0 and ctx['fold']==0)
    rows={};counts_by_split={};cdfs_by_split={};reports_by_split={};physical_runs=0;noop=0;equal25=0
    with np.load(path,allow_pickle=False) as z:
        setting=json.loads(z['setting_json'].item());assert setting in definitions()
        assert str(z['source_sha256'])==sha(experiment.__file__) and str(z['parent_fit_sha256'])==sha(ctx['prior_path'])
        profiles=shifted_profiles(z,ctx,setting)
        close(z['resource_area_gains'],ctx['balance']['gain_by_area'],'unchanged kappa')
        close(z['resource_common_gain'],ctx['balance']['common_gain'],'unchanged common kappa')
        loops=[('inner',g,f'graph{g}_',192) for g in (0,1)] if inner else [(s,g,f'{s}_graph{g}_',n) for s,n in (('train',576),('outer',192)) for g in (0,1)]
        for split,g,prefix,n in loops:
            if split=='inner':conditions=z['sim_conditions'];groups=z['sim_groups'];raw_weights=z['sim_weights'];seed=int(saved['training_seeds'][g])+88000001
            else:
                conditions=saved['sim_train_conditions' if split=='train' else 'sim_conditions'];groups=saved['sim_train_groups' if split=='train' else 'sim_groups'];raw_weights=saved['sim_train_weights' if split=='train' else 'sim_weights'];seed=int(saved['training_seeds' if split=='train' else 'test_seeds'][g])
            result=read_result(z,p,prefix);result.update({key:z[prefix+key] for key in weak_audit.EXTRA})
            assert int(result['n_trials'])==n and int(result['simulation_seed'])==seed
            base=ctx['nets']['train' if split=='inner' else split][g];network,offset=network_for(base,ctx['balance'],setting['baseline_sd_pa'])
            for key in network:
                if prefix+'network_'+key in z:
                    if key in ('baseline_current_pa','visual_current_exc_pa','observed_currents','hidden_currents'):close(z[prefix+'network_'+key],network[key],'physical network '+key,atol=1e-10)
                    else:exact(z[prefix+'network_'+key],network[key],'frozen network '+key)
            close(z[prefix+'baseline_offsets_pa'],offset,'fixed independent rank offsets',atol=1e-10)
            for a in (0,1):
                offsets=offset[:nu][area==a];close(offsets.mean(),0.,'mean-zero regional current',atol=1e-12)
                close(offsets.std(),setting['baseline_sd_pa'],'declared regional current spread',atol=1e-10)
            exact(offset[nu:],np.zeros(len(offset)-nu),'hidden baseline unchanged')
            first,number=event_first(result,nu);counts=rebin(result,p,nu,.01);fine=rebin(result,p,nu,.005)
            pre='' if inner else ('training_' if split=='train' else 'outer_')
            exact(z[pre+'first_times_s'][g],first,'raw first time');exact(z[pre+'first_unit_counts'][g],number,'raw first count')
            exact(z[pre+'counts10ms'][g],counts,'raw10ms counts');exact(z[pre+'counts5ms'][g],fine,'raw5ms counts')
            output=cdf(first,area,weights(conditions,groups,raw_weights));close(z[pre+'first_cdf'][g],output,'independent CDF')
            close(z[pre+'real_first_cdf'],ctx['real_cdf'][split],'original MAT first CDF');exact(z[pre+'first_thresholds_s'],THRESHOLDS,'absolute fixed thresholds')
            close(z[pre+'baseline_unit_rates_hz'][g],counts[:,:25].sum((0,1))/n/.25,'unit baseline rates')
            measures=timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],n,network['area'],network['readout_indices'],tuple(network['observed_counts']))
            report=scoring.score(ctx['refs'][split],measures,conditions,groups,raw_weights)
            persisted=json.loads(z[pre+'kernel_reports_json'].item())[g];compare(persisted['summary_rows'][0],report['summary_rows'][0],'kernel report')
            counts_by_split.setdefault(split,[]).append(counts);cdfs_by_split.setdefault(split,[]).append(output);reports_by_split.setdefault(split,[]).append(report)
            gains=1+ctx['condition_shrink']*ctx['fitted']['inner' if inner else 'full']['modulation'];close(result['condition_gains'],gains[conditions],'fixed known condition gain')
            if sampled:
                first_gain=np.r_[gains[conditions[0]][area],np.repeat(gains[conditions[0]],4),np.ones(8),np.repeat(gains[conditions[0]].mean(),4)]
                adjusted=dict(network)
                for key in ('visual_current_exc_pa','visual_current_inh_pa'):adjusted[key]=network[key]*first_gain
                physical(result,adjusted,p,ctx['actual_mechanism'],profiles);frozen.noise_and_current(result,network,p,ctx['state_setting']);physical_runs+=1
            if setting['baseline_sd_pa']==0 and setting['name']!='off':
                control=path.with_name(f'{ctx["tag"]}_fold{ctx["fold"]}_off_raw.npz') if inner else ctx['parent_archive']
                with np.load(control,allow_pickle=False) as old:
                    previous=read_result(old,p,prefix)
                    for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                        exact(result[key][result['spike_time_s']<=.025+1e-12],previous[key][previous['spike_time_s']<=.025+1e-12],'shift-only first25 events')
                    mask=result['trace_times_s']<=.025+1e-12
                    for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','adaptation_trace_pa','current_trace_pa','visual_current_trace_pa'):exact(result[key][mask],previous[key][mask],'shift-only first25 physical')
                    pf,_=event_first(previous,nu);exact(output[:,4],cdf(pf,area,weights(conditions,groups,raw_weights))[:,4],'shift-only first25 CDF')
                equal25+=1
            if not inner and setting['name']=='off':
                with np.load(ctx['parent_archive'],allow_pickle=False) as old:weak_audit.check_replay(result,old,prefix,p);exact(result['state_cross_fraction'],old[prefix+'state_cross_fraction'],'OFF c metadata')
                noop+=1
        for split,counts in counts_by_split.items():
            conditions=z['sim_conditions'] if inner else saved['sim_train_conditions' if split=='train' else 'sim_conditions']
            groups=z['sim_groups'] if inner else saved['sim_train_groups' if split=='train' else 'sim_groups'];w=z['sim_weights'] if inner else saved['sim_train_weights' if split=='train' else 'sim_weights']
            row,stats,rate_rows=summarize(counts,cdfs_by_split[split],reports_by_split[split],ctx,split,conditions,groups,w);rows[split]=row
            pre='' if inner else ('training_' if split=='train' else 'outer_')
            compare(json.loads(z[pre+'row_json'].item()),row,'independent full raw row')
            close(z[pre+'rates'],rate_rows,'raw rates');close(z[pre+'fano'],[s['fano'] for s in stats],'raw Fano');close(z[pre+'covariance'],[s['covariance'] for s in stats],'raw covariance')
            for key,value in row.items():
                if pre+key in z and key not in ('kernel_score','kernel_scores','mmd','mean_rates','fano_valid','fano_distance'):close(z[pre+key],value,'raw metric array '+key)
    serial=lambda value: value.tolist() if isinstance(value,np.ndarray) else value
    return dict(all_checks_passed=True,path=str(path),sha256=sha(path),journal_sha256=sha(journal),audit_script_sha256=sha(__file__),
                inner=inner,setting=setting,rows={split:{k:serial(v) for k,v in row.items()} for split,row in rows.items()},
                physical_sample_runs=physical_runs,noop_replay_runs=noop,shifted_first25_equalities=equal25)


def main():
    import mechanistic_firstlatency_experiment as experiment
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--available',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);records=[];paths=[]
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            ctx=None;tag='_'.join(names)
            for path in sorted([*(experiment.OUT/'inner_raw').glob(f'{tag}_fold{fold}_*_raw.npz'),*(experiment.OUT/'raw').glob(f'{tag}_fold{fold}_*_raw.npz')]):
                journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
                if not journal.exists():continue
                cache=OUT/(path.parent.name+'_'+path.stem+'_audit.json');record=json.loads(cache.read_text()) if cache.exists() else None
                if record is None or record['audit_script_sha256']!=sha(__file__) or record['sha256']!=sha(path) or record['journal_sha256']!=sha(journal):
                    if ctx is None:ctx=context(pair,fold,experiment)
                    record=audit_raw(path,ctx);cache.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
                    print(json.dumps(dict(status='firstlatency_raw_pass',pair='/'.join(names),fold=fold,file=path.name)),flush=True)
                records.append(record);paths.append(cache)
    summary=dict(all_checks_passed=True,raw_archives=len(records),inner_archives=sum(r['inner'] for r in records),final_archives=sum(not r['inner'] for r in records),
                 physical_sample_runs=sum(r['physical_sample_runs'] for r in records),noop_replay_runs=sum(r['noop_replay_runs'] for r in records),
                 shifted_first25_equalities=sum(r['shifted_first25_equalities'] for r in records),script_sha256=sha(__file__),record_sha256={str(p):sha(p) for p in paths})
    (OUT/'raw_audit.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='record_sha256'}),flush=True)


if __name__=='__main__':main()
