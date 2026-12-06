"""Independent event/condition/state audit; never calls a network simulator."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import mechanistic_factorial_experiment as experiment
import mechanistic_factorial_score as scoring
import mechanistic_crossarea_timing as timing
from audit_mechanistic_adaptation import sha,close,exact,rates,dispersion,fano_w1
from audit_mechanistic_crossarea import rebin,read_result,physical,audit_network,curve,isi
from audit_mechanistic_rise import external_profile

ROOT=experiment.ROOT
INPUT=experiment.OUT
OUT=ROOT/'results/mechanistic_factorial_audit'
EXTRA=('state_global_trace','state_regional_trace','noise_trace','private_noise_trace',
       'final_state_global','final_state_regional','final_observed_private','final_hidden_private',
       'final_noise','condition_gains','state_fraction','state_cross_fraction','state_tau_s')


def independent_condition(data,mask,values):
    s,t=np.deg2rad(values[:,:2]).T
    nx=np.sin(s)*np.cos(t);ny=np.sin(s)*np.sin(t);nz=np.cos(s);d=values[:,2]
    raw=np.c_[nx,ny,nx*nx-ny*ny,2*nx*ny,nz,d==np.unique(d)[1],d==np.unique(d)[2]]
    mean=raw.mean(0);sd=raw.std(0);X=(raw-mean)/sd;area=data['area']
    r=np.stack([data['binned_counts'][:,25:,area==a].sum((1,2))/(.5*sum(area==a)) for a in (0,1)],1)
    target=np.asarray([np.average(r[mask&(data['condition']==c)],axis=0,weights=data['weights'][mask&(data['condition']==c)]) for c in range(96)])
    grand=target.mean(0);beta=np.linalg.solve(X.T@X/96+.1*np.eye(7),X.T@(target/grand-1)/96)
    modulation=X@beta;modulation-=modulation.mean(0);scale=np.maximum(1.,abs(modulation).max(0)/.5);modulation/=scale
    return dict(features=X,feature_mean=mean,feature_sd=sd,coefficients=beta,target_post_rates_hz=target,
        grand_post_rates_hz=grand,modulation=modulation,gain_table=1+modulation,modulation_scale=scale,
        fit_source_rows=data['source_rows'][mask],fit_groups=np.unique(data['group'][mask]),condition_values=values,ridge=.1)


def context(pair,fold):
    names,tag,parent_path,parent_archive,saved,p,mechanism,pulses=experiment.read_parent(pair,fold)
    data=experiment.fit.real_data(names);test=np.isin(data['group'],experiment.fit.coarse.FOLDS[fold]);train=~test
    groups=np.unique(data['group'][train]);val=train&np.isin(data['group'],groups[[1,4]]);inner=train&~val
    exact(saved['train_rows'],data['source_rows'][train],'raw TRAIN rows');exact(saved['test_rows'],data['source_rows'][test],'raw OUTER rows')
    exact(saved['real_train_counts'],data['binned_counts'][train],'raw TRAIN counts');exact(saved['real_counts5ms'],data['fine_counts5ms'][test],'raw OUTER counts')
    values=np.unique(experiment.fit.load(names[0])['cond'],axis=0)
    fitted={key:independent_condition(data,mask,values) for key,mask in (('inner',inner),('full',train))}
    raw=timing.real_population_events(names,design=data);refs={};bandwidths={}
    for key,fitmask,evalmask in (('inner',inner,val),('train',train,train),('outer',train,test)):
        fitraw=timing.subset_recordings(raw,fitmask);evaluation=timing.subset_recordings(raw,evalmask)
        band=scoring.prepare_bandwidth(fitraw['measures'],fitraw['condition'],fitraw['group'],fitraw['weights'],taus_s=(.005,),required_conditions=np.arange(96))
        bandwidths[key]=band;refs[key]=scoring.prepare_reference(evaluation['measures'],evaluation['condition'],evaluation['group'],evaluation['weights'],band,required_conditions=np.arange(96))
    profiles=[external_profile(p,float(saved['arrival_s'][a]),float(saved['rise_tau_s'][a])) for a in (0,1)]
    nets={split:experiment.networks_from_parent(saved,p,saved[seeds]) for split,seeds in (('train','train_graph_seeds'),('outer','test_graph_seeds'))}
    def target(mask):
        return dict(rates=rates(data['binned_counts'][mask],data['area'],data['weights'][mask]),
                    stats=dispersion(data['binned_counts'][mask],data['condition'][mask],data['group'][mask],data['weights'][mask],data['area']))
    return dict(names=names,tag=tag,parent_path=parent_path,parent_archive=parent_archive,saved=saved,p=p,mechanism=mechanism,
        data=data,train=train,test=test,val=val,inner=inner,fitted=fitted,refs=refs,bandwidths=bandwidths,
        profiles=profiles,nets=nets,targets={'inner':target(val),'full':target(train)})


def compare_values(actual,expected,label):
    for key,value in expected.items():
        if key not in actual:continue
        if isinstance(value,(list,np.ndarray)):
            try:close(actual[key],value,label+'/'+key)
            except (TypeError,ValueError):exact(actual[key],value,label+'/'+key)
        elif isinstance(value,(bool,np.bool_)):assert bool(actual[key])==bool(value),label+'/'+key
        elif isinstance(value,(int,float,np.number)):close(actual[key],value,label+'/'+key)
        else:assert actual[key]==value,label+'/'+key


def condition_archive(z,prefix,expected):
    for key,value in expected.items():
        if np.asarray(value).dtype.kind in 'biu':exact(z[prefix+key],value,'condition '+key)
        else:close(z[prefix+key],value,'condition '+key,atol=1e-10)


def noise_and_current(result,network,p,setting):
    f=float(setting['state_fraction']);c=float(setting['state_cross_fraction'])
    for key in EXTRA:assert np.isfinite(result[key]).all(),key
    exact(result['state_fraction'],f,'state fraction');exact(result['state_cross_fraction'],c,'state cross fraction');exact(result['state_tau_s'],setting['state_tau_s'],'state time constant')
    region=np.r_[network['observed_area'],np.repeat([0,1,0,1,2],4)]
    expected=(np.sqrt(1-f)*result['private_noise_trace']+np.sqrt(f*(1-c))*result['state_regional_trace'][:,region]+
        np.sqrt(f*c)*result['state_global_trace']) if f else result['private_noise_trace']
    close(result['noise_trace'],expected,'actual mixed normalized noise',atol=1e-12)
    private=np.c_[result['final_observed_private'],result['final_hidden_private']]
    final=(np.sqrt(1-f)*private+np.sqrt(f*(1-c))*result['final_state_regional'][:,region]+
        np.sqrt(f*c)*result['final_state_global']) if f else private
    close(result['final_noise'],final,'ALLtrial final normalized noise',atol=1e-12)
    current=network['baseline_current_pa']+result['visual_current_trace_pa'][:-1]+p.noise_sd_pa*result['noise_trace'][:-1]-result['adaptation_trace_pa'][:-1]
    np.testing.assert_allclose(result['current_trace_pa'][:-1],current,atol=1e-4,rtol=2e-6)
    # Final current/visual rows repeat the final START row, while final w has
    # already advanced to the END. Do not incorrectly subtract final w there.
    exact(result['current_trace_pa'][-1],result['current_trace_pa'][-2],'repeated final current row') if p.record_every_n==1 else None


def audit_raw(path,ctx):
    journal_path=path.with_name(path.name.replace('_raw.npz','_journal.json'));journal=json.loads(journal_path.read_text());digest=sha(path)
    assert journal['output_sha256']==digest
    assert journal['provenance']==experiment.checkpoint_provenance(ctx['parent_path'],experiment.engine,scoring)
    isinner=path.parent.name=='inner_raw';saved=ctx['saved'];p=ctx['p'];area=saved['area'];nu=len(area);runs=[];train_rates=[];train_stats=[];reports=[]
    with np.load(path,allow_pickle=False) as z:
        setting=json.loads(z['setting_json'].item());fitted=ctx['fitted']['inner' if isinner else 'full'];condition_archive(z,'condition_fit_',fitted)
        assert str(z['source_sha256'])==sha(experiment.__file__) and str(z['engine_sha256'])==sha(experiment.engine.__file__)
        assert str(z['parent_fit_sha256'])==sha(ctx['parent_path'])
        assert json.loads(z['bandwidth_json'].item())==ctx['bandwidths']['inner' if isinner else 'outer']
        loops=[('inner',g,f'graph{g}_',192) for g in (0,1)] if isinner else [(split,g,f'{split}_graph{g}_',nr) for split,nr in (('train',576),('outer',192)) for g in (0,1)]
        for split,g,prefix,nr in loops:
            unconfigured=ctx['nets']['train' if split=='inner' else split][g]
            network=audit_network(z,prefix+'network_',unconfigured,p,saved['parent_currents'],saved['parent_family'],saved['parent_strength_ns'])
            result=read_result(z,p,prefix)
            result.update({key:z[prefix+key] for key in EXTRA})
            assert int(result['n_trials'])==nr
            if split=='inner':
                cond=z['sim_conditions'];groups=z['sim_groups'];weights=z['sim_weights'];seed=int(saved['training_seeds'][g])+experiment.INNER_SEED_OFFSET
            else:
                cond=saved['sim_train_conditions' if split=='train' else 'sim_conditions'];groups=saved['sim_train_groups' if split=='train' else 'sim_groups'];weights=saved['sim_train_weights' if split=='train' else 'sim_weights'];seed=int(saved['training_seeds' if split=='train' else 'test_seeds'][g])
            assert int(result['simulation_seed'])==seed
            gains=1+float(setting['shrink'])*fitted['modulation'];close(result['condition_gains'],gains[cond],'known-condition gain per trial')
            close(gains.mean(0),[1,1],'mean1 condition gains',atol=1e-13);assert np.all(gains>=.5-1e-12) and np.all(gains<=1.5+1e-12)
            first_gain=np.r_[gains[cond[0]][area],np.repeat(gains[cond[0]],4),np.ones(8),np.repeat(gains[cond[0]].mean(),4)]
            adjusted=dict(network)
            adjusted['visual_current_exc_pa']=network['visual_current_exc_pa']*first_gain
            adjusted['visual_current_inh_pa']=network['visual_current_inh_pa']*first_gain
            diagnostics=physical(result,adjusted,p,ctx['mechanism'],ctx['profiles']);noise_and_current(result,network,p,setting)
            runs.append({key:diagnostics[key] for key in ('events','observed_events','hidden_events')})
            counts=rebin(result,p,nu,.01);expected_counts=z['counts10ms'][g] if isinner else z['train_counts10ms' if split=='train' else 'outer_counts5ms'][g]
            exact(expected_counts,counts if split!='outer' else rebin(result,p,nu,.005),'raw observed endpoint counts')
            stats=dispersion(counts,cond,groups,weights,area)
            if isinner:
                close(z['rates'][g],rates(counts,area,weights),'raw inner rates');close(z['fano'][g],stats['fano'],'raw inner Fano');close(z['covariance'][g],stats['covariance'],'raw inner covariance')
            elif split=='train':
                close(z['training_rates'][g],rates(counts,area,weights),'raw TRAIN rates');close(z['training_fano'][g],stats['fano'],'raw TRAIN Fano');close(z['training_covariance'][g],stats['covariance'],'raw TRAIN covariance')
            measures=timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],nr,network['area'],network['readout_indices'],tuple(network['observed_counts']))
            report=scoring.score(ctx['refs'][split],measures,cond,groups,weights)
            persisted=json.loads(z['kernel_reports_json' if isinner else ('training_kernel_reports_json' if split=='train' else 'outer_kernel_reports_json')].item())[g]
            compare_values(persisted['summary_rows'][0],report['summary_rows'][0],'rawtrial kernel score')
            if split in ('inner','train'):
                train_rates.append(rates(counts,area,weights));train_stats.append(stats);reports.append(report)
            if not isinner and str(z['variant'])=='current':
                with np.load(ctx['parent_archive'],allow_pickle=False) as parent:
                    for key in ('spike_step','spike_trial','spike_unit','spike_pre_reset_mv','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa','final_voltage_mv','final_g_exc_ns','final_g_inh_ns','final_adaptation_pa','delivered_conductance_ns'):
                        exact(result[key],parent[prefix+key],'full raw CURRENT parent replay '+key)
            if split=='outer':
                actual=saved['real_counts5ms'].reshape(len(saved['real_counts5ms']),75,2,nu).sum(2)
                actual_curve=curve(actual,area,saved['real_weights']);sim_curve=curve(counts,area,weights)
                row=json.loads(z['outer_metrics_json'].item())[g]
                close(row['area_psth_rmse_hz'],np.sqrt(np.mean((actual_curve[25:]-sim_curve[25:])**2)),'raw OUTER PSTH RMSE')
                close(row['kernel_score'],report['score'],'raw OUTER primary kernel score');close(row['mmd'],report['mmd'],'raw OUTER MMD')
        target=ctx['targets']['inner' if isinner else 'full'];train_rates=np.asarray(train_rates)
        row=json.loads(z['row_json' if isinner else 'training_row_json'].item())
        expected=dict(mean_rates=train_rates.mean(0),fano_valid=bool(all(np.isfinite(value['fano']).all() for value in train_stats)),
            fano_distance=float(np.mean([fano_w1(target['stats']['fano'],value['fano'],area) for value in train_stats])),
            kernel_score=float(np.mean([value['score'] for value in reports])),mmd=float(np.mean([value['mmd'] for value in reports])))
        compare_values(row,expected,'raw summary statistic')
    return dict(all_checks_passed=True,path=str(path),sha256=digest,journal_sha256=sha(journal_path),audit_script_sha256=sha(__file__),inner=isinner,setting=setting,row=row,
        physical_runs=len(runs),events=sum(value['events'] for value in runs),observed_events=sum(value['observed_events'] for value in runs),hidden_events=sum(value['hidden_events'] for value in runs))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-dir',type=Path,default=INPUT);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--available',action='store_true');args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True);records=[];audit_sha=sha(__file__)
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            paths=sorted([* (args.input_dir/'inner_raw').glob(f'{"_".join(names)}_fold{fold}_*_raw.npz'),* (args.input_dir/'raw').glob(f'{"_".join(names)}_fold{fold}_*_raw.npz')])
            paths=[path for path in paths if path.with_name(path.name.replace('_raw.npz','_journal.json')).exists()]
            ctx=None
            for path in paths:
                cache=args.output_dir/(path.parent.name+'_'+path.stem+'_audit.json');record=json.loads(cache.read_text()) if cache.exists() else None
                if record is None or record['sha256']!=sha(path) or record['audit_script_sha256']!=audit_sha or record['journal_sha256']!=sha(path.with_name(path.name.replace('_raw.npz','_journal.json'))):
                    if ctx is None:ctx=context(pair,fold)
                    record=audit_raw(path,ctx);cache.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
                    print(json.dumps(dict(status='raw_audit_pass',pair='/'.join(names),fold=fold,file=path.name)),flush=True)
                assert record['all_checks_passed'];records.append(record)
    if not args.available:
        manifest=json.loads((args.input_dir/'manifest.json').read_text());assert manifest['status']=='complete'
        assert len(records)==192 and sum(row['inner'] for row in records)==128
        for key in ('input_sha256','output_fit_sha256','raw_output_sha256','inner_output_sha256'):
            for name,digest in manifest[key].items():assert sha(name if key=='input_sha256' else args.input_dir/name)==digest,name
        for name,digest in manifest['mat_sha256'].items():assert sha(ROOT/'data'/f'{name}.mat')==digest,name
    result=dict(all_checks_passed=True,raw_archives=len(records),inner_archives=sum(row['inner'] for row in records),final_archives=sum(not row['inner'] for row in records),
        physical_runs=sum(row['physical_runs'] for row in records),events=sum(row['events'] for row in records),observed_events=sum(row['observed_events'] for row in records),hidden_events=sum(row['hidden_events'] for row in records),
        script_sha256=audit_sha,scope='Read-only raw endpoint rebin/delayed conductance/adaptation/knowncondition visual gains/innerfit-only coefficient reconstruction/shared+private noise/current/finalstate/kernel score/source routes. Never calls simulation.')
    (args.output_dir/('available_audit.json' if args.available else 'final_audit.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
