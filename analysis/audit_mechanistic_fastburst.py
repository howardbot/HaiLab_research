"""Independent rate-matched fast-burst verification from immutable events.

No model generation is invoked. Real/simulated interval membership, weighted
fractions and observed-E rates are reconstructed without the scoring module.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import audit_mechanistic_burstfeedback as burst
from audit_mechanistic_adaptation import sha,close,exact
from audit_mechanistic_crossarea import read_result,rebin,physical

ROOT=burst.ROOT
OUT=ROOT/'results/mechanistic_fastburst_audit'
PHASES=('pre','early','late','post')
WINDOWS=np.array([[-.25,0.],[0.,.15],[.15,.5],[0.,.5]])
THRESHOLDS=np.array([.001,.002,.005,.010,.020,.050])
BANDS=np.array([0.,.002,.005,.010,.020])


def interval_counts(result,p,nobs):
    """Per trial/observed unit numerator+denominator using exact endpoint steps."""
    nr=int(result['n_trials']);numerator=np.zeros((nr,nobs,4,6),dtype=np.int64);denominator=np.zeros((nr,nobs,4),dtype=np.int64)
    tr=result['spike_trial'];unit=result['spike_unit'];step=result['spike_step']
    for phase,(left,right) in enumerate(WINDOWS):
        lo=round((left-p.start_s)/p.dt_s);hi=round((right-p.start_s)/p.dt_s)
        take=(unit<nobs)&(step>=lo)&(step<hi)
        order=np.lexsort((step[take],unit[take],tr[take]));s=step[take][order];u=unit[take][order];t=tr[take][order]
        same=(u[1:]==u[:-1])&(t[1:]==t[:-1]);gap=np.diff(s)[same]*p.dt_s;tu=t[1:][same];uu=u[1:][same]
        np.add.at(denominator[...,phase],(tu,uu),1)
        for k,threshold in enumerate(THRESHOLDS):np.add.at(numerator[...,phase,k],(tu,uu),(gap<threshold-1e-12).astype(np.int64))
    return numerator,denominator


def fractions(numerator,denominator,area,weights):
    weights=np.array(weights,dtype=float,copy=True);weights/=weights.sum();answer=np.full((4,2,6),np.nan)
    num=np.zeros_like(answer);den=np.zeros((4,2))
    for a in (0,1):
        take=area==a
        for phase in range(4):
            den[phase,a]=sum(weights[r]*denominator[r,take,phase].sum() for r in range(len(weights)))
            for k in range(6):
                num[phase,a,k]=sum(weights[r]*numerator[r,take,phase,k].sum() for r in range(len(weights)))
                if den[phase,a]>0:answer[phase,a,k]=num[phase,a,k]/den[phase,a]
    return dict(fractions=answer,weighted_numerators=num,weighted_denominators=den)


def independent_report(result,network,condition,groups,raw_weights,p):
    """All four phases' interval counts/rates/bands, independent raw cell loops."""
    area=np.asarray(network['observed_area']);nobs=network['n_observed'];ntrials=int(result['n_trials'])
    weights=burst.first.weights(condition,groups,raw_weights);n=np.bincount(area,minlength=2)
    ne=np.bincount(area[~network['inhibitory'][:nobs]],minlength=2)
    count=np.zeros((4,2));den=np.zeros((4,2));num=np.zeros((4,2,6));bands=np.zeros((4,2,4));ecount=np.zeros((4,2))
    tr=result['spike_trial'];u=result['spike_unit'];steps=result['spike_step'];take=u<nobs
    order=np.lexsort((steps[take],u[take],tr[take]));s=steps[take][order];tu=tr[take][order];uu=u[take][order]
    key=tu*nobs+uu;boundaries=np.r_[0,np.flatnonzero(np.diff(key))+1,len(key)]
    thresholds=np.rint(THRESHOLDS/p.dt_s).astype(int);edges=np.rint(BANDS/p.dt_s).astype(int)
    for left,right in zip(boundaries[:-1],boundaries[1:]):
        if left==right:continue
        trial=int(tu[left]);unit=int(uu[left]);a=int(area[unit]);events=s[left:right];w=weights[trial]
        for k,(start,end) in enumerate(WINDOWS):
            lo=round((start-p.start_s)/p.dt_s);hi=round((end-p.start_s)/p.dt_s)
            selected=events[(events>=lo)&(events<hi)];gap=np.diff(selected)
            count[k,a]+=w*len(selected);den[k,a]+=w*len(gap)
            if not network['inhibitory'][unit]:ecount[k,a]+=w*len(selected)
            num[k,a]+=[w*np.count_nonzero(gap<t) for t in thresholds]
            bands[k,a]+=[w*np.count_nonzero((gap>=low)&(gap<high)) for low,high in zip(edges[:-1],edges[1:])]
    exposure=np.diff(WINDOWS,axis=1)*n[None,:]
    probability=np.divide(num,den[...,None],out=np.full_like(num,np.nan),where=den[...,None]>0)
    bandprob=np.divide(bands,den[...,None],out=np.full_like(bands,np.nan),where=den[...,None]>0)
    erate=ecount/(np.diff(WINDOWS,axis=1)*ne[None,:])
    return dict(spike_count=count,interval_count=den,short_interval_count=num,band_interval_count=bands,
                isi_probability=probability,band_probability=bandprob,isi_density=num/exposure[...,None],band_density=bands/exposure[...,None],
                interval_density=den/exposure,rate_hz=count/exposure,e_spike_count=ecount,e_rate_hz=erate,
                n_observed_by_area=n,n_observed_e_by_area=ne,pre_e_rates_hz=erate[0],observed_e_pre_rates_hz=erate[0],
                pre_isi10_fraction=probability[0,:,3],pre_isi10_probability=probability[0,:,3],pre_isi10_density=(num/exposure[...,None])[0,:,3],
                pre_isi10_numerator=num[0,:,3],pre_isi_denominator=den[0],fastburst_valid=bool(np.isfinite(probability).all()))


def real_report(names,data,mask):
    """Reconstruct selected original MAT cells on the 30 kHz clock."""
    area=data['area'];n=np.bincount(area,minlength=2);w=burst.first.weights(data['condition'][mask],data['group'][mask],data['weights'][mask])
    rows=data['source_rows'][mask];count=np.zeros((4,2));den=np.zeros((4,2));num=np.zeros((4,2,6));bands=np.zeros((4,2,4))
    thresholds=np.rint(THRESHOLDS*30000).astype(int);edges=np.rint(BANDS*30000).astype(int)
    for a,name in enumerate(names):
        session=burst.load(name);assert session['sha256']==data['sources'][name]
        for i,row in enumerate(rows):
            anchor=session['ev'][118][row]
            for events in session['spikes'][row]:
                ticks=np.rint((events-anchor)*30000).astype(np.int64)
                for k,(start,end) in enumerate(WINDOWS):
                    lo=round(start*30000);hi=round(end*30000);t=ticks[(ticks>=lo)&(ticks<hi)];g=np.diff(t)
                    count[k,a]+=w[i]*len(t);den[k,a]+=w[i]*len(g)
                    num[k,a]+=[w[i]*np.count_nonzero(g<threshold) for threshold in thresholds]
                    bands[k,a]+=[w[i]*np.count_nonzero((g>=low)&(g<high)) for low,high in zip(edges[:-1],edges[1:])]
    exposure=np.diff(WINDOWS,axis=1)*n[None,:]
    probability=np.divide(num,den[...,None],out=np.full_like(num,np.nan),where=den[...,None]>0)
    bandprob=np.divide(bands,den[...,None],out=np.full_like(bands,np.nan),where=den[...,None]>0)
    return dict(spike_count=count,interval_count=den,short_interval_count=num,band_interval_count=bands,
                isi_probability=probability,band_probability=bandprob,isi_density=num/exposure[...,None],band_density=bands/exposure[...,None],
                interval_density=den/exposure,rate_hz=count/exposure,n_observed_by_area=n,
                pre_isi10_fraction=probability[0,:,3],pre_isi10_probability=probability[0,:,3],pre_isi10_density=(num/exposure[...,None])[0,:,3],
                pre_isi10_numerator=num[0,:,3],pre_isi_denominator=den[0],fastburst_valid=bool(np.isfinite(probability).all()),real_source_rows=rows)


def observed_e_rates(result,network,p):
    """Mean synthetic observed-E PRE rate per area, no observed cell pairing."""
    nobs=network['n_observed'];area=network['observed_area'];targets=np.flatnonzero(~network['inhibitory'][:nobs])
    take=(result['spike_unit']<nobs)&(result['spike_step']>=round((-.25-p.start_s)/p.dt_s))&(result['spike_step']<round(-p.start_s/p.dt_s))
    count=np.bincount(result['spike_unit'][take],minlength=len(network['area']))
    return np.array([count[targets[area[targets]==a]].sum()/(int(result['n_trials'])*.25*np.count_nonzero(area[targets]==a)) for a in (0,1)])


def context(pair,fold,experiment):
    ctx=burst.context(pair,fold,experiment)
    path=ROOT/'results/simulation_network/mechanistic_burstfeedback'/f'{ctx["tag"]}_fold{fold}_fit.npz'
    manifest=json.loads((path.parent/'manifest.json').read_text());assert sha(path)==manifest['output_fit_sha256'][path.name]
    with np.load(path,allow_pickle=False) as z:
        jump=float(z['feedback_jump_pa'][1]);train_path=Path(str(z['final_train_archive_path']));outer_path=Path(str(z['final_outer_archive_path']))
        assert str(z['final_train_archive_sha256'])==sha(train_path) and str(z['final_outer_archive_sha256'])==sha(outer_path)
        train_prefixes=list(map(str,z['final_train_archive_prefixes']))
    ctx.update(prior_path=path,parent_feedback_jump_pa=jump,parent_train_path=train_path,parent_train_prefixes=train_prefixes,parent_outer_path=outer_path)
    ctx['fast_real']={key:real_report(ctx['names'],ctx['data'],mask) for key,mask in (('inner',ctx['val']),('train',ctx['train']),('outer',ctx['test']))}
    return ctx


def calibration_key(mean_rates,target,offsets,index):
    return (float(np.max(abs(np.asarray(mean_rates)-target))),float(np.linalg.norm(offsets)),int(index))


def matched(mean_rates,target):
    return bool(np.isfinite(mean_rates).all() and np.all(abs(np.asarray(mean_rates)-target)<=1.+1e-10))


def correction(offsets,mean_rates,target,slope):
    return np.clip(np.asarray(offsets)+(np.asarray(target)-np.asarray(mean_rates))/np.asarray(slope),-120.,120.)


def metric_summary(reports,reference):
    prob=np.array([r['isi_probability'] for r in reports]);density=np.array([r['isi_density'] for r in reports])
    error=np.mean(abs(prob[:,0,:,3]-reference['isi_probability'][0,:,3]),axis=1)
    den_error=np.mean(abs(density[:,0,:,3]-reference['isi_density'][0,:,3]),axis=1)
    valid=bool(np.isfinite(prob).all() and np.isfinite(reference['isi_probability']).all() and np.isfinite(density).all())
    return dict(pre_isi10_mae=float(np.mean(error)),graph_pre_isi10_mae=error,
                pre_isi10_density_mae=float(np.mean(den_error)),graph_pre_isi10_density_mae=den_error,
                fastburst_valid=valid,direct_timing_valid=valid,
                observed_e_pre_rates_hz=np.array([r['observed_e_pre_rates_hz'] for r in reports]),
                graph_isi_probability=prob,graph_isi_density=density,graph_rate_hz=np.array([r['rate_hz'] for r in reports]),
                graph_e_rate_hz=np.array([r['e_rate_hz'] for r in reports]),graph_interval_count=np.array([r['interval_count'] for r in reports]),
                graph_short_interval_count=np.array([r['short_interval_count'] for r in reports]),graph_band_probability=np.array([r['band_probability'] for r in reports]),
                graph_band_density=np.array([r['band_density'] for r in reports]))


MARGINS=dict(first_early_mae=.01,mmd=.005,cross_r_error=.02,covariance_error=.05,peak_time_error_ms=5.,peak_amplitude_error=.04,postpeak_error=.04,first_no_spike_mae=.005)


def guarded(rows,target):
    rows=burst.first.weak_audit.independent_guards(rows,target);control=rows[0]
    for row in rows:
        row['rate_matched']=bool(np.isfinite(row['e_pre_rate_residual_hz']).all() and np.all(abs(np.asarray(row['e_pre_rate_residual_hz']))<=1.+1e-10))
        for key,margin in MARGINS.items():row[key+'_within_margin']=bool(np.isfinite([row[key],control[key]]).all() and row[key]<=control[key]+margin+1e-10)
        delta=control['pre_isi10_mae']-row['pre_isi10_mae'];row['primary_improvement']=delta;row['primary_improved']=bool(np.isfinite(delta) and delta>1e-10)
        row['eligible']=bool(row['rate_matched'] and row['relative_rate_guard_pass'] and row['fano_valid'] and row['fano_guard_pass']
                             and row['dependency_valid'] and row['shape_valid'] and row['direct_timing_valid'] and row['primary_improved']
                             and all(row[k+'_within_margin'] for k in MARGINS))
    return rows


def choose(rows,target):
    rows=guarded(rows,target);active=list(range(1,len(rows)));valid=[i for i in active if rows[i]['eligible']]
    if valid:return rows,min(valid,key=lambda i:(rows[i]['pre_isi10_mae'],rows[i]['feedback_jump_pa'])),'eligible_primary'
    match=[i for i in active if rows[i]['rate_matched'] and rows[i]['direct_timing_valid']]
    if match:return rows,min(match,key=lambda i:(rows[i]['pre_isi10_mae'],rows[i]['feedback_jump_pa'])),'matched_diagnostic'
    return rows,min(active,key=lambda i:(np.max(abs(np.asarray(rows[i]['e_pre_rate_residual_hz']))),rows[i]['pre_isi10_mae'] if np.isfinite(rows[i]['pre_isi10_mae']) else float('inf'),rows[i]['feedback_jump_pa'])),'unmatched_diagnostic'


def expected_network(ctx,stage,graph,offset):
    network=burst.network_for(ctx,stage,graph);changed=dict(network);base=network['baseline_current_pa'].copy();nobs=network['n_observed']
    vector=np.zeros(len(base));enabled=~network['inhibitory'][:nobs];vector[:nobs]=np.asarray(offset)[network['observed_area']]*enabled
    changed['baseline_current_pa']=base+vector
    return changed,vector


def archive_audit(path,ctx):
    path=Path(path);journal_path=path.with_name(path.name.replace('_raw.npz','_journal.json'));journal=json.loads(journal_path.read_text())
    experiment=ctx['experiment'];p=ctx['p'];area=ctx['saved']['area'];nu=len(area)
    sample=(ctx['pair_index']==0 and ctx['fold']==0) or path.parent.name!='inner_raw'
    directs=[];cdfs=[];clusters=[];counts=[];reports=[];physical_samples=0
    with np.load(path,allow_pickle=False) as z:
        stage=str(z['stage']);setting=json.loads(z['setting_json'].item());offset=np.asarray(setting['dc_offsets_pa'],float)
        assert offset.shape==(2,) and np.isfinite(offset).all() and np.all(abs(offset)<=120.+1e-12)
        jump=float(setting['feedback_jump_pa']);assert jump in (0.,100.,150.,300.,450.,600.)
        assert journal['output_sha256']==sha(path)
        assert journal['provenance']==dict(experiment.checkpoint_provenance(ctx['prior_path']),stage=stage,setting=setting)
        # The frozen ancestor constructs this inherited header. The executing
        # new driver/direct scorer are pinned separately by the stage journal.
        assert str(z['source_sha256'])==sha(experiment.prior.__file__) and str(z['engine_sha256'])==sha(experiment.engine.__file__)
        assert str(z['metrics_sha256'])==sha(experiment.prior.metrics.__file__)
        assert str(z['parent_fit_sha256'])==sha(ctx['prior_path'])
        mask,condition,group,raw_weights,stem,ntrials=burst.stage_data(ctx,stage)
        seedbase=ctx['saved']['training_seeds']+90000001 if stage=='inner' else ctx['saved']['training_seeds' if stage=='train' else 'test_seeds']
        exact(z['sim_conditions'],condition,'balanced conditions');exact(z['sim_groups'],group,'balanced groups');exact(z['sim_weights'],raw_weights,'balanced weights')
        reference=json.loads(z['direct_reference_json'].item());burst.first.compare(reference,ctx['fast_real'][stage],'independent MAT interval reference')
        profiles=[burst.first.physics.independent_profile(p,ctx['pulses'][a],ctx['actual_mechanism'],float(ctx['saved']['rise_tau_s'][a]),ctx['actual_mechanism'].exc_u) for a in (0,1)]
        for graph in (0,1):
            prefix=f'{stem}{graph}_';result=read_result(z,p,prefix)
            assert int(result['n_trials'])==ntrials and int(result['simulation_seed'])==int(seedbase[graph])
            network,vector=expected_network(ctx,stage,graph,offset)
            close(z[prefix+'dc_offsets_by_unit_pa'],vector,'uniform observed-E-only DC',atol=1e-10)
            for key,value in network.items():
                if prefix+'network_'+key in z:
                    if key in ('baseline_current_pa','visual_current_exc_pa','observed_currents','hidden_currents'):close(z[prefix+'network_'+key],value,'physical frozen/DC network '+key,atol=1e-10)
                    else:exact(z[prefix+'network_'+key],value,'frozen graph '+key)
            direct=independent_report(result,network,condition,group,raw_weights,p);directs.append(direct)
            burst.first.compare(json.loads(z['direct_reports_json'].item())[graph],direct,'independent interval extraction')
            for key,value in direct.items():
                if 'direct_'+key in z:close(z['direct_'+key][graph],value,'direct array '+key)
            count=rebin(result,p,nu,.01);fine=rebin(result,p,nu,.005);counts.append(count)
            exact(z['counts10ms'][graph],count,'raw coarse counts');exact(z['counts5ms'][graph],fine,'raw fine counts')
            sf,number=burst.first.event_first(result,nu);exact(z['first_times_s'][graph],sf,'raw first times');exact(z['first_unit_counts'][graph],number,'raw unit counts')
            balanced=burst.first.weights(condition,group,raw_weights);cf=burst.first.cdf(sf,area,balanced);cdfs.append(cf);close(z['first_cdf'][graph],cf,'raw first CDF')
            short=burst.event_windows(result,p,nu);exact(z['short_window_counts'][graph],short,'raw short windows');cluster=burst.cluster_profile(short,area,balanced);clusters.append(cluster);close(z['cluster_profile'][graph],cluster,'raw cluster profile')
            measure=burst.first.timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],ntrials,network['area'],network['readout_indices'],tuple(network['observed_counts']))
            report=burst.first.scoring.score(ctx['refs'][stage],measure,condition,group,raw_weights);reports.append(report)
            burst.first.compare(json.loads(z['kernel_reports_json'].item())[graph]['summary_rows'][0],report['summary_rows'][0],'raw kernel score')
            if sample:
                result.update({key:z[prefix+key] for key in (*burst.first.weak_audit.EXTRA,*burst.FEEDBACK_FIELDS)})
                gain=1+ctx['condition_shrink']*ctx['fitted']['inner' if stage=='inner' else 'full']['modulation'];close(result['condition_gains'],gain[condition],'frozen conditional gain')
                fg=np.r_[gain[condition[0]][area],np.repeat(gain[condition[0]],4),np.ones(8),np.repeat(gain[condition[0]].mean(),4)]
                adjusted=dict(network)
                for key in ('visual_current_exc_pa','visual_current_inh_pa'):adjusted[key]=network[key]*fg
                physical(result,adjusted,p,ctx['actual_mechanism'],profiles);burst.feedback_and_current(result,network,p,jump);physical_samples+=1
        row,_,_=burst.summarize(counts,cdfs,clusters,reports,ctx,stage,condition,group,raw_weights);row.update(metric_summary(directs,ctx['fast_real'][stage]))
        stored=json.loads(z['row_json'].item());burst.first.compare(stored,row,'independent probe metrics')
        burst.first.compare(json.loads(z['direct_summary_json'].item()),metric_summary(directs,ctx['fast_real'][stage]),'independent direct summary')
    serial=lambda v:v.tolist() if isinstance(v,np.ndarray) else v
    return dict(all_checks_passed=True,path=str(path),sha256=sha(path),journal_sha256=sha(journal_path),audit_script_sha256=sha(__file__),stage=stage,setting=setting,
                row={**{k:serial(v) for k,v in row.items()},**setting},physical_sample_runs=physical_samples,raw_runs=2)


def main():
    import mechanistic_fastburst_experiment as experiment
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--available',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);records=[];paths=[]
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            ctx=None;tag='_'.join(names)
            for path in sorted([*(experiment.OUT/'inner_raw').glob(f'{tag}_fold{fold}_*_raw.npz'),*(experiment.OUT/'train_raw').glob(f'{tag}_fold{fold}_*_raw.npz'),*(experiment.OUT/'raw').glob(f'{tag}_fold{fold}_*_raw.npz')]):
                journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
                if not journal.exists():continue
                cache=OUT/(path.parent.name+'_'+path.stem+'_audit.json');record=json.loads(cache.read_text()) if cache.exists() else None
                if record is None or record['audit_script_sha256']!=sha(__file__) or record['sha256']!=sha(path) or record['journal_sha256']!=sha(journal):
                    if ctx is None:ctx=context(pair,fold,experiment)
                    record=archive_audit(path,ctx);cache.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
                    print(json.dumps(dict(status='fastburst_raw_pass',pair='/'.join(names),fold=fold,file=path.name)),flush=True)
                records.append(record);paths.append(cache)
    result=dict(all_checks_passed=True,raw_archives=len(records),raw_runs=sum(r['raw_runs'] for r in records),physical_sample_runs=sum(r['physical_sample_runs'] for r in records),
                script_sha256=sha(__file__),record_sha256={str(p):sha(p) for p in paths})
    (OUT/'raw_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='record_sha256'}),flush=True)


if __name__=='__main__':main()
