"""Independent generated-spike feedback and two-stage burst-model audit.

No network is run here. Feedback, refractory behavior, endpoint measures and
promotion decisions are reconstructed from immutable generated events.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

import audit_mechanistic_firstlatency as first
from audit_mechanistic_adaptation import sha,close,exact,rates,dispersion,fano_w1
from audit_mechanistic_crossarea import read_result,rebin,physical
from paired_area_followup import load

ROOT=first.ROOT
OUT=ROOT/'results/mechanistic_burstfeedback_audit'
FEEDBACK_FIELDS=('feedback_fast_trace_pa','feedback_slow_trace_pa','feedback_fast_final_pa','feedback_slow_final_pa',
                 'feedback_enabled_units','feedback_jump_pa','feedback_slow_jump_pa','feedback_fast_tau_s','feedback_slow_tau_s')
WINDOW_START_MS=np.array([-175,-125,-75,-25,0])


def recorded_windows(names,data):
    result=np.zeros((len(data['source_rows']),len(data['area']),5),dtype=np.int64);offset=0
    for name in names:
        session=load(name);assert session['sha256']==data['sources'][name]
        for r,source in enumerate(data['source_rows']):
            anchor=session['ev'][118][source]
            for unit,events in enumerate(session['spikes'][source]):
                ticks=np.rint((events-anchor)*30000).astype(np.int64)
                for k,left in enumerate(WINDOW_START_MS):result[r,offset+unit,k]=np.count_nonzero((ticks>=30*left)&(ticks<30*(left+25)))
        offset+=len(session['labels'])
    assert offset==len(data['area'])
    return result


def event_windows(result,p,nobs):
    answer=np.zeros((int(result['n_trials']),nobs,5),dtype=np.int64)
    for k,left in enumerate(WINDOW_START_MS):
        lo=int(round((left/1000-p.start_s)/p.dt_s));hi=int(round(((left+25)/1000-p.start_s)/p.dt_s))
        take=(result['spike_unit']<nobs)&(result['spike_step']>=lo)&(result['spike_step']<hi)
        np.add.at(answer[...,k],(result['spike_trial'][take],result['spike_unit'][take]),1)
    return answer


def cluster_profile(counts,area,weights):
    out=np.zeros((2,5,3));weights=np.asarray(weights)/sum(weights)
    for a in (0,1):
        units=np.flatnonzero(area==a)
        for k in range(5):
            for metric in range(3):
                value=(counts[:,units,k]>=metric+1) if metric<2 else counts[:,units,k]
                out[a,k,metric]=sum(weights[r]*sum(value[r])/len(units) for r in range(len(weights)))
    return out


def cluster_metrics(simulated,recorded):
    error=abs(np.asarray(simulated)[...,1]-np.asarray(recorded)[...,1])
    pre=error[:,:,:4].mean((1,2));post=error[:,:,4].mean(1)
    return dict(cluster_mae=float(pre.mean()),cluster_post25_mae=float(post.mean()),graph_cluster_mae=pre,graph_cluster_post25_mae=post)


def choose(rows,target):
    guarded,_,_=first.choose(rows,target);baseline=guarded[0]['cluster_mae']
    for row in guarded:
        row['cluster_guard_pass']=bool(np.isfinite([row['cluster_mae'],baseline]).all() and row['cluster_mae']<=baseline+1e-10)
        row['eligible']=bool(row['eligible'] and row['cluster_guard_pass'])
    valid=[i for i,row in enumerate(guarded) if row['eligible']]
    return guarded,(min(valid,key=lambda i:guarded[i]['first_early_mae']) if valid else 0),not bool(valid)


def feedback_and_current(result,network,p,jump):
    """Recover every saved feedback trace and all-trial final states from events."""
    n=len(network['area']);nr=int(result['n_trials']);ns=round((p.end_s-p.start_s)/p.dt_s)
    targets=np.flatnonzero(~network['inhibitory'][:network['n_observed']]);exact(result['feedback_enabled_units'],targets,'observed synthetic E feedback only')
    exact(result['feedback_jump_pa'],jump,'fast jump');exact(result['feedback_fast_tau_s'],.008,'fast tau');exact(result['feedback_slow_tau_s'],.080,'slow tau')
    af=np.exp(-p.dt_s/.008);ass=np.exp(-p.dt_s/.080)
    slow=jump*(1-ass)/(1-af);close(result['feedback_slow_jump_pa'],slow,'independent discrete compensation',atol=1e-11)
    close(jump*p.dt_s/(1-af),slow*p.dt_s/(1-ass),'infinite discrete per-spike current areas',atol=1e-10)
    steps=result['spike_step'];tr=result['spike_trial'];unit=result['spike_unit']
    order=np.lexsort((steps,unit,tr));s=steps[order];t=tr[order];u=unit[order]
    same=(t[1:]==t[:-1])&(u[1:]==u[:-1]);assert np.all(np.diff(s)[same]>=int(np.ceil(p.refractory_s/p.dt_s-1e-12)))
    enabled=np.isin(unit,targets);trace_steps=np.rint((result['trace_times_s']-p.start_s)/p.dt_s).astype(int)
    recovered=[]
    for amplitude,tau,trace_key,final_key in ((jump,.008,'feedback_fast_trace_pa','feedback_fast_final_pa'),(slow,.080,'feedback_slow_trace_pa','feedback_slow_final_pa')):
        impulse=np.zeros((ns+1,n));take=enabled&(tr==0);np.add.at(impulse,(steps[take],unit[take]),amplitude)
        states=lfilter([1.],[1.,-np.exp(-p.dt_s/tau)],impulse,axis=0)
        close(result[trace_key],states[trace_steps],'own-spike START feedback '+trace_key,atol=1e-9)
        final=np.bincount(tr[enabled].astype(np.int64)*n+unit[enabled],weights=amplitude*np.exp(-(ns-steps[enabled])*p.dt_s/tau),minlength=nr*n).reshape(nr,n)
        close(result[final_key],final,'ALLtrial endpoint '+final_key,atol=1e-8)
        assert np.isfinite(result[trace_key]).all() and np.isfinite(result[final_key]).all()
        recovered.append(states)
    # Current's final entry repeats the last START current; w/feedback final
    # trace entries are true END states. Reconstruct the correct ns−1 states.
    impulse=np.zeros((ns+1,n));take=tr==0
    np.add.at(impulse,(steps[take],unit[take]),25.)
    w=lfilter([1.],[1.,-np.exp(-p.dt_s/.2)],impulse,axis=0)
    start=np.minimum(trace_steps,ns-1)
    expected=network['baseline_current_pa']+result['visual_current_trace_pa']+p.noise_sd_pa*result['noise_trace']-w[start]+recovered[0][start]-recovered[1][start]
    np.testing.assert_allclose(result['current_trace_pa'],expected,atol=1e-4,rtol=2e-6,err_msg='physical current with generated feedback')
    f=float(result['state_fraction']);c=float(result['state_cross_fraction'])
    region=np.r_[network['observed_area'],np.repeat([0,1,0,1,2],4)]
    noise=np.sqrt(1-f)*result['private_noise_trace']+np.sqrt(f*(1-c))*result['state_regional_trace'][:,region]+np.sqrt(f*c)*result['state_global_trace']
    close(result['noise_trace'],noise,'fixed mixed noise',atol=1e-12)
    private=np.c_[result['final_observed_private'],result['final_hidden_private']]
    final=np.sqrt(1-f)*private+np.sqrt(f*(1-c))*result['final_state_regional'][:,region]+np.sqrt(f*c)*result['final_state_global']
    close(result['final_noise'],final,'fixed ALLtrial final noise',atol=1e-12)
    return dict(events=len(steps),observed_events=int((unit<network['n_observed']).sum()),hidden_events=int((unit>=network['n_observed']).sum()),
                enabled_feedback_cells=len(targets),discrete_area_per_spike_pa_s=float(jump*p.dt_s/(1-af)))


def context(pair,fold,experiment):
    ctx=first.context(pair,fold,experiment)
    path=ROOT/'results/simulation_network/mechanistic_firstlatency'/f'{ctx["tag"]}_fold{fold}_fit.npz'
    manifest=json.loads((path.parent/'manifest.json').read_text());assert sha(path)==manifest['output_fit_sha256'][path.name]
    with np.load(path,allow_pickle=False) as z:
        parent_archive=Path(str(z['archive_paths'][1]));assert sha(parent_archive)==str(z['archive_sha256'][1])
        sd=float(z['baseline_sd_pa'][1]);pulses=tuple(tuple(tuple(v) for v in area) for area in json.loads(z['pulses_by_area_json'].item()))
    ctx.update(prior_path=path,parent_archive=parent_archive,parent_sd=sd,pulses=pulses)
    ctx['windows']=recorded_windows(ctx['names'],ctx['data']);ctx['real_cluster']={}
    for split,mask in (('inner',ctx['val']),('train',ctx['train']),('outer',ctx['test'])):
        data=ctx['data'];w=first.weights(data['condition'][mask],data['group'][mask],data['weights'][mask])
        ctx['real_cluster'][split]=cluster_profile(ctx['windows'][mask],data['area'],w)
    return ctx


def network_for(ctx,split,g):
    return first.network_for(ctx['nets']['train' if split=='inner' else split][g],ctx['balance'],ctx['parent_sd'])[0]


def stage_data(ctx,stage):
    saved=ctx['saved']
    if stage=='inner':
        return ctx['val'],np.tile(np.arange(96),2),np.repeat(np.unique(ctx['data']['group'][ctx['val']]),96),np.ones(192),'graph',192
    if stage=='train':return ctx['train'],saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights'],'train_graph',576
    return ctx['test'],saved['sim_conditions'],saved['sim_groups'],saved['sim_weights'],'outer_graph',192


def summarize(counts,cdfs,clusters,reports,ctx,stage,conditions,groups,weights):
    split=stage
    row,stats,rate_rows=first.summarize(counts,cdfs,reports,ctx,split,conditions,groups,weights)
    row.update(cluster_metrics(np.asarray(clusters),ctx['real_cluster'][stage]))
    return row,stats,rate_rows


def audit_archive(path,ctx):
    path=Path(path);journal_path=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    journal=json.loads(journal_path.read_text());digest=sha(path);experiment=ctx['experiment']
    p=ctx['p'];area=ctx['saved']['area'];nobs=len(area);runs=[];replays=0;streams=0
    with np.load(path,allow_pickle=False) as z:
        stage=str(z['stage']);assert stage in ('inner','train','outer')
        setting=json.loads(z['setting_json'].item());jump=float(setting['feedback_jump_pa'])
        assert setting==dict(name=f'b{jump:g}',feedback_jump_pa=jump) and jump in (0.,50.,100.,150.)
        expected=dict(experiment.checkpoint_provenance(ctx['prior_path']),stage=stage,feedback_jump_pa=jump)
        assert journal['output_sha256']==digest and journal['provenance']==expected
        assert str(z['source_sha256'])==sha(experiment.__file__) and str(z['engine_sha256'])==sha(experiment.engine.__file__)
        assert str(z['metrics_sha256'])==sha(experiment.metrics.__file__) and str(z['parent_fit_sha256'])==sha(ctx['prior_path'])
        assert str(z['parent_raw_archive_path'])==str(ctx['parent_archive']) and str(z['parent_raw_archive_sha256'])==sha(ctx['parent_archive'])
        assert json.loads(z['pulses_by_area_json'].item())==[[list(v) for v in a] for a in ctx['pulses']]
        assert json.loads(z['mechanism_json'].item())==__import__('dataclasses').asdict(ctx['actual_mechanism'])
        assert ctx['actual_mechanism'].adaptation_jump_pa==25. and ctx['actual_mechanism'].adaptation_tau_s==.2
        close(z['resource_area_gains'],ctx['balance']['gain_by_area'],'frozen physical resource gains')
        close(z['resource_common_gain'],ctx['balance']['common_gain'],'frozen common resource gain')
        close(z['parent_baseline_sd_pa'],ctx['parent_sd'],'frozen baseline spread')
        profiles=[first.physics.independent_profile(p,ctx['pulses'][a],ctx['actual_mechanism'],float(ctx['saved']['rise_tau_s'][a]),ctx['actual_mechanism'].exc_u) for a in (0,1)]
        exact(z['input_profile_times_s'],profiles[0]['times'],'frozen physical input times')
        for field in ('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive'):
            close(z['input_profile_'+field],np.column_stack([r[field] for r in profiles]),'frozen input '+field,atol=2e-13)
        mask,conditions,groups,raw_weights,stem,ntrials=stage_data(ctx,stage)
        exact(z['sim_conditions'],conditions,'balanced conditions');exact(z['sim_groups'],groups,'balanced groups');exact(z['sim_weights'],raw_weights,'balanced weights')
        frozen_band=ctx['bandwidths']['inner' if stage=='inner' else 'train'];assert json.loads(z['bandwidth_json'].item())==frozen_band
        fitted=ctx['fitted']['inner' if stage=='inner' else 'full'];first.frozen.condition_archive(z,'condition_fit_',fitted)
        real_cdf=ctx['real_cdf'][stage];real_cluster=ctx['real_cluster'][stage]
        exact(z['real_short_window_counts'],ctx['windows'][mask],'original MAT short-window counts')
        assert z['short_window_counts'].dtype==np.dtype('uint16') and z['real_short_window_counts'].dtype==np.dtype('uint16')
        exact(z['window_start_ms'],WINDOW_START_MS,'fixed half-open windows');exact(z['window_width_ms'],25,'window width')
        close(z['real_cluster_profile'],real_cluster,'balanced original MAT cluster profile')
        close(z['real_first_cdf'],real_cdf,'balanced original MAT first CDF')
        exact(z['first_thresholds_s'],first.THRESHOLDS,'fixed absolute first thresholds')
        counts=[];cdfs=[];clusters=[];reports=[]
        for graph in (0,1):
            prefix=f'{stem}{graph}_';result=read_result(z,p,prefix)
            result.update({key:z[prefix+key] for key in (*first.weak_audit.EXTRA,*FEEDBACK_FIELDS)})
            assert int(result['n_trials'])==ntrials
            seed=int(ctx['saved']['training_seeds' if stage!='outer' else 'test_seeds'][graph])+(89000001 if stage=='inner' else 0)
            assert int(result['simulation_seed'])==seed
            network=network_for(ctx,stage,graph)
            for key,value in network.items():
                if prefix+'network_'+key in z:
                    if key in ('baseline_current_pa','visual_current_exc_pa','observed_currents','hidden_currents'):close(z[prefix+'network_'+key],value,'frozen network '+key,atol=1e-10)
                    else:exact(z[prefix+'network_'+key],value,'frozen network '+key)
            gain=1+ctx['condition_shrink']*fitted['modulation'];close(result['condition_gains'],gain[conditions],'known-only condition gain')
            firstgain=np.r_[gain[conditions[0]][area],np.repeat(gain[conditions[0]],4),np.ones(8),np.repeat(gain[conditions[0]].mean(),4)]
            adjusted=dict(network)
            for key in ('visual_current_exc_pa','visual_current_inh_pa'):adjusted[key]=network[key]*firstgain
            physical(result,adjusted,p,ctx['actual_mechanism'],profiles)
            diagnostics=feedback_and_current(result,network,p,jump);runs.append(diagnostics)
            count=rebin(result,p,nobs,.01);fine=rebin(result,p,nobs,.005)
            exact(z['counts10ms'][graph],count,'event-derived10ms counts');exact(z['counts5ms'][graph],fine,'event-derived5ms counts')
            sf,number=first.event_first(result,nobs);exact(z['first_times_s'][graph],sf,'raw first times');exact(z['first_unit_counts'][graph],number,'raw first unit counts')
            balanced=first.weights(conditions,groups,raw_weights)
            output=first.cdf(sf,area,balanced);close(z['first_cdf'][graph],output,'independent first CDF')
            windows=event_windows(result,p,nobs);exact(z['short_window_counts'][graph],windows,'event-derived window counts')
            profile=cluster_profile(windows,area,balanced);close(z['cluster_profile'][graph],profile,'independent cluster profile')
            close(z['baseline_unit_rates_hz'][graph],count[:,:25].sum((0,1))/ntrials/.25,'unit baseline rates')
            measure=first.timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],ntrials,network['area'],network['readout_indices'],tuple(network['observed_counts']))
            report=first.scoring.score(ctx['refs'][stage],measure,conditions,groups,raw_weights)
            first.compare(json.loads(z['kernel_reports_json'].item())[graph]['summary_rows'][0],report['summary_rows'][0],'raw kernel')
            counts.append(count);cdfs.append(output);clusters.append(profile);reports.append(report)
            control=path.with_name(f'{ctx["tag"]}_fold{ctx["fold"]}_b0_raw.npz') if stage=='inner' else ctx['parent_archive']
            if stage!='inner' and jump==0.:
                with np.load(control,allow_pickle=False) as old:
                    first.weak_audit.check_replay(result,old,prefix,p)
                    exact(result['state_cross_fraction'],old[prefix+'state_cross_fraction'],'OFF metadata c')
                replays+=1
            if control!=path:
                with np.load(control,allow_pickle=False) as old:
                    for key in ('noise_trace','private_noise_trace','state_global_trace','state_regional_trace','final_noise','final_state_global','final_state_regional','final_observed_private','final_hidden_private','condition_gains'):
                        exact(result[key],old[prefix+key],'unchanged whole-run stochastic/input stream '+key)
                streams+=1
        row,stats,rate_rows=summarize(counts,cdfs,clusters,reports,ctx,stage,conditions,groups,raw_weights)
        stored=json.loads(z['row_json'].item());first.compare(stored,row,'independent stage metrics')
        for key,value in row.items():
            if key in z and key not in ('kernel_score','kernel_scores','mmd','mean_rates','fano_distance','fano_valid'):
                close(z[key],value,'independent metric array '+key)
        close(z['rates'],rate_rows,'event rates');close(z['fano'],[s['fano'] for s in stats],'event Fano');close(z['covariance'],[s['covariance'] for s in stats],'event covariance')
    serial=lambda value:value.tolist() if isinstance(value,np.ndarray) else value
    return dict(all_checks_passed=True,path=str(path),sha256=digest,journal_sha256=sha(journal_path),audit_script_sha256=sha(__file__),stage=stage,setting=setting,
                row={key:serial(value) for key,value in row.items()},physical_runs=2,feedback_reconstructions=2,noop_replay_runs=replays,paired_stream_equalities=streams,
                events=sum(r['events'] for r in runs),observed_events=sum(r['observed_events'] for r in runs),hidden_events=sum(r['hidden_events'] for r in runs))


def main():
    import mechanistic_burstfeedback_experiment as experiment
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--available',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);records=[];record_paths=[]
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            ctx=None;tag='_'.join(names)
            for path in sorted([*(experiment.OUT/'inner_raw').glob(f'{tag}_fold{fold}_*_raw.npz'),*(experiment.OUT/'train_raw').glob(f'{tag}_fold{fold}_*_raw.npz'),*(experiment.OUT/'raw').glob(f'{tag}_fold{fold}_*_raw.npz')]):
                journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
                if not journal.exists():continue
                cache=OUT/(path.parent.name+'_'+path.stem+'_audit.json');record=json.loads(cache.read_text()) if cache.exists() else None
                if record is None or record['audit_script_sha256']!=sha(__file__) or record['sha256']!=sha(path) or record['journal_sha256']!=sha(journal):
                    if ctx is None:ctx=context(pair,fold,experiment)
                    record=audit_archive(path,ctx);cache.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
                    print(json.dumps(dict(status='burst_raw_pass',pair='/'.join(names),fold=fold,file=path.name)),flush=True)
                assert record['all_checks_passed'];records.append(record);record_paths.append(cache)
    if not args.available:
        manifest=json.loads((experiment.OUT/'manifest.json').read_text());assert manifest['status']=='complete'
        assert len(records)==96 and sum(r['stage']=='inner' for r in records)==64 and sum(r['stage']=='train' for r in records)==16
    summary=dict(all_checks_passed=True,raw_archives=len(records),inner_archives=sum(r['stage']=='inner' for r in records),
                 provisional_train_archives=sum(r['stage']=='train' for r in records),selected_outer_archives=sum(r['stage']=='outer' for r in records),
                 physical_runs=sum(r['physical_runs'] for r in records),feedback_reconstructions=sum(r['feedback_reconstructions'] for r in records),
                 noop_replay_runs=sum(r['noop_replay_runs'] for r in records),paired_stream_equalities=sum(r['paired_stream_equalities'] for r in records),
                 events=sum(r['events'] for r in records),script_sha256=sha(__file__),record_sha256={str(p):sha(p) for p in record_paths})
    (OUT/'raw_audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='record_sha256'}),flush=True)


if __name__=='__main__':main()
