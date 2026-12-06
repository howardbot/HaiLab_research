"""Independent events, matching, null-control and promotion audit.

All saved draws are read, never regenerated en masse. Three first-case branch
draws are exactly replayed; synthetic recurrence and dt fixtures are separate.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.signal import lfilter

import audit_mechanistic_fastburst as old
from audit_mechanistic_adaptation import sha,close,exact
from audit_mechanistic_crossarea import read_result,rebin
from audit_mechanistic_firstlatency_cases import csv_check

ROOT=old.ROOT
OUT=ROOT/'results/mechanistic_dendritic_audit'
burst=old.burst


def serial(value):
    if isinstance(value,np.ndarray):return serial(value.tolist())
    if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [serial(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):return None
    if isinstance(value,np.generic):return value.item()
    return value


def write(path,value):path.write_text(json.dumps(serial(value),indent=2,allow_nan=False)+'\n')


def context(pair,fold,experiment):
    ctx=old.context(pair,fold,experiment)
    path=experiment.fast.OUT/f'{ctx["tag"]}_fold{fold}_fit.npz'
    with np.load(path,allow_pickle=False) as z:
        promoted=bool(z['promotion_pass'])
        inherited_dc=z['selected_dc_offsets_pa'].copy() if promoted else np.zeros(2)
        inherited_b=float(z['selected_dose_pa']) if promoted else float(z['inherited_feedback_jump_pa'])
        cp={stage:Path(str(z['effective_'+stage+'_archive_path'])) for stage in ('train','outer')}
        for stage,p in cp.items():assert sha(p)==str(z['effective_'+stage+'_archive_sha256'])
    ctx.update(prior_path=path,parent_train_path=cp['train'],parent_outer_path=cp['outer'],
               inherited_dc=inherited_dc,parent_feedback_jump_pa=inherited_b,experiment=experiment)
    return ctx


def network(ctx,stage,graph,additional):
    base=burst.network_for(ctx,stage,graph);nobs=base['n_observed']
    enabled=~base['inhibitory'][:nobs];a=base['observed_area']
    inherited=np.zeros(len(base['area']));inherited[:nobs]=ctx['inherited_dc'][a]*enabled
    delta=np.zeros_like(inherited);delta[:nobs]=np.asarray(additional)[a]*enabled
    answer=dict(base,baseline_current_pa=base['baseline_current_pa']+inherited+delta)
    return answer,delta


def direct_summary(reports,reference):
    row=old.metric_summary(reports,reference)
    prob=np.array([r['band_probability'][0,:,1] for r in reports]);density=np.array([r['band_density'][0,:,1] for r in reports])
    error=abs(prob-reference['band_probability'][0,:,1]).mean(1)
    row.update(pre_band25_mae=float(error.mean()),graph_pre_band25_mae=error,
               graph_pre_band25_probability=prob,graph_pre_band25_density=density)
    return row


def states(result,net,p,mode,jump):
    """Independent own-event kernels, finite gates, axial and current identities."""
    n=len(net['area']);nr=int(result['n_trials']);ns=round((p.end_s-p.start_s)/p.dt_s)
    target=np.flatnonzero(~net['inhibitory'][:net['n_observed']]);t=result['spike_trial'];u=result['spike_unit'];s=result['spike_step']
    order=np.lexsort((s,u,t));same=(t[order][1:]==t[order][:-1])&(u[order][1:]==u[order][:-1])
    assert np.all(np.diff(s[order])[same]>=int(np.ceil(p.refractory_s/p.dt_s-1e-12)))
    take=(t==0)&np.isin(u,target);indices=np.rint((result['trace_times_s']-p.start_s)/p.dt_s).astype(int)
    own=np.zeros((ns+1,n));np.add.at(own,(s[take],u[take]),1.)
    slow_jump=jump*(-np.expm1(-p.dt_s/.080))/(-np.expm1(-p.dt_s/.008))
    exact(result['feedback_enabled_units'],target,'observed synthetic E targets')
    close(result['feedback_slow_jump_pa'],slow_jump,'charge-balanced inherited slow jump')
    kernels=[]
    for amplitude,tau,trace,final in ((jump,.008,'feedback_fast_trace_pa','feedback_fast_final_pa'),(slow_jump,.080,'feedback_slow_trace_pa','feedback_slow_final_pa')):
        values=lfilter([amplitude],[1.,-np.exp(-p.dt_s/tau)],own,axis=0);kernels.append(values)
        close(result[trace],values[indices],'own-spike feedback',atol=1e-9)
        enabled=np.isin(u,target)
        value=np.bincount(t[enabled].astype(np.int64)*n+u[enabled],weights=amplitude*np.exp(-(ns-s[enabled])*p.dt_s/tau),minlength=nr*n).reshape(nr,n)
        close(result[final],value,'all-trial feedback endpoint',atol=1e-8)
    axial=np.zeros_like(result['current_trace_pa'],dtype=float)
    if mode!='inherited':
        exact(result['dendritic_target_units'],target,'dendrite targets')
        v=result['dendritic_voltage_trace_mv'];h=result['dendritic_availability_trace'];bap=result['dendritic_bap_trace_ns'];nap=result['dendritic_nap_trace_ns']
        assert np.isfinite(v).all() and np.all((h>=0)&(h<=1)) and np.isfinite(bap).all() and np.all(bap>=0)
        for key in ('dendritic_final_voltage_mv','dendritic_final_availability','dendritic_final_bap_ns','dendritic_peak_voltage_mv'):assert np.isfinite(result[key]).all()
        assert np.all((result['dendritic_final_availability']>=0)&(result['dendritic_final_availability']<=1))
        values=lfilter([20.],[1.,-np.exp(-p.dt_s/.00045)],own[:,target],axis=0)
        close(bap,values[indices],'own-spike END to START bAP',atol=1e-10)
        enabled=np.isin(u,target);lookup=np.full(n,-1);lookup[target]=np.arange(len(target))
        value=np.bincount(t[enabled].astype(np.int64)*len(target)+lookup[u[enabled]],weights=20.*np.exp(-(ns-s[enabled])*p.dt_s/.00045),minlength=nr*len(target)).reshape(nr,len(target))
        close(result['dendritic_final_bap_ns'],value,'all-trial bAP endpoint',atol=1e-10)
        soma=result['voltage_trace_mv'][:,target]
        expected=28.*(v-soma);actual=result['dendritic_axial_to_soma_trace_pa']
        quantization=28.*np.spacing(abs(soma)).astype(float)*.5+1e-9
        assert np.all(abs(actual-expected)<=quantization),'Axial identity exceeds float32 soma quantization'
        expected_nap=55./(1.+np.exp(-(v+43.)/3.))*h if mode=='active' else np.zeros_like(v)
        close(nap,expected_nap,'active regenerative conductance/passive null',atol=1e-12)
        axial[:,target]=actual
        for key,trace in (('dendritic_final_voltage_mv',v),('dendritic_final_availability',h),('dendritic_final_bap_ns',bap)):exact(result[key][0],trace[-1],'first-trial endpoint '+key)
    # All saved START currents except the terminal entry, which deliberately
    # repeats unsaved ns-1 START rather than the terminal dendritic END state.
    impulse=np.zeros((ns+1,n));take=t==0;np.add.at(impulse,(s[take],u[take]),25.)
    adaptation=lfilter([1.],[1.,-np.exp(-p.dt_s/.2)],impulse,axis=0)
    expected=net['baseline_current_pa']+result['visual_current_trace_pa']+p.noise_sd_pa*result['noise_trace']-adaptation[indices]+kernels[0][indices]-kernels[1][indices]+axial
    np.testing.assert_allclose(result['current_trace_pa'][:-1],expected[:-1],atol=2e-4,rtol=2e-6)
    return dict(events=len(s),dendritic_cells=len(target) if mode!='inherited' else 0)


def archive(path,ctx):
    path=Path(path);jp=path.with_name(path.name.replace('_raw.npz','_journal.json'));j=json.loads(jp.read_text());experiment=ctx['experiment'];p=ctx['p'];nu=len(ctx['saved']['area'])
    with np.load(path,allow_pickle=False) as z:
        stage=str(z['stage']);setting=json.loads(z['setting_json'].item());mode=setting['dendritic_mode'];offset=np.array(setting['dc_offsets_pa'])
        assert mode in ('inherited','passive','active') and offset.shape==(2,) and np.isfinite(offset).all() and np.all(abs(offset)<=120.+1e-12)
        assert j['output_sha256']==sha(path) and j['provenance']==dict(experiment.checkpoint_provenance(ctx['prior_path']),stage=stage,setting=setting)
        assert str(z['source_sha256'])==sha(experiment.prior.__file__) and str(z['engine_sha256'])==sha(experiment.prior.engine.__file__)
        assert str(z['metrics_sha256'])==sha(experiment.prior.metrics.__file__) and str(z['parent_fit_sha256'])==sha(ctx['prior_path'])
        close(z['inherited_dc_offsets_pa'],ctx['inherited_dc'],'inherited effective DC');close(z['parent_effective_feedback_jump_pa'],ctx['parent_feedback_jump_pa'],'inherited effective feedback')
        mask,condition,groups,weights,stem,ntrials=burst.stage_data(ctx,stage)
        exact(z['sim_conditions'],condition,'condition labels');exact(z['sim_groups'],groups,'group labels');exact(z['sim_weights'],weights,'trial weights')
        reference=ctx['fast_real'][stage];burst.first.compare(json.loads(z['direct_reference_json'].item()),reference,'independent MAT intervals')
        seeds=ctx['saved']['training_seeds']+91000001 if stage=='inner' else ctx['saved']['training_seeds' if stage=='train' else 'test_seeds']
        counts=[];cdfs=[];clusters=[];directs=[];reports=json.loads(z['kernel_reports_json'].item());replayed=0;phys=[]
        for graph in (0,1):
            prefix=f'{stem}{graph}_';result=read_result(z,p,prefix)
            result.update({key:z[prefix+key] for key in (*burst.first.weak_audit.EXTRA,*burst.FEEDBACK_FIELDS)})
            for key in z.files:
                if key.startswith(prefix+'dendritic_'):result[key[len(prefix):]]=z[key]
            assert int(result['n_trials'])==ntrials and int(result['simulation_seed'])==int(seeds[graph])
            net,delta=network(ctx,stage,graph,offset)
            close(z[prefix+'additional_dc_by_unit_pa'],delta,'uniform additional observed E DC',atol=1e-10)
            for key,value in net.items():
                if prefix+'network_'+key in z:
                    if np.asarray(value).dtype.kind in 'fc':close(z[prefix+'network_'+key],value,'frozen inherited graph/DC '+key,atol=1e-10)
                    else:exact(z[prefix+'network_'+key],value,'frozen inherited graph/DC '+key)
            direct=old.independent_report(result,net,condition,groups,weights,p);directs.append(direct)
            burst.first.compare(json.loads(z['direct_reports_json'].item())[graph],direct,'independent direct interval counts')
            count=rebin(result,p,nu,.01);counts.append(count);exact(z['counts10ms'][graph],count,'event 10ms counts');exact(z['counts5ms'][graph],rebin(result,p,nu,.005),'event 5ms counts')
            first,number=burst.first.event_first(result,nu);exact(z['first_times_s'][graph],first,'event first times');exact(z['first_unit_counts'][graph],number,'event first unit counts')
            balanced=burst.first.weights(condition,groups,weights);cdf=burst.first.cdf(first,ctx['saved']['area'],balanced);cdfs.append(cdf);close(z['first_cdf'][graph],cdf,'first CDF')
            windows=burst.event_windows(result,p,nu);exact(z['short_window_counts'][graph],windows,'event short windows');cluster=burst.cluster_profile(windows,ctx['saved']['area'],balanced);clusters.append(cluster);close(z['cluster_profile'][graph],cluster,'event cluster profile')
            phys.append(states(result,net,p,mode,ctx['parent_feedback_jump_pa']))
            representative=(ctx['pair_index']==0 and ctx['fold']==0 and stage=='inner' and graph==0 and setting['name'] in ('inherited_control','passive_probe0','active_probe0'))
            if representative:
                actual=experiment.engine.simulate(net,p,ctx['pulses'],ntrials,int(seeds[graph]),ctx['actual_mechanism'],ctx['saved']['rise_tau_s'],condition_gain_by_trial_area=result['condition_gains'],state_fraction=float(result['state_fraction']),state_cross_fraction=float(result['state_cross_fraction']),state_tau_s=float(result['state_tau_s']),feedback_jump_pa=ctx['parent_feedback_jump_pa'],dendritic_mode=mode)
                for key,value in actual.items():
                    if key=='spike_time_s':exact(value,result[key],'representative exact time')
                    else:exact(z[prefix+key],value,'representative exact '+mode+'/'+key)
                measure=burst.first.timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],ntrials,net['area'],net['readout_indices'],tuple(net['observed_counts']))
                report=burst.first.scoring.score(ctx['refs'][stage],measure,condition,groups,weights)
                burst.first.compare(reports[graph]['summary_rows'][0],report['summary_rows'][0],'representative independent kernel')
                replayed+=1
        row,_,_=burst.summarize(counts,cdfs,clusters,reports,ctx,stage,condition,groups,weights);row.update(direct_summary(directs,reference))
        burst.first.compare(json.loads(z['row_json'].item()),row,'all independently reconstructed non-kernel stage metrics')
        burst.first.compare(json.loads(z['direct_summary_json'].item()),old.metric_summary(directs,reference),'independent direct summary')
    return dict(all_checks_passed=True,path=str(path),sha256=sha(path),journal_sha256=sha(jp),script_sha256=sha(__file__),stage=stage,setting=setting,row=serial(dict(row,**setting)),physical_runs=2,representative_replays=replayed,state_reconstructions=2,events=sum(v['events'] for v in phys))


def get_record(path,ctx):
    path=Path(path);cache=OUT/(path.parent.name+'_'+path.stem+'_audit.json');jp=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    r=json.loads(cache.read_text()) if cache.exists() else None
    if r is None or r['script_sha256']!=sha(__file__) or r['sha256']!=sha(path) or r['journal_sha256']!=sha(jp):
        r=archive(path,ctx);write(cache,r);print(json.dumps(dict(status='dendritic_raw_pass',file=path.name)),flush=True)
    assert r['all_checks_passed'];return r,cache


def main():
    import mechanistic_dendritic_experiment as experiment
    parser=argparse.ArgumentParser();parser.add_argument('--available',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);records={};paths={}
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            ctx=None;tag='_'.join(names)
            for folder in ('inner_raw','train_raw','raw'):
                for p in sorted((experiment.OUT/folder).glob(f'{tag}_fold{fold}_*_raw.npz')):
                    if not p.with_name(p.name.replace('_raw.npz','_journal.json')).exists():continue
                    if ctx is None:ctx=context(pair,fold,experiment)
                    r,cache=get_record(p,ctx);records[str(p)]=r;paths[str(cache)]=sha(cache)
    write(OUT/'raw_audit.json',dict(all_checks_passed=True,raw_archives=len(records),physical_runs=2*len(records),state_reconstructions=sum(r['state_reconstructions'] for r in records.values()),representative_replays=sum(r['representative_replays'] for r in records.values()),record_sha256=paths,script_sha256=sha(__file__)))
    if not args.available:
        import audit_mechanistic_dendritic_cases as cases
        cases.main(records,paths)


if __name__=='__main__':main()
