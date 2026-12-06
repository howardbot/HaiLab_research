"""Fixed OU-amplitude sensitivity of the frozen adaptive recruitment LIF model.

Two new physical noise arms, cached four controls, identical TRAIN-only current
calibration and holdout design. No ancestor source/output is modified.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_lif_combined as combined
closure=combined.closure
recruitment=combined.recruitment
fit=combined.fit
lif=combined.lif
OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_noise'
PROTOCOL=lif.ROOT/'simulation_network/mechanistic_noise_protocol_zh.md'
NEW_MECHANISMS=(replace(combined.MECHANISMS[3],name='recruitment_b25_noise2'),
                replace(combined.MECHANISMS[3],name='recruitment_b25_noise4'))
MECHANISMS=combined.MECHANISMS+NEW_MECHANISMS
NOISE_GAINS=np.array([1.,1.,1.,1.,2.,4.])


def arm_parameters(p,index):
    if not 0<=index<6:raise ValueError('Unknown noise arm')
    return replace(p,noise_sd_pa=p.noise_sd_pa*NOISE_GAINS[index])


def calibration(networks,p,target_windows,target_rates,seeds,mechanism,warmstart):
    baseline,stage_a=combined.baseline_calibration(networks,p,target_windows[:2],seeds,mechanism)
    parameters,current,history=combined.visual_calibration(networks,p,target_windows,target_rates[2:],seeds,mechanism,baseline,warmstart)
    np.testing.assert_allclose(current['mean_rates'][:2],stage_a['selected_rates'],rtol=0,atol=1e-12)
    return parameters,current,stage_a,history


def process_job(job):
    pair_index,fold,out=job;names=fit.coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    path=combined.OUT/f'{tag}_fold{fold}_local_only_fit.npz';ancestor=json.loads((combined.OUT/'manifest.json').read_text())
    if fit.sha(path)!=ancestor['output_fit_sha256'][path.name]:raise AssertionError('Parent artifact changed')
    output=out/path.name;journal=out/path.name.replace('_fit.npz','_journal.json')
    if output.exists() or journal.exists():
        if not(output.exists() and journal.exists()):raise AssertionError('Partial case preserved; explicit recovery required')
        previous=json.loads(journal.read_text())
        if any(previous[k]!=v for k,v in dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output)).items()):raise AssertionError('Existing case provenance differs')
        print(json.dumps(dict(status='reused_complete_case',pair=pair,fold=fold)),flush=True);return previous['result']
    with np.load(path) as parent:arrays={k:parent[k].copy() for k in parent.files}
    journal_record=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
    if journal_record['output_sha256']!=fit.sha(path) or journal_record['script_sha256']!=ancestor['script_sha256'] or journal_record['protocol_sha256']!=ancestor['input_sha256'][str(combined.PROTOCOL)]:raise AssertionError('Parent journal provenance differs')
    parent_journal=journal_record['result']
    data=fit.real_data(names);area=data['area'];sizes=tuple(int((area==a).sum()) for a in (0,1));test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    if any(ancestor['mat_sha256'][k]!=v for k,v in data['sources'].items()):raise AssertionError('Recording changed')
    np.testing.assert_array_equal(arrays['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(arrays['test_rows'],data['source_rows'][test])
    original_path=closure.OUT/path.name
    closure_manifest=json.loads((closure.OUT/'manifest.json').read_text())
    if fit.sha(original_path)!=closure_manifest['output_fit_sha256'][path.name]:raise AssertionError('Original closure artifact changed')
    if journal_record['parent_sha256']!=fit.sha(original_path):raise AssertionError('Parent journal warmstart ancestry differs')
    with np.load(original_path) as original:warmstart=original['all_mechanism_parameters'][1,2:].copy()
    p=lif.Parameters(**json.loads(arrays['parameters_json'].item()));target=arrays['target_training_windows'];target_rates=arrays['target_training_rates']
    graph_seeds=arrays['train_graph_seeds'];outer_seeds=arrays['test_graph_seeds'];training_seeds=arrays['training_seeds'];test_seeds=arrays['test_seeds']
    networks=[lif.build_network(*sizes,p,seed=int(s)) for s in graph_seeds];outer_networks=[lif.build_network(*sizes,p,seed=int(s)) for s in outer_seeds]
    trcond=arrays['sim_train_conditions'];trgroup=arrays['sim_train_groups'];trweights=arrays['sim_train_weights'];tecond=arrays['sim_conditions'];tegroup=arrays['sim_groups'];teweights=arrays['sim_weights']
    real_stats=fit.dispersion(arrays['real_train_counts'],arrays['real_train_conditions'],arrays['real_train_groups'],arrays['real_train_weights'],area)
    candidates=[dict(r) for r in parent_journal['candidates']];outer=[dict(r) for r in parent_journal['outer'] if r['model']!='selected']
    actual_isi=fit.real_isi(data,test);actual_moments=recruitment.window_moments(data['binned_counts'][test],area,data['weights'][test]);fits=[];all_results=[];all_fine=[];all_curves=[];all_fano=[];all_cov=[]
    for k,mechanism in enumerate(NEW_MECHANISMS):
        index=k+4;arm_p=arm_parameters(p,index)
        parameters,current,stage_a,history=calibration(networks,arm_p,target,target_rates,training_seeds,mechanism,warmstart)
        stats=[fit.dispersion(counts,trcond,trgroup,trweights,area) for counts in current['counts']]
        w1=float(np.mean([fit.fano_distance(real_stats,s,area) for s in stats]));error=abs(current['mean_rates']-target_rates)
        row=dict(pair=pair,fold=fold,family='local_only',mechanism=mechanism.name,frozen_noise=arrays['frozen_noise'].item(),
            baseline_closure_pass=bool(np.all(error[:2]<=closure.rate_band(target_rates[:2]))),postmean_closure_pass=bool(np.all(error[2:]<=closure.rate_band(target_rates[2:]))),
            rate_closure_pass=bool(np.all(error<=closure.rate_band(target_rates))),fano_valid=bool(all(np.isfinite(s['fano']).all() for s in stats)),
            training_fano_distance=w1,training_window_rmse=float(np.sqrt(current['key'][2])),
            training_eight_window_rmse=float(np.sqrt(np.mean(((current['mean_moments']-target)/np.maximum(target,5.))**2))),postmean_violation=float(current['key'][0]),mean_relative_rate_error=float(np.mean(error/np.maximum(target_rates,1.))))
        for j,label in enumerate(recruitment.PARAMETER_NAMES):row[f'current_{label}_pa']=float(parameters[j])
        for j,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):row[f'target_{label}_hz']=float(target_rates[j]);row[f'fit_{label}_hz']=float(current['mean_rates'][j])
        candidates.append(row);fits.append(dict(parameters=parameters,current=current,stage_a=stage_a,history=history,fano=np.array([s['fano'] for s in stats]),covariance=np.array([s['covariance'] for s in stats])))
        results=[];fine=[];curves=[];fanos=[];covariances=[]
        for graph,(network,seed) in enumerate(zip(outer_networks,test_seeds)):
            result=combined.simulate(recruitment.current_network(network,parameters),arm_p,fit.VISUAL_PULSES,192,int(seed),mechanism)
            counts=fit.simulated_counts(result,arm_p,len(area));results.append(result);fine.append(fit.simulated_counts(result,arm_p,len(area),.005))
            metric,_,sim_stats,_,sim_curve=fit.evaluation(data['binned_counts'][test],counts,area,data['condition'][test],data['group'][test],data['weights'][test],tecond,tegroup,teweights,actual_isi,fit.simulated_isi(result,area))
            moments=recruitment.window_moments(counts,area,teweights)
            metric['heldout_window_rmse']=float(np.sqrt(np.mean(((moments-actual_moments)/np.maximum(target,5.))**2)))
            metric['heldout_postwindow_rmse']=float(np.sqrt(np.mean(((moments[2:]-actual_moments[2:])/np.maximum(target[2:],5.))**2)))
            real_contrast=(actual_moments[2:4]-actual_moments[6:8])/np.maximum(target_rates[2:],5.)
            sim_contrast=(moments[2:4]-moments[6:8])/np.maximum(target_rates[2:],5.)
            metric['heldout_early_late_contrast_rmse']=float(np.sqrt(np.mean((sim_contrast-real_contrast)**2)))
            outer.append(dict(pair=pair,fold=fold,family='local_only',mechanism=mechanism.name,graph_index=graph,graph_seed=int(outer_seeds[graph]),no_eligible_candidate=False,model=mechanism.name,**metric))
            curves.append(sim_curve);fanos.append(sim_stats['fano']);covariances.append(sim_stats['covariance'])
        all_results.append(results);all_fine.append(fine);all_curves.append(curves);all_fano.append(fanos);all_cov.append(covariances)
    parent_w1=candidates[0]['training_fano_distance'];allowance=max(.2,.25*parent_w1)
    for index,row in enumerate(candidates):
        row['fano_guard_pass']=bool(row['training_fano_distance']<=parent_w1+allowance);row['eligible']=bool(row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass'])
        row['noise_gain']=float(NOISE_GAINS[index]);row['noise_sd_pa']=float(arm_parameters(p,index).noise_sd_pa)
    winner,failed=closure.choose(candidates);selected=candidates.index(winner)
    for index,row in enumerate(candidates):row['selected']=index==selected;row['no_eligible_candidate']=failed
    for row in outer:row['no_eligible_candidate']=failed
    outer += [dict(row,model='selected') for row in outer if row['model']==MECHANISMS[selected].name]
    # Parent scientific arrays, event sets and traces stay exact. Four-control
    # calibration logs retain their original keys; ONLY new logs use new_*.
    append_keys=dict(all_mechanism_parameters=np.array([f['parameters'] for f in fits]),all_mechanism_train_counts=np.array([f['current']['counts'] for f in fits]),
        all_mechanism_rates=np.array([f['current']['rates'] for f in fits]),all_mechanism_moments=np.array([f['current']['moments'] for f in fits]),
        all_mechanism_fano=np.array([f['fano'] for f in fits]),all_mechanism_covariance=np.array([f['covariance'] for f in fits]),
        all_sim_counts5ms=np.asarray(all_fine),all_sim_area_psth_hz=np.asarray(all_curves),all_sim_test_fano=np.asarray(all_fano),all_sim_test_covariance=np.asarray(all_cov))
    for key,new in append_keys.items():arrays[key]=np.concatenate([arrays[key],new],axis=0)
    arrays.update(mechanism_names=np.array([m.name for m in MECHANISMS]),mechanism_json=json.dumps([asdict(m) for m in MECHANISMS]),
        selected_mechanism=winner['mechanism'],selected_mechanism_index=selected,no_eligible_candidate=failed,
        sim_counts5ms=arrays['all_sim_counts5ms'][selected],sim_area_psth_hz=arrays['all_sim_area_psth_hz'][selected],
        model_noise_gain=NOISE_GAINS,model_noise_sd_pa=np.array([arm_parameters(p,i).noise_sd_pa for i in range(6)]),
        model_parameters_json=np.array([json.dumps(asdict(arm_parameters(p,i)),sort_keys=True) for i in range(6)]),
        parent_log_model_count=np.asarray(4),new_model_indices=np.array([4,5]),new_visual_warmstarts=np.tile(warmstart,(2,1)),
        parent_combined_fit_sha256=fit.sha(path),original_closure_fit_sha256=fit.sha(original_path))
    for key in ('points','rates','bracketed','closest_indices','selected_rates','monotonic_violation_hz','nonmonotonic','rate_closure_pass'):
        arrays[f'new_baseline_{key}']=np.array([f['stage_a'][key] for f in fits])
    for key in ('points','moments','rates','roles','jacobians','mean_jacobians','singular_values','jacobian_ranks','accepted','damping','qp_success','qp_status','qp_iterations','qp_messages','linear_constraint_low','linear_constraint_high','proposed_linear_means','point_keys','final_point_index','final_key','final_active_bounds'):
        arrays[f'new_visual_{key}']=np.array([f['history'][key] for f in fits])
    for k,results in enumerate(all_results):
        index=k+4
        for graph,result in enumerate(results):
            keep=(result['spike_time_s']>=-.25)&(result['spike_time_s']<.5)
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                arrays[f'mechanism{index}_graph{graph}_{key}']=result[key][keep];arrays[f'mechanism{index}_graph{graph}_full_{key}']=result[key]
            for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace','adaptation_trace_pa','final_adaptation_pa'):
                arrays[f'mechanism{index}_graph{graph}_{key}']=result[key]
    np.savez_compressed(output,**arrays)
    choice=dict(pair=pair,fold=fold,family='local_only',selected_mechanism=winner['mechanism'],frozen_noise=winner['frozen_noise'],noise_gain=winner['noise_gain'],noise_sd_pa=winner['noise_sd_pa'],no_eligible_candidate=failed,
        **{key:winner[key] for key in ('baseline_closure_pass','postmean_closure_pass','rate_closure_pass','fano_guard_pass','fano_valid','training_window_rmse','postmean_violation','mean_relative_rate_error')})
    result=dict(candidates=candidates,outer=outer,choice=choice,sources=data['sources'])
    journal.write_text(json.dumps(dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output),result=result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(choice),flush=True);return result


def checks():
    p=lif.Parameters()
    assert arm_parameters(p,0)==p
    for i in range(6):
        value=arm_parameters(p,i)
        assert value.noise_sd_pa==p.noise_sd_pa*NOISE_GAINS[i]
        assert replace(value,noise_sd_pa=p.noise_sd_pa)==p
    assert NEW_MECHANISMS[0].adaptation_jump_pa==NEW_MECHANISMS[1].adaptation_jump_pa==25.


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();checks()
    paths=[Path(__file__),Path(combined.__file__),Path(closure.__file__),Path(recruitment.__file__),Path(lif.__file__),Path(fit.__file__),PROTOCOL,combined.OUT/'manifest.json',closure.OUT/'manifest.json']
    paths += [directory/f'{"_".join(names)}_fold{fold}_local_only_fit.npz' for directory in (combined.OUT,closure.OUT) for names in fit.coarse.PAIRS for fold in range(4)]
    paths += [combined.OUT/f'{"_".join(names)}_fold{fold}_local_only_journal.json' for names in fit.coarse.PAIRS for fold in range(4)]
    hashes={str(path):fit.sha(path) for path in paths};ancestor=json.loads((combined.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(combined.__file__):raise AssertionError('Combined source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Ancestor dependency changed')
    for filename,digest in ancestor['output_fit_sha256'].items():
        if hashes[str(combined.OUT/filename)]!=digest:raise AssertionError('Combined artifact changed')
    original=json.loads((closure.OUT/'manifest.json').read_text())
    for filename,digest in original['output_fit_sha256'].items():
        if hashes[str(closure.OUT/filename)]!=digest:raise AssertionError('Closure warmstart artifact changed')
    args.output_dir.mkdir(parents=True,exist_ok=True);provenance=dict(script_sha256=fit.sha(__file__),input_sha256=hashes)
    provenance_path=args.output_dir/'execution_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text())!=provenance:raise AssertionError('Existing execution provenance differs')
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    jobs=[(pair,fold,args.output_dir) for pair in range(4) for fold in range(4)];started=time.perf_counter()
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,6)) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[r for result in results for r in result['candidates']];outer=[r for result in results for r in result['outer']];choices=[r['choice'] for r in results]
    fit.write(args.output_dir/'training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    excluded={'pair','fold','family','mechanism','model','graph_index','graph_seed','no_eligible_candidate'};keys=[key for key in outer[0] if key not in excluded];summary=[]
    for pair in [*('/'.join(names) for names in fit.coarse.PAIRS),'all']:
        for model in [m.name for m in MECHANISMS]+['selected']:
            rows=[r for r in outer if (pair=='all' or r['pair']==pair) and r['model']==model]
            summary.append(dict(pair=pair,model=model,no_eligible_fit_fraction=float(np.mean([r['no_eligible_candidate'] for r in rows])),**{key:float(np.mean([r[key] for r in rows])) for key in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for path in paths:
        if hashes[str(path)]!=fit.sha(path):raise AssertionError('Frozen source/protocol/ancestor changed')
    outputs={path.name:fit.sha(path) for path in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=outputs,mat_sha256={key:value for result in results for key,value in result['sources'].items()},
        mechanisms=[asdict(m) for m in MECHANISMS],noise_gains=NOISE_GAINS.tolist(),
        physical='NOnewphysics. Frozencombinedsimulator qE/qI→h,all-neuronb25/tauw.2s inbothnewarms. ONLYglobalOUcurrentSDmultiplier2/4; tau/synapses/graphs/types/delays/seeds/readout/time/winitialization allsame. Paramspermodelstoredexplicitly. Noactualspike/PSTH/gain/phaseinputs.',
        controls='Firstfourcachedparentarms preservecounts/params/TRAINstatistics/fixedoutermetrics/events/traces exactly;notrerun/refit. Originalparentcalibrationlogsremainfour-modelarrays;parent_log_model_count=4. Newcalibrationlogsuse new_* prefix. Fullsix-modelaggregatearraysandupdatedTRAINselectionstored.',
        calibration='EachNEWarmOWN11full576×2graphTRAINbaselinepoints and21full576×2visualpoints viafrozencombinedhelpers. SAMEgraph/standard-normalnoiseseedsallpoints;means/qp/actuallex/boundsunchanged. BothnewarmswarmstartfromORIGINALclosureTRAINrecruitment4amps,notnewcombinedb25. Baselinebounds0..500/visual0..700fixed;unbracketed/highnoisebaselinefailure retained.',
        selection='Sixcandidateorderparent4,noise2,noise4. Actual4TRAINrateclosure≤max(1Hz,.1target),finiteallSIMFano,W1≤unchangedparentrectW1+max(.2,.25parentrectW1). EligibleminimumsixwindowRMSE,tiefixedorder;noneeligiblelexpostviolation→fourrateerror→shapeandflag. Noouterselection.',
        evaluation='All6fixedarmsandselectedonmatchedsame2outergraphs×192trials;old4directcached,new2physicallysimulated. Samefourpairs/fourfolds/observedNandreal30kHzclock/duplicateweights/design. FinePSTH/Fano/cov/ISI/lagdisplayedwithfailures. Previouslyexploredfolds,noindependentconfirmationclaim.',
        caveats='Sensitivityunderb25,supportsnoisecalibrationrestrictiononly;notfullnoiseoptimizationofallmechanismsandnotadaptationidentification. LargeSDmayexceedbaselineat0pA;noexpandedbounds/rescue. SameTRAINnormalizers andcachedcontrolskeepcomparisontransparent.',
        elapsed_seconds=time.perf_counter()-started,rows=dict(candidates=len(candidates),outer=len(outer),choices=len(choices),fits=len(outputs)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',fits=len(outputs))),flush=True)


if __name__=='__main__':main()
