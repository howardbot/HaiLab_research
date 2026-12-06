"""Joint command-arrival/rise sensitivity with immutable three-arm controls.

Advances only the physical input command by the fixed rise time. This linear
mean-delay heuristic does not retime spikes or exactly compensate nonlinear q/h/w.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_lif_rise as rise
latency=rise.latency
noise=rise.noise
combined=rise.combined
closure=rise.closure
recruitment=rise.recruitment
fit=rise.fit
lif=rise.lif
OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_phase_rise'
PROTOCOL=lif.ROOT/'simulation_network/mechanistic_phase_rise_protocol_zh.md'
MODEL_NAMES=rise.MODEL_NAMES+('advance5_rise5','advance10_rise10')
RISE_TAU_S=np.array([0.,.005,.010,.005,.010])
ARRIVAL_SHIFT_S=np.array([0.,0.,0.,-.005,-.010])


def arm_schedule(parent_arrival_s,index):
    if not 0<=index<5:raise ValueError('Unknown arm')
    arrival=float(parent_arrival_s+ARRIVAL_SHIFT_S[index])
    if arrival<=0:raise ValueError('Physical input must remain poststimulus')
    return arrival,float(RISE_TAU_S[index])


def calibration(networks,p,target_shape,target_mean,seeds,mechanism,baseline,warmstart,arrival,baseline_reference,rise_tau_s):
    return rise.visual_calibration(networks,p,target_shape,target_mean,seeds,mechanism,baseline,warmstart,arrival,baseline_reference,rise_tau_s)


def process_job(job):
    pair_index,fold,out=job;names=fit.coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    path=rise.OUT/f'{tag}_fold{fold}_local_only_fit.npz';ancestor=json.loads((rise.OUT/'manifest.json').read_text())
    if fit.sha(path)!=ancestor['output_fit_sha256'][path.name]:raise AssertionError('Parent artifact changed')
    output=out/path.name;journal=out/path.name.replace('_fit.npz','_journal.json')
    if output.exists() or journal.exists():
        if not(output.exists() and journal.exists()):raise AssertionError('Partial case preserved; explicit recovery required')
        previous=json.loads(journal.read_text())
        if any(previous[key]!=value for key,value in dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output)).items()):raise AssertionError('Existing case provenance differs')
        print(json.dumps(dict(status='reused_complete_case',pair=pair,fold=fold)),flush=True);return previous['result']
    with np.load(path) as parent:arrays={key:parent[key].copy() for key in parent.files}
    parent_journal=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
    if parent_journal['output_sha256']!=fit.sha(path) or parent_journal['script_sha256']!=ancestor['script_sha256'] or parent_journal['protocol_sha256']!=ancestor['input_sha256'][str(rise.PROTOCOL)]:raise AssertionError('Parent journal provenance differs')
    parent_result=parent_journal['result'];p=lif.Parameters(**json.loads(arrays['parameters_json'].item()));mechanism=combined.Mechanism(**json.loads(arrays['mechanism_json'].item())[0])
    if mechanism.adaptation_jump_pa!=25.:raise AssertionError('Unexpected conditional mechanism')
    parent_arrival=float(arrays['arrival_s'][0]);arrivals=np.array([arm_schedule(parent_arrival,index)[0] for index in range(5)])
    baseline=arrays['baseline_parameters'].copy();baseline_reference=arrays['baseline_train_counts'].copy()
    original_path=closure.OUT/path.name;original_manifest=json.loads((closure.OUT/'manifest.json').read_text())
    if fit.sha(original_path)!=original_manifest['output_fit_sha256'][path.name]:raise AssertionError('Closure warmstart changed')
    with np.load(original_path) as original:warmstart=original['all_mechanism_parameters'][1,2:].copy()
    data=fit.real_data(names);area=data['area'];sizes=tuple(int((area==a).sum()) for a in (0,1));test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    if any(ancestor['mat_sha256'][key]!=value for key,value in data['sources'].items()):raise AssertionError('Recording changed')
    np.testing.assert_array_equal(arrays['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(arrays['test_rows'],data['source_rows'][test])
    networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in arrays['train_graph_seeds']];outer_networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in arrays['test_graph_seeds']]
    target=arrays['target_training_shape'];target_rates=arrays['target_training_rates'];target_moments=arrays['target_training_moments']
    real_stats=fit.dispersion(arrays['real_train_counts'],arrays['real_train_conditions'],arrays['real_train_groups'],arrays['real_train_weights'],area)
    candidates=[dict(row) for row in parent_result['candidates']];outer=[dict(row) for row in parent_result['outer'] if row['model'] in rise.MODEL_NAMES]
    actual_isi=fit.real_isi(data,test);actual_shape=latency.shape_moments(data['binned_counts'][test],area,data['weights'][test]);actual_moments=np.r_[fit.area_rates(data['binned_counts'][test],area,data['weights'][test])[:2],actual_shape]
    fits=[];all_results=[];all_fine=[];all_curves=[];all_fano=[];all_cov=[]
    for index in (3,4):
        arrival,tau=arm_schedule(parent_arrival,index);latency.verify_arrival(p,arrival,mechanism)
        parameters,current,history=calibration(networks,p,target,target_rates[2:],arrays['training_seeds'],mechanism,baseline,warmstart,arrival,baseline_reference,tau)
        stats=[fit.dispersion(counts,arrays['sim_train_conditions'],arrays['sim_train_groups'],arrays['sim_train_weights'],area) for counts in current['counts']]
        w1=float(np.mean([fit.fano_distance(real_stats,value,area) for value in stats]));error=abs(current['mean_rates']-target_rates)
        training=rise.training_statistics(arrays['real_train_counts'],current['counts'],area,arrays['real_train_weights'])
        row=dict(pair=pair,fold=fold,family='local_only',mechanism=MODEL_NAMES[index],arrival_s=arrival,rise_tau_s=tau,conditional_parent=arrays['conditional_parent_name'].item(),frozen_noise=arrays['frozen_noise'].item(),noise_gain=float(arrays['model_noise_gain'][0]),noise_sd_pa=p.noise_sd_pa,
            baseline_closure_pass=bool(np.all(error[:2]<=closure.rate_band(target_rates[:2]))),postmean_closure_pass=bool(np.all(error[2:]<=closure.rate_band(target_rates[2:]))),rate_closure_pass=bool(np.all(error<=closure.rate_band(target_rates))),
            fano_valid=bool(all(np.isfinite(value['fano']).all() for value in stats)),training_fano_distance=w1,training_window_rmse=float(np.sqrt(current['key'][2])),postmean_violation=float(current['key'][0]),mean_relative_rate_error=float(np.mean(error/np.maximum(target_rates,1.))),
            training_psth_rmse_hz=training['psth_rmse_hz'],training_peak_timing_mae_ms=training['peak_timing_mae_ms'])
        for j,label in enumerate(recruitment.PARAMETER_NAMES):row[f'current_{label}_pa']=float(parameters[j])
        for j,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):row[f'target_{label}_hz']=float(target_rates[j]);row[f'fit_{label}_hz']=float(current['mean_rates'][j])
        candidates.append(row);fits.append(dict(parameters=parameters,current=current,history=history,training=training,fano=np.array([value['fano'] for value in stats]),covariance=np.array([value['covariance'] for value in stats])))
        results=[];fine=[];curves=[];fanos=[];cov=[]
        for graph,(network,seed) in enumerate(zip(outer_networks,arrays['test_seeds'])):
            result=rise.simulate(recruitment.current_network(network,parameters),p,latency.pulses_for_arrival(arrival),192,int(seed),mechanism,tau)
            counts=fit.simulated_counts(result,p,len(area));results.append(result);fine.append(fit.simulated_counts(result,p,len(area),.005))
            metric,_,sim_stats,_,sim_curve=fit.evaluation(data['binned_counts'][test],counts,area,data['condition'][test],data['group'][test],data['weights'][test],arrays['sim_conditions'],arrays['sim_groups'],arrays['sim_weights'],actual_isi,fit.simulated_isi(result,area))
            shape=latency.shape_moments(counts,area);moments=np.r_[fit.area_rates(counts,area)[:2],shape]
            metric['heldout_window_rmse']=float(np.sqrt(np.mean(((moments-actual_moments)/np.maximum(target_moments,5.))**2)))
            metric['heldout_postwindow_rmse']=float(np.sqrt(np.mean(((shape-actual_shape)/np.maximum(target,5.))**2)))
            metric['heldout_legacy_postwindow_rmse']=float(np.sqrt(np.mean(((shape[2:]-actual_shape[2:])/np.maximum(target[2:],5.))**2)))
            metric['heldout_onset_rmse']=float(np.sqrt(np.mean(((shape[:2]-actual_shape[:2])/np.maximum(target[:2],5.))**2)))
            metric['heldout_early_late_contrast_rmse']=float(np.sqrt(np.mean((((shape[2:4]-shape[6:8])-(actual_shape[2:4]-actual_shape[6:8]))/np.maximum(target_rates[2:],5.))**2)))
            outer.append(dict(pair=pair,fold=fold,family='local_only',mechanism=MODEL_NAMES[index],arrival_s=arrival,rise_tau_s=tau,conditional_parent=arrays['conditional_parent_name'].item(),graph_index=graph,graph_seed=int(arrays['test_graph_seeds'][graph]),no_eligible_candidate=False,model=MODEL_NAMES[index],**metric))
            curves.append(sim_curve);fanos.append(sim_stats['fano']);cov.append(sim_stats['covariance'])
        all_results.append(results);all_fine.append(fine);all_curves.append(curves);all_fano.append(fanos);all_cov.append(cov)
    guard_reference=float(arrays['guard_reference_fano_w1']);allowance=max(.2,.25*guard_reference)
    for index,row in enumerate(candidates):
        row['fano_guard_pass']=bool(row['training_fano_distance']<=guard_reference+allowance)
        row['parent_three_pool_selected']=bool(index<3 and index==int(arrays['selected_mechanism_index']))
        row['parent_three_pool_legacy_selected']=bool(index<3 and index==int(arrays['legacy_selected_mechanism_index']))
        row['model_origin']='cached_three_pool' if index<3 else 'new_two_arm'
    selected,failed,legacy_selected,legacy_failed=rise.choose_models(candidates);winner=candidates[selected]
    for index,row in enumerate(candidates):row['selected']=index==selected;row['legacy_selected']=index==legacy_selected;row['no_eligible_candidate']=failed;row['legacy_no_eligible_candidate']=legacy_failed
    for row in outer:row['no_eligible_candidate']=failed
    outer += [dict(row,model='selected') for row in outer if row['model']==MODEL_NAMES[selected]]
    outer += [dict(row,model='legacy_coarse',no_eligible_candidate=legacy_failed) for row in outer if row['model']==MODEL_NAMES[legacy_selected]]
    minimum_arrival=float(arrivals.min())
    for graph in range(2):
        for results in all_results:
            result=results[graph];reference_time=arrays[f'mechanism0_graph{graph}_full_spike_time_s'];before=reference_time<minimum_arrival-1e-12;newbefore=result['spike_time_s']<minimum_arrival-1e-12
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):np.testing.assert_array_equal(arrays[f'mechanism0_graph{graph}_full_{key}'][before],result[key][newbefore])
            trace_before=arrays[f'mechanism0_graph{graph}_trace_times_s']<minimum_arrival-1e-12
            for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','adaptation_trace_pa'):np.testing.assert_array_equal(arrays[f'mechanism0_graph{graph}_{key}'][trace_before],result[key][trace_before])
    # Retain every old scientific array and log. Only pool-selection metadata
    # changes; concatenated model axes keep the first three entries exact.
    append=dict(all_mechanism_parameters=np.array([value['parameters'] for value in fits]),all_mechanism_train_counts=np.array([value['current']['counts'] for value in fits]),all_mechanism_rates=np.array([value['current']['rates'] for value in fits]),
        all_mechanism_moments=np.array([np.concatenate([value['current']['rates'][:,:2],value['current']['moments']],axis=1) for value in fits]),all_mechanism_fano=np.array([value['fano'] for value in fits]),all_mechanism_covariance=np.array([value['covariance'] for value in fits]),
        all_sim_counts5ms=np.asarray(all_fine),all_sim_area_psth_hz=np.asarray(all_curves),all_sim_test_fano=np.asarray(all_fano),all_sim_test_covariance=np.asarray(all_cov),
        all_training_area_psth_hz=np.array([value['training']['sim_area_psth_hz'] for value in fits]),all_training_peak_times_ms=np.array([value['training']['peak_times_ms'] for value in fits]),all_training_peak_timing_errors_ms=np.array([value['training']['peak_timing_errors_ms'] for value in fits]),
        all_training_psth_rmse_hz=np.array([value['training']['psth_rmse_hz'] for value in fits]),all_training_peak_timing_mae_ms=np.array([value['training']['peak_timing_mae_ms'] for value in fits]),all_training_peak_heights_hz=np.array([value['training']['peak_heights_hz'] for value in fits]))
    for key,value in append.items():arrays[key]=np.concatenate([arrays[key],value],axis=0)
    arrays.update(parent_three_pool_selected_mechanism_index=arrays['selected_mechanism_index'],parent_three_pool_selected_mechanism=arrays['selected_mechanism'],parent_three_pool_no_eligible_candidate=arrays['no_eligible_candidate'],
        parent_three_pool_legacy_selected_mechanism_index=arrays['legacy_selected_mechanism_index'],parent_three_pool_legacy_selected_mechanism=arrays['legacy_selected_mechanism'],parent_three_pool_legacy_no_eligible_candidate=arrays['legacy_no_eligible_candidate'])
    arrays.update(mechanism_names=np.array(MODEL_NAMES),mechanism_json=json.dumps([asdict(mechanism)]*5),arrival_s=arrivals,rise_tau_s=RISE_TAU_S,arrival_shift_s=ARRIVAL_SHIFT_S,
        pulses_json=np.array([json.dumps(latency.pulses_for_arrival(value)) for value in arrivals]),input_first_step=np.array([latency.verify_arrival(p,value,mechanism) for value in arrivals]),
        selected_mechanism=MODEL_NAMES[selected],selected_mechanism_index=selected,selected_arrival_s=float(arrivals[selected]),selected_rise_tau_s=float(RISE_TAU_S[selected]),no_eligible_candidate=failed,
        legacy_selected_mechanism=MODEL_NAMES[legacy_selected],legacy_selected_mechanism_index=legacy_selected,legacy_no_eligible_candidate=legacy_failed,
        sim_counts5ms=arrays['all_sim_counts5ms'][selected],legacy_sim_counts5ms=arrays['all_sim_counts5ms'][legacy_selected],sim_area_psth_hz=arrays['all_sim_area_psth_hz'][selected],
        parent_log_model_count=3,new_model_indices=np.array([3,4]),model_origin=np.array(['cached_three_pool']*3+['new_two_arm']*2),model_parameters_json=np.array([json.dumps(asdict(p),sort_keys=True)]*5),model_noise_gain=np.repeat(arrays['model_noise_gain'][0],5),model_noise_sd_pa=np.repeat(p.noise_sd_pa,5),
        new_visual_warmstarts=np.tile(warmstart,(2,1)),parent_rise_fit_sha256=fit.sha(path),original_closure_fit_sha256=fit.sha(original_path))
    for key in ('points','moments','rates','roles','jacobians','mean_jacobians','singular_values','jacobian_ranks','accepted','damping','qp_success','qp_status','qp_iterations','qp_messages','linear_constraint_low','linear_constraint_high','proposed_linear_means','point_keys','final_point_index','final_key','final_active_bounds'):arrays[f'new_visual_{key}']=np.array([value['history'][key] for value in fits])
    profiles=[]
    for k,results in enumerate(all_results):
        index=k+3;profile=rise.input_profiles(p,latency.pulses_for_arrival(arrivals[index]),mechanism,float(RISE_TAU_S[index]));profiles.append(profile)
        for graph,result in enumerate(results):
            keep=(result['spike_time_s']>=-.25)&(result['spike_time_s']<.5)
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):arrays[f'mechanism{index}_graph{graph}_{key}']=result[key][keep];arrays[f'mechanism{index}_graph{graph}_full_{key}']=result[key]
            for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace','adaptation_trace_pa','final_adaptation_pa','rise_trace','final_rise','final_q_exc','final_q_inh','final_recruitment'):arrays[f'mechanism{index}_graph{graph}_{key}']=result[key]
    for key in ('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive'):arrays[f'all_input_{key}']=np.concatenate([arrays[f'all_input_{key}'],np.array([profile[key] for profile in profiles])],axis=0)
    arrays['all_input_rise_mid']=np.concatenate([arrays['all_input_rise_mid'],np.array([profile['rise_mid'] for profile in profiles])],axis=0)
    arrays['all_input_integrals_s']=np.concatenate([arrays['all_input_integrals_s'],np.array([[np.sum(profile[key][:-1])*p.dt_s for key in ('stimulus','rise','exc_drive','inh_drive')] for profile in profiles])],axis=0)
    np.savez_compressed(output,**arrays)
    choice=dict(pair=pair,fold=fold,family='local_only',selected_mechanism=MODEL_NAMES[selected],selected_arrival_s=float(arrivals[selected]),selected_rise_tau_s=float(RISE_TAU_S[selected]),legacy_selected_mechanism=MODEL_NAMES[legacy_selected],legacy_no_eligible_candidate=legacy_failed,no_eligible_candidate=failed,
        parent_three_pool_selected_mechanism=parent_result['choice']['selected_mechanism'],parent_three_pool_legacy_selected_mechanism=parent_result['choice']['legacy_selected_mechanism'],
        **{key:winner[key] for key in ('baseline_closure_pass','postmean_closure_pass','rate_closure_pass','fano_guard_pass','fano_valid','training_window_rmse','training_psth_rmse_hz','training_peak_timing_mae_ms','peak_timing_guard_pass','postmean_violation','mean_relative_rate_error')})
    result=dict(candidates=candidates,outer=outer,choice=choice,sources=data['sources'])
    journal.write_text(json.dumps(dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output),result=result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(choice),flush=True);return result


def checks():
    assert MODEL_NAMES==('step','rise5','rise10','advance5_rise5','advance10_rise10')
    p=lif.Parameters(dt_s=.0002,start_s=-1.25,end_s=.5)
    for parent in (.035,.040,.045):
        for index in range(5):
            arrival,tau=arm_schedule(parent,index);latency.verify_arrival(p,arrival,combined.MECHANISMS[3])
            if index>=3:assert np.isclose(arrival+tau,parent,atol=1e-12,rtol=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();checks()
    paths=[Path(__file__),Path(rise.__file__),Path(latency.__file__),Path(noise.__file__),Path(combined.__file__),Path(closure.__file__),Path(recruitment.__file__),Path(lif.__file__),Path(fit.__file__),PROTOCOL,rise.OUT/'manifest.json',rise.OUT/'profile_numerics.json',closure.OUT/'manifest.json']
    paths += [directory/f'{"_".join(names)}_fold{fold}_local_only_fit.npz' for directory in (rise.OUT,closure.OUT) for names in fit.coarse.PAIRS for fold in range(4)]
    paths += [rise.OUT/f'{"_".join(names)}_fold{fold}_local_only_journal.json' for names in fit.coarse.PAIRS for fold in range(4)]
    hashes={str(path):fit.sha(path) for path in paths};ancestor=json.loads((rise.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(rise.__file__):raise AssertionError('Rise source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Ancestor dependency changed')
    if ancestor['profile_numerics_sha256']!=hashes[str(rise.OUT/'profile_numerics.json')]:raise AssertionError('Frozen profile oracle changed')
    for filename,digest in ancestor['output_fit_sha256'].items():
        if hashes[str(rise.OUT/filename)]!=digest:raise AssertionError('Rise artifact changed')
    original=json.loads((closure.OUT/'manifest.json').read_text())
    for filename,digest in original['output_fit_sha256'].items():
        if hashes[str(closure.OUT/filename)]!=digest:raise AssertionError('Closure artifact changed')
    args.output_dir.mkdir(parents=True,exist_ok=True);provenance=dict(script_sha256=fit.sha(__file__),input_sha256=hashes)
    provenance_path=args.output_dir/'execution_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text())!=provenance:raise AssertionError('Existing execution provenance differs')
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    jobs=[(pair,fold,args.output_dir) for pair in range(4) for fold in range(4)];started=time.perf_counter()
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,6)) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[row for result in results for row in result['candidates']];outer=[row for result in results for row in result['outer']];choices=[result['choice'] for result in results]
    fit.write(args.output_dir/'training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    excluded={'pair','fold','family','mechanism','model','conditional_parent','graph_index','graph_seed','no_eligible_candidate'};keys=[key for key in outer[0] if key not in excluded];summary=[]
    for pair in [*('/'.join(names) for names in fit.coarse.PAIRS),'all']:
        for model in [*MODEL_NAMES,'selected','legacy_coarse']:
            rows=[row for row in outer if (pair=='all' or row['pair']==pair) and row['model']==model]
            summary.append(dict(pair=pair,model=model,no_eligible_fit_fraction=float(np.mean([row['no_eligible_candidate'] for row in rows])),**{key:float(np.mean([row[key] for row in rows])) for key in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for path in paths:
        if hashes[str(path)]!=fit.sha(path):raise AssertionError('Frozen source/protocol/ancestor changed')
    outputs={path.name:fit.sha(path) for path in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=outputs,mat_sha256={key:value for result in results for key,value in result['sources'].items()},model_names=MODEL_NAMES,rise_tau_s=RISE_TAU_S.tolist(),arrival_shift_s=ARRIVAL_SHIFT_S.tolist(),
        physical='EXACTfrozenriseengine/r-midpointq/h/operatorLIF/generatedw. NewarmsONLYadvancephysicalSbytau:advance5_rise5a−5ms/tau5,advance10_rise10a−10ms/tau10;duration1.017s. Conditionalparentlatencyarrival35/40/45ms/noise/baseline/graphs/types/readout/seedstaysfixed. Nooutputretiming/realspike/PSTHdrive.',
        controls='Originalthreeparentarms params/TRAINstatistics/counts/fixedoutermetrics/fullburnin/traces/profiles/integrals directcachedexact. Parentthreepoolprimary/legacyindices+flagsstoredseparately fromrecomputedfivepoolcontext. Originalcalibrationlogskept3models;new_visual_*2logsmapnew_model_indices3/4. Oldriseoutputsunchanged.',
        calibration='OnlyNEWtwoarmsown21full576×2graphcoarse8momentfitfromSAMEORIGINALclosureTRAINrecruit4amps. Baselineexactparentownpre0prefix,norebaseline. Sameconstraints/FD20/trust100/bounds/QP/lex/damping andallTRAINseeds. No extraoptimizationbudgetfromparentwinner.',
        selection='Fivepoolorderstep/rise5/rise10/advance5_rise5/advance10_rise10. EXACToriginalriseprimarybase(rate/Fano)guard AND TRAINpeakMAE<=ORIGINALcachedstep;eligibleminimumfullTRAINPSTHRMSE(pergraphthenmean). Legacycoarsebase-only8RMSEcounterfactual. Noouterchoice;originalstepreferenceunchanged.',
        evaluation='64newphysicalouterrealizations(2arms×2graphs×16),96oldcached,160totalfixed;224CSVrowsincludingprimary/legacyreferences,not224independentsims. Same192outertrials/graphs/real30kHzclock/dedupweights/conditions. Fullnewburnin/profiles/w saved;strictcommonprefixcheckedbeforeMINactualarrival, notoldarrival. Inspect0-30msresponseasnewcommandsmayarrive25ms.',
        caveats='a−tau compensatesmeanONLYinunitgainlinearfilter,notnonlinearq/h/w/spikes or finitecharge/peak. Samepulsewidthdoesnotmeandeliveredchargeequal. NewgridmotivatedexploredTRAIN/outertradeoff;notindependentconfirmation orconduction/receptor/connectivityidentification. Fixedcouplingnotfullarrival×risegrid.',
        elapsed_seconds=time.perf_counter()-started,rows=dict(candidates=len(candidates),outer=len(outer),choices=len(choices),fits=len(outputs)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',fits=len(outputs))),flush=True)


if __name__=='__main__':main()
