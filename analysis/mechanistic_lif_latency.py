"""Conditional autonomous LIF input-arrival sensitivity with matched fitting.

Freezes each prior TRAIN-selected adaptation/noise model. Only common physical
visual arrival and four TRAIN-calibrated visual currents vary; no retimed output.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_lif_noise as noise
combined=noise.combined
closure=noise.closure
recruitment=noise.recruitment
fit=noise.fit
lif=noise.lif
OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_latency'
PROTOCOL=lif.ROOT/'simulation_network/mechanistic_latency_protocol_zh.md'
ARRIVALS_S=np.array([.05,.045,.04,.035])
MODEL_NAMES=('arrival50','arrival45','arrival40','arrival35')
VISUAL_DURATION_S=1.017


def pulses_for_arrival(arrival_s):
    if not np.isfinite(arrival_s) or arrival_s<0:raise ValueError('Invalid arrival')
    return ((float(arrival_s),VISUAL_DURATION_S),)


def verify_arrival(p,arrival_s,mechanism):
    profile=recruitment.input_profiles(p,pulses_for_arrival(arrival_s),mechanism)
    expected=round((arrival_s-p.start_s)/p.dt_s)
    if not np.isclose(p.start_s+expected*p.dt_s,arrival_s,atol=1e-12,rtol=0):raise ValueError('Arrival must align integration step')
    active=np.flatnonzero(profile['stimulus']>0)
    if len(active)==0 or active[0]!=expected:raise AssertionError('Physical input arrival moved off declared step')
    return expected


def shape_moments(counts,area,weights=None):
    """Eight POST moments: area30–50,50–100,100–200,200–500ms rates."""
    counts=np.asarray(counts);weights=np.ones(len(counts)) if weights is None else np.asarray(weights)
    if counts.shape[1]!=75:raise ValueError('Expected10mscounts spanning−250..500ms')
    curve=np.einsum('r,rtu->tu',weights/weights.sum(),counts)
    result=[]
    for left,right,duration in ((28,30,.02),(30,35,.05),(35,45,.1),(45,75,.3)):
        rates=curve[left:right].sum(0)/duration;result.extend([rates[area==a].mean() for a in (0,1)])
    return np.asarray(result)


def visual_calibration(networks,p,target_shape,target_mean,seeds,mechanism,baseline,initial_visual,arrival_s,baseline_reference):
    normalizer=np.maximum(target_shape,5.);visual=np.clip(np.asarray(initial_visual),0.,700.)
    points=[];moments_log=[];rates_log=[];roles=[];keys_log=[];jacobians=[];mean_jacobians=[];singular=[];accepted=[];damping_log=[];qp=[]
    damping=1.;pulses=pulses_for_arrival(arrival_s);verify_arrival(p,arrival_s,mechanism)
    def evaluate(value,role):
        counts=[];moments=[];rates=[]
        for graph,(network,seed) in enumerate(zip(networks,seeds)):
            result=combined.simulate(recruitment.current_network(network,np.r_[baseline,value]),p,pulses,576,int(seed),mechanism)
            generated=fit.simulated_counts(result,p,len(network['area']))
            np.testing.assert_array_equal(generated[:,:25],baseline_reference[graph])
            counts.append(generated);moments.append(shape_moments(generated,network['area']));rates.append(fit.area_rates(generated,network['area']))
        points.append(value.copy());moments_log.append(np.asarray(moments));rates_log.append(np.asarray(rates));roles.append(role)
        averaged=np.mean(moments,axis=0);averaged_rates=np.mean(rates,axis=0)
        shape=float(np.mean(((averaged-target_shape)/normalizer)**2));key=closure.score_key(averaged_rates[2:],target_mean,shape);keys_log.append(key)
        return dict(counts=np.asarray(counts),moments=np.asarray(moments),rates=np.asarray(rates),mean_moments=averaged,mean_rates=averaged_rates,key=key,point_index=len(points)-1)
    current=evaluate(visual,'initial')
    for iteration in range(4):
        J=np.empty((8,4));mean_J=np.empty((2,4))
        for k in range(4):
            step=20. if visual[k]+20.<=700. else -20.;value=visual.copy();value[k]=np.clip(value[k]+step,0.,700.);actual_step=value[k]-visual[k]
            measured=evaluate(value,f'iteration{iteration}_parameter{k}')
            J[:,k]=(measured['mean_moments']-current['mean_moments'])/(normalizer*actual_step)
            mean_J[:,k]=(measured['mean_rates'][2:]-current['mean_rates'][2:])/actual_step
        residual=(target_shape-current['mean_moments'])/normalizer
        delta,qp_result=closure.constrained_step(visual,J,mean_J,residual,current['mean_rates'][2:],target_mean,damping)
        proposal=np.clip(visual+delta,0.,700.);value=evaluate(proposal,f'iteration{iteration}_proposal');better=closure.lex_accept(current['key'],value['key'])
        jacobians.append(J);mean_jacobians.append(mean_J);singular.append(np.linalg.svd(J,compute_uv=False));accepted.append(better);damping_log.append(damping);qp.append(qp_result)
        if better:visual=proposal;current=value;damping*=.5
        else:damping*=2.
    assert len(points)==21
    return np.r_[baseline,visual],current,dict(points=np.asarray(points),moments=np.asarray(moments_log),rates=np.asarray(rates_log),roles=np.asarray(roles),
        jacobians=np.asarray(jacobians),mean_jacobians=np.asarray(mean_jacobians),singular_values=np.asarray(singular),jacobian_ranks=np.asarray([np.linalg.matrix_rank(x) for x in jacobians]),
        accepted=np.asarray(accepted),damping=np.asarray(damping_log),qp_success=np.array([r['qp_success'] for r in qp]),qp_status=np.array([r['qp_status'] for r in qp]),qp_iterations=np.array([r['qp_iterations'] for r in qp]),
        qp_messages=np.array([r['qp_message'] for r in qp]),linear_constraint_low=np.array([r['linear_constraint_low'] for r in qp]),linear_constraint_high=np.array([r['linear_constraint_high'] for r in qp]),proposed_linear_means=np.array([r['proposed_linear_means'] for r in qp]),
        point_keys=np.asarray(keys_log),final_point_index=current['point_index'],final_key=np.asarray(current['key']),final_active_bounds=(np.isclose(visual,0.)|np.isclose(visual,700.)))


def process_job(job):
    pair_index,fold,out=job;names=fit.coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    path=noise.OUT/f'{tag}_fold{fold}_local_only_fit.npz';ancestor=json.loads((noise.OUT/'manifest.json').read_text())
    if fit.sha(path)!=ancestor['output_fit_sha256'][path.name]:raise AssertionError('Parent artifact changed')
    output=out/path.name;journal=out/path.name.replace('_fit.npz','_journal.json')
    if output.exists() or journal.exists():
        if not(output.exists() and journal.exists()):raise AssertionError('Partial case preserved; explicit recovery required')
        previous=json.loads(journal.read_text())
        if any(previous[k]!=v for k,v in dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output)).items()):raise AssertionError('Existing case provenance differs')
        print(json.dumps(dict(status='reused_complete_case',pair=pair,fold=fold)),flush=True);return previous['result']
    with np.load(path) as parent:old={key:parent[key].copy() for key in parent.files}
    parent_journal=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
    if parent_journal['output_sha256']!=fit.sha(path) or parent_journal['script_sha256']!=ancestor['script_sha256'] or parent_journal['protocol_sha256']!=ancestor['input_sha256'][str(noise.PROTOCOL)]:raise AssertionError('Parent journal provenance differs')
    selected_parent=int(old['selected_mechanism_index']);source_name=old['mechanism_names'][selected_parent].item()
    p=lif.Parameters(**json.loads(old['model_parameters_json'][selected_parent].item()));mechanism=combined.Mechanism(**json.loads(old['mechanism_json'].item())[selected_parent])
    if mechanism.adaptation_jump_pa!=25.:raise AssertionError('Unexpected conditional parent mechanism')
    baseline=old['all_mechanism_parameters'][selected_parent,:2].copy();baseline_reference=old['all_mechanism_train_counts'][selected_parent,:,:,:25].copy()
    original_path=closure.OUT/path.name;original_manifest=json.loads((closure.OUT/'manifest.json').read_text())
    if fit.sha(original_path)!=original_manifest['output_fit_sha256'][path.name]:raise AssertionError('Closure warmstart artifact changed')
    with np.load(original_path) as original:warmstart=original['all_mechanism_parameters'][1,2:].copy()
    data=fit.real_data(names);area=data['area'];sizes=tuple(int((area==a).sum()) for a in (0,1));test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    if any(ancestor['mat_sha256'][key]!=value for key,value in data['sources'].items()):raise AssertionError('Recording changed')
    np.testing.assert_array_equal(old['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(old['test_rows'],data['source_rows'][test])
    networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in old['train_graph_seeds']];outer_networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in old['test_graph_seeds']]
    target_shape=shape_moments(data['binned_counts'][train],area,data['weights'][train]);target_rates=old['target_training_rates'];target_moments=np.r_[target_rates[:2],target_shape]
    real_stats=fit.dispersion(old['real_train_counts'],old['real_train_conditions'],old['real_train_groups'],old['real_train_weights'],area)
    fits=[];rows=[]
    for index,arrival in enumerate(ARRIVALS_S):
        parameters,current,history=visual_calibration(networks,p,target_shape,target_rates[2:],old['training_seeds'],mechanism,baseline,warmstart,arrival,baseline_reference)
        stats=[fit.dispersion(counts,old['sim_train_conditions'],old['sim_train_groups'],old['sim_train_weights'],area) for counts in current['counts']]
        w1=float(np.mean([fit.fano_distance(real_stats,s,area) for s in stats]));error=abs(current['mean_rates']-target_rates)
        row=dict(pair=pair,fold=fold,family='local_only',mechanism=MODEL_NAMES[index],arrival_s=float(arrival),conditional_parent=source_name,
            frozen_noise=old['frozen_noise'].item(),noise_gain=float(old['model_noise_gain'][selected_parent]),noise_sd_pa=p.noise_sd_pa,
            baseline_closure_pass=bool(np.all(error[:2]<=closure.rate_band(target_rates[:2]))),postmean_closure_pass=bool(np.all(error[2:]<=closure.rate_band(target_rates[2:]))),
            rate_closure_pass=bool(np.all(error<=closure.rate_band(target_rates))),fano_valid=bool(all(np.isfinite(s['fano']).all() for s in stats)),training_fano_distance=w1,
            training_window_rmse=float(np.sqrt(current['key'][2])),postmean_violation=float(current['key'][0]),mean_relative_rate_error=float(np.mean(error/np.maximum(target_rates,1.))))
        for j,label in enumerate(recruitment.PARAMETER_NAMES):row[f'current_{label}_pa']=float(parameters[j])
        for j,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):row[f'target_{label}_hz']=float(target_rates[j]);row[f'fit_{label}_hz']=float(current['mean_rates'][j])
        rows.append(row);fits.append(dict(parameters=parameters,current=current,history=history,fano=np.array([s['fano'] for s in stats]),covariance=np.array([s['covariance'] for s in stats])))
    guard_reference=float(parent_journal['result']['candidates'][0]['training_fano_distance']);allowance=max(.2,.25*guard_reference)
    for row in rows:
        row['fano_guard_pass']=row['training_fano_distance']<=guard_reference+allowance;row['eligible']=row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass']
    winner,failed=closure.choose(rows);selected=rows.index(winner)
    candidates=[dict(row,selected=index==selected,no_eligible_candidate=failed) for index,row in enumerate(rows)]
    actual_isi=fit.real_isi(data,test);actual_shape=shape_moments(data['binned_counts'][test],area,data['weights'][test]);actual_moments=np.r_[fit.area_rates(data['binned_counts'][test],area,data['weights'][test])[:2],actual_shape]
    all_results=[];all_fine=[];all_curves=[];all_fano=[];all_cov=[];outer=[]
    for index,arrival in enumerate(ARRIVALS_S):
        results=[];fine=[];curves=[];fanos=[];cov=[]
        for graph,(network,seed) in enumerate(zip(outer_networks,old['test_seeds'])):
            result=combined.simulate(recruitment.current_network(network,fits[index]['parameters']),p,pulses_for_arrival(arrival),192,int(seed),mechanism)
            counts=fit.simulated_counts(result,p,len(area));results.append(result);fine.append(fit.simulated_counts(result,p,len(area),.005))
            metric,_,sim_stats,real_curve,sim_curve=fit.evaluation(data['binned_counts'][test],counts,area,data['condition'][test],data['group'][test],data['weights'][test],old['sim_conditions'],old['sim_groups'],old['sim_weights'],actual_isi,fit.simulated_isi(result,area))
            shape=shape_moments(counts,area);moments=np.r_[fit.area_rates(counts,area)[:2],shape]
            metric['heldout_window_rmse']=float(np.sqrt(np.mean(((moments-actual_moments)/np.maximum(target_moments,5.))**2)))
            metric['heldout_postwindow_rmse']=float(np.sqrt(np.mean(((shape-actual_shape)/np.maximum(target_shape,5.))**2)))
            metric['heldout_legacy_postwindow_rmse']=float(np.sqrt(np.mean(((shape[2:]-actual_shape[2:])/np.maximum(target_shape[2:],5.))**2)))
            metric['heldout_onset_rmse']=float(np.sqrt(np.mean(((shape[:2]-actual_shape[:2])/np.maximum(target_shape[:2],5.))**2)))
            real_contrast=(actual_shape[2:4]-actual_shape[6:8])/np.maximum(target_rates[2:],5.);sim_contrast=(shape[2:4]-shape[6:8])/np.maximum(target_rates[2:],5.)
            metric['heldout_early_late_contrast_rmse']=float(np.sqrt(np.mean((sim_contrast-real_contrast)**2)))
            context=dict(pair=pair,fold=fold,family='local_only',mechanism=MODEL_NAMES[index],arrival_s=float(arrival),conditional_parent=source_name,graph_index=graph,graph_seed=int(old['test_graph_seeds'][graph]),no_eligible_candidate=failed)
            outer.append(dict(context,model=MODEL_NAMES[index],**metric))
            if index==selected:outer.append(dict(context,model='selected',**metric))
            curves.append(sim_curve);fanos.append(sim_stats['fano']);cov.append(sim_stats['covariance'])
        all_results.append(results);all_fine.append(fine);all_curves.append(curves);all_fano.append(fanos);all_cov.append(cov)
    # Exact common-prefix across candidates: all amplitude/driving differences
    # are off before the earliest35ms arrival. Current trace at35 is excluded.
    for graph in range(2):
        reference=all_results[0][graph]
        for index in range(1,4):
            result=all_results[index][graph]
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                np.testing.assert_array_equal(reference[key][reference['spike_time_s']<.035-1e-12],result[key][result['spike_time_s']<.035-1e-12])
            before=reference['trace_times_s']<.035-1e-12
            for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','adaptation_trace_pa'):
                np.testing.assert_array_equal(reference[key][before],result[key][before])
    spike_arrays={};trace_arrays={}
    for index,results in enumerate(all_results):
        for graph,result in enumerate(results):
            keep=(result['spike_time_s']>=-.25)&(result['spike_time_s']<.5)
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                spike_arrays[f'mechanism{index}_graph{graph}_{key}']=result[key][keep];spike_arrays[f'mechanism{index}_graph{graph}_full_{key}']=result[key]
            for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace','adaptation_trace_pa','final_adaptation_pa'):
                trace_arrays[f'mechanism{index}_graph{graph}_{key}']=result[key]
    shared_keys=('real_counts5ms','real_conditions','real_groups','real_weights','sim_conditions','sim_groups','sim_weights','real_train_counts','real_train_conditions','real_train_groups','real_train_weights','sim_train_conditions','sim_train_groups','sim_train_weights','real_training_fano','real_test_fano','real_test_covariance','zero_inhibitory_afferent_fraction','train_graph_seeds','test_graph_seeds','training_seeds','test_seeds','train_inhibitory','test_inhibitory','train_weights_exc_ns','train_weights_inh_ns','test_weights_exc_ns','test_weights_inh_ns','train_rows','test_rows','readout_indices','psth_centers_s')
    arrays={key:old[key] for key in shared_keys}
    arrays.update(pair=pair,fold=fold,family='local_only',area=area,unit_labels=data['unit_labels'],mechanism_names=np.array(MODEL_NAMES),mechanism_json=json.dumps([asdict(mechanism)]*4),
        parameter_names=np.array(recruitment.PARAMETER_NAMES),parameter_bounds=recruitment.BOUNDS,all_mechanism_parameters=np.array([f['parameters'] for f in fits]),
        selected_mechanism=winner['mechanism'],selected_mechanism_index=selected,selected_arrival_s=float(ARRIVALS_S[selected]),arrival_s=ARRIVALS_S,visual_duration_s=VISUAL_DURATION_S,
        pulses_json=np.array([json.dumps(pulses_for_arrival(value)) for value in ARRIVALS_S]),input_first_step=np.array([verify_arrival(p,value,mechanism) for value in ARRIVALS_S]),
        no_eligible_candidate=failed,frozen_noise=old['frozen_noise'],conditional_parent_index=selected_parent,conditional_parent_name=source_name,conditional_parent_noise_gain=old['model_noise_gain'][selected_parent],conditional_parent_noise_sd_pa=p.noise_sd_pa,
        model_noise_gain=np.repeat(old['model_noise_gain'][selected_parent],4),model_noise_sd_pa=np.repeat(p.noise_sd_pa,4),model_parameters_json=np.array([json.dumps(asdict(p),sort_keys=True)]*4),
        parameters_json=json.dumps(asdict(p),sort_keys=True),baseline_parameters=baseline,baseline_train_counts=baseline_reference,visual_warmstarts=np.tile(warmstart,(4,1)),guard_reference_fano_w1=guard_reference,
        all_sim_counts5ms=np.asarray(all_fine),sim_counts5ms=np.asarray(all_fine[selected]),parent_counts5ms=np.asarray(all_fine[0]),historical_parent_counts5ms=old['all_sim_counts5ms'][selected_parent],
        all_mechanism_train_counts=np.array([f['current']['counts'] for f in fits]),all_mechanism_rates=np.array([f['current']['rates'] for f in fits]),
        all_mechanism_moments=np.array([np.concatenate([f['current']['rates'][:,:2],f['current']['moments']],axis=1) for f in fits]),
        all_mechanism_fano=np.array([f['fano'] for f in fits]),all_mechanism_covariance=np.array([f['covariance'] for f in fits]),
        target_training_moments=target_moments,target_training_windows=target_moments,target_training_shape=target_shape,target_training_rates=target_rates,moment_normalizer=np.maximum(target_moments,5.),shape_normalizer=np.maximum(target_shape,5.),legacy_target_training_moments=old['target_training_windows'],
        all_sim_test_fano=np.array(all_fano),all_sim_test_covariance=np.array(all_cov),real_area_psth_hz=real_curve,all_sim_area_psth_hz=np.asarray(all_curves),sim_area_psth_hz=np.asarray(all_curves[selected]),historical_parent_area_psth_hz=old['all_sim_area_psth_hz'][selected_parent],
        score_start_s=-.25,bin_s=.005,train_bin_s=.01,parent_noise_fit_sha256=fit.sha(path),original_closure_fit_sha256=fit.sha(original_path),mat_sources_json=json.dumps(data['sources'],sort_keys=True),**spike_arrays,**trace_arrays)
    for key in ('points','moments','rates','roles','jacobians','mean_jacobians','singular_values','jacobian_ranks','accepted','damping','qp_success','qp_status','qp_iterations','qp_messages','linear_constraint_low','linear_constraint_high','proposed_linear_means','point_keys','final_point_index','final_key','final_active_bounds'):
        arrays[f'visual_{key}']=np.array([f['history'][key] for f in fits])
    np.savez_compressed(output,**arrays)
    choice=dict(pair=pair,fold=fold,family='local_only',selected_mechanism=winner['mechanism'],selected_arrival_s=float(ARRIVALS_S[selected]),conditional_parent=source_name,frozen_noise=winner['frozen_noise'],noise_gain=winner['noise_gain'],noise_sd_pa=p.noise_sd_pa,no_eligible_candidate=failed,
        **{key:winner[key] for key in ('baseline_closure_pass','postmean_closure_pass','rate_closure_pass','fano_guard_pass','fano_valid','training_window_rmse','postmean_violation','mean_relative_rate_error')})
    result=dict(candidates=candidates,outer=outer,choice=choice,sources=data['sources'])
    journal.write_text(json.dumps(dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output),result=result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(choice),flush=True);return result


def checks():
    assert tuple(MODEL_NAMES)==('arrival50','arrival45','arrival40','arrival35')
    p=lif.Parameters(dt_s=.0002,start_s=-1.25,end_s=.5)
    for value in ARRIVALS_S:verify_arrival(p,value,combined.MECHANISMS[3])
    counts=np.ones((2,75,2));np.testing.assert_allclose(shape_moments(counts,np.array([0,1])),100.)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();checks()
    paths=[Path(__file__),Path(noise.__file__),Path(combined.__file__),Path(closure.__file__),Path(recruitment.__file__),Path(lif.__file__),Path(fit.__file__),PROTOCOL,noise.OUT/'manifest.json',closure.OUT/'manifest.json']
    paths += [directory/f'{"_".join(names)}_fold{fold}_local_only_fit.npz' for directory in (noise.OUT,closure.OUT) for names in fit.coarse.PAIRS for fold in range(4)]
    paths += [noise.OUT/f'{"_".join(names)}_fold{fold}_local_only_journal.json' for names in fit.coarse.PAIRS for fold in range(4)]
    hashes={str(path):fit.sha(path) for path in paths};ancestor=json.loads((noise.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(noise.__file__):raise AssertionError('Noise source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Ancestor dependency changed')
    for filename,digest in ancestor['output_fit_sha256'].items():
        if hashes[str(noise.OUT/filename)]!=digest:raise AssertionError('Noise artifact changed')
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
    candidates=[r for result in results for r in result['candidates']];outer=[r for result in results for r in result['outer']];choices=[r['choice'] for r in results]
    fit.write(args.output_dir/'training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    excluded={'pair','fold','family','mechanism','model','conditional_parent','graph_index','graph_seed','no_eligible_candidate'};keys=[key for key in outer[0] if key not in excluded];summary=[]
    for pair in [*('/'.join(names) for names in fit.coarse.PAIRS),'all']:
        for model in [*MODEL_NAMES,'selected']:
            rows=[r for r in outer if (pair=='all' or r['pair']==pair) and r['model']==model]
            summary.append(dict(pair=pair,model=model,no_eligible_fit_fraction=float(np.mean([r['no_eligible_candidate'] for r in rows])),**{key:float(np.mean([r[key] for r in rows])) for key in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for path in paths:
        if hashes[str(path)]!=fit.sha(path):raise AssertionError('Frozen source/protocol/ancestor changed')
    outputs={path.name:fit.sha(path) for path in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=outputs,mat_sha256={key:value for result in results for key,value in result['sources'].items()},
        model_names=MODEL_NAMES,arrivals_s=ARRIVALS_S.tolist(),
        physical='EXACTunchangedcombinedLIFengine. EachfoldconditionalparentnoiseTRAINwinner frozen,b25/tauw.2s,ownnoise/graphs/types/seeds/weights/delays/readout/warmup. ONLYcommonexternalvisualarrival35/40/45/50ms differs;duration1.017s. ExactintegrationfirstONstepverified,nosynapticdelaychange/outputretiming/realspike/PSTH/gaininputs.',
        baseline='ReuseconditionalparentOWNbaselinecurrentandpergraphTRAINpre0counts;noextrabaselinefits. AtALL21pointseachgeneratedTRAINprefixcountsbitexactparentselected. Allcandidateouterevents/statesstrictpre35msbitexact. OldselectedcachehistoricalcomparisonONLY,notcandidate.',
        calibration='ALLfourfromSAMEoriginalclosureTRAINrecruit4visualamps,21full576×2graphpoints(eachinitial+4x4FD20pA+proposal),pairedfixedseeds. Baselinefrozen,visual0..700/trust100. EightPOSTshape targets:area30-50,50-100,100-200,200-500ms,eachnormalizedmax(TRAINtarget,5Hz)/equalweight. Tenreportedmomentsbaseline2+8shape;visual_moments8/all_mechanism_moments10.',
        optimization='Exactfrozenclosureconstrained_step/lex_accept. ShapeJ8×4,postmeanJ2×4;halfbandlinearconstraints,target±.5max(1Hz,.1target),SLSQP100iter/ftol1e-10/analyticgrad,invalid1e-7→meanridgefallbackwithoutnewsims. Actualfullpostmeanclosurelex anddampingunchanged. All21logs/J/SVD/QP/acceptsaved.',
        selection='Fourcandidatesordered50,45,40,35ms(tieoriginal). Actual4TRAINrateclosure≤max(1Hz,.1target),finiteallSIMFano,W1≤frozenPARENTRECTW1+max(.2,.25parentrectW1). Eligibleminimum8shapeRMSE;noneeligibleclosurelexfallbackandflag. Priornoise/modelnotreselected. Noouterselection.',
        evaluation='All4fixedandselectedsame2outergraphs×192trialseach/16cases. Real30kHzclock/duplicateweights/completegroups andbalanced96conditiondesign retained. Main10msPSTHRMSEpluscov/Fano/ISI/oldpeak/wide30-100peak. FixedonsetwindowTRAINfit;effectivearrivalnotmeasuredpathwaylatency;parentselectedseparatehistoricalcomparison.',
        caveats='Gridmotivatedbypreviouslyexploredouter40-50mserror,thereforeexploratory. ChangeincludesarrivalandaddedTRAINonsettarget;fresh50sameobjectiveiscontrol. Notnovelmechanism/structureidentification,notinterarealatencyfit,notactual118eventcorrection.',
        elapsed_seconds=time.perf_counter()-started,rows=dict(candidates=len(candidates),outer=len(outer),choices=len(choices),fits=len(outputs)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',fits=len(outputs))),flush=True)


if __name__=='__main__':main()
