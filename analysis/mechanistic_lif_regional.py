"""Area-specific physical input profiles in autonomous local-only LIF.

Selects one TRAIN-calibrated source per area, then runs a complete vector-input
network. Cached output composition is only an exact-replay check, never the model.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import wasserstein_distance

import mechanistic_lif_phase_rise as phase
rise=phase.rise
latency=phase.latency
noise=phase.noise
combined=phase.combined
closure=phase.closure
recruitment=phase.recruitment
fit=phase.fit
lif=phase.lif
OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_regional'
PROTOCOL=lif.ROOT/'simulation_network/mechanistic_regional_protocol_zh.md'
MODEL_NAMES=('global_control','regional')


def assemble_parameters(source_parameters,source_indices):
    indices=np.asarray(source_indices,dtype=int)
    if indices.shape!=(2,) or np.any(indices<0) or np.any(indices>=len(source_parameters)):raise ValueError('Invalid regional source indices')
    return np.array([source_parameters[indices[a],j] for j,a in enumerate((0,1,0,1,0,1))])


def area_selection(saved,parent_candidates):
    """NEW per-area TRAIN guards relative to current global winner."""
    area=saved['area'];reference=int(saved['selected_mechanism_index']);target=saved['target_training_rates'];weights=saved['real_train_weights']
    real_curve=fit.area_curves(saved['real_train_counts'],area,weights)
    real_peak=rise.peak_times_ms(real_curve);real_fano=saved['real_training_fano'];rows=[];chosen=[];fallback=[]
    for a in (0,1):
        take=area==a
        # Booleanadvancedindex axes differ across NumPy indexing forms; select
        # graph dimension explicitly to keep each draw's distribution separate.
        reference_w1=float(np.mean([wasserstein_distance(real_fano[take][np.isfinite(real_fano[take])],graph[take]) for graph in saved['all_mechanism_fano'][reference]]))
        reference_peak=float(np.mean(abs(saved['all_training_peak_times_ms'][reference,:,a]-real_peak[a])))
        candidates=[]
        for index,name in enumerate(phase.MODEL_NAMES):
            rates=saved['all_mechanism_rates'][index].mean(0);errors=abs(rates[[a,a+2]]-target[[a,a+2]])
            finite=bool(all(np.isfinite(graph[take]).all() for graph in saved['all_mechanism_fano'][index]))
            w1=float(np.mean([wasserstein_distance(real_fano[take][np.isfinite(real_fano[take])],graph[take]) for graph in saved['all_mechanism_fano'][index]])) if finite else 1e6
            curves=saved['all_training_area_psth_hz'][index,:,:,a]
            rmse=float(np.mean(np.sqrt(np.mean((curves[:,25:]-real_curve[None,25:,a])**2,axis=1))))
            peak=float(np.mean(abs(saved['all_training_peak_times_ms'][index,:,a]-real_peak[a])))
            closure_pass=bool(np.all(errors<=closure.rate_band(target[[a,a+2]])))
            source_base=bool(parent_candidates[index]['base_eligible'])
            fano_guard=bool(w1<=reference_w1+max(.2,.25*reference_w1));peak_guard=bool(peak<=reference_peak+1e-10)
            eligible=source_base and closure_pass and finite and fano_guard and peak_guard
            candidates.append(dict(area_index=a,area_name=('CIP','V3A')[a],source_index=index,source_name=name,source_global_base_eligible=source_base,
                area_rate_closure_pass=closure_pass,area_fano_valid=finite,area_fano_w1=w1,area_fano_reference_w1=reference_w1,area_fano_guard_pass=fano_guard,
                area_peak_timing_mae_ms=peak,area_peak_reference_mae_ms=reference_peak,area_peak_guard_pass=peak_guard,training_area_psth_rmse_hz=rmse,eligible=eligible))
        eligible=[row for row in candidates if row['eligible']]
        selected=min(eligible,key=lambda row:row['training_area_psth_rmse_hz'])['source_index'] if eligible else reference
        chosen.append(selected);fallback.append(not bool(eligible));rows.extend([dict(row,selected=row['source_index']==selected,area_fallback=not bool(eligible)) for row in candidates])
    return np.asarray(chosen),np.asarray(fallback),rows


def vector_profiles(p,pulses_by_area,mechanism,tau_by_area):
    if len(pulses_by_area)!=2 or len(tau_by_area)!=2:raise ValueError('Two regional inputs required')
    profiles=[rise.input_profiles(p,tuple(tuple(x) for x in pulses_by_area[a]),mechanism,float(tau_by_area[a])) for a in (0,1)]
    for other in profiles[1:]:np.testing.assert_array_equal(profiles[0]['times'],other['times'])
    return dict(times=profiles[0]['times'],**{key:np.column_stack([profile[key] for profile in profiles]) for key in ('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive')})


def simulate(network,p,pulses_by_area,n_trials=24,seed=None,mechanism=combined.MECHANISMS[3],tau_by_area=(0.,0.)):
    """Physical local LIF; membrane freezes START-step w and exact q/h drives."""
    if mechanism.adaptation_tau_s<=0 or mechanism.adaptation_jump_pa<0:raise ValueError('Invalid adaptation parameters')
    lif.validate(p)
    if n_trials<1:raise ValueError('Positive trial count required')
    profile=vector_profiles(p,pulses_by_area,mechanism,tau_by_area)
    nunit=len(network['area']);rng=np.random.default_rng(p.seed if seed is None else seed)
    nsteps=len(profile['times'])-1;weights_exc,weights_inh=lif.active_weights(network,'local_only')
    cross=network['area'][:,None]!=network['area'][None,:]
    if np.any(weights_exc[1:]) or np.any(weights_inh[1:]) or np.any(weights_exc[:,cross]) or np.any(weights_inh[:,cross]):raise ValueError('Exact regional contract requires zero ACTIVE cross-area weights')
    if weights_exc.shape!=(3,nunit,nunit) or weights_inh.shape!=weights_exc.shape:raise ValueError('Invalid conductance dimensions')
    if np.any(weights_exc<0) or np.any(weights_inh<0):raise ValueError('Conductances must be nonnegative')
    if np.any(weights_exc[:,:,network['inhibitory']]) or np.any(weights_inh[:,:,~network['inhibitory']]):raise ValueError('Dale constraint')
    delays=np.rint(np.array([p.local_delay_s,p.feedforward_delay_s,p.feedback_delay_s])/p.dt_s).astype(int)
    ring_size=int(delays.max())+2;emitted=np.zeros((ring_size,n_trials,nunit),bool)
    voltage=np.full((n_trials,nunit),p.initial_voltage_mv);ge=np.zeros_like(voltage);gi=np.zeros_like(voltage);adaptation=np.zeros_like(voltage)
    ref_until=np.full((n_trials,nunit),-1,dtype=int);ref_steps=int(np.ceil(p.refractory_s/p.dt_s-1e-12))
    private=rng.normal(size=voltage.shape);common=rng.normal(size=(n_trials,1))
    rho=np.exp(-p.dt_s/p.noise_tau_s);innovation=np.sqrt(1.-rho**2)
    ge_decay=np.exp(-p.dt_s/p.exc_tau_s);gi_decay=np.exp(-p.dt_s/p.inh_tau_s)
    trial_out=[];unit_out=[];step_out=[];pre_reset=[]
    trace_time=[];trace_v=[];trace_ge=[];trace_gi=[];trace_current=[];trace_visual=[];trace_w=[]
    exc=network['visual_current_exc_pa'];inh=network['visual_current_inh_pa'];is_inh=network['inhibitory']
    for k in range(nsteps):
        for channel,delay in enumerate(delays):
            source=emitted[(k-delay)%ring_size]
            if np.any(weights_exc[channel]):ge+=source@weights_exc[channel].T
            if np.any(weights_inh[channel]):gi+=source@weights_inh[channel].T
        private=rho*private+innovation*rng.normal(size=private.shape)
        common=rho*common+innovation*rng.normal(size=common.shape)
        visual=np.where(is_inh,inh*profile['inh_drive'][k,network['area']],exc*profile['exc_drive'][k,network['area']])
        current=network['baseline_current_pa']+visual+p.noise_sd_pa*private-adaptation
        if k%p.record_every_n==0:
            trace_time.append(profile['times'][k]);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
            trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_w.append(adaptation[0].copy())
        candidate=lif.voltage_step(voltage,ge,gi,current,p);held=k<ref_until;candidate[held]=p.reset_mv
        fired=(candidate>=p.threshold_mv)&~held
        if np.any(fired):
            tr,un=np.nonzero(fired);trial_out.append(tr.astype(np.int32));unit_out.append(un.astype(np.int16));step_out.append(np.full(len(tr),k+1,dtype=np.int32));pre_reset.append(candidate[fired].copy())
        candidate[fired]=p.reset_mv;ref_until[fired]=k+1+ref_steps;voltage=candidate
        emitted[(k+1)%ring_size]=fired;ge*=ge_decay;gi*=gi_decay
        adaptation=combined.adaptation_step(adaptation,fired,p.dt_s,mechanism.adaptation_tau_s,mechanism.adaptation_jump_pa)
        if not(np.all(np.isfinite(voltage)) and np.all(np.isfinite(adaptation))):raise FloatingPointError('Nonfinite physical state')
    trace_time.append(p.end_s);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
    trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_w.append(adaptation[0].copy())
    concatenate=lambda x,dtype:np.concatenate(x).astype(dtype) if x else np.array([],dtype=dtype)
    st=concatenate(step_out,np.int32);take=np.r_[np.arange(0,nsteps,p.record_every_n),nsteps]
    return dict(spike_time_s=p.start_s+st*p.dt_s,spike_step=st,spike_trial=concatenate(trial_out,np.int32),spike_unit=concatenate(unit_out,np.int16),spike_pre_reset_mv=concatenate(pre_reset,float),
        trace_times_s=np.asarray(trace_time),voltage_trace_mv=np.asarray(trace_v,dtype=np.float32),g_exc_trace_ns=np.asarray(trace_ge,dtype=np.float32),g_inh_trace_ns=np.asarray(trace_gi,dtype=np.float32),
        current_trace_pa=np.asarray(trace_current,dtype=np.float32),visual_current_trace_pa=np.asarray(trace_visual,dtype=np.float32),adaptation_trace_pa=np.asarray(trace_w,dtype=np.float32),
        rise_trace=profile['rise'][take].astype(np.float32),q_exc_trace=profile['q_exc'][take].astype(np.float32),q_inh_trace=profile['q_inh'][take].astype(np.float32),recruitment_trace=profile['recruitment'][take].astype(np.float32),
        exc_drive_trace=profile['exc_drive'][take].astype(np.float32),inh_drive_trace=profile['inh_drive'][take].astype(np.float32),
        final_rise=np.asarray(profile['rise'][-1]),final_q_exc=np.asarray(profile['q_exc'][-1]),final_q_inh=np.asarray(profile['q_inh'][-1]),final_recruitment=np.asarray(profile['recruitment'][-1]),final_voltage_mv=voltage,final_g_exc_ns=ge,final_g_inh_ns=gi,final_adaptation_pa=adaptation,
        active_weights_exc_ns=weights_exc,active_weights_inh_ns=weights_inh,n_trials=np.asarray(n_trials),simulation_seed=np.asarray(p.seed if seed is None else seed))




def verify_outer_area(result,saved,source,graph,area_index,area):
    take=area==area_index;prefix=f'mechanism{source}_graph{graph}_'
    newtake=area[result['spike_unit']]==area_index;oldtake=area[saved[prefix+'full_spike_unit']]==area_index
    for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):np.testing.assert_array_equal(result[key][newtake],saved[prefix+'full_'+key][oldtake])
    for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa'):np.testing.assert_array_equal(result[key][:,take],saved[prefix+key][:,take])
    for key in ('rise_trace','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace'):np.testing.assert_array_equal(result[key][:,area_index],saved[prefix+key])
    np.testing.assert_array_equal(result['final_adaptation_pa'][:,take],saved[prefix+'final_adaptation_pa'][:,take])


def process_job(job):
    pair_index,fold,out=job;names=fit.coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    path=phase.OUT/f'{tag}_fold{fold}_local_only_fit.npz';ancestor=json.loads((phase.OUT/'manifest.json').read_text())
    if fit.sha(path)!=ancestor['output_fit_sha256'][path.name]:raise AssertionError('Parent artifact changed')
    output=out/path.name;journal=out/path.name.replace('_fit.npz','_journal.json')
    if output.exists() or journal.exists():
        if not(output.exists() and journal.exists()):raise AssertionError('Partial case preserved; explicit recovery required')
        previous=json.loads(journal.read_text())
        if any(previous[key]!=value for key,value in dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output)).items()):raise AssertionError('Existing case provenance differs')
        print(json.dumps(dict(status='reused_complete_case',pair=pair,fold=fold)),flush=True);return previous['result']
    with np.load(path) as parent:saved={key:parent[key].copy() for key in parent.files}
    parent_record=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
    if parent_record['output_sha256']!=fit.sha(path) or parent_record['script_sha256']!=ancestor['script_sha256'] or parent_record['protocol_sha256']!=ancestor['input_sha256'][str(phase.PROTOCOL)]:raise AssertionError('Parent journal provenance differs')
    sources,fallback,candidate_rows=area_selection(saved,parent_record['result']['candidates'])
    parameters=assemble_parameters(saved['all_mechanism_parameters'],sources);area=saved['area'];sizes=tuple(int((area==a).sum()) for a in (0,1));reference=int(saved['selected_mechanism_index'])
    p=lif.Parameters(**json.loads(saved['parameters_json'].item()));mechanism=combined.Mechanism(**json.loads(saved['mechanism_json'].item())[0]);arrivals=saved['arrival_s'][sources];taus=saved['rise_tau_s'][sources]
    pulses=tuple(latency.pulses_for_arrival(arrival) for arrival in arrivals)
    for arrival in arrivals:latency.verify_arrival(p,arrival,mechanism)
    data=fit.real_data(names);test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    if any(ancestor['mat_sha256'][key]!=value for key,value in data['sources'].items()):raise AssertionError('Recording changed')
    np.testing.assert_array_equal(saved['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(saved['test_rows'],data['source_rows'][test])
    networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in saved['train_graph_seeds']];outer_networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in saved['test_graph_seeds']]
    train_counts=[];train_results=[]
    for graph,(network,seed) in enumerate(zip(networks,saved['training_seeds'])):
        result=simulate(recruitment.current_network(network,parameters),p,pulses,576,int(seed),mechanism,taus);counts=fit.simulated_counts(result,p,len(area))
        for a in (0,1):np.testing.assert_array_equal(counts[:,:,area==a],saved['all_mechanism_train_counts'][sources[a],graph][:,:,area==a])
        train_counts.append(counts);train_results.append(result)
    train_counts=np.asarray(train_counts);train_stats=[fit.dispersion(counts,saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights'],area) for counts in train_counts]
    training=rise.training_statistics(saved['real_train_counts'],train_counts,area,saved['real_train_weights'])
    actual_isi=fit.real_isi(data,test);actual_shape=latency.shape_moments(data['binned_counts'][test],area,data['weights'][test]);target=saved['target_training_shape'];rates_target=saved['target_training_rates']
    actual_moments=np.r_[fit.area_rates(data['binned_counts'][test],area,data['weights'][test])[:2],actual_shape]
    outer=[dict(row,model='global_control',mechanism='global_control') for row in parent_record['result']['outer'] if row['model']=='selected']
    results=[];fine=[];curves=[];fanos=[];cov=[];new_metrics=[]
    for graph,(network,seed) in enumerate(zip(outer_networks,saved['test_seeds'])):
        result=simulate(recruitment.current_network(network,parameters),p,pulses,192,int(seed),mechanism,taus);counts=fit.simulated_counts(result,p,len(area))
        for a in (0,1):
            verify_outer_area(result,saved,int(sources[a]),graph,a,area)
            np.testing.assert_array_equal(fit.simulated_counts(result,p,len(area),.005)[:,:,area==a],saved['all_sim_counts5ms'][sources[a],graph][:,:,area==a])
        metric,_,sim_stats,real_curve,sim_curve=fit.evaluation(data['binned_counts'][test],counts,area,data['condition'][test],data['group'][test],data['weights'][test],saved['sim_conditions'],saved['sim_groups'],saved['sim_weights'],actual_isi,fit.simulated_isi(result,area))
        shape=latency.shape_moments(counts,area);moments=np.r_[fit.area_rates(counts,area)[:2],shape]
        metric['heldout_window_rmse']=float(np.sqrt(np.mean(((moments-actual_moments)/np.maximum(saved['target_training_moments'],5.))**2)))
        metric['heldout_postwindow_rmse']=float(np.sqrt(np.mean(((shape-actual_shape)/np.maximum(target,5.))**2)))
        metric['heldout_legacy_postwindow_rmse']=float(np.sqrt(np.mean(((shape[2:]-actual_shape[2:])/np.maximum(target[2:],5.))**2)))
        metric['heldout_onset_rmse']=float(np.sqrt(np.mean(((shape[:2]-actual_shape[:2])/np.maximum(target[:2],5.))**2)))
        metric['heldout_early_late_contrast_rmse']=float(np.sqrt(np.mean((((shape[2:4]-shape[6:8])-(actual_shape[2:4]-actual_shape[6:8]))/np.maximum(rates_target[2:],5.))**2)))
        context=dict(pair=pair,fold=fold,family='local_only',mechanism='regional',arrival_s=float(np.mean(arrivals)),rise_tau_s=float(np.mean(taus)),conditional_parent=saved['conditional_parent_name'].item(),graph_index=graph,graph_seed=int(saved['test_graph_seeds'][graph]),no_eligible_candidate=bool(np.any(fallback)))
        outer.append(dict(context,model='regional',**metric));outer.append(dict(context,model='selected',**metric));new_metrics.append(metric)
        results.append(result);fine.append(fit.simulated_counts(result,p,len(area),.005));curves.append(sim_curve);fanos.append(sim_stats['fano']);cov.append(sim_stats['covariance'])
    shared=('real_counts5ms','real_conditions','real_groups','real_weights','sim_conditions','sim_groups','sim_weights','real_train_counts','real_train_conditions','real_train_groups','real_train_weights','sim_train_conditions','sim_train_groups','sim_train_weights','real_training_fano','real_test_fano','real_test_covariance','zero_inhibitory_afferent_fraction','train_graph_seeds','test_graph_seeds','training_seeds','test_seeds','train_inhibitory','test_inhibitory','train_weights_exc_ns','train_weights_inh_ns','test_weights_exc_ns','test_weights_inh_ns','train_rows','test_rows','readout_indices','psth_centers_s','target_training_moments','target_training_windows','target_training_shape','target_training_rates','moment_normalizer','shape_normalizer')
    arrays={key:saved[key] for key in shared}
    arrays.update(pair=pair,fold=fold,family='local_only',area=area,unit_labels=data['unit_labels'],mechanism_names=np.array(MODEL_NAMES),mechanism_json=json.dumps([asdict(mechanism)]*2),parameters_json=json.dumps(asdict(p),sort_keys=True),model_parameters_json=np.array([json.dumps(asdict(p),sort_keys=True)]*2),
        parameter_names=np.array(recruitment.PARAMETER_NAMES),parameter_bounds=recruitment.BOUNDS,all_mechanism_parameters=np.stack([saved['all_mechanism_parameters'][reference],parameters]),selected_mechanism='regional',selected_mechanism_index=1,
        regional_source_indices=sources,regional_source_names=saved['mechanism_names'][sources],regional_arrival_s=arrivals,regional_rise_tau_s=taus,regional_parameters=parameters,
        regional_source_parameters=saved['all_mechanism_parameters'][sources],global_control_source_index=reference,global_control_source_name=saved['mechanism_names'][reference],global_control_parameters=saved['all_mechanism_parameters'][reference],
        area_fallback=fallback,no_eligible_candidate=bool(np.any(fallback)),global_control_no_eligible_candidate=saved['no_eligible_candidate'],frozen_noise=saved['frozen_noise'],model_noise_gain=np.repeat(saved['model_noise_gain'][0],2),model_noise_sd_pa=np.repeat(p.noise_sd_pa,2),
        model_arrival_s=np.stack([np.repeat(saved['arrival_s'][reference],2),arrivals]),model_rise_tau_s=np.stack([np.repeat(saved['rise_tau_s'][reference],2),taus]),pulses_by_area_json=json.dumps(pulses),
        all_sim_counts5ms=np.stack([saved['sim_counts5ms'],np.asarray(fine)]),sim_counts5ms=np.asarray(fine),parent_counts5ms=saved['sim_counts5ms'],
        all_mechanism_train_counts=np.stack([saved['all_mechanism_train_counts'][reference],train_counts]),regional_train_counts=train_counts,regional_training_psth_rmse_hz=training['psth_rmse_hz'],regional_training_peak_timing_mae_ms=training['peak_timing_mae_ms'],
        regional_training_area_psth_hz=training['sim_area_psth_hz'],real_training_area_psth_hz=training['real_area_psth_hz'],regional_training_fano=np.array([value['fano'] for value in train_stats]),regional_training_covariance=np.array([value['covariance'] for value in train_stats]),
        all_sim_test_fano=np.stack([saved['all_sim_test_fano'][reference],np.array(fanos)]),all_sim_test_covariance=np.stack([saved['all_sim_test_covariance'][reference],np.array(cov)]),
        real_area_psth_hz=real_curve,all_sim_area_psth_hz=np.stack([saved['sim_area_psth_hz'],np.asarray(curves)]),sim_area_psth_hz=np.asarray(curves),
        source_mechanism_names=saved['mechanism_names'],source_arrival_s=saved['arrival_s'],source_rise_tau_s=saved['rise_tau_s'],source_all_parameters=saved['all_mechanism_parameters'],
        area_candidate_statistics_json=json.dumps(candidate_rows,sort_keys=True),parent_phase_rise_fit_sha256=fit.sha(path),mat_sources_json=json.dumps(data['sources'],sort_keys=True),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
        TRAIN_counts_exact_source_area=True,OUTER_full_events_states_exact_source_area=True)
    for graph in range(2):
        prefix=f'mechanism{reference}_graph{graph}_'
        for key in saved:
            if key.startswith(prefix):arrays['mechanism0_graph'+str(graph)+'_'+key[len(prefix):]]=saved[key]
    for split,split_results in (('train',train_results),('outer',results)):
        for graph,result in enumerate(split_results):
            prefix=f'regional_{split}_graph{graph}_'
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv','trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace','adaptation_trace_pa','final_adaptation_pa','rise_trace','final_rise','final_q_exc','final_q_inh','final_recruitment'):arrays[prefix+key]=result[key]
            if split=='outer':
                keep=(result['spike_time_s']>=-.25)&(result['spike_time_s']<.5)
                for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):arrays[f'mechanism1_graph{graph}_{key}']=result[key][keep];arrays[f'mechanism1_graph{graph}_full_{key}']=result[key]
                for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace','adaptation_trace_pa','final_adaptation_pa','rise_trace','final_rise','final_q_exc','final_q_inh','final_recruitment'):arrays[f'mechanism1_graph{graph}_{key}']=result[key]
    profile=vector_profiles(p,pulses,mechanism,taus);arrays['input_times_s']=profile['times']
    for key in ('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive'):arrays[f'regional_input_{key}']=profile[key]
    arrays['regional_input_integrals_s']=np.stack([profile[key][:-1].sum(0)*p.dt_s for key in ('stimulus','rise','exc_drive','inh_drive')],axis=1)
    np.savez_compressed(output,**arrays)
    choice=dict(pair=pair,fold=fold,family='local_only',selected_mechanism='regional',cip_source=phase.MODEL_NAMES[sources[0]],v3a_source=phase.MODEL_NAMES[sources[1]],cip_arrival_s=float(arrivals[0]),v3a_arrival_s=float(arrivals[1]),cip_rise_tau_s=float(taus[0]),v3a_rise_tau_s=float(taus[1]),area_fallback=bool(np.any(fallback)),global_control_source=phase.MODEL_NAMES[reference],regional_training_psth_rmse_hz=training['psth_rmse_hz'],regional_training_peak_timing_mae_ms=training['peak_timing_mae_ms'])
    result=dict(candidates=[dict(pair=pair,fold=fold,**row) for row in candidate_rows],outer=outer,choice=choice,sources=data['sources'])
    journal.write_text(json.dumps(dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output),result=result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(choice),flush=True);return result


def checks():
    parameters=np.arange(30.).reshape(5,6)
    np.testing.assert_array_equal(assemble_parameters(parameters,[1,3]),[6,19,8,21,10,23])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();checks()
    paths=[Path(__file__),Path(phase.__file__),Path(rise.__file__),Path(latency.__file__),Path(noise.__file__),Path(combined.__file__),Path(closure.__file__),Path(recruitment.__file__),Path(lif.__file__),Path(fit.__file__),PROTOCOL,phase.OUT/'manifest.json']
    paths += [phase.OUT/f'{"_".join(names)}_fold{fold}_local_only_fit.npz' for names in fit.coarse.PAIRS for fold in range(4)]
    paths += [phase.OUT/f'{"_".join(names)}_fold{fold}_local_only_journal.json' for names in fit.coarse.PAIRS for fold in range(4)]
    hashes={str(path):fit.sha(path) for path in paths};ancestor=json.loads((phase.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(phase.__file__):raise AssertionError('Phase source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Ancestor dependency changed')
    for filename,digest in ancestor['output_fit_sha256'].items():
        if hashes[str(phase.OUT/filename)]!=digest:raise AssertionError('Phase artifact changed')
    args.output_dir.mkdir(parents=True,exist_ok=True);provenance=dict(script_sha256=fit.sha(__file__),input_sha256=hashes)
    provenance_path=args.output_dir/'execution_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text())!=provenance:raise AssertionError('Existing execution provenance differs')
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    jobs=[(pair,fold,args.output_dir) for pair in range(4) for fold in range(4)];started=time.perf_counter()
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,6)) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[row for result in results for row in result['candidates']];outer=[row for result in results for row in result['outer']];choices=[result['choice'] for result in results]
    fit.write(args.output_dir/'area_training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    excluded={'pair','fold','family','mechanism','model','conditional_parent','graph_index','graph_seed','no_eligible_candidate'};keys=[key for key in outer[0] if key not in excluded];summary=[]
    for pair in [*('/'.join(names) for names in fit.coarse.PAIRS),'all']:
        for model in [*MODEL_NAMES,'selected']:
            rows=[row for row in outer if (pair=='all' or row['pair']==pair) and row['model']==model]
            summary.append(dict(pair=pair,model=model,no_eligible_fit_fraction=float(np.mean([row['no_eligible_candidate'] for row in rows])),**{key:float(np.mean([row[key] for row in rows])) for key in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for path in paths:
        if hashes[str(path)]!=fit.sha(path):raise AssertionError('Frozen source/protocol/ancestor changed')
    outputs={path.name:fit.sha(path) for path in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=outputs,mat_sha256={key:value for result in results for key,value in result['sources'].items()},model_names=MODEL_NAMES,
        physical='FULLlocal-onlyvectorinputLIFthresholdsimulation,sameN/OUdrawshape/order/seeds/synapses/types/weights/refractory/generatedw. Eachareaown5sourceprofileandthreecurrents,r/qE/qI/h states(time,area). ACTIVEcrossweightsallchannels/areaoffblockmustzero;potentialgraphmetadataunchanged. Nooutputstitch/filter/realspikeinput.',
        selection='NEWareaTRAINmodelselectionfrom5sources independently(25implicitcombinations). RequireoriginalsourceGLOBALbase_eligible,ownbaseline/postrateclosure/max(1Hz,.1target),allownSIMFanofinite;areaW1<=CURRENTparentGLOBALWINNERsameareaW1+max(.2,.25reference),areaTRAINpeakMAE<=sameareaPARENTGLOBALWINNER. TheseareNEWlocalrefs,nottheoldglobalrectguard. EligibleminownTRAINfullcurveRMSE(meanpergraph);tie5sourceorder;nonefallbackparentglobalindexandflag. Noamplituderefit.',
        composition='Assembles[baseC,V,EvisC,V,IvisC,V]fromownareasourcefits. Runs2TRAINgraphs×576and2OUTERgraphs×192per16=64newnetworks. ProductionTRAINcountsbitexactcachedsourceareacounts;productionOUTERfullburnevents/prethreshold/V/ge/gi/current/visual/w/r/q/h/areaCOUNTSbitexactcachedsource. TRAINsourcefullrawnotavailablethereforenoproductionTRAINeventreplayclaim;smallpurefixturetestprovesfull-eventdecomposition.',
        controls='global_control iscachedparentfivepoolPRIMARYglobalwinner,allscienceunchanged. regionalisnewphysicaloutput;selectedaliasregional,notnewdraw. globalcontrolsourceindexandregional2sourcechoices/arrival/tau/parameters/guardtable/fallbacksaved;candidatearea_training_candidates.csv160rows.',
        evaluation='Same4pairs×4folds/readout9/6,10/13,8/13,7/10/real30kHzclock/weights/design;allunitsreadout. PergraphglobalPSTH/Fano/cov/ISI andregionalcurves. Metricsrecomputedfromnewfullnetworkspikes,crosscovnotstitched. Model-arrival/rise metadata2×2 permodel/area,notoneglobalvalue. SourceareaTRAINcurveimprovementdoesnotguaranteeglobalOUTERimprovement.',
        caveats='AddsinputheterogeneityandTRAINselectioncapacity25vs5thoughnoextraamplitudefits. ExactdecompositionisONLYthisuncoupledphysicalmodelcontract,notproofofrealbrainuncoupling. Foldspreviouslyexplored,norealconnectivity/receptor/latencyidentification.',
        elapsed_seconds=time.perf_counter()-started,rows=dict(area_candidates=len(candidates),outer=len(outer),choices=len(choices),fits=len(outputs)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',fits=len(outputs))),flush=True)


if __name__=='__main__':main()
