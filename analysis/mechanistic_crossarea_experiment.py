"""Matched population-projection/hidden-relay spiking-network experiment.

Every recording pair is modeled separately. Hidden model projection cells drive
cross-area routes; no edge identifies two real recorded neurons as connected.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_lif_crossarea as engine
import mechanistic_crossarea_timing as timing
regional=engine.regional
phase=regional.phase
rise=regional.rise
latency=regional.latency
fit=regional.fit
lif=regional.lif
OUT=lif.ROOT/'results/simulation_network/mechanistic_crossarea'
PROTOCOL=lif.ROOT/'simulation_network/mechanistic_crossarea_protocol_zh.md'
LITERATURE=lif.ROOT/'simulation_network/mechanistic_crossarea_literature_zh.md'
CANDIDATES=(('local',0.),)+tuple((family,float(strength)) for family in engine.FAMILIES[1:] for strength in engine.STRENGTHS_NS)
CALIBRATION_TRIALS=96
TRAIN_TRIALS=576
OUTER_TRIALS=192
CALIBRATION_SEED_OFFSET=83000001


def candidate_name(family,strength):
    return family if family=='local' else f'{family}_s{strength:g}'


MODEL_NAMES=tuple(candidate_name(*candidate) for candidate in CANDIDATES)


def observed_counts(result,network,p,bin_s=.01):
    return fit.simulated_counts(engine.observed_result(result,network),p,network['n_observed'],bin_s)


def visual_gain_geometry(parent_currents,network,p,pulses,mechanism,taus):
    """Fixed mean pA/area at gain1, based on actual observed E/I composition."""
    profile=regional.vector_profiles(p,pulses,mechanism,taus);take=(profile['times'][:-1]>=0)&(profile['times'][:-1]<.5)
    means={key:profile[key][:-1][take].sum(0)*p.dt_s/.5 for key in ('exc_drive','inh_drive')}
    nobs=network['n_observed'];area=network['observed_area'];inhibitory=network['inhibitory'][:nobs];budget=[];maximum=[]
    for a in (0,1):
        fraction=float(inhibitory[area==a].mean())
        budget.append((1.-fraction)*parent_currents[2+a]*means['exc_drive'][a]+fraction*parent_currents[4+a]*means['inh_drive'][a])
        maximum.append(max(parent_currents[2+a],parent_currents[4+a]))
    return np.asarray(budget),np.asarray(maximum)


def gain_correction(baseline,gains,parent_currents,target,measured,p,mean_budget,max_amplitude):
    """Two fixed bounded analytic f-I corrections; no line-search/retry."""
    baseline=np.asarray(baseline,float);gains=np.asarray(gains,float)
    delta_base=np.clip(.8*(fit.rate_to_current(target[:2],p)-fit.rate_to_current(measured[:2],p)),-50.,50.)
    new_base=np.clip(baseline+delta_base,0.,500.);actual_base=new_base-baseline
    desired_visual=.8*(fit.rate_to_current(target[2:],p)-fit.rate_to_current(measured[2:],p))-actual_base
    identified=(mean_budget>1e-12)&(max_amplitude>0.)
    delta_gain=np.divide(desired_visual,mean_budget,out=np.zeros(2),where=identified)
    gain_step=np.divide(100.,max_amplitude,out=np.zeros(2),where=max_amplitude>0.)
    delta_gain=np.clip(delta_gain,-gain_step,gain_step)
    upper=np.divide(700.,max_amplitude,out=np.zeros(2),where=max_amplitude>0.)
    new_gain=np.where(identified,np.clip(gains+delta_gain,0.,upper),gains)
    return new_base,new_gain,dict(actual_baseline_delta_pa=actual_base,desired_visual_mean_delta_pa=desired_visual,
        actual_gain_delta=new_gain-gains,visual_gain_identified=identified)


def currents_from_gains(parent_currents,baseline,gains):
    return np.r_[baseline,np.asarray(parent_currents[2:4])*gains,np.asarray(parent_currents[4:6])*gains]


def calibrate_currents(networks,p,parent_currents,target,training_seeds,pulses,mechanism,taus,family,strength):
    """All15: two paired96-trial evaluations/corrections, final576 evaluation."""
    baseline=np.asarray(parent_currents[:2]).copy();gains=np.ones(2);history=[];calibration_seeds=np.asarray(training_seeds)+CALIBRATION_SEED_OFFSET
    geometry=[visual_gain_geometry(parent_currents,network,p,pulses,mechanism,taus) for network in networks]
    mean_budget=np.mean([value[0] for value in geometry],axis=0);max_amplitude=geometry[0][1]
    for iteration,n_trials in enumerate((CALIBRATION_TRIALS,CALIBRATION_TRIALS,TRAIN_TRIALS)):
        currents=currents_from_gains(parent_currents,baseline,gains);rates=[];results=[];counts=[]
        seeds=training_seeds if iteration==2 else calibration_seeds
        for network,seed in zip(networks,seeds):
            configured=engine.configure(network,currents,family,strength)
            result=engine.simulate(configured,p,pulses,n_trials,int(seed),mechanism,taus)
            measured=observed_counts(result,configured,p);rates.append(fit.area_rates(measured,configured['observed_area']));results.append(result);counts.append(measured)
        averaged=np.mean(rates,axis=0)
        row=dict(iteration=iteration,n_trials=n_trials,parameters=currents.copy(),baseline=baseline.copy(),gains=gains.copy(),rates=np.asarray(rates),seeds=np.asarray(seeds).copy())
        if iteration<2:
            baseline,gains,change=gain_correction(baseline,gains,parent_currents,target,averaged,p,mean_budget,max_amplitude);row.update(change)
        history.append(row)
    return currents,np.asarray(counts),results,dict(parameters=np.array([row['parameters'] for row in history]),baseline=np.array([row['baseline'] for row in history]),gains=np.array([row['gains'] for row in history]),rates=np.array([row['rates'] for row in history]),seeds=np.array([row['seeds'] for row in history]),
        n_trials=np.array([row['n_trials'] for row in history]),mean_visual_budget_pa=mean_budget,max_parent_visual_amplitude_pa=max_amplitude,
        actual_baseline_delta_pa=np.array([row['actual_baseline_delta_pa'] for row in history[:2]]),desired_visual_mean_delta_pa=np.array([row['desired_visual_mean_delta_pa'] for row in history[:2]]),actual_gain_delta=np.array([row['actual_gain_delta'] for row in history[:2]]),visual_gain_identified=np.array([row['visual_gain_identified'] for row in history[:2]]))


def select_candidates(rows):
    """Matched-newlocal guards; tau5ms signed timing TRAIN score is primary."""
    reference=rows[0]['training_fano_distance'];limit=reference+max(.2,.25*reference)
    for row in rows:
        row['fano_guard_pass']=bool(row['training_fano_distance']<=limit)
        row['eligible']=bool(row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass'])
    def choose(values):
        valid=[row for row in values if row['eligible']]
        if valid:return min(valid,key=lambda row:row['training_timing_score']),False
        return min(values,key=lambda row:(row['max_rate_violation'],row['mean_relative_rate_error'],row['training_timing_score'])),True
    winners={}
    for family in engine.FAMILIES:
        winner,failed=choose([row for row in rows if row['family']==family])
        winners[family]=dict(index=rows.index(winner),candidate=winner['candidate'],no_eligible_candidate=failed)
    winner,failed=choose(rows)
    return rows.index(winner),failed,winners


def simulated_isi(result,area):
    """Same strict physical ISI thresholds as fit.simulated_isi, grouped once."""
    take=(result['spike_time_s']>=0)&(result['spike_time_s']<.5)
    times=result['spike_time_s'][take];units=result['spike_unit'][take]
    labels=result['spike_trial'][take]*len(area)+units
    order=np.argsort(labels,kind='stable');labels=labels[order];times=times[order];units=units[order]
    same=labels[1:]==labels[:-1];gaps=np.diff(times)[same];a=np.asarray(area)[units[1:][same]]
    denominators=np.array([(a==j).sum() for j in (0,1)],float)
    numerators=np.array([[(gaps[a==j]<value-1e-12).sum() for value in (.001,.002,.005,.010,.020)] for j in (0,1)],float)
    return numerators,denominators


def restore_result(archive,p,prefix):
    """Reconstruct actual END times from the persisted integer integration step."""
    answer={key[len(prefix):]:archive[key] for key in archive if key.startswith(prefix)}
    answer['spike_time_s']=p.start_s+answer['spike_step']*p.dt_s
    return answer


def pack_result(arrays,prefix,result):
    for key,value in result.items():
        if key!='spike_time_s':arrays[prefix+key]=value


def pack_network(arrays,prefix,network):
    for key in ('area','observed_area','inhibitory','readout_indices','observed_counts','hidden_pool_indices','hidden_currents','labels','graph_seed',
                'weights_exc_ns','weights_inh_ns','active_weights_exc_ns','active_weights_inh_ns','channel_delays_s','channel_names',
                'baseline_current_pa','visual_current_exc_pa','visual_current_inh_pa','observed_currents'):
        arrays[prefix+key]=network[key]


def hidden_diagnostics(result,network,p):
    post=(result['spike_time_s']>=0)&(result['spike_time_s']<.5)
    by_unit=np.bincount(result['spike_unit'][post],minlength=len(network['area']))/(int(result['n_trials'])*.5)
    pools=network['hidden_pool_indices']
    return dict(pool_rate_hz=by_unit[pools].mean(1),pool_e_rate_hz=by_unit[pools[:,:3]].mean(1),
                pool_i_rate_hz=by_unit[pools[:,3]],delivered_conductance_ns=result['delivered_conductance_ns'])


def read_case(pair_index,fold):
    names=fit.coarse.PAIRS[pair_index];tag='_'.join(names);path=regional.OUT/f'{tag}_fold{fold}_local_only_fit.npz'
    ancestor=json.loads((regional.OUT/'manifest.json').read_text());journal_path=path.with_name(path.name.replace('_fit.npz','_journal.json'))
    if fit.sha(path)!=ancestor['output_fit_sha256'][path.name]:raise AssertionError('Frozen regional artifact changed')
    record=json.loads(journal_path.read_text())
    if record['output_sha256']!=fit.sha(path) or record['script_sha256']!=ancestor['script_sha256'] or record['protocol_sha256']!=ancestor['input_sha256'][str(regional.PROTOCOL)]:raise AssertionError('Frozen regional journal changed')
    with np.load(path) as z:saved={key:z[key].copy() for key in z.files}
    p=lif.Parameters(**json.loads(saved['parameters_json'].item()))
    mechanism=engine.combined.Mechanism(**json.loads(saved['mechanism_json'].item())[1])
    pulses=tuple(latency.pulses_for_arrival(arrival) for arrival in saved['regional_arrival_s'])
    return names,tag,path,saved,record,p,mechanism,pulses


def networks_from_case(saved,p,seeds):
    sizes=tuple(int((saved['area']==a).sum()) for a in (0,1))
    return [engine.build_network(lif.build_network(*sizes,p,seed=int(seed)),p,hidden_currents=saved['regional_parameters']) for seed in seeds]


def provenance_record(path):
    return dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),engine_sha256=fit.sha(engine.__file__),
                timing_sha256=fit.sha(timing.__file__),parent_sha256=fit.sha(path))


def zero_preflight_job(job):
    pair_index,fold,out=job;names,tag,path,saved,record,p,mechanism,pulses=read_case(pair_index,fold)
    destination=out/'zero_preflight'/f'{tag}_fold{fold}.json';expected=provenance_record(path)
    if destination.exists():
        previous=json.loads(destination.read_text())
        if previous['provenance']!=expected or not previous['pass']:raise AssertionError('Zero-preflight journal differs')
        return previous
    networks=networks_from_case(saved,p,saved['test_graph_seeds']);rows=[]
    event_keys=('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv')
    trace_keys=('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa',
                'rise_trace','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace','final_adaptation_pa')
    for graph,(network,seed) in enumerate(zip(networks,saved['test_seeds'])):
        configured=engine.configure(network,saved['regional_parameters'],'local',0.)
        result=engine.simulate(configured,p,pulses,OUTER_TRIALS,int(seed),mechanism,saved['regional_rise_tau_s'])
        observed=engine.observed_result(result,configured);prefix=f'regional_outer_graph{graph}_'
        for key in (*event_keys,*trace_keys):np.testing.assert_array_equal(observed[key],saved[prefix+key])
        np.testing.assert_array_equal(observed_counts(result,configured,p,.005),saved['sim_counts5ms'][graph])
        rows.append(dict(graph_index=graph,graph_seed=int(saved['test_graph_seeds'][graph]),seed=int(seed),n_trials=OUTER_TRIALS,
                         observed_events=len(observed['spike_step']),full_events=len(result['spike_step']),events_states_counts_exact=True))
    result=dict(pair='/'.join(names),fold=fold,provenance=expected,pass_=True,graphs=rows)
    result['pass']=result.pop('pass_');destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='zero_output_exact',pair='/'.join(names),fold=fold)),flush=True)
    return result


def timing_score(reference,result,network,conditions,groups,weights):
    measures=timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],
        int(result['n_trials']),network['area'],network['readout_indices'],expected_observed_counts=tuple(network['observed_counts']))
    return float(timing.score_mean_embedding(reference,measures,conditions,groups,weights)['score'])


def candidate_job(index,context):
    """One atomic candidate checkpoint; final TRAIN and OUTER are full LIF runs."""
    (names,tag,fold,out,path,saved,p,mechanism,pulses,data,train,test,networks,outer_networks,target,reference)=context
    family,strength=CANDIDATES[index];name=MODEL_NAMES[index]
    raw_name=f'{tag}_fold{fold}_{name}_raw.npz';destination=out/'raw'/raw_name
    journal=out/'raw'/raw_name.replace('_raw.npz','_journal.json');expected=provenance_record(path)
    if destination.exists() or journal.exists():
        if not(destination.exists() and journal.exists()):raise AssertionError('Incomplete candidate preserved; explicit recovery required')
        previous=json.loads(journal.read_text())
        if previous['provenance']!=expected or previous['output_sha256']!=fit.sha(destination):raise AssertionError('Candidate checkpoint provenance differs')
        return previous['result']
    currents,counts,train_results,history=calibrate_currents(networks,p,saved['regional_parameters'],target['rates'],saved['training_seeds'],
        pulses,mechanism,saved['regional_rise_tau_s'],family,strength)
    area=saved['area'];sizes=tuple(int((area==a).sum()) for a in (0,1));stats=[];scores=[];train_curves=[];train_hidden=[]
    arrays=dict(pair='/'.join(names),fold=fold,candidate_index=index,candidate_name=name,family=family,strength_ns=strength,
        parameters_json=json.dumps(asdict(p),sort_keys=True),mechanism_json=json.dumps(asdict(mechanism),sort_keys=True),
        observed_currents=currents,hidden_currents=saved['regional_parameters'],area=area,n_observed=len(area),
        arrival_s=saved['regional_arrival_s'],rise_tau_s=saved['regional_rise_tau_s'],pulses_by_area_json=json.dumps(pulses),
        clock_description='spike_time_s=start_s+spike_step*dt_s; generated threshold crossing at END of integration step',
        parent_regional_sha256=fit.sha(path),source_sha256=fit.sha(__file__),engine_sha256=fit.sha(engine.__file__))
    arrays.update({'calibration_'+key:value for key,value in history.items()})
    for graph,(network,result,generated) in enumerate(zip(networks,train_results,counts)):
        configured=engine.configure(network,currents,family,strength)
        stats.append(fit.dispersion(generated,saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights'],area))
        scores.append(timing_score(reference,result,configured,saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights']))
        train_curves.append(fit.area_curves(generated,area,saved['sim_train_weights']))
        train_hidden.append(hidden_diagnostics(result,configured,p))
        pack_result(arrays,f'train_graph{graph}_',result);pack_network(arrays,f'train_graph{graph}_network_',configured)
    rates=history['rates'][-1].mean(0);error=abs(rates-target['rates']);band=regional.closure.rate_band(target['rates'])
    row=dict(pair='/'.join(names),fold=fold,candidate_index=index,candidate=name,family=family,strength_ns=strength,
        rate_closure_pass=bool(np.all(error<=band)),fano_valid=bool(all(np.isfinite(value['fano']).all() for value in stats)),
        training_fano_distance=float(np.mean([fit.fano_distance(target['dispersion'],value,area) for value in stats])),
        training_timing_score=float(np.mean(scores)),training_timing_graph0=scores[0],training_timing_graph1=scores[1],
        max_rate_violation=float(np.maximum(error/band-1.,0.).max()),mean_relative_rate_error=float(np.mean(error/np.maximum(target['rates'],1.))),
        max_absolute_rate_error_hz=float(error.max()))
    for i,label in enumerate(('cip_baseline','v3a_baseline','cip_post','v3a_post')):
        row['training_'+label+'_rate_hz']=float(rates[i]);row['target_'+label+'_rate_hz']=float(target['rates'][i])
    actual_isi=fit.real_isi(data,test);outer=[];fine=[];curves=[];fanos=[];covariances=[];outer_hidden=[]
    for graph,(network,seed) in enumerate(zip(outer_networks,saved['test_seeds'])):
        configured=engine.configure(network,currents,family,strength)
        result=engine.simulate(configured,p,pulses,OUTER_TRIALS,int(seed),mechanism,saved['regional_rise_tau_s'])
        observed=engine.observed_result(result,configured);generated=fit.simulated_counts(observed,p,len(area))
        metric,_,sim_stats,real_curve,sim_curve=fit.evaluation(data['binned_counts'][test],generated,area,
            data['condition'][test],data['group'][test],data['weights'][test],saved['sim_conditions'],saved['sim_groups'],saved['sim_weights'],
            actual_isi,simulated_isi(observed,area))
        outer.append(dict(pair='/'.join(names),fold=fold,candidate_index=index,candidate=name,family=family,strength_ns=strength,
            model=name,graph_index=graph,graph_seed=int(saved['test_graph_seeds'][graph]),**metric))
        fine.append(fit.simulated_counts(observed,p,len(area),.005));curves.append(sim_curve);fanos.append(sim_stats['fano']);covariances.append(sim_stats['covariance'])
        outer_hidden.append(hidden_diagnostics(result,configured,p))
        pack_result(arrays,f'outer_graph{graph}_',result);pack_network(arrays,f'outer_graph{graph}_network_',configured)
    arrays.update(train_counts10ms=counts,outer_counts5ms=np.asarray(fine),training_rates=history['rates'][-1],training_timing_scores=np.asarray(scores),
        training_area_psth_hz=np.asarray(train_curves),training_fano=np.array([value['fano'] for value in stats]),
        training_covariance=np.array([value['covariance'] for value in stats]),outer_area_psth_hz=np.asarray(curves),outer_fano=np.asarray(fanos),outer_covariance=np.asarray(covariances),
        real_area_psth_hz=real_curve,training_statistics_json=json.dumps(row,sort_keys=True),outer_metrics_json=json.dumps(outer,sort_keys=True))
    for split,values in (('training',train_hidden),('outer',outer_hidden)):
        for key in values[0]:arrays[split+'_'+key]=np.asarray([value[key] for value in values])
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_name(destination.stem+'_incomplete.npz')
    if temporary.exists():temporary.rename(temporary.with_name(temporary.stem+f'_preserved_{time.time_ns()}.npz'))
    np.savez_compressed(temporary,**arrays);temporary.rename(destination)
    result=dict(training=row,outer=outer,archive_path=str(destination),archive_sha256=fit.sha(destination))
    journal.write_text(json.dumps(dict(provenance=expected,output_sha256=result['archive_sha256'],result=result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='candidate_complete',pair='/'.join(names),fold=fold,candidate=name,training_timing_score=row['training_timing_score'],rate_closure_pass=row['rate_closure_pass'])),flush=True)
    return result


def process_job(job):
    pair_index,fold,out=job;names,tag,path,saved,parent_record,p,mechanism,pulses=read_case(pair_index,fold)
    destination=out/f'{tag}_fold{fold}_fit.npz';journal=out/f'{tag}_fold{fold}_journal.json';expected=provenance_record(path)
    if destination.exists() or journal.exists():
        if not(destination.exists() and journal.exists()):raise AssertionError('Incomplete case preserved; explicit recovery required')
        previous=json.loads(journal.read_text())
        if previous['provenance']!=expected or previous['output_sha256']!=fit.sha(destination):raise AssertionError('Existing case provenance differs')
        for raw,digest in previous['archive_sha256'].items():
            if fit.sha(raw)!=digest:raise AssertionError('Existing candidate archive changed')
        print(json.dumps(dict(status='reused_complete_case',pair='/'.join(names),fold=fold)),flush=True);return previous['result']
    data=fit.real_data(names);test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    ancestor=json.loads((regional.OUT/'manifest.json').read_text())
    if any(ancestor['mat_sha256'][key]!=value for key,value in data['sources'].items()):raise AssertionError('Recording changed')
    np.testing.assert_array_equal(saved['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(saved['test_rows'],data['source_rows'][test])
    target=fit.target_statistics(data,train);np.testing.assert_array_equal(target['rates'],saved['target_training_rates'])
    raw=timing.real_population_events(names,design=data);real_train=timing.subset_recordings(raw,train)
    reference=timing.prepare_reference(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],taus_s=[.005],required_conditions=np.arange(96))
    networks=networks_from_case(saved,p,saved['train_graph_seeds']);outer_networks=networks_from_case(saved,p,saved['test_graph_seeds'])
    context=(names,tag,fold,out,path,saved,p,mechanism,pulses,data,train,test,networks,outer_networks,target,reference)
    candidates=[candidate_job(index,context) for index in range(len(CANDIDATES))]
    rows=[value['training'].copy() for value in candidates];selected,failed,family_winners=select_candidates(rows)
    family_indices=np.array([family_winners[family]['index'] for family in engine.FAMILIES]);family_failed=np.array([family_winners[family]['no_eligible_candidate'] for family in engine.FAMILIES])
    outer=[]
    for index,value in enumerate(candidates):
        for row in value['outer']:
            outer.append(dict(row,no_eligible_candidate=not rows[index]['eligible']))
    for row in candidates[selected]['outer']:outer.append(dict(row,model='selected',no_eligible_candidate=failed))
    for family,index,invalid in zip(engine.FAMILIES,family_indices,family_failed):
        for row in candidates[index]['outer']:outer.append(dict(row,model='family_'+family,no_eligible_candidate=bool(invalid)))
    historical=[dict(row,model='historical_regional',candidate='historical_regional',candidate_index=-1,family='historical_regional',strength_ns=0.) for row in parent_record['result']['outer'] if row['model']=='selected']
    outer.extend(historical)
    shared=('real_counts5ms','real_conditions','real_groups','real_weights','sim_conditions','sim_groups','sim_weights','real_train_counts','real_train_conditions','real_train_groups','real_train_weights',
        'sim_train_conditions','sim_train_groups','sim_train_weights','real_training_fano','real_test_fano','real_test_covariance','train_graph_seeds','test_graph_seeds','training_seeds','test_seeds',
        'train_rows','test_rows','psth_centers_s','target_training_moments','target_training_windows','target_training_shape','target_training_rates')
    arrays={key:saved[key] for key in shared};area=saved['area']
    arrays.update(pair='/'.join(names),fold=fold,area=area,unit_labels=data['unit_labels'],candidate_names=np.asarray(MODEL_NAMES),candidate_families=np.array([value[0] for value in CANDIDATES]),
        candidate_strength_ns=np.array([value[1] for value in CANDIDATES]),family_names=np.asarray(engine.FAMILIES),family_selected_indices=family_indices,family_winner_indices=family_indices,
        family_no_eligible_candidate=family_failed,selected_candidate_index=selected,selected_candidate=MODEL_NAMES[selected],selected_mechanism_index=selected,selected_mechanism=MODEL_NAMES[selected],
        no_eligible_candidate=failed,candidate_eligible=np.array([row['eligible'] for row in rows]),candidate_rate_closure_pass=np.array([row['rate_closure_pass'] for row in rows]),
        candidate_fano_valid=np.array([row['fano_valid'] for row in rows]),candidate_fano_guard_pass=np.array([row['fano_guard_pass'] for row in rows]),
        candidate_training_timing_score=np.array([row['training_timing_score'] for row in rows]),candidate_training_fano_distance=np.array([row['training_fano_distance'] for row in rows]),
        parent_counts5ms=saved['sim_counts5ms'],historical_regional_counts5ms=saved['sim_counts5ms'],parent_regional_parameters=saved['regional_parameters'],
        regional_source_indices=saved['regional_source_indices'],regional_source_names=saved['regional_source_names'],arrival_s=saved['regional_arrival_s'],rise_tau_s=saved['regional_rise_tau_s'],
        parameters_json=json.dumps(asdict(p),sort_keys=True),mechanism_json=json.dumps(asdict(mechanism),sort_keys=True),pulses_by_area_json=json.dumps(pulses),
        readout_indices=np.arange(len(area)),n_observed=len(area),n_hidden=20,hidden_pool_names=np.array(engine.POOL_NAMES),channel_names=np.array(engine.CHANNEL_NAMES),channel_delays_s=engine.DELAYS_S,
        archive_paths=np.array([value['archive_path'] for value in candidates]),archive_sha256=np.array([value['archive_sha256'] for value in candidates]),
        parent_regional_fit_sha256=fit.sha(path),mat_sources_json=json.dumps(data['sources'],sort_keys=True),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
        selection_statistics_json=json.dumps(rows,sort_keys=True),family_selection_json=json.dumps(family_winners,sort_keys=True),zero_output_exact=True)
    mapping=dict(all_parameters='observed_currents',all_train_counts='train_counts10ms',all_sim_counts5ms='outer_counts5ms',all_training_rates='training_rates',
        all_training_timing_scores='training_timing_scores',all_training_area_psth_hz='training_area_psth_hz',all_training_fano='training_fano',all_training_covariance='training_covariance',
        all_sim_area_psth_hz='outer_area_psth_hz',all_sim_test_fano='outer_fano',all_sim_test_covariance='outer_covariance',all_training_pool_rate_hz='training_pool_rate_hz',all_outer_pool_rate_hz='outer_pool_rate_hz',
        all_training_delivered_conductance_ns='training_delivered_conductance_ns',all_outer_delivered_conductance_ns='outer_delivered_conductance_ns')
    collected={key:[] for key in mapping}
    for candidate in candidates:
        with np.load(candidate['archive_path']) as archive:
            for public,key in mapping.items():collected[public].append(archive[key])
    arrays.update({key:np.asarray(value) for key,value in collected.items()})
    arrays.update(all_mechanism_parameters=arrays['all_parameters'],all_mechanism_train_counts=arrays['all_train_counts'],mechanism_names=np.asarray(MODEL_NAMES),
        sim_counts5ms=arrays['all_sim_counts5ms'][selected],sim_area_psth_hz=arrays['all_sim_area_psth_hz'][selected],real_area_psth_hz=fit.area_curves(data['binned_counts'][test],area,data['weights'][test]))
    for split,nets in (('train',networks),('test',outer_networks)):
        for key in ('area','inhibitory','readout_indices','hidden_pool_indices','weights_exc_ns','weights_inh_ns'):
            arrays[split+'_network_'+key]=np.array([network[key] for network in nets])
    np.savez_compressed(destination,**arrays)
    choice=dict(pair='/'.join(names),fold=fold,selected_candidate=MODEL_NAMES[selected],selected_candidate_index=selected,
        selected_family=rows[selected]['family'],selected_strength_ns=rows[selected]['strength_ns'],no_eligible_candidate=failed,
        n_eligible=int(sum(row['eligible'] for row in rows)),training_timing_score=rows[selected]['training_timing_score'],
        matched_local_timing_score=rows[0]['training_timing_score'])
    result=dict(candidates=rows,outer=outer,choice=choice,family_winners=family_winners,sources=data['sources'])
    journal.write_text(json.dumps(dict(provenance=expected,output_sha256=fit.sha(destination),archive_sha256={value['archive_path']:value['archive_sha256'] for value in candidates},result=result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='case_complete',**choice)),flush=True);return result


def input_paths():
    modules=(engine,timing,regional,phase,rise,latency,regional.noise,regional.combined,regional.closure,regional.recruitment,lif,fit)
    paths=[Path(__file__),PROTOCOL,LITERATURE,regional.OUT/'manifest.json',regional.OUT/'delivery_manifest.json']
    paths.extend(Path(module.__file__) for module in modules)
    paths.extend(regional.OUT/f'{"_".join(names)}_fold{fold}_local_only_{suffix}' for names in fit.coarse.PAIRS for fold in range(4) for suffix in ('fit.npz','journal.json'))
    return list(dict.fromkeys(paths))


def verify_ancestor():
    ancestor=json.loads((regional.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(regional.__file__):raise AssertionError('Regional source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Frozen ancestor dependency changed: '+path)
    for filename,digest in ancestor['output_fit_sha256'].items():
        if fit.sha(regional.OUT/filename)!=digest:raise AssertionError('Frozen regional fit changed')
    delivery=json.loads((regional.OUT/'delivery_manifest.json').read_text())
    if delivery['status']!='complete':raise AssertionError('Regional delivery incomplete')
    for field in ('source_sha256','artifact_sha256'):
        for path,digest in delivery[field].items():
            if fit.sha(lif.ROOT/path)!=digest:raise AssertionError('Frozen regional delivery changed: '+path)


def checks():
    assert len(CANDIDATES)==15 and MODEL_NAMES[0]=='local'
    p=lif.Parameters();parent=np.array([200.,200.,100.,200.,50.,100.])
    baseline,gain,log=gain_correction(parent[:2],np.ones(2),parent,np.ones(4)*10,np.ones(4)*10,p,np.zeros(2),np.ones(2))
    np.testing.assert_array_equal(gain,np.ones(2));assert not log['visual_gain_identified'].any()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--zero-preflight-only',action='store_true');args=parser.parse_args();checks()
    if args.workers<1:raise ValueError('Positive worker count required')
    verify_ancestor();paths=input_paths();hashes={str(path):fit.sha(path) for path in paths}
    args.output_dir.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    provenance=dict(script_sha256=fit.sha(__file__),input_sha256=hashes)
    provenance_path=args.output_dir/'execution_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text())!=provenance:raise AssertionError('Existing execution provenance differs')
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    jobs=[(pair,fold,args.output_dir) for pair in range(4) for fold in range(4)]
    workers=min(args.workers,6)
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as pool:zero=list(pool.map(zero_preflight_job,jobs))
    else:zero=[zero_preflight_job(job) for job in jobs]
    if len(zero)!=16 or not all(value['pass'] for value in zero):raise AssertionError('Production zero-output gate failed')
    (args.output_dir/'zero_preflight_summary.json').write_text(json.dumps(dict(pass_=True,cases=16,physical_runs=32,results=zero),indent=2)+'\n')
    if args.zero_preflight_only:return
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[row for result in results for row in result['candidates']];outer=[row for result in results for row in result['outer']];choices=[result['choice'] for result in results]
    fit.write(args.output_dir/'training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    families=[dict(pair=result['choice']['pair'],fold=result['choice']['fold'],family=family,**winner) for result in results for family,winner in result['family_winners'].items()]
    fit.write(args.output_dir/'family_selection.csv',families)
    numeric_keys=list(next(value for value in results[0]['outer'] if value['model']=='local'))
    excluded={'pair','fold','candidate_index','candidate','family','strength_ns','model','graph_index','graph_seed','no_eligible_candidate','mechanism','conditional_parent','arrival_s','rise_tau_s'}
    keys=[key for key in numeric_keys if key not in excluded];summary=[]
    for pair in [*('/'.join(names) for names in fit.coarse.PAIRS),'all']:
        for model in (*MODEL_NAMES,'selected',*('family_'+family for family in engine.FAMILIES),'historical_regional'):
            rows=[row for row in outer if (pair=='all' or row['pair']==pair) and row['model']==model]
            summary.append(dict(pair=pair,model=model,**{key:float(np.mean([row[key] for row in rows])) for key in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for path in paths:
        if fit.sha(path)!=hashes[str(path)]:raise AssertionError('Frozen input changed during run: '+str(path))
    verify_ancestor()
    outputs={path.name:fit.sha(path) for path in sorted(args.output_dir.glob('*_fit.npz'))}
    raw_outputs={str(path.relative_to(args.output_dir)):fit.sha(path) for path in sorted((args.output_dir/'raw').glob('*.npz')) if '_incomplete' not in path.name}
    if len(outputs)!=16 or len(raw_outputs)!=240:raise AssertionError('Incomplete fixed-candidate outputs')
    manifest=dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=outputs,raw_output_sha256=raw_outputs,
        mat_sha256={key:value for result in results for key,value in result['sources'].items()},candidate_names=MODEL_NAMES,families=engine.FAMILIES,
        physical='Autonomous conductance-LIF observed+20 hidden cells; no observed-to-observed cross-area edge. Source-hiddenE only long-range links. Integer END times/full precision threshold voltages, full burn-in events/states. Known input and private OU only; no empirical spike prefix/template.',
        calibration='All15 same three evaluation budget: two96trialx2graphs with two fixed bounded baseline/common-visual-gain corrections; final576x2TRAIN without extra correction. Four observed current degrees, frozen hidden exogenous currents. New matchedlocal is refitted equally; historical regional remains separate cached control.',
        selection='TRAIN equal96condition/area signed tau5ms exponential-kernel mean-embedding discrepancy, graph-averaged; preserves negative U values. Four rate closure, all sim Fano finite, W1<=newmatchedlocal+max(.2,.25reference). Each8family strength winner and global15winner use same guards/tieorder; failures lexicographic max rate violation/mean relative rate error/timing. No outer selection.',
        scope='Descriptive exploratory signed U under possible export-group drift, not calibrated population test. Population readout timing, not deterministic real-cell spike prediction. Linear mean embedding does not identify cross-area covariance/structure; report independent heldout covariance/ISI/Fano/PSTH and exact multi-tau timing. Single-animal sparse repeated folds, unknown real neuron overlap/types/delays.',
        zero_preflight=dict(cases=16,physical_runs=32,observed_events_states_counts_exact=True),
        raw_schema='raw/{pair}_fold{fold}_{candidate}_raw.npz; train_graph{0,1}_/outer_graph{0,1}_spike_step,spike_trial,spike_unit,spike_pre_reset_mv; time=p.start_s+step*p.dt_s; network_ prefix maps all full observed+hidden cells and active channels.',
        rows=dict(fits=len(outputs),raw_archives=len(raw_outputs),training_candidates=len(candidates),outer=len(outer),choices=len(choices),family_choices=len(families)),elapsed_seconds=time.perf_counter()-started)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',fits=len(outputs),raw_archives=len(raw_outputs))),flush=True)


if __name__=='__main__':main()
