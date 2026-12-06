"""Conditional factorial test of known-condition drive and autonomous state.

The parent circuit and currents are frozen results of a previous six-TRAIN-
group experiment. New mechanism fitting/selection uses inner TRAIN subsets;
this is conditional mechanism validation, not a fully untouched pipeline.
No observed trial prefix or empirical temporal waveform drives the network.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_crossarea_experiment as cross
import mechanistic_crossarea_timing as timing
import mechanistic_factorial_score as scoring
import mechanistic_lif_factorial as engine
import mechanistic_factorial_condition as condition_model

fit=cross.fit
lif=cross.lif
ROOT=lif.ROOT
OUT=ROOT/'results/simulation_network/mechanistic_factorial'
PROTOCOL=ROOT/'simulation_network/mechanistic_factorial_protocol_zh.md'
VARIANTS=('current','condition','state','both')
N_CONDITIONS=96
INNER_TRIALS=192
TRAIN_TRIALS=576
OUTER_TRIALS=192
INNER_SEED_OFFSET=85000001
SHRINKS=(.25,1.)
STATE_CONFIGS=tuple(dict(state_fraction=f,state_tau_s=.2,state_cross_fraction=c)
                    for f in (.25,.5) for c in (0.,.5))


def inner_definitions():
    return [dict(name='current',shrink=0.,state_fraction=0.,state_tau_s=.2,state_cross_fraction=.5),
        *[dict(name=f'condition_s{value:g}',shrink=value,state_fraction=0.,state_tau_s=.2,state_cross_fraction=.5) for value in SHRINKS],
        *[dict(name=f"state_f{row['state_fraction']:g}_c{row['state_cross_fraction']:g}",shrink=0.,**row) for row in STATE_CONFIGS]]


def read_parent(pair_index,fold):
    """Read the frozen selected parent without introducing neuron identities."""
    names=fit.coarse.PAIRS[pair_index];tag='_'.join(names)
    path=cross.OUT/f'{tag}_fold{fold}_fit.npz'
    manifest=json.loads((cross.OUT/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['rows']['fits']!=16:raise AssertionError('Complete frozen parent required')
    if fit.sha(path)!=manifest['output_fit_sha256'][path.name]:raise AssertionError('Parent fit fingerprint differs')
    fields=('pair','fold','area','unit_labels','parameters_json','mechanism_json','selected_candidate_index',
        'candidate_names','candidate_families','candidate_strength_ns','all_parameters','parent_regional_parameters',
        'arrival_s','rise_tau_s','pulses_by_area_json','archive_paths','archive_sha256',
        'train_graph_seeds','test_graph_seeds','training_seeds','test_seeds','train_rows','test_rows',
        'real_counts5ms','real_conditions','real_groups','real_weights','real_train_counts',
        'real_train_conditions','real_train_groups','real_train_weights','sim_conditions','sim_groups','sim_weights',
        'sim_train_conditions','sim_train_groups','sim_train_weights','real_training_fano','real_test_fano',
        'real_test_covariance','target_training_rates','mat_sources_json','readout_indices')
    with np.load(path,allow_pickle=False) as z:saved={key:z[key].copy() for key in fields}
    index=int(saved['selected_candidate_index']);parent_archive=Path(str(saved['archive_paths'][index]))
    if fit.sha(parent_archive)!=str(saved['archive_sha256'][index]):raise AssertionError('Selected parent raw archive differs')
    with np.load(path,allow_pickle=False) as z:
        saved['parent_currents']=z['all_parameters'][index].copy()
        saved['parent_family']=str(z['candidate_families'][index])
        saved['parent_strength_ns']=float(z['candidate_strength_ns'][index])
        saved['parent_candidate']=str(z['candidate_names'][index])
    p=lif.Parameters(**json.loads(saved['parameters_json'].item()))
    mechanism=engine.combined.Mechanism(**json.loads(saved['mechanism_json'].item()))
    pulses=tuple(tuple(tuple(value) for value in area_pulses) for area_pulses in json.loads(saved['pulses_by_area_json'].item()))
    return names,tag,path,parent_archive,saved,p,mechanism,pulses


def stimulus_values(names):
    """Known physical design only; no actual trial activity enters features."""
    session=fit.load(names[0]);values=np.unique(session['cond'],axis=0)
    if values.shape!=(96,3):raise ValueError('Expected96 known slant/tilt/FixDistance triples')
    return values


def observed_counts(result,network,p,bin_s=.01):
    return cross.observed_counts(result,network,p,bin_s)


def pack_result(arrays,prefix,result):
    cross.pack_result(arrays,prefix,result)


def pack_network(arrays,prefix,network):
    cross.pack_network(arrays,prefix,network)


def restore_result(archive,p,prefix):return cross.restore_result(archive,p,prefix)


def checkpoint_provenance(parent_path,engine_module,scoring_module):
    return dict(driver_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),
        engine_sha256=fit.sha(engine_module.__file__),scoring_sha256=fit.sha(scoring_module.__file__),
        parent_fit_sha256=fit.sha(parent_path))


def atomic_savez(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.stem+'_incomplete.npz')
    if temporary.exists():temporary.rename(temporary.with_name(temporary.stem+f'_preserved_{time.time_ns()}.npz'))
    np.savez_compressed(temporary,**arrays);temporary.rename(path)


def conditional_selection(rows):
    """Choose on NEW inner score only, keeping all signed values and failures."""
    if not rows:raise ValueError('At least one conditional validation row required')
    valid=[row for row in rows if row['eligible']]
    if valid:return min(valid,key=lambda row:row['kernel_score']),False
    return rows[0],True


def networks_from_parent(saved,p,seeds):
    sizes=tuple(int(sum(saved['area']==a)) for a in (0,1))
    index=int(saved['selected_candidate_index']);currents=saved['parent_currents']
    family=saved['parent_family'];strength=saved['parent_strength_ns']
    answer=[]
    for seed in seeds:
        original=lif.build_network(*sizes,p,seed=int(seed))
        network=engine.build_network(original,p,seed=int(seed),hidden_currents=saved['parent_regional_parameters'])
        answer.append(engine.configure(network,currents,family,strength))
    return answer


def measures(result,network):
    return timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],
        int(result['n_trials']),network['area'],network['readout_indices'],tuple(network['observed_counts']))


def simulate_setting(network,p,pulses,setting,fitted,conditions,seed,mechanism,taus):
    gain=condition_model.condition_gains(fitted,conditions,setting['shrink'])
    return engine.simulate(network,p,pulses,len(conditions),int(seed),mechanism,taus,
        condition_gain_by_trial_area=gain,state_fraction=setting['state_fraction'],
        state_cross_fraction=setting['state_cross_fraction'],state_tau_s=setting['state_tau_s'])


def evaluation_statistics(counts,area,conditions,groups,weights,target):
    rates=np.array([fit.area_rates(value,area) for value in counts])
    stats=[fit.dispersion(value,conditions,groups,weights,area) for value in counts]
    return dict(rates=rates,mean_rates=rates.mean(0),fano=np.array([value['fano'] for value in stats]),
        covariance=np.array([value['covariance'] for value in stats]),
        fano_valid=bool(all(np.isfinite(value['fano']).all() for value in stats)),
        fano_distance=float(np.mean([fit.fano_distance(target['dispersion'],value,area) for value in stats])))


def add_guards(rows,target_rates):
    """Relative guards retain the frozen parent despite two-group drift."""
    target=np.asarray(target_rates,float);current=np.asarray(rows[0]['mean_rates'],float)
    absolute_band=np.maximum(1.,.1*target)
    relative_band=np.maximum(absolute_band,abs(current-target)+.25)
    reference=float(rows[0]['fano_distance']);fano_limit=reference+max(.2,.25*reference)
    for row in rows:
        error=abs(np.asarray(row['mean_rates'])-target)
        row.update(absolute_rate_closure_pass=bool(np.all(error<=absolute_band)),
            relative_rate_guard_pass=bool(np.all(error<=relative_band)),
            max_rate_violation=float(np.maximum(error/relative_band-1.,0.).max()),
            mean_relative_rate_error=float(np.mean(error/np.maximum(target,1.))),
            fano_guard_pass=bool(row['fano_distance']<=fano_limit),
            kernel_score_finite=bool(np.isfinite(row['kernel_score'])),
            relative_rate_band=relative_band.copy(),absolute_rate_band=absolute_band.copy(),
            reference_current_mean_rates=current.copy(),reference_current_fano_distance=reference)
        row['eligible']=bool(row['relative_rate_guard_pass'] and row['fano_valid'] and row['fano_guard_pass'] and row['kernel_score_finite'])
    return rows


def serializable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {key:serializable(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [serializable(item) for item in value]
    return value


def write_json(path,value):Path(path).write_text(json.dumps(serializable(value),indent=2,allow_nan=False)+'\n')


def score_result(reference,result,network,conditions,groups,weights):
    report=scoring.score(reference,measures(result,network),conditions,groups,weights)
    if not report['defined'] or report['score'] is None:raise ValueError('Undefined primary kernel bandwidth/score')
    return report


def pack_fitted(arrays,prefix,fitted):
    for key,value in fitted.items():arrays[prefix+key]=value


def inner_candidate(setting,context):
    names,tag,fold,out,parent_path,saved,p,mechanism,pulses,networks,fitted,reference,target,sim_conditions,sim_groups,sim_weights=context
    path=out/'inner_raw'/f'{tag}_fold{fold}_{setting["name"]}_raw.npz';journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=checkpoint_provenance(parent_path,engine,scoring)
    if path.exists() or journal.exists():
        if not(path.exists() and journal.exists()):raise AssertionError('Partial inner checkpoint retained; explicit recovery required')
        record=json.loads(journal.read_text())
        if record['provenance']!=expected or record['output_sha256']!=fit.sha(path):raise AssertionError('Inner checkpoint provenance differs')
        return record['result']
    area=saved['area'];counts=[];scores=[];reports=[]
    arrays=dict(pair='/'.join(names),fold=fold,setting_json=json.dumps(setting,sort_keys=True),
        parameters_json=json.dumps(asdict(p),sort_keys=True),mechanism_json=json.dumps(asdict(mechanism),sort_keys=True),
        source_sha256=fit.sha(__file__),engine_sha256=fit.sha(engine.__file__),parent_fit_sha256=fit.sha(parent_path),
        sim_conditions=sim_conditions,sim_groups=sim_groups,sim_weights=sim_weights,
        area=area,readout_indices=saved['readout_indices'],bandwidth_json=json.dumps(reference['bandwidth'],sort_keys=True),
        parent_currents=saved['parent_currents'],parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'])
    pack_fitted(arrays,'condition_fit_',fitted)
    for graph,(network,seed) in enumerate(zip(networks,saved['training_seeds']+INNER_SEED_OFFSET)):
        result=simulate_setting(network,p,pulses,setting,fitted,sim_conditions,seed,mechanism,saved['rise_tau_s'])
        generated=observed_counts(result,network,p);counts.append(generated)
        report=score_result(reference,result,network,sim_conditions,sim_groups,sim_weights);scores.append(report['score']);reports.append(report)
        pack_result(arrays,f'graph{graph}_',result);pack_network(arrays,f'graph{graph}_network_',network)
    counts=np.asarray(counts);stats=evaluation_statistics(counts,area,sim_conditions,sim_groups,sim_weights,target)
    row=dict(setting=setting['name'],**{key:value for key,value in setting.items() if key!='name'},
        kernel_score=float(np.mean(scores)),kernel_scores=np.asarray(scores),mmd=float(np.mean([report['mmd'] for report in reports])),
        mean_rates=stats['rates'].mean(0),fano_distance=stats['fano_distance'],fano_valid=stats['fano_valid'])
    arrays.update(counts10ms=counts,rates=stats['rates'],fano=stats['fano'],
        covariance=stats['covariance'],kernel_reports_json=json.dumps(serializable(reports),sort_keys=True),
        row_json=json.dumps(serializable(row),sort_keys=True))
    atomic_savez(path,arrays)
    result=dict(row=serializable(row),archive_path=str(path),archive_sha256=fit.sha(path),setting=setting)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json.dumps(dict(status='inner_complete',pair='/'.join(names),fold=fold,setting=setting['name'],kernel_score=row['kernel_score'])),flush=True)
    return result


def parent_exact(result,archive,p,prefix,network):
    observed=engine.observed_result(result,network);parent=cross.restore_result(archive,p,prefix)
    keys=('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv',
          'trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa',
          'visual_current_trace_pa','adaptation_trace_pa','rise_trace','q_exc_trace','q_inh_trace',
          'recruitment_trace','exc_drive_trace','inh_drive_trace','final_voltage_mv',
          'final_g_exc_ns','final_g_inh_ns','final_adaptation_pa','delivered_conductance_ns')
    # All events/physical states, including hidden cells, must replay. The
    # observed filtered copy is separately rebinned and audited below.
    for key in keys:np.testing.assert_array_equal(result[key],parent[key])
    np.testing.assert_array_equal(observed_counts(result,network,p),observed_counts(parent,network,p))
    return dict(full_events_states_exact=True,full_events=len(result['spike_step']),observed_events=len(observed['spike_step']))


def final_variant(name,setting,context):
    names,tag,fold,out,parent_path,parent_archive,saved,p,mechanism,pulses,networks,outer_networks,fitted,train_reference,outer_reference,data,train,test=context
    path=out/'raw'/f'{tag}_fold{fold}_{name}_raw.npz';journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=checkpoint_provenance(parent_path,engine,scoring)
    if path.exists() or journal.exists():
        if not(path.exists() and journal.exists()):raise AssertionError('Partial final checkpoint retained; explicit recovery required')
        record=json.loads(journal.read_text())
        if record['provenance']!=expected or record['output_sha256']!=fit.sha(path):raise AssertionError('Final checkpoint provenance differs')
        return record['result']
    area=saved['area'];train_counts=[];train_reports=[];outer_counts=[];outer_reports=[];outer_rows=[];train_hidden=[];outer_hidden=[];control=[]
    arrays=dict(pair='/'.join(names),fold=fold,variant=name,setting_json=json.dumps(setting,sort_keys=True),area=area,
        parameters_json=json.dumps(asdict(p),sort_keys=True),mechanism_json=json.dumps(asdict(mechanism),sort_keys=True),
        source_sha256=fit.sha(__file__),engine_sha256=fit.sha(engine.__file__),parent_fit_sha256=fit.sha(parent_path),
        parent_raw_archive_sha256=fit.sha(parent_archive),parent_currents=saved['parent_currents'],
        parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'],
        arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],readout_indices=saved['readout_indices'],
        bandwidth_json=json.dumps(outer_reference['bandwidth'],sort_keys=True))
    pack_fitted(arrays,'condition_fit_',fitted)
    target=fit.target_statistics(data,train);actual_isi=fit.real_isi(data,test)
    for graph,(network,seed) in enumerate(zip(networks,saved['training_seeds'])):
        result=simulate_setting(network,p,pulses,setting,fitted,saved['sim_train_conditions'],seed,mechanism,saved['rise_tau_s'])
        generated=observed_counts(result,network,p);train_counts.append(generated)
        train_reports.append(score_result(train_reference,result,network,saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights']))
        train_hidden.append(cross.hidden_diagnostics(result,network,p))
        if name=='current':
            with np.load(parent_archive,allow_pickle=False) as parent:control.append(dict(split='train',graph=graph,**parent_exact(result,parent,p,f'train_graph{graph}_',network)))
        pack_result(arrays,f'train_graph{graph}_',result);pack_network(arrays,f'train_graph{graph}_network_',network)
    stats=evaluation_statistics(np.asarray(train_counts),area,saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights'],target)
    train_row=dict(variant=name,kernel_score=float(np.mean([value['score'] for value in train_reports])),
        mmd=float(np.mean([value['mmd'] for value in train_reports])),mean_rates=stats['rates'].mean(0),
        fano_distance=stats['fano_distance'],fano_valid=stats['fano_valid'])
    for graph,(network,seed) in enumerate(zip(outer_networks,saved['test_seeds'])):
        result=simulate_setting(network,p,pulses,setting,fitted,saved['sim_conditions'],seed,mechanism,saved['rise_tau_s'])
        observed=engine.observed_result(result,network);generated=fit.simulated_counts(observed,p,len(area))
        report=score_result(outer_reference,result,network,saved['sim_conditions'],saved['sim_groups'],saved['sim_weights']);outer_reports.append(report)
        metric,_,sim_stats,real_curve,sim_curve=fit.evaluation(data['binned_counts'][test],generated,area,
            data['condition'][test],data['group'][test],data['weights'][test],saved['sim_conditions'],saved['sim_groups'],saved['sim_weights'],
            actual_isi,cross.simulated_isi(observed,area))
        outer_rows.append(dict(pair='/'.join(names),fold=fold,model=name,variant=name,graph_index=graph,
            graph_seed=int(saved['test_graph_seeds'][graph]),kernel_score=float(report['score']),mmd=float(report['mmd']),
            kernel_rr=report['summary_rows'][0]['rr'],kernel_ss=report['summary_rows'][0]['ss'],kernel_rs=report['summary_rows'][0]['rs'],**metric))
        outer_counts.append(fit.simulated_counts(observed,p,len(area),.005));outer_hidden.append(cross.hidden_diagnostics(result,network,p))
        if name=='current':
            with np.load(parent_archive,allow_pickle=False) as parent:control.append(dict(split='outer',graph=graph,**parent_exact(result,parent,p,f'outer_graph{graph}_',network)))
        pack_result(arrays,f'outer_graph{graph}_',result);pack_network(arrays,f'outer_graph{graph}_network_',network)
    arrays.update(train_counts10ms=np.asarray(train_counts),outer_counts5ms=np.asarray(outer_counts),
        training_rates=stats['rates'],training_fano=stats['fano'],
        training_covariance=stats['covariance'],
        training_row_json=json.dumps(serializable(train_row),sort_keys=True),outer_metrics_json=json.dumps(serializable(outer_rows),sort_keys=True),
        training_kernel_reports_json=json.dumps(serializable(train_reports),sort_keys=True),outer_kernel_reports_json=json.dumps(serializable(outer_reports),sort_keys=True),
        exact_parent_control_json=json.dumps(control,sort_keys=True))
    for split,values in (('training',train_hidden),('outer',outer_hidden)):
        for key in values[0]:arrays[split+'_'+key]=np.asarray([value[key] for value in values])
    atomic_savez(path,arrays)
    result=dict(training=serializable(train_row),outer=serializable(outer_rows),archive_path=str(path),archive_sha256=fit.sha(path),setting=setting,control=control)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json.dumps(dict(status='variant_complete',pair='/'.join(names),fold=fold,variant=name)),flush=True)
    return result


def process_job(job):
    pair_index,fold,out=job;names,tag,parent_path,parent_archive,saved,p,mechanism,pulses=read_parent(pair_index,fold)
    destination=out/f'{tag}_fold{fold}_fit.npz';journal=out/f'{tag}_fold{fold}_journal.json'
    expected=checkpoint_provenance(parent_path,engine,scoring)
    if destination.exists() or journal.exists():
        if not(destination.exists() and journal.exists()):raise AssertionError('Incomplete case checkpoint needs explicit recovery')
        previous=json.loads(journal.read_text())
        if previous['provenance']!=expected or previous['output_sha256']!=fit.sha(destination):raise AssertionError('Case checkpoint source differs')
        for path,digest in previous['archive_sha256'].items():
            if fit.sha(path)!=digest:raise AssertionError('Case archive changed')
        print(json.dumps(dict(status='reused_complete_case',pair='/'.join(names),fold=fold)),flush=True)
        return previous['result']
    data=fit.real_data(names);area=saved['area'];test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    np.testing.assert_array_equal(data['area'],area);np.testing.assert_array_equal(data['source_rows'][train],saved['train_rows']);np.testing.assert_array_equal(data['source_rows'][test],saved['test_rows'])
    if data['sources']!=json.loads(saved['mat_sources_json'].item()):raise AssertionError('Source MAT fingerprints differ')
    groups=np.unique(data['group'][train]);assert len(groups)==6
    inner_val_groups=groups[[1,4]];inner_val=train&np.isin(data['group'],inner_val_groups);inner_fit=train&~inner_val
    design=condition_model.condition_design(names)
    inner_fitted=condition_model.fit_condition(data,inner_fit,design)
    raw=timing.real_population_events(names,design=data)
    real_fit=timing.subset_recordings(raw,inner_fit);real_val=timing.subset_recordings(raw,inner_val)
    inner_bandwidth=scoring.prepare_bandwidth(real_fit['measures'],real_fit['condition'],real_fit['group'],real_fit['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    inner_reference=scoring.prepare_reference(real_val['measures'],real_val['condition'],real_val['group'],real_val['weights'],inner_bandwidth,required_conditions=np.arange(96))
    inner_target=fit.target_statistics(data,inner_val)
    sim_condition=np.tile(np.arange(96),2);sim_group=np.repeat(inner_val_groups,96);sim_weights=np.ones(192)
    networks=networks_from_parent(saved,p,saved['train_graph_seeds']);outer_networks=networks_from_parent(saved,p,saved['test_graph_seeds'])
    context=(names,tag,fold,out,parent_path,saved,p,mechanism,pulses,networks,inner_fitted,inner_reference,inner_target,sim_condition,sim_group,sim_weights)
    definitions=inner_definitions();inner_results=[inner_candidate(setting,context) for setting in definitions]
    rows=add_guards([dict(value['row']) for value in inner_results],inner_target['rates'])
    condition_row,condition_failed=conditional_selection([rows[0],*rows[1:3]])
    state_row,state_failed=conditional_selection([rows[0],*rows[3:7]])
    condition_index=next(index for index,row in enumerate(rows) if row is condition_row)
    state_index=next(index for index,row in enumerate(rows) if row is state_row)
    both=dict(name='both',shrink=float(definitions[condition_index]['shrink']),
        **{key:definitions[state_index][key] for key in ('state_fraction','state_cross_fraction','state_tau_s')})
    inner_results.append(inner_candidate(both,context));definitions.append(both)
    rows=add_guards([dict(value['row']) for value in inner_results],inner_target['rates'])
    source_indices=(0,condition_index,state_index,7)
    variant_rows=[dict(rows[index],variant=name,source_inner_index=index) for name,index in zip(VARIANTS,source_indices)]
    selected_row,selected_failed=conditional_selection(variant_rows)
    selected=next(index for index,row in enumerate(variant_rows) if row is selected_row)
    settings=[dict(definitions[index],name=name) for name,index in zip(VARIANTS,source_indices)]
    # Full TRAIN refit is intentionally AFTER every inner component/global
    # choice. No final score or eligibility can revise those choices.
    fitted=condition_model.fit_condition(data,train,design)
    real_train=timing.subset_recordings(raw,train);real_outer=timing.subset_recordings(raw,test)
    final_bandwidth=scoring.prepare_bandwidth(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    train_reference=scoring.prepare_reference(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],final_bandwidth,required_conditions=np.arange(96))
    outer_reference=scoring.prepare_reference(real_outer['measures'],real_outer['condition'],real_outer['group'],real_outer['weights'],final_bandwidth,required_conditions=np.arange(96))
    final_context=(names,tag,fold,out,parent_path,parent_archive,saved,p,mechanism,pulses,networks,outer_networks,fitted,train_reference,outer_reference,data,train,test)
    finals=[final_variant(name,setting,final_context) for name,setting in zip(VARIANTS,settings)]
    final_rows=add_guards([dict(value['training']) for value in finals],fit.target_statistics(data,train)['rates'])
    outer=[]
    for index,value in enumerate(finals):
        outer.extend(dict(row,final_train_absolute_eligible=final_rows[index]['absolute_rate_closure_pass'] and final_rows[index]['fano_valid'] and final_rows[index]['fano_guard_pass'],
            final_train_relative_eligible=final_rows[index]['eligible'],inner_selected=index==selected) for row in value['outer'])
    outer.extend(dict(row,model='selected',inner_choice_fixed=True,
        final_train_absolute_eligible=final_rows[selected]['absolute_rate_closure_pass'] and final_rows[selected]['fano_valid'] and final_rows[selected]['fano_guard_pass'],
        final_train_relative_eligible=final_rows[selected]['eligible']) for row in finals[selected]['outer'])
    shared=('real_counts5ms','real_conditions','real_groups','real_weights','real_train_counts','real_train_conditions','real_train_groups','real_train_weights',
        'sim_conditions','sim_groups','sim_weights','sim_train_conditions','sim_train_groups','sim_train_weights','real_training_fano','real_test_fano','real_test_covariance',
        'train_graph_seeds','test_graph_seeds','training_seeds','test_seeds','train_rows','test_rows','target_training_rates','unit_labels')
    arrays={key:saved[key] for key in shared}
    arrays.update(pair='/'.join(names),fold=fold,area=area,readout_indices=saved['readout_indices'],n_observed=len(area),n_hidden=20,
        variant_names=np.asarray(VARIANTS),mechanism_names=np.asarray(VARIANTS),selected_variant_index=selected,selected_variant=VARIANTS[selected],
        selected_mechanism_index=selected,selected_mechanism=VARIANTS[selected],no_eligible_candidate=selected_failed,
        component_condition_index=condition_index,component_state_index=state_index,component_condition_failed=condition_failed,component_state_failed=state_failed,
        parent_candidate=saved['parent_candidate'],parent_candidate_index=saved['selected_candidate_index'],parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'],
        parent_currents=saved['parent_currents'],parent_regional_parameters=saved['parent_regional_parameters'],parent_raw_archive_path=str(parent_archive),parent_raw_archive_sha256=fit.sha(parent_archive),
        all_parameters=np.tile(saved['parent_currents'],(4,1)),all_mechanism_parameters=np.tile(saved['parent_currents'],(4,1)),
        parameters_json=json.dumps(asdict(p),sort_keys=True),mechanism_json=json.dumps(asdict(mechanism),sort_keys=True),pulses_by_area_json=json.dumps(pulses),
        arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],condition_shrink=np.array([setting['shrink'] for setting in settings]),
        state_fraction=np.array([setting['state_fraction'] for setting in settings]),state_cross_fraction=np.array([setting['state_cross_fraction'] for setting in settings]),state_tau_s=np.array([setting['state_tau_s'] for setting in settings]),
        inner_fit_groups=np.unique(data['group'][inner_fit]),inner_val_groups=inner_val_groups,inner_fit_rows=data['source_rows'][inner_fit],inner_val_rows=data['source_rows'][inner_val],
        inner_sim_conditions=sim_condition,inner_sim_groups=sim_group,inner_sim_weights=sim_weights,
        inner_bandwidth_json=json.dumps(inner_bandwidth,sort_keys=True),final_bandwidth_json=json.dumps(final_bandwidth,sort_keys=True),
        inner_settings_json=json.dumps(definitions,sort_keys=True),variant_settings_json=json.dumps(settings,sort_keys=True),inner_statistics_json=json.dumps(serializable(rows),sort_keys=True),
        inner_variant_statistics_json=json.dumps(serializable(variant_rows),sort_keys=True),final_training_statistics_json=json.dumps(serializable(final_rows),sort_keys=True),
        inner_archive_paths=np.array([value['archive_path'] for value in inner_results]),inner_archive_sha256=np.array([value['archive_sha256'] for value in inner_results]),
        archive_paths=np.array([value['archive_path'] for value in finals]),archive_sha256=np.array([value['archive_sha256'] for value in finals]),
        final_train_absolute_rate_closure_pass=np.array([row['absolute_rate_closure_pass'] for row in final_rows]),
        final_train_relative_rate_guard_pass=np.array([row['relative_rate_guard_pass'] for row in final_rows]),final_train_fano_valid=np.array([row['fano_valid'] for row in final_rows]),
        final_train_fano_guard_pass=np.array([row['fano_guard_pass'] for row in final_rows]),final_train_relative_eligible=np.array([row['eligible'] for row in final_rows]),
        inner_variant_eligible=np.array([row['eligible'] for row in variant_rows]),inner_variant_kernel_score=np.array([row['kernel_score'] for row in variant_rows]),
        parent_crossarea_fit_sha256=fit.sha(parent_path),mat_sources_json=json.dumps(data['sources'],sort_keys=True),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
        conditional_parent_training_scope='Frozen parent topology/current/input choices used allsixTRAINgroups, including newinnerVALgroups; innerselection conditional on parent, not untouched end-to-end validation.')
    pack_fitted(arrays,'inner_condition_',inner_fitted);pack_fitted(arrays,'full_condition_',fitted)
    mapping=dict(all_train_counts='train_counts10ms',all_sim_counts5ms='outer_counts5ms',all_training_rates='training_rates',
        all_training_fano='training_fano',all_training_covariance='training_covariance',
        all_training_pool_rate_hz='training_pool_rate_hz',all_outer_pool_rate_hz='outer_pool_rate_hz',
        all_training_delivered_conductance_ns='training_delivered_conductance_ns',all_outer_delivered_conductance_ns='outer_delivered_conductance_ns')
    for public,key in mapping.items():
        values=[]
        for value in finals:
            with np.load(value['archive_path'],allow_pickle=False) as archive:values.append(archive[key])
        arrays[public]=np.asarray(values)
    arrays.update(all_mechanism_train_counts=arrays['all_train_counts'],sim_counts5ms=arrays['all_sim_counts5ms'][selected],
        real_area_psth_hz=fit.area_curves(data['binned_counts'][test],area,data['weights'][test]),
        all_sim_area_psth_hz=np.array([[fit.area_curves(value.reshape(len(value),75,2,len(area)).sum(2),area,saved['sim_weights']) for value in variant] for variant in arrays['all_sim_counts5ms']]))
    arrays['sim_area_psth_hz']=arrays['all_sim_area_psth_hz'][selected]
    atomic_savez(destination,arrays)
    choice=dict(pair='/'.join(names),fold=fold,selected_variant=VARIANTS[selected],selected_variant_index=selected,no_eligible_candidate=selected_failed,
        component_condition_source=definitions[condition_index]['name'],component_state_source=definitions[state_index]['name'],
        condition_shrink=float(settings[1]['shrink']),state_fraction=float(settings[2]['state_fraction']),state_cross_fraction=float(settings[2]['state_cross_fraction']),
        inner_kernel_score=float(variant_rows[selected]['kernel_score']),inner_current_kernel_score=float(variant_rows[0]['kernel_score']),
        final_selected_absolute_rate_closed=bool(final_rows[selected]['absolute_rate_closure_pass']),final_selected_relative_eligible=bool(final_rows[selected]['eligible']))
    result=dict(choice=choice,inner_candidates=[dict(pair='/'.join(names),fold=fold,**serializable(row)) for row in rows],
        inner_variants=[dict(pair='/'.join(names),fold=fold,**serializable(row)) for row in variant_rows],
        final_training=[dict(pair='/'.join(names),fold=fold,**serializable(row)) for row in final_rows],outer=outer,sources=data['sources'])
    archives={value['archive_path']:value['archive_sha256'] for value in [*inner_results,*finals]}
    write_json(journal,dict(provenance=expected,output_sha256=fit.sha(destination),archive_sha256=archives,result=result))
    print(json.dumps(dict(status='case_complete',**choice)),flush=True)
    return result


def input_paths():
    modules=(engine,condition_model,scoring,timing,cross,cross.engine,fit,lif)
    paths=[Path(__file__),PROTOCOL,cross.OUT/'manifest.json',cross.OUT/'delivery_manifest.json']
    paths.extend(Path(module.__file__) for module in modules)
    for names in fit.coarse.PAIRS:
        for fold in range(4):
            path=cross.OUT/f'{"_".join(names)}_fold{fold}_fit.npz';paths.extend((path,path.with_name(path.name.replace('_fit.npz','_journal.json'))))
            with np.load(path,allow_pickle=False) as saved:
                index=int(saved['selected_candidate_index']);paths.append(Path(str(saved['archive_paths'][index])))
    parent=json.loads((cross.OUT/'manifest.json').read_text());paths.extend(Path(name) for name in parent['input_sha256'])
    return list(dict.fromkeys(paths))


def verify_parent():
    manifest=json.loads((cross.OUT/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['rows']['fits']!=16:raise AssertionError('Completed16parentfits required')
    if manifest['script_sha256']!=fit.sha(cross.__file__):raise AssertionError('Parent runner changed')
    for name,digest in manifest['input_sha256'].items():
        if fit.sha(name)!=digest:raise AssertionError('Parent source/input changed: '+name)
    for name,digest in manifest['output_fit_sha256'].items():
        if fit.sha(cross.OUT/name)!=digest:raise AssertionError('Parent fit changed: '+name)
    for name,digest in manifest['mat_sha256'].items():
        if fit.sha(ROOT/'data'/f'{name}.mat')!=digest:raise AssertionError('Raw recording changed: '+name)
    delivery=json.loads((cross.OUT/'delivery_manifest.json').read_text())
    if delivery['status']!='complete':raise AssertionError('Parent delivery incomplete')
    for key in ('source_sha256','artifact_sha256'):
        for name,digest in delivery[key].items():
            if fit.sha(ROOT/name)!=digest:raise AssertionError('Frozen parent delivery changed: '+name)


def checks():
    values=inner_definitions();assert len(values)==7 and len(VARIANTS)==4
    assert [row['shrink'] for row in values[:3]]==[0.,.25,1.]
    assert {(row['state_fraction'],row['state_cross_fraction']) for row in values[3:]}=={(.25,0.),(.25,.5),(.5,0.),(.5,.5)}
    rows=[dict(eligible=True,kernel_score=-.5),dict(eligible=True,kernel_score=-.5)]
    assert conditional_selection(rows)==(rows[0],False)
    for row in rows:row['eligible']=False
    assert conditional_selection(rows)==(rows[0],True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=6);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();checks()
    if args.check_only:print('Factorial definitions/conditional-selection contracts PASS; no model outcomes read.');return
    if not 1<=args.workers<=6:raise ValueError('Worker count must be1..6')
    verify_parent();paths=input_paths();hashes={str(path):fit.sha(path) for path in paths}
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True);execution=dict(script_sha256=fit.sha(__file__),input_sha256=hashes)
    execution_path=out/'execution_provenance.json'
    if execution_path.exists() and json.loads(execution_path.read_text())!=execution:raise AssertionError('Existing run provenance differs')
    write_json(execution_path,execution);start=time.monotonic();jobs=[(pair,fold,out) for pair in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    outer=[row for result in results for row in result['outer']];inner=[row for result in results for row in result['inner_candidates']]
    variants=[row for result in results for row in result['inner_variants']];final_train=[row for result in results for row in result['final_training']]
    choices=[result['choice'] for result in results]
    fit.write(out/'outer_metrics.csv',outer);fit.write(out/'inner_candidates.csv',inner);fit.write(out/'inner_variants.csv',variants)
    fit.write(out/'final_training.csv',final_train);fit.write(out/'selection.csv',choices)
    excluded={'pair','fold','model','variant','graph_index','graph_seed','inner_selected','inner_choice_fixed','final_train_absolute_eligible','final_train_relative_eligible'}
    keys=[key for key in outer[0] if key not in excluded];summary=[]
    for pair in [*('/'.join(names) for names in fit.coarse.PAIRS),'all']:
        for model in (*VARIANTS,'selected'):
            take=[row for row in outer if row['model']==model and (pair=='all' or row['pair']==pair)]
            summary.append(dict(pair=pair,model=model,**{key:float(np.mean([row[key] for row in take])) for key in keys}))
    fit.write(out/'summary.csv',summary)
    for path,digest in hashes.items():
        if fit.sha(path)!=digest:raise AssertionError('Frozen input changed during run: '+path)
    verify_parent()
    fits={path.name:fit.sha(path) for path in sorted(out.glob('*_fit.npz'))}
    raw={str(path.relative_to(out)):fit.sha(path) for path in sorted((out/'raw').glob('*_raw.npz'))}
    inner_raw={str(path.relative_to(out)):fit.sha(path) for path in sorted((out/'inner_raw').glob('*_raw.npz'))}
    assert len(fits)==16 and len(raw)==64 and len(inner_raw)==128
    manifest=dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=fits,
        raw_output_sha256=raw,inner_output_sha256=inner_raw,mat_sha256={key:value for result in results for key,value in result['sources'].items()},
        variant_names=VARIANTS,rows=dict(fits=16,final_archives=64,inner_archives=128,inner_candidates=len(inner),inner_variants=len(variants),
            final_training=len(final_train),outer=len(outer),selection=len(choices)),elapsed_seconds=time.monotonic()-start,
        physical='512actualautonomousLIFnetworks:16cases×(8innerconfigurations×2TRAINgraphs192trials+4finalvariants×(2TRAINgraphs576+2OUTERgraphs192)). All observed+20hidden generatedevents/states; no observedcrossedges/prefix/PSTHdrive.',
        selection='Conditionalnewmechanismselection on2of6TRAINgroups (sortedpositions1,4); newconditioncoeffsfitother4. Parenttopology/currentsalreadyusedall6 andremainfrozen. IncludescomponentOFF,currentpriorityties; finalcombinedusesseparatelyselectedlevels,nojointretune. InnerrawtrialkernelSS-2RS withFIT4bandwidth andrelativecurrentrate/Fanoguards. Global4variantchoice frozenbeforefull6coeffrefit/finalevaluation; finalTRAINflagsneverreselect.',
        final_kernel='RawtrialRBF: exacttau5observedpopulationjointspikemeasuredistance, prior-to-kernel inverse-multiplicitygroupweights, RR/SSdifferentgroups, finalbandwidthREALfullTRAIN6beforeOUTER. Oldcollapsed groupmeanskernel is differentrepresentation, not silently overwritten.',
        control='Currentfinal2TRAIN+2OUTER fullraw events/pre_reset/physicaltraces/finals/deliveredincrements and observedcounts exactlyreplaypreviousselectedparent. Actualnewnetworkruns,notcachedoutputcomposition.',
        scope='Exploratorysingleanimal/previouslyviewedouterfolds/unknownneuronidentities/condition-blindparentnuisances. Rawtrialdistributionofpooledobservedreadout,notdeterministicrealcellspikereplayoruniquestructureidentification. Newstatepreservesinstantmarginalnoisepowerbutmaychangecolorspectrum; conditiongainmean1doesnotguaranteemeanfiringunchanged.')
    write_json(out/'manifest.json',manifest);print(json.dumps(dict(status='complete',fits=16,inner_archives=128,final_archives=64)),flush=True)


if __name__=='__main__':main()
