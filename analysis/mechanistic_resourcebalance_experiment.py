"""Fixed-charge stronger E-resource dynamics on a frozen weak-state network.

New files only. Every membrane spike is simulated; known input profiles define
the deterministic current multipliers before any model outcome is generated.
Selection is conditional on extensively reused parent and condition choices.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_weakstate_experiment as weak
import mechanistic_resourcebalance_model as model

factorial=weak.factorial
cross=weak.cross
fit=weak.fit
lif=weak.lif
engine=weak.engine
condition_model=weak.condition_model
scoring=weak.scoring
timing=weak.timing
ROOT=weak.ROOT
OUT=ROOT/'results/simulation_network/mechanistic_resourcebalance'
PROTOCOL=ROOT/'simulation_network/mechanistic_resourcebalance_protocol_zh.md'
VARIANTS=('weak_control','resource_selected')
EXC_U=(4.,6.,8.,12.)
INNER_SEED_OFFSET=87000001
SHARED_FIELDS=weak.SHARED_FIELDS
DEPENDENCY_FIELDS=weak.DEPENDENCY_FIELDS
SHAPE_FIELDS=model.SHAPE_FIELDS
SHAPE_SCORES=('peak_amplitude_error','peak_time_error_ms','postpeak_error')
serializable=weak.serializable
json_value=weak.json_value
write_json=weak.write_json
atomic_savez=weak.atomic_savez
conditional_selection=weak.conditional_selection
pack_result=weak.pack_result
pack_network=weak.pack_network
pack_fitted=weak.pack_fitted
restore_result=weak.restore_result
observed_counts=weak.observed_counts
score_result=weak.score_result


def inner_definitions(shrink=1.,state_fraction=0.,state_cross_fraction=0.,state_tau_s=.2):
    return [dict(name=f'u{u:g}',exc_u=u,shrink=float(shrink),state_fraction=float(state_fraction),
        state_cross_fraction=float(state_cross_fraction),state_tau_s=float(state_tau_s)) for u in EXC_U]


def add_guards(rows,target_rates):
    weak.add_guards(rows,target_rates)
    for row in rows:
        row['shape_valid']=bool(row['shape_valid'])
        for key in SHAPE_SCORES:
            reference=rows[0][key];value=row[key]
            row['reference_control_'+key]=reference
            row[key+'_guard_pass']=bool(row['shape_valid'] and weak.finite(reference) and weak.finite(value)
                and value<=reference+1e-10)
        row['eligible']=bool(row['eligible'] and row['shape_valid'] and all(row[key+'_guard_pass'] for key in SHAPE_SCORES))
    return rows


def read_parent(pair_index,fold):
    names=fit.coarse.PAIRS[pair_index];tag='_'.join(names);path=weak.OUT/f'{tag}_fold{fold}_fit.npz'
    manifest=json.loads((weak.OUT/'manifest.json').read_text())
    if fit.sha(path)!=manifest['output_fit_sha256'][path.name]:raise AssertionError('Frozen weak-state fit differs')
    fields=(*SHARED_FIELDS,'area','readout_indices','parameters_json','mechanism_json','pulses_by_area_json',
        'parent_currents','parent_regional_parameters','parent_family','parent_strength_ns','parent_candidate','parent_candidate_index',
        'arrival_s','rise_tau_s','archive_paths','archive_sha256','condition_shrink','state_fraction','state_cross_fraction','state_tau_s',
        'inner_fit_groups','inner_val_groups','inner_fit_rows','inner_val_rows','inner_bandwidth_json','final_bandwidth_json','mat_sources_json',
        'historical_current_archive_path','historical_current_archive_sha256','condition_parent_archive_path','condition_parent_archive_sha256')
    with np.load(path,allow_pickle=False) as z:
        saved={key:z[key].copy() for key in fields}
        saved.update({key:z[key].copy() for key in z.files if key.startswith(('inner_condition_','full_condition_'))})
    for name,digest in ((str(saved['archive_paths'][1]),str(saved['archive_sha256'][1])),
        (str(saved['historical_current_archive_path']),str(saved['historical_current_archive_sha256'])),
        (str(saved['condition_parent_archive_path']),str(saved['condition_parent_archive_sha256']))):
        if fit.sha(name)!=digest:raise AssertionError('Frozen historical raw archive differs')
    p=lif.Parameters(**json.loads(saved['parameters_json'].item()))
    mechanism=engine.combined.Mechanism(**json.loads(saved['mechanism_json'].item()))
    pulses=tuple(tuple(tuple(value) for value in area) for area in json.loads(saved['pulses_by_area_json'].item()))
    if mechanism.exc_u!=4.:raise AssertionError('Expected frozen parent E-resource u=4')
    return names,tag,path,saved,p,mechanism,pulses


def checkpoint_provenance(parent_path,balance_path=None):
    modules=(model,weak,factorial,engine,condition_model,scoring,timing,cross,cross.engine,fit,lif)
    sources={str(Path(module.__file__)):fit.sha(module.__file__) for module in modules}
    result=dict(driver_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),source_sha256=sources,
        parent_fit_sha256=fit.sha(parent_path),parent_manifest_sha256=fit.sha(weak.OUT/'manifest.json'),
        parent_delivery_sha256=fit.sha(weak.OUT/'delivery_manifest.json'))
    if balance_path is not None:result['balance_plan_sha256']=fit.sha(balance_path)
    return result


def pack_balance(arrays,balance):
    for key in ('exc_u','reference_exc_u','area_gains','common_gain','reference_integrals_s','new_integrals_s',
        'normalization_start_s','normalization_end_s'):
        arrays['resource_'+key]=balance[key]
    arrays['resource_profile_times_s']=balance['profile']['times']
    for key in model.PROFILE_KEYS:
        arrays['resource_profile_'+key]=balance['profile'][key]
        arrays['resource_reference_profile_'+key]=balance['reference_profile'][key]


def balance_plan(names,tag,fold,out,parent_path,saved,p,mechanism,pulses):
    """Freeze all four deterministic input hypotheses BEFORE any network run."""
    path=out/'balance_plans'/f'{tag}_fold{fold}_balance.npz';journal=path.with_suffix('.json')
    balances=[model.balance_profiles(p,pulses,mechanism,tuple(saved['rise_tau_s']),u) for u in EXC_U]
    arrays=dict(pair='/'.join(names),fold=fold,candidate_exc_u=np.asarray(EXC_U),
        parameters_json=json_value(asdict(p)),reference_mechanism_json=json_value(asdict(mechanism)),
        candidate_mechanism_json=np.array([json_value(asdict(value['mechanism'])) for value in balances]),
        pulses_by_area_json=json_value(pulses),rise_tau_s=saved['rise_tau_s'],parent_fit_sha256=fit.sha(parent_path),
        source_sha256=fit.sha(__file__),model_sha256=fit.sha(model.__file__),protocol_sha256=fit.sha(PROTOCOL))
    for index,balance in enumerate(balances):
        packed={};pack_balance(packed,balance)
        for key,value in packed.items():arrays[f'candidate{index}_'+key]=value
    expected=checkpoint_provenance(parent_path)
    cached=weak.cached_result(path,journal,expected)
    if cached is None:
        atomic_savez(path,arrays);write_json(journal,dict(provenance=expected,output_sha256=fit.sha(path),result=dict(path=str(path))))
    else:
        with np.load(path,allow_pickle=False) as old:
            if set(old.files)!=set(arrays):raise AssertionError('Frozen balance plan field set differs')
            for key,value in arrays.items():np.testing.assert_array_equal(old[key],value,err_msg=key)
    return path,balances


def simulate_setting(network,p,pulses,setting,fitted,conditions,seed,balance,taus):
    changed=model.apply_balance(network,balance)
    gain=condition_model.condition_gains(fitted,conditions,setting['shrink'])
    result=engine.simulate(changed,p,pulses,len(conditions),int(seed),balance['mechanism'],taus,
        condition_gain_by_trial_area=gain,state_fraction=setting['state_fraction'],
        state_cross_fraction=setting['state_cross_fraction'],state_tau_s=setting['state_tau_s'])
    return result,changed


def statistics(counts,area,conditions,groups,weights,target,real_counts,real_weights):
    stats=weak.evaluation_statistics(counts,area,conditions,groups,weights,target)
    stats.update(model.shape_metrics(counts,real_counts,area,weights,real_weights))
    return stats


def metric_row(stats,reports,**identity):
    return dict(**identity,kernel_score=float(np.mean([report['score'] for report in reports])),
        kernel_scores=np.array([report['score'] for report in reports]),mmd=float(np.mean([report['mmd'] for report in reports])),
        mean_rates=stats['mean_rates'],fano_distance=stats['fano_distance'],fano_valid=stats['fano_valid'],
        **{key:stats[key] for key in (*DEPENDENCY_FIELDS,*SHAPE_FIELDS)})


def raw_header(names,fold,parent_path,saved,p,balance,balance_path,setting):
    arrays=dict(pair='/'.join(names),fold=fold,setting_json=json_value(setting),parameters_json=json_value(asdict(p)),
        mechanism_json=json_value(asdict(balance['mechanism'])),reference_mechanism_json=saved['mechanism_json'],
        source_sha256=fit.sha(__file__),model_sha256=fit.sha(model.__file__),engine_sha256=fit.sha(engine.__file__),
        parent_fit_sha256=fit.sha(parent_path),balance_plan_path=str(balance_path),balance_plan_sha256=fit.sha(balance_path),
        parent_currents=saved['parent_currents'],parent_regional_parameters=saved['parent_regional_parameters'],
        parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'],
        area=saved['area'],readout_indices=saved['readout_indices'],arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],
        pulses_by_area_json=saved['pulses_by_area_json'])
    pack_balance(arrays,balance);return arrays


def inner_candidate(setting,balance,context):
    names,tag,fold,out,parent_path,balance_path,saved,p,pulses,networks,fitted,reference,target,real_counts,real_weights,conditions,groups,weights=context
    path=out/'inner_raw'/f'{tag}_fold{fold}_{setting["name"]}_raw.npz';journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=checkpoint_provenance(parent_path,balance_path);cached=weak.cached_result(path,journal,expected)
    if cached is not None:return cached
    arrays=raw_header(names,fold,parent_path,saved,p,balance,balance_path,setting)
    arrays.update(sim_conditions=conditions,sim_groups=groups,sim_weights=weights,bandwidth_json=json_value(reference['bandwidth']),
        simulation_seeds=saved['training_seeds']+INNER_SEED_OFFSET,graph_seeds=saved['train_graph_seeds'])
    pack_fitted(arrays,'condition_fit_',fitted);counts=[];reports=[]
    for graph,(network,seed) in enumerate(zip(networks,saved['training_seeds']+INNER_SEED_OFFSET)):
        result,changed=simulate_setting(network,p,pulses,setting,fitted,conditions,seed,balance,saved['rise_tau_s'])
        counts.append(observed_counts(result,changed,p));reports.append(score_result(reference,result,changed,conditions,groups,weights))
        pack_result(arrays,f'graph{graph}_',result);pack_network(arrays,f'graph{graph}_network_',changed)
        arrays[f'graph{graph}_resource_gain_by_unit']=model.gain_by_unit(network,balance)
        arrays[f'graph{graph}_parent_visual_current_exc_pa']=network['visual_current_exc_pa']
    counts=np.asarray(counts);stats=statistics(counts,saved['area'],conditions,groups,weights,target,real_counts,real_weights)
    row=metric_row(stats,reports,setting=setting['name'],**{key:value for key,value in setting.items() if key!='name'})
    arrays.update(counts10ms=counts,rates=stats['rates'],fano=stats['fano'],covariance=stats['covariance'],
        kernel_reports_json=json_value(reports),row_json=json_value(row),**{key:stats[key] for key in (*DEPENDENCY_FIELDS,*SHAPE_FIELDS)})
    atomic_savez(path,arrays);result=dict(row=serializable(row),archive_path=str(path),archive_sha256=fit.sha(path),setting=setting)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json_value(dict(status='inner_complete',pair='/'.join(names),fold=fold,setting=setting['name'],kernel_score=row['kernel_score'])),flush=True)
    return result


def weak_exact(result,archive,p,prefix,network):
    answer=factorial.parent_exact(result,archive,p,prefix,network);parent=restore_result(archive,p,prefix)
    for key in result:
        if key in parent:np.testing.assert_array_equal(result[key],parent[key],err_msg=key)
    return dict(**answer,all_shared_physical_fields_exact=True,all_shared_result_fields_exact=True)


def final_variant(name,setting,balance,context):
    names,tag,fold,out,parent_path,balance_path,saved,p,pulses,networks,outer_networks,fitted,train_reference,outer_reference,data,train,test=context
    path=out/'raw'/f'{tag}_fold{fold}_{name}_raw.npz';journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=checkpoint_provenance(parent_path,balance_path);cached=weak.cached_result(path,journal,expected)
    if cached is not None:return cached
    parent_archive=Path(str(saved['archive_paths'][1]));area=saved['area']
    arrays=raw_header(names,fold,parent_path,saved,p,balance,balance_path,setting)
    arrays.update(variant=name,weak_control_parent_archive_path=str(parent_archive),weak_control_parent_archive_sha256=fit.sha(parent_archive),
        bandwidth_json=json_value(outer_reference['bandwidth']))
    pack_fitted(arrays,'condition_fit_',fitted)
    counts=[];reports=[];outer_counts=[];outer_reports=[];outer_rows=[];train_hidden=[];outer_hidden=[];control=[]
    target=fit.target_statistics(data,train);actual_isi=fit.real_isi(data,test)
    for graph,(network,seed) in enumerate(zip(networks,saved['training_seeds'])):
        result,changed=simulate_setting(network,p,pulses,setting,fitted,saved['sim_train_conditions'],seed,balance,saved['rise_tau_s'])
        counts.append(observed_counts(result,changed,p));reports.append(score_result(train_reference,result,changed,saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights']))
        train_hidden.append(cross.hidden_diagnostics(result,changed,p))
        if name=='weak_control':
            with np.load(parent_archive,allow_pickle=False) as old:control.append(dict(split='train',graph=graph,**weak_exact(result,old,p,f'train_graph{graph}_',changed)))
        pack_result(arrays,f'train_graph{graph}_',result);pack_network(arrays,f'train_graph{graph}_network_',changed)
        arrays[f'train_graph{graph}_resource_gain_by_unit']=model.gain_by_unit(network,balance)
        arrays[f'train_graph{graph}_parent_visual_current_exc_pa']=network['visual_current_exc_pa']
    stats=statistics(np.asarray(counts),area,saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights'],
        target,data['binned_counts'][train],data['weights'][train])
    train_row=metric_row(stats,reports,variant=name)
    for graph,(network,seed) in enumerate(zip(outer_networks,saved['test_seeds'])):
        result,changed=simulate_setting(network,p,pulses,setting,fitted,saved['sim_conditions'],seed,balance,saved['rise_tau_s'])
        observed=engine.observed_result(result,changed);generated=fit.simulated_counts(observed,p,len(area))
        report=score_result(outer_reference,result,changed,saved['sim_conditions'],saved['sim_groups'],saved['sim_weights']);outer_reports.append(report)
        metrics,_,_,_,_=fit.evaluation(data['binned_counts'][test],generated,area,
            data['condition'][test],data['group'][test],data['weights'][test],saved['sim_conditions'],saved['sim_groups'],saved['sim_weights'],
            actual_isi,cross.simulated_isi(observed,area))
        shape=model.shape_metrics(generated[None],data['binned_counts'][test],area,saved['sim_weights'],data['weights'][test])
        outer_rows.append(dict(pair='/'.join(names),fold=fold,model=name,variant=name,graph_index=graph,
            graph_seed=int(saved['test_graph_seeds'][graph]),kernel_score=float(report['score']),mmd=float(report['mmd']),
            kernel_rr=report['summary_rows'][0]['rr'],kernel_ss=report['summary_rows'][0]['ss'],kernel_rs=report['summary_rows'][0]['rs'],
            **metrics,**{key:shape[key] for key in ('shape_valid',*SHAPE_SCORES)}))
        outer_counts.append(fit.simulated_counts(observed,p,len(area),.005));outer_hidden.append(cross.hidden_diagnostics(result,changed,p))
        if name=='weak_control':
            with np.load(parent_archive,allow_pickle=False) as old:control.append(dict(split='outer',graph=graph,**weak_exact(result,old,p,f'outer_graph{graph}_',changed)))
        pack_result(arrays,f'outer_graph{graph}_',result);pack_network(arrays,f'outer_graph{graph}_network_',changed)
        arrays[f'outer_graph{graph}_resource_gain_by_unit']=model.gain_by_unit(network,balance)
        arrays[f'outer_graph{graph}_parent_visual_current_exc_pa']=network['visual_current_exc_pa']
    arrays.update(train_counts10ms=np.asarray(counts),outer_counts5ms=np.asarray(outer_counts),training_rates=stats['rates'],
        training_fano=stats['fano'],training_covariance=stats['covariance'],training_row_json=json_value(train_row),
        outer_metrics_json=json_value(outer_rows),training_kernel_reports_json=json_value(reports),outer_kernel_reports_json=json_value(outer_reports),
        exact_parent_control_json=json_value(control),**{'training_'+key:stats[key] for key in (*DEPENDENCY_FIELDS,*SHAPE_FIELDS)})
    for split,values in (('training',train_hidden),('outer',outer_hidden)):
        for key in values[0]:arrays[split+'_'+key]=np.asarray([value[key] for value in values])
    atomic_savez(path,arrays)
    result=dict(training=serializable(train_row),outer=serializable(outer_rows),archive_path=str(path),archive_sha256=fit.sha(path),setting=setting,control=control)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json_value(dict(status='variant_complete',pair='/'.join(names),fold=fold,variant=name)),flush=True);return result


def process_job(job):
    pair_index,fold,out=job;names,tag,parent_path,saved,p,mechanism,pulses=read_parent(pair_index,fold)
    # All input hypotheses and their source fingerprint are persisted before
    # opening any checkpoint containing a model outcome.
    balance_path,balances=balance_plan(names,tag,fold,out,parent_path,saved,p,mechanism,pulses)
    destination=out/f'{tag}_fold{fold}_fit.npz';journal=out/f'{tag}_fold{fold}_journal.json';expected=checkpoint_provenance(parent_path,balance_path)
    cached=weak.cached_result(destination,journal,expected)
    if cached is not None:
        print(json_value(dict(status='reused_complete_case',pair='/'.join(names),fold=fold)),flush=True);return cached
    data=fit.real_data(names);area=saved['area'];test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    np.testing.assert_array_equal(data['area'],area)
    for key,mask in (('train_rows',train),('test_rows',test)):np.testing.assert_array_equal(data['source_rows'][mask],saved[key])
    if data['sources']!=json.loads(saved['mat_sources_json'].item()):raise AssertionError('Source MAT fingerprints differ')
    groups=np.unique(data['group'][train]);assert len(groups)==6
    inner_val_groups=groups[[1,4]];inner_val=train&np.isin(data['group'],inner_val_groups);inner_fit=train&~inner_val
    for key,value in (('inner_val_groups',inner_val_groups),('inner_fit_groups',np.unique(data['group'][inner_fit])),
        ('inner_fit_rows',data['source_rows'][inner_fit]),('inner_val_rows',data['source_rows'][inner_val])):np.testing.assert_array_equal(saved[key],value)
    inner_fitted=weak.fitted_from_saved(saved,'inner_condition_');fitted=weak.fitted_from_saved(saved,'full_condition_')
    np.testing.assert_array_equal(inner_fitted['fit_source_rows'],data['source_rows'][inner_fit]);np.testing.assert_array_equal(fitted['fit_source_rows'],data['source_rows'][train])
    raw=timing.real_population_events(names,design=data);real_fit=timing.subset_recordings(raw,inner_fit);real_val=timing.subset_recordings(raw,inner_val)
    inner_bandwidth=scoring.prepare_bandwidth(real_fit['measures'],real_fit['condition'],real_fit['group'],real_fit['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(inner_bandwidth)!=json_value(json.loads(saved['inner_bandwidth_json'].item())):raise AssertionError('Inherited INNER kernel bandwidth differs')
    reference=scoring.prepare_reference(real_val['measures'],real_val['condition'],real_val['group'],real_val['weights'],inner_bandwidth,required_conditions=np.arange(96))
    target=fit.target_statistics(data,inner_val);conditions=np.tile(np.arange(96),2);sim_groups=np.repeat(inner_val_groups,96);weights=np.ones(192)
    networks=weak.networks_from_parent(saved,p,saved['train_graph_seeds']);outer_networks=weak.networks_from_parent(saved,p,saved['test_graph_seeds'])
    definitions=inner_definitions(saved['condition_shrink'][1],saved['state_fraction'][1],saved['state_cross_fraction'][1],saved['state_tau_s'][1])
    context=(names,tag,fold,out,parent_path,balance_path,saved,p,pulses,networks,inner_fitted,reference,target,data['binned_counts'][inner_val],data['weights'][inner_val],conditions,sim_groups,weights)
    inner=[inner_candidate(setting,balance,context) for setting,balance in zip(definitions,balances)]
    rows=add_guards([dict(value['row']) for value in inner],target['rates']);selected_row,failed=conditional_selection(rows)
    selected=next(index for index,row in enumerate(rows) if row is selected_row)
    indices=(0,selected);settings=[dict(definitions[index],name=name) for index,name in zip(indices,VARIANTS)]
    # The INNER choice is immutable before final TRAIN or OUTER is evaluated.
    real_train=timing.subset_recordings(raw,train);real_outer=timing.subset_recordings(raw,test)
    final_bandwidth=scoring.prepare_bandwidth(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(final_bandwidth)!=json_value(json.loads(saved['final_bandwidth_json'].item())):raise AssertionError('Inherited final kernel bandwidth differs')
    train_reference=scoring.prepare_reference(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],final_bandwidth,required_conditions=np.arange(96))
    outer_reference=scoring.prepare_reference(real_outer['measures'],real_outer['condition'],real_outer['group'],real_outer['weights'],final_bandwidth,required_conditions=np.arange(96))
    final_context=(names,tag,fold,out,parent_path,balance_path,saved,p,pulses,networks,outer_networks,fitted,train_reference,outer_reference,data,train,test)
    finals=[final_variant(name,setting,balances[index],final_context) for name,setting,index in zip(VARIANTS,settings,indices)]
    final_rows=add_guards([dict(value['training']) for value in finals],fit.target_statistics(data,train)['rates'])
    outer=[dict(row,final_train_absolute_rate_closed=final_rows[index]['absolute_rate_closure_pass'],
        final_train_relative_eligible=final_rows[index]['eligible'],inner_choice_fixed=True) for index,value in enumerate(finals) for row in value['outer']]
    arrays={key:saved[key] for key in SHARED_FIELDS}
    arrays.update(pair='/'.join(names),fold=fold,area=area,readout_indices=saved['readout_indices'],n_observed=len(area),n_hidden=20,
        variant_names=np.array(VARIANTS),mechanism_names=np.array(VARIANTS),selected_variant_index=1,selected_variant='resource_selected',
        selected_mechanism_index=1,selected_mechanism='resource_selected',selected_candidate_index=selected,selected_candidate=definitions[selected]['name'],
        no_eligible_candidate=failed,candidate_names=np.array([setting['name'] for setting in definitions]),candidate_exc_u=np.array(EXC_U),
        parent_candidate=saved['parent_candidate'],parent_candidate_index=saved['parent_candidate_index'],parent_family=saved['parent_family'],
        parent_strength_ns=saved['parent_strength_ns'],parent_currents=saved['parent_currents'],parent_regional_parameters=saved['parent_regional_parameters'],
        parent_weakstate_fit_path=str(parent_path),parent_weakstate_fit_sha256=fit.sha(parent_path),
        weak_control_parent_archive_path=saved['archive_paths'][1],weak_control_parent_archive_sha256=saved['archive_sha256'][1],
        historical_current_archive_path=saved['historical_current_archive_path'],historical_current_archive_sha256=saved['historical_current_archive_sha256'],
        historical_condition_archive_path=saved['condition_parent_archive_path'],historical_condition_archive_sha256=saved['condition_parent_archive_sha256'],
        all_parameters=np.tile(saved['parent_currents'],(2,1)),all_mechanism_parameters=np.tile(saved['parent_currents'],(2,1)),
        parameters_json=json_value(asdict(p)),mechanism_json=json_value(asdict(balances[selected]['mechanism'])),
        reference_mechanism_json=saved['mechanism_json'],all_mechanism_json=np.array([json_value(asdict(balances[index]['mechanism'])) for index in indices]),
        pulses_by_area_json=json_value(pulses),arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],
        condition_shrink=np.array([setting['shrink'] for setting in settings]),state_fraction=np.array([setting['state_fraction'] for setting in settings]),
        state_cross_fraction=np.array([setting['state_cross_fraction'] for setting in settings]),state_tau_s=np.array([setting['state_tau_s'] for setting in settings]),
        exc_u=np.array([setting['exc_u'] for setting in settings]),resource_area_gains=np.array([balances[index]['area_gains'] for index in indices]),
        resource_common_gain=np.array([balances[index]['common_gain'] for index in indices]),
        resource_reference_integrals_s=balances[0]['reference_integrals_s'],resource_new_integrals_s=np.array([balances[index]['new_integrals_s'] for index in indices]),
        candidate_resource_area_gains=np.array([value['area_gains'] for value in balances]),candidate_resource_common_gain=np.array([value['common_gain'] for value in balances]),
        resource_normalization_start_s=0.,resource_normalization_end_s=.5,balance_plan_path=str(balance_path),balance_plan_sha256=fit.sha(balance_path),
        inner_fit_groups=saved['inner_fit_groups'],inner_val_groups=inner_val_groups,inner_fit_rows=saved['inner_fit_rows'],inner_val_rows=saved['inner_val_rows'],
        inner_sim_conditions=conditions,inner_sim_groups=sim_groups,inner_sim_weights=weights,inner_simulation_seeds=saved['training_seeds']+INNER_SEED_OFFSET,
        inner_bandwidth_json=json_value(inner_bandwidth),final_bandwidth_json=json_value(final_bandwidth),inner_settings_json=json_value(definitions),variant_settings_json=json_value(settings),
        inner_statistics_json=json_value(rows),final_training_statistics_json=json_value(final_rows),
        inner_archive_paths=np.array([value['archive_path'] for value in inner]),inner_archive_sha256=np.array([value['archive_sha256'] for value in inner]),
        archive_paths=np.array([value['archive_path'] for value in finals]),archive_sha256=np.array([value['archive_sha256'] for value in finals]),
        inner_candidate_eligible=np.array([row['eligible'] for row in rows]),inner_candidate_kernel_score=np.array([row['kernel_score'] for row in rows]),
        mat_sources_json=json_value(data['sources']),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
        resource_scope='Fixed known-reference START-profile E charge in[0,.5), no empirical PSTH/time input; stored multipliers must stay fixed for future pulse counterfactuals. Large transient amplitudes not clipped.',
        conditional_parent_training_scope='Frozen circuitry/current/condition/state choices reuse TRAIN and INNER groups; repeated explored OUTER folds. No independent end-to-end validation.')
    for key in ('absolute_rate_closure_pass','relative_rate_guard_pass','fano_valid','fano_guard_pass','dependency_valid','cross_r_guard_pass','covariance_guard_pass',
        'shape_valid','peak_amplitude_error_guard_pass','peak_time_error_ms_guard_pass','postpeak_error_guard_pass','eligible'):
        arrays['final_train_'+key]=np.array([row[key] for row in final_rows])
    arrays['final_train_relative_eligible']=arrays['final_train_eligible']
    for key in (*DEPENDENCY_FIELDS,*SHAPE_FIELDS):
        arrays['inner_'+key]=np.array([value['row'][key] for value in inner],dtype=bool if key in ('dependency_valid','shape_valid') else float)
    pack_fitted(arrays,'inner_condition_',inner_fitted);pack_fitted(arrays,'full_condition_',fitted)
    mapping=dict(all_train_counts='train_counts10ms',all_sim_counts5ms='outer_counts5ms',all_training_rates='training_rates',all_training_fano='training_fano',
        all_training_covariance='training_covariance',all_training_pool_rate_hz='training_pool_rate_hz',all_outer_pool_rate_hz='outer_pool_rate_hz',
        all_training_delivered_conductance_ns='training_delivered_conductance_ns',all_outer_delivered_conductance_ns='outer_delivered_conductance_ns')
    for public,key in mapping.items():
        values=[]
        for value in finals:
            with np.load(value['archive_path'],allow_pickle=False) as archive:values.append(archive[key])
        arrays[public]=np.asarray(values)
    arrays.update(all_mechanism_train_counts=arrays['all_train_counts'],sim_counts5ms=arrays['all_sim_counts5ms'][1],
        real_area_psth_hz=fit.area_curves(data['binned_counts'][test],area,data['weights'][test]),
        all_sim_area_psth_hz=np.array([[fit.area_curves(value.reshape(len(value),75,2,len(area)).sum(2),area,saved['sim_weights']) for value in variant] for variant in arrays['all_sim_counts5ms']]))
    arrays['sim_area_psth_hz']=arrays['all_sim_area_psth_hz'][1];atomic_savez(destination,arrays)
    choice=dict(pair='/'.join(names),fold=fold,selected_candidate_index=selected,selected_candidate=definitions[selected]['name'],exc_u=settings[1]['exc_u'],
        no_eligible_candidate=failed,inner_kernel_score=rows[selected]['kernel_score'],inner_control_kernel_score=rows[0]['kernel_score'],
        final_selected_absolute_rate_closed=final_rows[1]['absolute_rate_closure_pass'],final_selected_relative_eligible=final_rows[1]['eligible'])
    for key in ('cross_r_error','covariance_error',*SHAPE_SCORES):choice.update({'inner_'+key:rows[selected][key],'inner_control_'+key:rows[0][key]})
    result=dict(choice=serializable(choice),inner_candidates=[dict(pair='/'.join(names),fold=fold,**serializable(row)) for row in rows],
        final_training=[dict(pair='/'.join(names),fold=fold,**serializable(row)) for row in final_rows],outer=outer,sources=data['sources'])
    archives={value['archive_path']:value['archive_sha256'] for value in [*inner,*finals]};archives[str(balance_path)]=fit.sha(balance_path)
    write_json(journal,dict(provenance=expected,output_sha256=fit.sha(destination),archive_sha256=archives,result=result))
    print(json_value(dict(status='case_complete',**choice)),flush=True);return result


def verify_parent():
    weak.verify_parent();manifest=json.loads((weak.OUT/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['rows']['fits']!=16:raise AssertionError('Completed weak-state parent required')
    if manifest['script_sha256']!=fit.sha(weak.__file__):raise AssertionError('Frozen weak-state runner changed')
    for name,digest in manifest['input_sha256'].items():
        if fit.sha(name)!=digest:raise AssertionError('Frozen weak-state input changed: '+name)
    for name,digest in manifest['output_fit_sha256'].items():
        if fit.sha(weak.OUT/name)!=digest:raise AssertionError('Frozen weak-state fit changed: '+name)
    delivery=json.loads((weak.OUT/'delivery_manifest.json').read_text())
    if delivery['status']!='complete':raise AssertionError('Frozen weak-state delivery incomplete')
    for key in ('source_sha256','artifact_sha256'):
        for name,digest in delivery[key].items():
            if fit.sha(ROOT/name)!=digest:raise AssertionError('Frozen weak-state delivery changed: '+name)


def input_paths():
    paths=[Path(__file__),Path(model.__file__),PROTOCOL,weak.PROTOCOL,Path(weak.__file__),weak.OUT/'manifest.json',weak.OUT/'delivery_manifest.json']
    manifest=json.loads((weak.OUT/'manifest.json').read_text());paths.extend(Path(name) for name in manifest['input_sha256'])
    delivery=json.loads((weak.OUT/'delivery_manifest.json').read_text())
    for key in ('source_sha256','artifact_sha256'):paths.extend(ROOT/name for name in delivery[key])
    for names in fit.coarse.PAIRS:
        for fold in range(4):
            path=weak.OUT/f'{"_".join(names)}_fold{fold}_fit.npz';paths.extend((path,path.with_name(path.name.replace('_fit.npz','_journal.json'))))
            with np.load(path,allow_pickle=False) as saved:
                paths.extend((Path(str(saved['archive_paths'][1])),Path(str(saved['historical_current_archive_path'])),Path(str(saved['condition_parent_archive_path']))))
    return list(dict.fromkeys(paths))


def checks():
    assert EXC_U==(4.,6.,8.,12.) and VARIANTS==('weak_control','resource_selected')
    definitions=inner_definitions(.25,.1,.25,.2);assert len(definitions)==4
    assert all(row['shrink']==.25 and row['state_fraction']==.1 and row['state_cross_fraction']==.25 for row in definitions)
    rows=[dict(eligible=True,kernel_score=-1.),dict(eligible=True,kernel_score=-1.)];assert conditional_selection(rows)[0] is rows[0]
    for row in rows:row['eligible']=False
    assert conditional_selection(rows)==(rows[0],True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=6);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();checks()
    if args.check_only:print('Resource-balance grid and OFF selection contracts PASS; no model outcomes read.');return
    if not 1<=args.workers<=6:raise ValueError('Workers must be 1..6')
    verify_parent();hashes={str(path):fit.sha(path) for path in input_paths()};out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    execution=dict(script_sha256=fit.sha(__file__),input_sha256=hashes);execution_path=out/'execution_provenance.json'
    if execution_path.exists() and json.loads(execution_path.read_text())!=execution:raise AssertionError('Existing execution provenance differs')
    write_json(execution_path,execution);start=time.monotonic();jobs=[(pair,fold,out) for pair in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    inner=[row for result in results for row in result['inner_candidates']];outer=[row for result in results for row in result['outer']]
    training=[row for result in results for row in result['final_training']];choices=[result['choice'] for result in results]
    for name,rows in (('inner_candidates',inner),('outer_metrics',outer),('final_training',training),('selection',choices)):fit.write(out/f'{name}.csv',rows)
    excluded={'pair','fold','model','variant','graph_index','graph_seed','inner_choice_fixed','final_train_absolute_rate_closed','final_train_relative_eligible'}
    keys=[key for key in outer[0] if key not in excluded];summary=[]
    for pair in [*('/'.join(names) for names in fit.coarse.PAIRS),'all']:
        for variant in VARIANTS:
            take=[row for row in outer if row['model']==variant and (pair=='all' or row['pair']==pair)]
            summary.append(dict(pair=pair,model=variant,**{key:float(np.mean([row[key] for row in take])) for key in keys}))
    fit.write(out/'summary.csv',summary)
    for path,digest in hashes.items():
        if fit.sha(path)!=digest:raise AssertionError('Frozen input changed during run: '+path)
    verify_parent();fits={path.name:fit.sha(path) for path in sorted(out.glob('*_fit.npz'))}
    raw={str(path.relative_to(out)):fit.sha(path) for path in sorted((out/'raw').glob('*_raw.npz'))}
    inner_raw={str(path.relative_to(out)):fit.sha(path) for path in sorted((out/'inner_raw').glob('*_raw.npz'))}
    plans={str(path.relative_to(out)):fit.sha(path) for path in sorted((out/'balance_plans').glob('*_balance.npz'))}
    assert len(fits)==16 and len(raw)==32 and len(inner_raw)==64 and len(plans)==16
    manifest=dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=fits,
        raw_output_sha256=raw,inner_output_sha256=inner_raw,balance_plan_sha256=plans,
        mat_sha256={key:value for result in results for key,value in result['sources'].items()},variant_names=VARIANTS,
        rows=dict(fits=16,final_archives=32,inner_archives=64,balance_plans=16,inner_candidates=len(inner),final_training=len(training),outer=len(outer),selection=len(choices)),
        elapsed_seconds=time.monotonic()-start,actual_network_runs=256,
        physical='16cases x (4INNERsettings x 2graphs + 2finalvariants x 4graphs) =256 actual autonomous LIF simulations. OFF u4 exactly replays frozen weak-selected full events and states.',
        selection='Frozen condition/state/circuit choices; new paired INNER seed+87000001; u4/6/8/12 and known-input charge balance only. Rate/Fano, graphwise r/covariance and three shape constraints relative OFF. Eligible minimum 5ms rawtrial SS-2RS; OFF ties/fallback. Final flags/OUTER do not reselect.',
        input_budget='START samples in[0,.5); area kappa = old/new E-profile integrals; common kappa = sum(old)/sum(new). Multipliers fixed before any model outcome and must remain fixed for future pulses. Actual mechanism_json carries candidate exc_u; I and baselines unchanged. New transient amplitudes may exceed inherited static bounds; no clipping.',
        scope='Previously explored single-animal folds, reused ancestor/condition/state choices, and exploratory u-grid; no independent confirmation or unique brain-structure identification. Historical models are cached references, not new simulation runs.')
    write_json(out/'manifest.json',manifest);print(json_value(dict(status='complete',fits=16,inner_archives=64,final_archives=32,physical_runs=256)),flush=True)


if __name__=='__main__':main()
