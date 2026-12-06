"""Frozen-condition, weaker autonomous state comparison with TRAIN dependency guards.

This is conditional exploration on previously selected circuitry and condition
coefficients. No real trial spikes or temporal waveform is an input. Historical
factorial files remain immutable; every new final branch is actually simulated.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_factorial_experiment as factorial

cross=factorial.cross
fit=factorial.fit
lif=factorial.lif
engine=factorial.engine
condition_model=factorial.condition_model
scoring=factorial.scoring
timing=factorial.timing
ROOT=lif.ROOT
OUT=ROOT/'results/simulation_network/mechanistic_weakstate'
PROTOCOL=ROOT/'simulation_network/mechanistic_weakstate_protocol_zh.md'
VARIANTS=('condition','weak_selected')
INNER_SEED_OFFSET=86000001
DEPENDENCY_TOLERANCE=1e-10
SHARED_FIELDS=('real_counts5ms','real_conditions','real_groups','real_weights','real_train_counts',
    'real_train_conditions','real_train_groups','real_train_weights','sim_conditions','sim_groups','sim_weights',
    'sim_train_conditions','sim_train_groups','sim_train_weights','real_training_fano','real_test_fano',
    'real_test_covariance','train_graph_seeds','test_graph_seeds','training_seeds','test_seeds','train_rows',
    'test_rows','target_training_rates','unit_labels')
observed_counts=factorial.observed_counts
pack_result=factorial.pack_result
pack_network=factorial.pack_network
restore_result=factorial.restore_result
pack_fitted=factorial.pack_fitted
atomic_savez=factorial.atomic_savez
conditional_selection=factorial.conditional_selection
measures=factorial.measures
simulate_setting=factorial.simulate_setting
score_result=factorial.score_result


def inner_definitions(shrink=1.):
    return [dict(name='condition_off',shrink=float(shrink),state_fraction=0.,state_cross_fraction=0.,state_tau_s=.2),
        *[dict(name=f'weak_f{f:g}_c{c:g}',shrink=float(shrink),state_fraction=f,state_cross_fraction=c,state_tau_s=.2)
          for f in (.025,.05,.1,.2) for c in (0.,.25)]]


def dependency_metrics(covariances,target_covariance):
    """Integrated post-count residual dependencies, scored BEFORE graph averaging."""
    covariances=np.asarray(covariances,float);target=np.asarray(target_covariance,float)
    if covariances.ndim!=3 or covariances.shape[1:]!=(2,2) or target.shape!=(2,2):
        raise ValueError('Expected one 2x2 covariance per graph and one real 2x2 covariance')
    def correlation(cov):
        if not np.isfinite(cov).all() or np.any(np.diag(cov)<=0):return float('nan')
        return float(cov[0,1]/np.sqrt(cov[0,0]*cov[1,1]))
    real_r=correlation(target)
    graph_r=np.asarray([correlation(value) for value in covariances])
    graph_r_error=abs(graph_r-real_r)
    scale=np.sqrt(np.maximum(np.diag(target),.05))
    graph_cov_error=np.linalg.norm((covariances-target)/(scale[:,None]*scale[None,:]),axis=(1,2))
    valid=bool(np.isfinite(real_r) and np.isfinite(graph_r).all() and np.isfinite(graph_cov_error).all()
        and abs(real_r)<=1.+1e-12 and np.all(abs(graph_r)<=1.+1e-12))
    return dict(real_cross_r=real_r,graph_cross_r=graph_r,graph_cross_r_error=graph_r_error,
        graph_covariance_errors=graph_cov_error,cross_r_error=float(np.mean(graph_r_error)),
        covariance_error=float(np.mean(graph_cov_error)),dependency_valid=valid)


def finite(value):
    return value is not None and bool(np.isfinite(value))


def add_guards(rows,target_rates):
    """The first row is the paired condition-only/OFF control, on TRAIN only."""
    if not rows:raise ValueError('Condition-only control required')
    target=np.asarray(target_rates,float);control=np.asarray(rows[0]['mean_rates'],float)
    absolute=np.maximum(1.,.1*target);relative=np.maximum(absolute,abs(control-target)+.25)
    fano_reference=rows[0]['fano_distance']
    fano_limit=fano_reference+max(.2,.25*fano_reference) if finite(fano_reference) else None
    r_reference=rows[0]['cross_r_error'];cov_reference=rows[0]['covariance_error']
    for row in rows:
        error=abs(np.asarray(row['mean_rates'],float)-target)
        row.update(absolute_rate_closure_pass=bool(np.isfinite(error).all() and np.all(error<=absolute)),
            relative_rate_guard_pass=bool(np.isfinite(error).all() and np.all(error<=relative)),
            max_rate_violation=float(np.maximum(error/relative-1.,0.).max()),
            mean_relative_rate_error=float(np.mean(error/np.maximum(target,1.))),
            fano_guard_pass=bool(finite(row['fano_distance']) and finite(fano_limit) and row['fano_distance']<=fano_limit),
            kernel_score_finite=finite(row['kernel_score']),relative_rate_band=relative.copy(),absolute_rate_band=absolute.copy(),
            reference_condition_mean_rates=control.copy(),reference_condition_fano_distance=fano_reference,
            reference_condition_cross_r_error=r_reference,reference_condition_covariance_error=cov_reference,
            cross_r_guard_pass=bool(row['dependency_valid'] and finite(r_reference) and finite(row['cross_r_error'])
                and row['cross_r_error']<=r_reference+DEPENDENCY_TOLERANCE),
            covariance_guard_pass=bool(row['dependency_valid'] and finite(cov_reference) and finite(row['covariance_error'])
                and row['covariance_error']<=cov_reference+DEPENDENCY_TOLERANCE))
        row['eligible']=bool(row['relative_rate_guard_pass'] and row['fano_valid'] and row['fano_guard_pass']
            and row['kernel_score_finite'] and row['cross_r_guard_pass'] and row['covariance_guard_pass'])
    return rows


def serializable(value):
    if isinstance(value,np.ndarray):return serializable(value.tolist())
    if isinstance(value,np.generic):return serializable(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,dict):return {key:serializable(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [serializable(item) for item in value]
    return value


def json_value(value):return json.dumps(serializable(value),sort_keys=True,allow_nan=False)


def write_json(path,value):Path(path).write_text(json.dumps(serializable(value),indent=2,allow_nan=False)+'\n')


def fitted_from_saved(saved,prefix):
    return {key[len(prefix):]:value.copy() for key,value in saved.items() if key.startswith(prefix)}


def read_parent(pair_index,fold):
    names=fit.coarse.PAIRS[pair_index];tag='_'.join(names);path=factorial.OUT/f'{tag}_fold{fold}_fit.npz'
    manifest=json.loads((factorial.OUT/'manifest.json').read_text())
    if fit.sha(path)!=manifest['output_fit_sha256'][path.name]:raise AssertionError('Frozen factorial fit differs')
    fields=(*SHARED_FIELDS,'area','readout_indices','parameters_json','mechanism_json','pulses_by_area_json',
        'parent_currents','parent_regional_parameters','parent_family','parent_strength_ns','parent_candidate','parent_candidate_index',
        'arrival_s','rise_tau_s','archive_paths','archive_sha256','condition_shrink','selected_variant_index',
        'inner_fit_groups','inner_val_groups','inner_fit_rows','inner_val_rows','inner_bandwidth_json','final_bandwidth_json','mat_sources_json')
    with np.load(path,allow_pickle=False) as z:
        saved={key:z[key].copy() for key in fields}
        saved.update({key:z[key].copy() for key in z.files if key.startswith(('inner_condition_','full_condition_'))})
    for index in {0,1,int(saved['selected_variant_index'])}:
        if fit.sha(str(saved['archive_paths'][index]))!=str(saved['archive_sha256'][index]):raise AssertionError('Frozen historical raw archive differs')
    p=lif.Parameters(**json.loads(saved['parameters_json'].item()))
    mechanism=engine.combined.Mechanism(**json.loads(saved['mechanism_json'].item()))
    pulses=tuple(tuple(tuple(value) for value in area) for area in json.loads(saved['pulses_by_area_json'].item()))
    return names,tag,path,saved,p,mechanism,pulses


def networks_from_parent(saved,p,seeds):
    sizes=tuple(int(sum(saved['area']==a)) for a in (0,1));answer=[]
    for seed in seeds:
        original=lif.build_network(*sizes,p,seed=int(seed))
        network=engine.build_network(original,p,seed=int(seed),hidden_currents=saved['parent_regional_parameters'])
        answer.append(engine.configure(network,saved['parent_currents'],str(saved['parent_family']),float(saved['parent_strength_ns'])))
    return answer


def checkpoint_provenance(parent_path):
    modules=(factorial,engine,condition_model,scoring,timing,cross,cross.engine,fit,lif)
    sources={str(Path(module.__file__)):fit.sha(module.__file__) for module in modules}
    return dict(driver_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),source_sha256=sources,
        parent_fit_sha256=fit.sha(parent_path),parent_manifest_sha256=fit.sha(factorial.OUT/'manifest.json'),
        parent_delivery_sha256=fit.sha(factorial.OUT/'delivery_manifest.json'))


def cached_result(path,journal,expected):
    if not(path.exists() or journal.exists()):return None
    if not(path.exists() and journal.exists()):raise AssertionError('Partial checkpoint preserved; explicit recovery required')
    record=json.loads(journal.read_text())
    if record['provenance']!=expected or record['output_sha256']!=fit.sha(path):raise AssertionError('Checkpoint provenance differs')
    for name,digest in record.get('archive_sha256',{}).items():
        if fit.sha(name)!=digest:raise AssertionError('Checkpoint raw archive differs')
    return record['result']


def evaluation_statistics(counts,area,conditions,groups,weights,target):
    answer=factorial.evaluation_statistics(counts,area,conditions,groups,weights,target)
    answer.update(dependency_metrics(answer['covariance'],target['dispersion']['covariance']))
    return answer


DEPENDENCY_FIELDS=('real_cross_r','graph_cross_r','graph_cross_r_error','graph_covariance_errors',
    'cross_r_error','covariance_error','dependency_valid')


def inner_candidate(setting,context):
    names,tag,fold,out,parent_path,saved,p,mechanism,pulses,networks,fitted,reference,target,conditions,groups,weights=context
    path=out/'inner_raw'/f'{tag}_fold{fold}_{setting["name"]}_raw.npz';journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=checkpoint_provenance(parent_path);cached=cached_result(path,journal,expected)
    if cached is not None:return cached
    arrays=dict(pair='/'.join(names),fold=fold,setting_json=json_value(setting),parameters_json=json_value(asdict(p)),
        mechanism_json=json_value(asdict(mechanism)),source_sha256=fit.sha(__file__),engine_sha256=fit.sha(engine.__file__),
        parent_fit_sha256=fit.sha(parent_path),sim_conditions=conditions,sim_groups=groups,sim_weights=weights,
        area=saved['area'],readout_indices=saved['readout_indices'],bandwidth_json=json_value(reference['bandwidth']),
        parent_currents=saved['parent_currents'],parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'],
        simulation_seeds=saved['training_seeds']+INNER_SEED_OFFSET,graph_seeds=saved['train_graph_seeds'])
    pack_fitted(arrays,'condition_fit_',fitted);counts=[];reports=[]
    for graph,(network,seed) in enumerate(zip(networks,saved['training_seeds']+INNER_SEED_OFFSET)):
        result=simulate_setting(network,p,pulses,setting,fitted,conditions,seed,mechanism,saved['rise_tau_s'])
        counts.append(observed_counts(result,network,p));reports.append(score_result(reference,result,network,conditions,groups,weights))
        pack_result(arrays,f'graph{graph}_',result);pack_network(arrays,f'graph{graph}_network_',network)
    counts=np.asarray(counts);stats=evaluation_statistics(counts,saved['area'],conditions,groups,weights,target)
    row=dict(setting=setting['name'],**{key:value for key,value in setting.items() if key!='name'},
        kernel_score=float(np.mean([report['score'] for report in reports])),kernel_scores=np.array([report['score'] for report in reports]),
        mmd=float(np.mean([report['mmd'] for report in reports])),mean_rates=stats['mean_rates'],
        fano_distance=stats['fano_distance'],fano_valid=stats['fano_valid'],**{key:stats[key] for key in DEPENDENCY_FIELDS})
    arrays.update(counts10ms=counts,rates=stats['rates'],fano=stats['fano'],covariance=stats['covariance'],
        kernel_reports_json=json_value(reports),row_json=json_value(row),**{key:stats[key] for key in DEPENDENCY_FIELDS})
    atomic_savez(path,arrays)
    result=dict(row=serializable(row),archive_path=str(path),archive_sha256=fit.sha(path),setting=setting)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json_value(dict(status='inner_complete',pair='/'.join(names),fold=fold,setting=setting['name'],kernel_score=row['kernel_score'])),flush=True)
    return result


def condition_exact(result,archive,p,prefix,network):
    answer=factorial.parent_exact(result,archive,p,prefix,network)
    parent=restore_result(archive,p,prefix)
    # Beyond the previous physical-state identity, also compare the newly
    # retained gain/noise/final-current diagnostics whenever both have them.
    np.testing.assert_array_equal(result['state_fraction'],0.)
    np.testing.assert_array_equal(parent['state_fraction'],0.)
    for key in result:
        # The canonical OFF label uses c=0; the frozen control used c=.5.
        # With f=0 this allocation parameter cannot affect any physical field.
        if key in parent and key!='state_cross_fraction':np.testing.assert_array_equal(result[key],parent[key])
    return dict(**answer,all_shared_physical_fields_exact=True,
        zero_state_cross_fraction_metadata_only=True)


def final_variant(name,setting,context):
    names,tag,fold,out,parent_path,saved,p,mechanism,pulses,networks,outer_networks,fitted,train_reference,outer_reference,data,train,test=context
    path=out/'raw'/f'{tag}_fold{fold}_{name}_raw.npz';journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=checkpoint_provenance(parent_path);cached=cached_result(path,journal,expected)
    if cached is not None:return cached
    parent_archive=Path(str(saved['archive_paths'][1]));area=saved['area']
    arrays=dict(pair='/'.join(names),fold=fold,variant=name,setting_json=json_value(setting),area=area,
        parameters_json=json_value(asdict(p)),mechanism_json=json_value(asdict(mechanism)),
        source_sha256=fit.sha(__file__),engine_sha256=fit.sha(engine.__file__),parent_fit_sha256=fit.sha(parent_path),
        condition_parent_archive_path=str(parent_archive),condition_parent_archive_sha256=fit.sha(parent_archive),
        parent_currents=saved['parent_currents'],parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'],
        arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],readout_indices=saved['readout_indices'],
        bandwidth_json=json_value(outer_reference['bandwidth']))
    pack_fitted(arrays,'condition_fit_',fitted)
    train_counts=[];train_reports=[];outer_counts=[];outer_reports=[];outer_rows=[];train_hidden=[];outer_hidden=[];control=[]
    target=fit.target_statistics(data,train);actual_isi=fit.real_isi(data,test)
    for graph,(network,seed) in enumerate(zip(networks,saved['training_seeds'])):
        result=simulate_setting(network,p,pulses,setting,fitted,saved['sim_train_conditions'],seed,mechanism,saved['rise_tau_s'])
        train_counts.append(observed_counts(result,network,p))
        train_reports.append(score_result(train_reference,result,network,saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights']))
        train_hidden.append(cross.hidden_diagnostics(result,network,p))
        if name=='condition':
            with np.load(parent_archive,allow_pickle=False) as parent:control.append(dict(split='train',graph=graph,**condition_exact(result,parent,p,f'train_graph{graph}_',network)))
        pack_result(arrays,f'train_graph{graph}_',result);pack_network(arrays,f'train_graph{graph}_network_',network)
    stats=evaluation_statistics(np.asarray(train_counts),area,saved['sim_train_conditions'],saved['sim_train_groups'],saved['sim_train_weights'],target)
    train_row=dict(variant=name,kernel_score=float(np.mean([value['score'] for value in train_reports])),
        mmd=float(np.mean([value['mmd'] for value in train_reports])),mean_rates=stats['mean_rates'],
        fano_distance=stats['fano_distance'],fano_valid=stats['fano_valid'],**{key:stats[key] for key in DEPENDENCY_FIELDS})
    for graph,(network,seed) in enumerate(zip(outer_networks,saved['test_seeds'])):
        result=simulate_setting(network,p,pulses,setting,fitted,saved['sim_conditions'],seed,mechanism,saved['rise_tau_s'])
        observed=engine.observed_result(result,network);generated=fit.simulated_counts(observed,p,len(area))
        report=score_result(outer_reference,result,network,saved['sim_conditions'],saved['sim_groups'],saved['sim_weights']);outer_reports.append(report)
        metric,_,_,_,_=fit.evaluation(data['binned_counts'][test],generated,area,
            data['condition'][test],data['group'][test],data['weights'][test],saved['sim_conditions'],saved['sim_groups'],saved['sim_weights'],
            actual_isi,cross.simulated_isi(observed,area))
        outer_rows.append(dict(pair='/'.join(names),fold=fold,model=name,variant=name,graph_index=graph,
            graph_seed=int(saved['test_graph_seeds'][graph]),kernel_score=float(report['score']),mmd=float(report['mmd']),
            kernel_rr=report['summary_rows'][0]['rr'],kernel_ss=report['summary_rows'][0]['ss'],kernel_rs=report['summary_rows'][0]['rs'],**metric))
        outer_counts.append(fit.simulated_counts(observed,p,len(area),.005));outer_hidden.append(cross.hidden_diagnostics(result,network,p))
        if name=='condition':
            with np.load(parent_archive,allow_pickle=False) as parent:control.append(dict(split='outer',graph=graph,**condition_exact(result,parent,p,f'outer_graph{graph}_',network)))
        pack_result(arrays,f'outer_graph{graph}_',result);pack_network(arrays,f'outer_graph{graph}_network_',network)
    arrays.update(train_counts10ms=np.asarray(train_counts),outer_counts5ms=np.asarray(outer_counts),training_rates=stats['rates'],
        training_fano=stats['fano'],training_covariance=stats['covariance'],training_row_json=json_value(train_row),
        outer_metrics_json=json_value(outer_rows),training_kernel_reports_json=json_value(train_reports),
        outer_kernel_reports_json=json_value(outer_reports),exact_parent_control_json=json_value(control),
        **{'training_'+key:stats[key] for key in DEPENDENCY_FIELDS})
    for split,values in (('training',train_hidden),('outer',outer_hidden)):
        for key in values[0]:arrays[split+'_'+key]=np.asarray([value[key] for value in values])
    atomic_savez(path,arrays)
    result=dict(training=serializable(train_row),outer=serializable(outer_rows),archive_path=str(path),archive_sha256=fit.sha(path),setting=setting,control=control)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json_value(dict(status='variant_complete',pair='/'.join(names),fold=fold,variant=name)),flush=True)
    return result


def process_job(job):
    pair_index,fold,out=job;names,tag,parent_path,saved,p,mechanism,pulses=read_parent(pair_index,fold)
    destination=out/f'{tag}_fold{fold}_fit.npz';journal=out/f'{tag}_fold{fold}_journal.json';expected=checkpoint_provenance(parent_path)
    cached=cached_result(destination,journal,expected)
    if cached is not None:
        print(json_value(dict(status='reused_complete_case',pair='/'.join(names),fold=fold)),flush=True);return cached
    data=fit.real_data(names);area=saved['area'];test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    np.testing.assert_array_equal(data['area'],area);np.testing.assert_array_equal(data['source_rows'][train],saved['train_rows']);np.testing.assert_array_equal(data['source_rows'][test],saved['test_rows'])
    if data['sources']!=json.loads(saved['mat_sources_json'].item()):raise AssertionError('Source MAT fingerprints differ')
    groups=np.unique(data['group'][train]);assert len(groups)==6
    inner_val_groups=groups[[1,4]];inner_val=train&np.isin(data['group'],inner_val_groups);inner_fit=train&~inner_val
    for key,value in (('inner_val_groups',inner_val_groups),('inner_fit_groups',np.unique(data['group'][inner_fit])),
        ('inner_fit_rows',data['source_rows'][inner_fit]),('inner_val_rows',data['source_rows'][inner_val])):np.testing.assert_array_equal(saved[key],value)
    inner_fitted=fitted_from_saved(saved,'inner_condition_');fitted=fitted_from_saved(saved,'full_condition_')
    np.testing.assert_array_equal(inner_fitted['fit_source_rows'],data['source_rows'][inner_fit]);np.testing.assert_array_equal(fitted['fit_source_rows'],data['source_rows'][train])
    raw=timing.real_population_events(names,design=data);real_fit=timing.subset_recordings(raw,inner_fit);real_val=timing.subset_recordings(raw,inner_val)
    inner_bandwidth=scoring.prepare_bandwidth(real_fit['measures'],real_fit['condition'],real_fit['group'],real_fit['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(inner_bandwidth)!=json_value(json.loads(saved['inner_bandwidth_json'].item())):raise AssertionError('Inherited INNER kernel bandwidth differs')
    reference=scoring.prepare_reference(real_val['measures'],real_val['condition'],real_val['group'],real_val['weights'],inner_bandwidth,required_conditions=np.arange(96))
    inner_target=fit.target_statistics(data,inner_val);conditions=np.tile(np.arange(96),2);sim_groups=np.repeat(inner_val_groups,96);weights=np.ones(192)
    networks=networks_from_parent(saved,p,saved['train_graph_seeds']);outer_networks=networks_from_parent(saved,p,saved['test_graph_seeds'])
    definitions=inner_definitions(float(saved['condition_shrink'][1]))
    context=(names,tag,fold,out,parent_path,saved,p,mechanism,pulses,networks,inner_fitted,reference,inner_target,conditions,sim_groups,weights)
    inner=[inner_candidate(setting,context) for setting in definitions];rows=add_guards([dict(value['row']) for value in inner],inner_target['rates'])
    selected_row,selection_failed=conditional_selection(rows);selected=next(index for index,row in enumerate(rows) if row is selected_row)
    settings=[dict(definitions[index],name=name) for index,name in zip((0,selected),VARIANTS)]
    # Selection is fixed above. Full TRAIN and OUTER scores never revise it.
    real_train=timing.subset_recordings(raw,train);real_outer=timing.subset_recordings(raw,test)
    final_bandwidth=scoring.prepare_bandwidth(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(final_bandwidth)!=json_value(json.loads(saved['final_bandwidth_json'].item())):raise AssertionError('Inherited final kernel bandwidth differs')
    train_reference=scoring.prepare_reference(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],final_bandwidth,required_conditions=np.arange(96))
    outer_reference=scoring.prepare_reference(real_outer['measures'],real_outer['condition'],real_outer['group'],real_outer['weights'],final_bandwidth,required_conditions=np.arange(96))
    final_context=(names,tag,fold,out,parent_path,saved,p,mechanism,pulses,networks,outer_networks,fitted,train_reference,outer_reference,data,train,test)
    finals=[final_variant(name,setting,final_context) for name,setting in zip(VARIANTS,settings)]
    final_rows=add_guards([dict(value['training']) for value in finals],fit.target_statistics(data,train)['rates'])
    outer=[dict(row,final_train_absolute_rate_closed=final_rows[index]['absolute_rate_closure_pass'],
        final_train_relative_eligible=final_rows[index]['eligible'],inner_choice_fixed=True) for index,value in enumerate(finals) for row in value['outer']]
    historical_selected=int(saved['selected_variant_index']);arrays={key:saved[key] for key in SHARED_FIELDS}
    arrays.update(pair='/'.join(names),fold=fold,area=area,readout_indices=saved['readout_indices'],n_observed=len(area),n_hidden=20,
        variant_names=np.array(VARIANTS),mechanism_names=np.array(VARIANTS),selected_variant_index=1,selected_variant='weak_selected',
        selected_mechanism_index=1,selected_mechanism='weak_selected',selected_candidate_index=selected,selected_candidate=definitions[selected]['name'],
        no_eligible_candidate=selection_failed,candidate_names=np.array([setting['name'] for setting in definitions]),
        candidate_state_fraction=np.array([setting['state_fraction'] for setting in definitions]),candidate_state_cross_fraction=np.array([setting['state_cross_fraction'] for setting in definitions]),
        parent_candidate=saved['parent_candidate'],parent_candidate_index=saved['parent_candidate_index'],parent_family=saved['parent_family'],
        parent_strength_ns=saved['parent_strength_ns'],parent_currents=saved['parent_currents'],parent_regional_parameters=saved['parent_regional_parameters'],
        condition_parent_archive_path=saved['archive_paths'][1],condition_parent_archive_sha256=saved['archive_sha256'][1],
        historical_current_archive_path=saved['archive_paths'][0],historical_current_archive_sha256=saved['archive_sha256'][0],
        historical_selected_archive_path=saved['archive_paths'][historical_selected],historical_selected_archive_sha256=saved['archive_sha256'][historical_selected],
        historical_selected_variant_index=historical_selected,parent_factorial_fit_path=str(parent_path),parent_factorial_fit_sha256=fit.sha(parent_path),
        all_parameters=np.tile(saved['parent_currents'],(2,1)),all_mechanism_parameters=np.tile(saved['parent_currents'],(2,1)),
        parameters_json=json_value(asdict(p)),mechanism_json=json_value(asdict(mechanism)),pulses_by_area_json=json_value(pulses),
        arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],condition_shrink=np.array([setting['shrink'] for setting in settings]),
        state_fraction=np.array([setting['state_fraction'] for setting in settings]),state_cross_fraction=np.array([setting['state_cross_fraction'] for setting in settings]),state_tau_s=np.array([setting['state_tau_s'] for setting in settings]),
        inner_fit_groups=saved['inner_fit_groups'],inner_val_groups=inner_val_groups,inner_fit_rows=saved['inner_fit_rows'],inner_val_rows=saved['inner_val_rows'],
        inner_sim_conditions=conditions,inner_sim_groups=sim_groups,inner_sim_weights=weights,inner_simulation_seeds=saved['training_seeds']+INNER_SEED_OFFSET,
        inner_bandwidth_json=json_value(inner_bandwidth),final_bandwidth_json=json_value(final_bandwidth),inner_settings_json=json_value(definitions),variant_settings_json=json_value(settings),
        inner_statistics_json=json_value(rows),final_training_statistics_json=json_value(final_rows),
        inner_archive_paths=np.array([value['archive_path'] for value in inner]),inner_archive_sha256=np.array([value['archive_sha256'] for value in inner]),
        archive_paths=np.array([value['archive_path'] for value in finals]),archive_sha256=np.array([value['archive_sha256'] for value in finals]),
        inner_candidate_eligible=np.array([row['eligible'] for row in rows]),inner_candidate_kernel_score=np.array([row['kernel_score'] for row in rows]),
        mat_sources_json=json_value(data['sources']),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
        dependency_definition='0..500ms integrated condition/group residual population-count covariance; mean per-graph absolute r error and normalized Frobenius error; not zero-lag 5ms residual correlation.',
        conditional_parent_training_scope='Frozen circuitry/currents used sixTRAINgroups; frozen condition gamma previously selected on same innerVALgroups. This is conditional exploration, not independent end-to-end validation.')
    for key in ('absolute_rate_closure_pass','relative_rate_guard_pass','fano_valid','fano_guard_pass','dependency_valid','cross_r_guard_pass','covariance_guard_pass','eligible'):
        arrays['final_train_'+key]=np.array([row[key] for row in final_rows])
    arrays['final_train_relative_eligible']=arrays['final_train_eligible']
    for key in DEPENDENCY_FIELDS:
        arrays['inner_'+key]=np.array([value['row'][key] for value in inner],dtype=bool if key=='dependency_valid' else float)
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
    choice=dict(pair='/'.join(names),fold=fold,selected_candidate_index=selected,selected_candidate=definitions[selected]['name'],
        condition_shrink=settings[1]['shrink'],state_fraction=settings[1]['state_fraction'],state_cross_fraction=settings[1]['state_cross_fraction'],
        no_eligible_candidate=selection_failed,inner_kernel_score=rows[selected]['kernel_score'],inner_condition_kernel_score=rows[0]['kernel_score'],
        inner_cross_r_error=rows[selected]['cross_r_error'],inner_condition_cross_r_error=rows[0]['cross_r_error'],
        inner_covariance_error=rows[selected]['covariance_error'],inner_condition_covariance_error=rows[0]['covariance_error'],
        final_selected_absolute_rate_closed=final_rows[1]['absolute_rate_closure_pass'],final_selected_relative_eligible=final_rows[1]['eligible'])
    result=dict(choice=serializable(choice),inner_candidates=[dict(pair='/'.join(names),fold=fold,**serializable(row)) for row in rows],
        final_training=[dict(pair='/'.join(names),fold=fold,**serializable(row)) for row in final_rows],outer=outer,sources=data['sources'])
    archives={value['archive_path']:value['archive_sha256'] for value in [*inner,*finals]}
    write_json(journal,dict(provenance=expected,output_sha256=fit.sha(destination),archive_sha256=archives,result=result))
    print(json_value(dict(status='case_complete',**choice)),flush=True);return result


def verify_parent():
    factorial.verify_parent();manifest=json.loads((factorial.OUT/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['rows']['fits']!=16:raise AssertionError('Completed factorial parent required')
    if manifest['script_sha256']!=fit.sha(factorial.__file__):raise AssertionError('Frozen factorial runner changed')
    for name,digest in manifest['input_sha256'].items():
        if fit.sha(name)!=digest:raise AssertionError('Frozen factorial input changed: '+name)
    for name,digest in manifest['output_fit_sha256'].items():
        if fit.sha(factorial.OUT/name)!=digest:raise AssertionError('Frozen factorial fit changed: '+name)
    delivery=json.loads((factorial.OUT/'delivery_manifest.json').read_text())
    if delivery['status']!='complete':raise AssertionError('Frozen factorial delivery incomplete')
    for key in ('source_sha256','artifact_sha256'):
        for name,digest in delivery[key].items():
            if fit.sha(ROOT/name)!=digest:raise AssertionError('Frozen factorial delivery changed: '+name)


def input_paths():
    modules=(factorial,engine,condition_model,scoring,timing,cross,cross.engine,fit,lif)
    paths=[Path(__file__),PROTOCOL,factorial.PROTOCOL,factorial.OUT/'manifest.json',factorial.OUT/'delivery_manifest.json']
    paths.extend(Path(module.__file__) for module in modules)
    manifest=json.loads((factorial.OUT/'manifest.json').read_text());paths.extend(Path(name) for name in manifest['input_sha256'])
    delivery=json.loads((factorial.OUT/'delivery_manifest.json').read_text())
    for key in ('source_sha256','artifact_sha256'):paths.extend(ROOT/name for name in delivery[key])
    for names in fit.coarse.PAIRS:
        for fold in range(4):
            path=factorial.OUT/f'{"_".join(names)}_fold{fold}_fit.npz';paths.extend((path,path.with_name(path.name.replace('_fit.npz','_journal.json'))))
            with np.load(path,allow_pickle=False) as saved:
                paths.extend(Path(str(saved['archive_paths'][index])) for index in {0,1,int(saved['selected_variant_index'])})
    return list(dict.fromkeys(paths))


def checks():
    definitions=inner_definitions(.25);assert len(definitions)==9 and VARIANTS==('condition','weak_selected')
    assert [(row['state_fraction'],row['state_cross_fraction']) for row in definitions]==[(0.,0.),*[(f,c) for f in (.025,.05,.1,.2) for c in (0.,.25)]]
    assert all(row['shrink']==.25 and row['state_tau_s']==.2 for row in definitions)
    target=np.eye(2);candidates=np.array([[[1.,.5],[.5,1.]],[[1.,-.5],[-.5,1.]]])
    values=dependency_metrics(candidates,target);assert values['cross_r_error']==.5 and values['covariance_error']>0
    assert not dependency_metrics(np.array([[[1.,2.],[2.,1.]]]),target)['dependency_valid']
    rows=[dict(eligible=True,kernel_score=-1.),dict(eligible=True,kernel_score=-1.)];assert conditional_selection(rows)[0] is rows[0]
    for row in rows:row['eligible']=False
    assert conditional_selection(rows)==(rows[0],True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=6);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();checks()
    if args.check_only:print('Weak-state definitions, per-graph dependency errors, and OFF selection contracts PASS; no model outcomes read.');return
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
        for model in VARIANTS:
            take=[row for row in outer if row['model']==model and (pair=='all' or row['pair']==pair)]
            summary.append(dict(pair=pair,model=model,**{key:float(np.mean([row[key] for row in take])) for key in keys}))
    fit.write(out/'summary.csv',summary)
    for path,digest in hashes.items():
        if fit.sha(path)!=digest:raise AssertionError('Frozen input changed during run: '+path)
    verify_parent();fits={path.name:fit.sha(path) for path in sorted(out.glob('*_fit.npz'))}
    raw={str(path.relative_to(out)):fit.sha(path) for path in sorted((out/'raw').glob('*_raw.npz'))}
    inner_raw={str(path.relative_to(out)):fit.sha(path) for path in sorted((out/'inner_raw').glob('*_raw.npz'))}
    assert len(fits)==16 and len(raw)==32 and len(inner_raw)==144
    manifest=dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=fits,
        raw_output_sha256=raw,inner_output_sha256=inner_raw,mat_sha256={key:value for result in results for key,value in result['sources'].items()},
        variant_names=VARIANTS,rows=dict(fits=16,final_archives=32,inner_archives=144,inner_candidates=len(inner),final_training=len(training),outer=len(outer),selection=len(choices)),
        elapsed_seconds=time.monotonic()-start,actual_network_runs=416,
        physical='16cases x (9INNERsettings x 2graphs + 2finalvariants x 4graphs) =416 actual autonomous LIF simulations. Historical current/strong-selected comparisons are frozen references only.',
        selection='Conditional fixed-condition comparison: frozen gamma and coefficients, new paired INNER seed+86000001, 9 candidates including OFF; rate/Fano plus per-graph integrated residual r and normalized covariance errors <= OFF+1e-10. Eligible minimum rawtrial kernel SS-2RS; OFF ties/fallback. Final TRAIN flags and OUTER never reselect.',
        final_kernel='Rawtrial RBF joint observed population, tau5ms, bandwidth frozen on REAL fullTRAIN6 before OUTER; RR/SS only different groups and equal conditions/groups.',
        control='64 final condition-only draws physically simulated and all shared full observed/hidden events, physical states, gain/noise diagnostics exactly replay frozen factorial condition raw archives.',
        scope='Previously explored single-animal folds and reused parent/condition choices; no new independent validation. Spike-distribution similarity cannot uniquely identify brain structure. Shared noise preserves instantaneous marginal variance, not necessarily temporal spectrum.')
    write_json(out/'manifest.json',manifest);print(json_value(dict(status='complete',fits=16,inner_archives=144,final_archives=32,physical_runs=416)),flush=True)


if __name__=='__main__':main()
