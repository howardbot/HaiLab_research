"""First-spike objective: small input lags versus synthetic excitability spread.

The resource-selected parent and its charge multipliers stay frozen. Nine
actual inner arms are compared; only the selected final offspring is newly
simulated. The final control is an explicitly cached, fingerprinted parent.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_resourcebalance_experiment as parent
import mechanistic_firstlatency_metrics as metrics
import mechanistic_factorial_timing_report as first_helper

weak=parent.weak
fit=parent.fit
lif=parent.lif
engine=parent.engine
scoring=parent.scoring
timing=parent.timing
ROOT=parent.ROOT
OUT=ROOT/'results/simulation_network/mechanistic_firstlatency'
PROTOCOL=ROOT/'simulation_network/mechanistic_firstlatency_protocol_zh.md'
VARIANTS=('resource_control','latency_selected')
INNER_SEED_OFFSET=88000001
serializable=weak.serializable
json_value=weak.json_value
write_json=weak.write_json
atomic_savez=weak.atomic_savez
FIRST_FIELDS=('first_early_mae','first_legacy_mae','first_full_mae','first_no_spike_mae','first_cond25_mae')


def inner_definitions():
    return [dict(name='off',arrival_shift_s=[0.,0.],baseline_sd_pa=0.),
        dict(name='cip_minus4',arrival_shift_s=[-.004,0.],baseline_sd_pa=0.),
        dict(name='cip_plus4',arrival_shift_s=[.004,0.],baseline_sd_pa=0.),
        dict(name='v3a_minus4',arrival_shift_s=[0.,-.004],baseline_sd_pa=0.),
        dict(name='v3a_plus4',arrival_shift_s=[0.,.004],baseline_sd_pa=0.),
        *[dict(name=f'baseline_sd{sd:g}',arrival_shift_s=[0.,0.],baseline_sd_pa=sd) for sd in (20.,40.,60.,80.)]]


def shifted_pulses(p,pulses,offsets):
    """Shift onset only in (onset,duration) tuples; preserve duration exactly."""
    answer=[]
    for area,shift in zip(pulses,offsets):
        if shift==0.:answer.append(area);continue
        steps=int(round(shift/p.dt_s))
        if not np.isclose(steps*p.dt_s,shift,rtol=0,atol=1e-12):raise ValueError('On-grid input shift required')
        latest=max(value[0]+value[1] for value in area)+abs(shift)+2*p.dt_s
        grid=p.start_s+np.arange(int(np.ceil((latest-p.start_s)/p.dt_s))+2)*p.dt_s
        changed=[]
        for left,duration in area:
            indices=np.searchsorted(grid,[left,left+duration],side='left')
            moved=indices+steps
            low=max(grid[moved[0]-1],grid[moved[1]-1]-duration)
            high=min(grid[moved[0]],grid[moved[1]]-duration)
            candidates=[float(left+steps*p.dt_s),float((low+high)/2),float(high)]
            for value in tuple(candidates):
                candidates.extend((float(np.nextafter(value,-np.inf)),float(np.nextafter(value,np.inf))))
            onset=next((value for value in candidates
                if np.array_equal(np.searchsorted(grid,[value,value+duration],side='left'),moved)),None)
            if onset is None:raise AssertionError('Could not preserve both shifted START edges and exact pulse duration')
            changed.append((onset,duration))
        answer.append(tuple(changed))
    return tuple(answer)


def read_parent(pair_index,fold):
    names=fit.coarse.PAIRS[pair_index];tag='_'.join(names);path=parent.OUT/f'{tag}_fold{fold}_fit.npz'
    manifest=json.loads((parent.OUT/'manifest.json').read_text())
    if fit.sha(path)!=manifest['output_fit_sha256'][path.name]:raise AssertionError('Resource parent fit differs')
    fields=(*parent.SHARED_FIELDS,'area','readout_indices','parameters_json','mechanism_json','reference_mechanism_json','pulses_by_area_json',
        'parent_currents','parent_regional_parameters','parent_family','parent_strength_ns','parent_candidate','parent_candidate_index',
        'arrival_s','rise_tau_s','archive_paths','archive_sha256','condition_shrink','state_fraction','state_cross_fraction','state_tau_s',
        'inner_fit_groups','inner_val_groups','inner_fit_rows','inner_val_rows','inner_bandwidth_json','final_bandwidth_json','mat_sources_json',
        'historical_current_archive_path','historical_current_archive_sha256','historical_condition_archive_path','historical_condition_archive_sha256',
        'exc_u','resource_area_gains','resource_common_gain','resource_reference_integrals_s','resource_new_integrals_s')
    with np.load(path,allow_pickle=False) as z:
        saved={key:z[key].copy() for key in fields}
        saved.update({key:z[key].copy() for key in z.files if key.startswith(('inner_condition_','full_condition_'))})
    raw=Path(str(saved['archive_paths'][1]))
    if fit.sha(raw)!=str(saved['archive_sha256'][1]):raise AssertionError('Frozen resource-selected raw differs')
    p=lif.Parameters(**json.loads(str(saved['parameters_json'])))
    mechanism=engine.combined.Mechanism(**json.loads(str(saved['mechanism_json'])))
    pulses=tuple(tuple(tuple(value) for value in area) for area in json.loads(str(saved['pulses_by_area_json'])))
    balance=dict(exc_u=float(saved['exc_u'][1]),area_gains=saved['resource_area_gains'][1],common_gain=float(saved['resource_common_gain'][1]),mechanism=mechanism)
    if mechanism.exc_u!=balance['exc_u']:raise AssertionError('Selected actual E resource mechanism differs')
    return names,tag,path,raw,saved,p,mechanism,pulses,balance


def checkpoint_provenance(parent_path):
    modules=(metrics,first_helper,parent,parent.model,weak,parent.factorial,engine,parent.condition_model,scoring,timing,parent.cross,fit,lif)
    return dict(driver_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_fit_sha256=fit.sha(parent_path),
        parent_manifest_sha256=fit.sha(parent.OUT/'manifest.json'),parent_delivery_sha256=fit.sha(parent.OUT/'delivery_manifest.json'),
        source_sha256={str(Path(module.__file__)):fit.sha(module.__file__) for module in modules})


def first_reference(first,area,conditions,groups,weights):
    return metrics.first_cdf(first,area,first_helper.balanced_weights(conditions,groups,weights))


def metric_data(results,networks,c,split,reference):
    """One definition for fresh draws and the explicitly cached control."""
    saved=c['saved'];data=c['data'];mask=c[split];area=saved['area'];outer=split=='test'
    conditions=saved['sim_conditions'] if outer else saved['sim_train_conditions']
    groups=saved['sim_groups'] if outer else saved['sim_train_groups'];weights=saved['sim_weights'] if outer else saved['sim_train_weights']
    if split=='inner':conditions=c['inner_conditions'];groups=c['inner_groups'];weights=c['inner_weights']
    counts=[];fine=[];reports=[];firsts=[];unitcounts=[];cdfs=[];baseline_rates=[];hidden=[];outer_rows=[]
    first_real=first_reference(c['real_first'][mask],area,data['condition'][mask],data['group'][mask],data['weights'][mask])
    actual_isi=fit.real_isi(data,mask) if outer else None
    for graph,(result,network) in enumerate(zip(results,networks)):
        observed=engine.observed_result(result,network);count=fit.simulated_counts(observed,c['p'],len(area));counts.append(count)
        fine.append(fit.simulated_counts(observed,c['p'],len(area),.005));reports.append(parent.score_result(reference,result,network,conditions,groups,weights))
        first,number=first_helper.first_and_counts(result,len(conditions),len(area));firsts.append(first);unitcounts.append(number)
        cdfs.append(first_reference(first,area,conditions,groups,weights));baseline_rates.append(count[:,:25].sum((0,1))/len(count)/.25)
        hidden.append(parent.cross.hidden_diagnostics(result,network,c['p']))
        if outer:
            metric,_,_,_,_=fit.evaluation(data['binned_counts'][mask],count,area,data['condition'][mask],data['group'][mask],data['weights'][mask],
                conditions,groups,weights,actual_isi,parent.cross.simulated_isi(observed,area))
            shape=parent.model.shape_metrics(count[None],data['binned_counts'][mask],area,weights,data['weights'][mask])
            first_metric=metrics.first_metrics(np.asarray(cdfs[-1:]),first_real)
            outer_rows.append(dict(pair='/'.join(c['names']),fold=c['fold'],graph_index=graph,graph_seed=int(saved['test_graph_seeds'][graph]),
                kernel_score=float(reports[-1]['score']),mmd=float(reports[-1]['mmd']),**metric,
                **{key:shape[key] for key in ('shape_valid',*parent.SHAPE_SCORES)},**{key:first_metric[key] for key in FIRST_FIELDS}))
    counts=np.asarray(counts);stats=parent.statistics(counts,area,conditions,groups,weights,fit.target_statistics(data,mask),data['binned_counts'][mask],data['weights'][mask])
    row=parent.metric_row(stats,reports);row.update(metrics.first_metrics(np.asarray(cdfs),first_real))
    arrays=dict(counts10ms=counts,counts5ms=np.asarray(fine),rates=stats['rates'],fano=stats['fano'],covariance=stats['covariance'],
        first_times_s=np.asarray(firsts),first_unit_counts=np.asarray(unitcounts),first_cdf=np.asarray(cdfs),real_first_cdf=first_real,
        first_thresholds_s=metrics.THRESHOLDS_S,baseline_unit_rates_hz=np.asarray(baseline_rates),
        kernel_reports_json=json_value(reports),row_json=json_value(row),**{key:stats[key] for key in (*parent.DEPENDENCY_FIELDS,*parent.SHAPE_FIELDS)})
    for key in FIRST_FIELDS:
        arrays[key]=row[key];arrays['graph_'+key]=row['graph_'+key]
    for key in hidden[0]:arrays[key]=np.asarray([value[key] for value in hidden])
    return dict(row=serializable(row),arrays=arrays,outer=serializable(outer_rows))


def transformed_networks(c,seeds,setting):
    answer=[]
    for original in weak.networks_from_parent(c['saved'],c['p'],seeds):
        resource=parent.model.apply_balance(original,c['balance'])
        answer.append(metrics.apply_baseline_spread(resource,setting['baseline_sd_pa']))
    return answer


def raw_header(c,setting,pulses):
    saved=c['saved'];profile=engine.regional.vector_profiles(c['p'],pulses,c['mechanism'],saved['rise_tau_s'])
    arrays=dict(pair='/'.join(c['names']),fold=c['fold'],setting_json=json_value(setting),parameters_json=saved['parameters_json'],
        mechanism_json=saved['mechanism_json'],source_sha256=fit.sha(__file__),metrics_sha256=fit.sha(metrics.__file__),
        engine_sha256=fit.sha(engine.__file__),parent_fit_sha256=fit.sha(c['parent_path']),area=saved['area'],readout_indices=saved['readout_indices'],
        parent_currents=saved['parent_currents'],parent_regional_parameters=saved['parent_regional_parameters'],
        parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'],
        pulses_by_area_json=json_value(pulses),parent_pulses_by_area_json=saved['pulses_by_area_json'],
        arrival_shift_s=setting['arrival_shift_s'],baseline_sd_pa=setting['baseline_sd_pa'],baseline_rank_seed_offset=88100001,
        arrival_s=saved['arrival_s']+setting['arrival_shift_s'],rise_tau_s=saved['rise_tau_s'],
        resource_exc_u=c['balance']['exc_u'],resource_area_gains=c['balance']['area_gains'],resource_common_gain=c['balance']['common_gain'],
        resource_reference_integrals_s=saved['resource_reference_integrals_s'],resource_parent_new_integrals_s=saved['resource_new_integrals_s'][1],
        input_profile_times_s=profile['times'])
    for key in parent.model.PROFILE_KEYS:arrays['input_profile_'+key]=profile[key]
    return arrays


def simulate_draws(c,setting,seeds,graph_seeds,conditions,arrays,prefix):
    pulses=shifted_pulses(c['p'],c['pulses'],setting['arrival_shift_s']);networks=transformed_networks(c,graph_seeds,setting)
    results=[];saved=c['saved'];fitted=c['inner_fitted'] if prefix=='graph' else c['fitted']
    gain=parent.condition_model.condition_gains(fitted,conditions,float(saved['condition_shrink'][1]))
    for graph,(network,seed) in enumerate(zip(networks,seeds)):
        result=engine.simulate(network,c['p'],pulses,len(conditions),int(seed),c['mechanism'],saved['rise_tau_s'],
            condition_gain_by_trial_area=gain,state_fraction=float(saved['state_fraction'][1]),
            state_cross_fraction=float(saved['state_cross_fraction'][1]),state_tau_s=float(saved['state_tau_s'][1]))
        results.append(result);parent.pack_result(arrays,f'{prefix}{graph}_',result);parent.pack_network(arrays,f'{prefix}{graph}_network_',network)
        base=weak.networks_from_parent(saved,c['p'],[graph_seeds[graph]])[0]
        arrays[f'{prefix}{graph}_baseline_offsets_pa']=network['baseline_current_pa']-base['baseline_current_pa']
    return results,networks


def pre25_exact(result,old,p,prefix):
    previous=parent.restore_result(old,p,prefix)
    for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
        np.testing.assert_array_equal(result[key][result['spike_time_s']<=.025+1e-12],previous[key][previous['spike_time_s']<=.025+1e-12])
    take=result['trace_times_s']<=.025+1e-12
    for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','adaptation_trace_pa','current_trace_pa','visual_current_trace_pa'):
        np.testing.assert_array_equal(result[key][take],previous[key][take])
    return dict(full_observed_hidden_prefix25_exact=True)


def inner_candidate(c,setting,reference):
    tag=c['tag'];fold=c['fold'];out=c['out'];path=out/'inner_raw'/f'{tag}_fold{fold}_{setting["name"]}_raw.npz'
    journal=path.with_name(path.name.replace('_raw.npz','_journal.json'));expected=checkpoint_provenance(c['parent_path'])
    cached=weak.cached_result(path,journal,expected)
    if cached is not None:return cached
    pulses=shifted_pulses(c['p'],c['pulses'],setting['arrival_shift_s']);arrays=raw_header(c,setting,pulses)
    parent.pack_fitted(arrays,'condition_fit_',c['inner_fitted'])
    results,networks=simulate_draws(c,setting,c['saved']['training_seeds']+INNER_SEED_OFFSET,c['saved']['train_graph_seeds'],c['inner_conditions'],arrays,'graph')
    report=metric_data(results,networks,c,'inner',reference);row=dict(report['row'],setting=setting['name'],**{k:v for k,v in setting.items() if k!='name'})
    checks=[]
    if setting['baseline_sd_pa']==0 and setting['name']!='off':
        control=out/'inner_raw'/f'{tag}_fold{fold}_off_raw.npz'
        with np.load(control,allow_pickle=False) as old:
            np.testing.assert_array_equal(report['arrays']['first_cdf'][:,:,4],old['first_cdf'][:,:,4])
            for graph,result in enumerate(results):checks.append(pre25_exact(result,old,c['p'],f'graph{graph}_'))
    arrays.update(report['arrays']);arrays.update(sim_conditions=c['inner_conditions'],sim_groups=c['inner_groups'],sim_weights=c['inner_weights'],
        simulation_seeds=c['saved']['training_seeds']+INNER_SEED_OFFSET,graph_seeds=c['saved']['train_graph_seeds'],
        row_json=json_value(row),prefix25_checks_json=json_value(checks),bandwidth_json=json_value(reference['bandwidth']))
    atomic_savez(path,arrays);result=dict(row=serializable(row),archive_path=str(path),archive_sha256=fit.sha(path),setting=setting)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json_value(dict(status='inner_complete',pair='/'.join(c['names']),fold=fold,setting=setting['name'],first_early_mae=row['first_early_mae'])),flush=True);return result


def final_selected(c,setting,train_reference,outer_reference):
    path=c['out']/'raw'/f'{c["tag"]}_fold{c["fold"]}_latency_selected_raw.npz';journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=checkpoint_provenance(c['parent_path']);cached=weak.cached_result(path,journal,expected)
    if cached is not None:return cached
    pulses=shifted_pulses(c['p'],c['pulses'],setting['arrival_shift_s']);arrays=raw_header(c,setting,pulses);arrays['variant']='latency_selected'
    parent.pack_fitted(arrays,'condition_fit_',c['fitted']);reports={};controls=[]
    for split,stem,seeds,graph_seeds,conditions,reference in (
        ('train','train_graph',c['saved']['training_seeds'],c['saved']['train_graph_seeds'],c['saved']['sim_train_conditions'],train_reference),
        ('test','outer_graph',c['saved']['test_seeds'],c['saved']['test_graph_seeds'],c['saved']['sim_conditions'],outer_reference)):
        results,networks=simulate_draws(c,setting,seeds,graph_seeds,conditions,arrays,stem)
        reports[split]=metric_data(results,networks,c,split,reference)
        with np.load(c['parent_archive'],allow_pickle=False) as old:
            for graph,result in enumerate(results):
                if setting['name']=='off':controls.append(dict(split=split,graph=graph,**parent.weak_exact(result,old,c['p'],f'{stem}{graph}_',networks[graph])))
                elif setting['baseline_sd_pa']==0:controls.append(dict(split=split,graph=graph,**pre25_exact(result,old,c['p'],f'{stem}{graph}_')))
    arrays['exact_parent_control_json']=json_value(controls)
    for split,public in (('train','training'),('test','outer')):
        for key,value in reports[split]['arrays'].items():arrays[public+'_'+key]=value
    arrays['train_counts10ms']=reports['train']['arrays']['counts10ms'];arrays['outer_counts5ms']=reports['test']['arrays']['counts5ms']
    arrays['training_row_json']=json_value(reports['train']['row']);arrays['outer_metrics_json']=json_value(reports['test']['outer'])
    atomic_savez(path,arrays)
    result=dict(training=reports['train']['row'],outer=reports['test']['outer'],archive_path=str(path),archive_sha256=fit.sha(path),setting=setting)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json_value(dict(status='final_complete',pair='/'.join(c['names']),fold=c['fold'],setting=setting['name'])),flush=True);return result


def process_job(job):
    pair_index,fold,out=job;names,tag,parent_path,parent_archive,saved,p,mechanism,pulses,balance=read_parent(pair_index,fold)
    path=out/f'{tag}_fold{fold}_fit.npz';journal=out/f'{tag}_fold{fold}_journal.json';expected=checkpoint_provenance(parent_path)
    cached=weak.cached_result(path,journal,expected)
    if cached is not None:return cached
    data=fit.real_data(names);test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test;groups=np.unique(data['group'][train])
    inner=train&np.isin(data['group'],groups[[1,4]]);inner_fit=train&~inner
    for key,mask in (('train_rows',train),('test_rows',test),('inner_val_rows',inner),('inner_fit_rows',inner_fit)):
        np.testing.assert_array_equal(saved[key],data['source_rows'][mask])
    if data['sources']!=json.loads(str(saved['mat_sources_json'])):raise AssertionError('Real recording fingerprints differ')
    real_first,_=first_helper.real_first_and_counts(names,data)
    c=dict(names=names,tag=tag,fold=fold,out=out,parent_path=parent_path,parent_archive=parent_archive,saved=saved,p=p,
        mechanism=mechanism,pulses=pulses,balance=balance,data=data,test=test,train=train,inner=inner,real_first=real_first,
        fitted=weak.fitted_from_saved(saved,'full_condition_'),inner_fitted=weak.fitted_from_saved(saved,'inner_condition_'),
        inner_conditions=np.tile(np.arange(96),2),inner_groups=np.repeat(groups[[1,4]],96),inner_weights=np.ones(192))
    raw=timing.real_population_events(names,design=data);fit_raw=timing.subset_recordings(raw,inner_fit);val_raw=timing.subset_recordings(raw,inner)
    band=scoring.prepare_bandwidth(fit_raw['measures'],fit_raw['condition'],fit_raw['group'],fit_raw['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(band)!=json_value(json.loads(str(saved['inner_bandwidth_json']))):raise AssertionError('Inner bandwidth differs')
    reference=scoring.prepare_reference(val_raw['measures'],val_raw['condition'],val_raw['group'],val_raw['weights'],band,required_conditions=np.arange(96))
    definitions=inner_definitions();inner_results=[inner_candidate(c,setting,reference) for setting in definitions]
    rows,selected,failed=metrics.choose([value['row'] for value in inner_results],fit.target_statistics(data,inner)['rates']);setting=definitions[selected]
    real_train=timing.subset_recordings(raw,train);real_test=timing.subset_recordings(raw,test)
    final_band=scoring.prepare_bandwidth(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(final_band)!=json_value(json.loads(str(saved['final_bandwidth_json']))):raise AssertionError('Final bandwidth differs')
    train_ref=scoring.prepare_reference(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],final_band,required_conditions=np.arange(96))
    outer_ref=scoring.prepare_reference(real_test['measures'],real_test['condition'],real_test['group'],real_test['weights'],final_band,required_conditions=np.arange(96))
    # The parent control below is an explicit read-only reference, not a run.
    control={};off=definitions[0]
    with np.load(parent_archive,allow_pickle=False) as archive:
        for split,prefix,graph_seeds,ref in (('train','train_graph',saved['train_graph_seeds'],train_ref),('test','outer_graph',saved['test_graph_seeds'],outer_ref)):
            results=[parent.restore_result(archive,p,f'{prefix}{graph}_') for graph in range(2)]
            control[split]=metric_data(results,transformed_networks(c,graph_seeds,off),c,split,ref)
    final=final_selected(c,setting,train_ref,outer_ref)
    training,_,_=metrics.choose([control['train']['row'],final['training']],fit.target_statistics(data,train)['rates'])
    outer=[]
    for i,values in enumerate((control['test']['outer'],final['outer'])):
        outer.extend(dict(value,model=VARIANTS[i],variant=VARIANTS[i],archive_is_cached=i==0,inner_choice_fixed=True,
            final_train_relative_eligible=training[i]['eligible']) for value in values)
    arrays={key:saved[key] for key in parent.SHARED_FIELDS}
    arrays.update(pair='/'.join(names),fold=fold,area=saved['area'],readout_indices=saved['readout_indices'],n_observed=len(saved['area']),n_hidden=20,
        parameters_json=saved['parameters_json'],mechanism_json=saved['mechanism_json'],reference_mechanism_json=saved['reference_mechanism_json'],
        variant_names=np.array(VARIANTS),mechanism_names=np.array(VARIANTS),selected_variant_index=1,selected_variant='latency_selected',
        selected_candidate_index=selected,selected_candidate=setting['name'],no_eligible_candidate=failed,
        candidate_names=np.array([value['name'] for value in definitions]),candidate_arrival_shift_s=np.array([value['arrival_shift_s'] for value in definitions]),
        candidate_baseline_sd_pa=np.array([value['baseline_sd_pa'] for value in definitions]),arrival_shift_s=np.array([[0.,0.],setting['arrival_shift_s']]),
        baseline_sd_pa=np.array([0.,setting['baseline_sd_pa']]),baseline_rank_seed_offset=88100001,
        pulses_by_area_json=json_value(shifted_pulses(p,pulses,setting['arrival_shift_s'])),parent_pulses_by_area_json=saved['pulses_by_area_json'],
        arrival_s=saved['arrival_s']+setting['arrival_shift_s'],parent_arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],
        parent_resourcebalance_fit_path=str(parent_path),parent_resourcebalance_fit_sha256=fit.sha(parent_path),
        resource_control_parent_archive_path=str(parent_archive),resource_control_parent_archive_sha256=fit.sha(parent_archive),
        historical_current_archive_path=saved['historical_current_archive_path'],historical_current_archive_sha256=saved['historical_current_archive_sha256'],
        historical_condition_archive_path=saved['historical_condition_archive_path'],historical_condition_archive_sha256=saved['historical_condition_archive_sha256'],
        resource_exc_u=balance['exc_u'],exc_u=np.repeat(balance['exc_u'],2),resource_area_gains=np.tile(balance['area_gains'],(2,1)),resource_common_gain=np.repeat(balance['common_gain'],2),
        condition_shrink=saved['condition_shrink'],state_fraction=saved['state_fraction'],state_cross_fraction=saved['state_cross_fraction'],state_tau_s=saved['state_tau_s'],
        parent_currents=saved['parent_currents'],parent_regional_parameters=saved['parent_regional_parameters'],parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'],
        inner_fit_groups=saved['inner_fit_groups'],inner_val_groups=saved['inner_val_groups'],inner_fit_rows=saved['inner_fit_rows'],inner_val_rows=saved['inner_val_rows'],
        inner_sim_conditions=c['inner_conditions'],inner_sim_groups=c['inner_groups'],inner_sim_weights=c['inner_weights'],inner_simulation_seeds=saved['training_seeds']+INNER_SEED_OFFSET,
        inner_bandwidth_json=json_value(band),final_bandwidth_json=json_value(final_band),inner_settings_json=json_value(definitions),
        variant_settings_json=json_value([off,setting]),inner_statistics_json=json_value(rows),final_training_statistics_json=json_value(training),
        inner_archive_paths=np.array([v['archive_path'] for v in inner_results]),inner_archive_sha256=np.array([v['archive_sha256'] for v in inner_results]),
        archive_paths=np.array([str(parent_archive),final['archive_path']]),archive_sha256=np.array([fit.sha(parent_archive),final['archive_sha256']]),
        archive_is_cached=np.array([True,False]),inner_candidate_eligible=np.array([r['eligible'] for r in rows]),
        inner_candidate_first_early_mae=np.array([r['first_early_mae'] for r in rows]),first_thresholds_s=metrics.THRESHOLDS_S,
        mat_sources_json=json_value(data['sources']),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
        conditional_parent_training_scope='Repeated TRAIN/INNER groups, inherited resource/condition/state choices and explored OUTER folds. No independent end-to-end validation.')
    with np.load(final['archive_path'],allow_pickle=False) as archive:
        arrays['all_train_counts']=np.array([control['train']['arrays']['counts10ms'],archive['train_counts10ms']])
        arrays['all_sim_counts5ms']=np.array([control['test']['arrays']['counts5ms'],archive['outer_counts5ms']])
        for split,public in (('train','training'),('test','outer')):
            for key in ('first_times_s','first_unit_counts','first_cdf','real_first_cdf','baseline_unit_rates_hz'):
                arrays['all_'+public+'_'+key]=np.array([control[split]['arrays'][key],archive[public+'_'+key]])
    for key in ('eligible','absolute_rate_closure_pass','relative_rate_guard_pass','fano_valid','fano_guard_pass','dependency_valid','shape_valid'):
        arrays['final_train_'+('relative_eligible' if key=='eligible' else key)]=np.array([row[key] for row in training])
    parent.pack_fitted(arrays,'inner_condition_',c['inner_fitted']);parent.pack_fitted(arrays,'full_condition_',c['fitted'])
    arrays['sim_counts5ms']=arrays['all_sim_counts5ms'][1];atomic_savez(path,arrays)
    choice=dict(pair='/'.join(names),fold=fold,selected_candidate=setting['name'],selected_candidate_index=selected,no_eligible_candidate=failed,
        arrival_shift_cip_ms=1000*setting['arrival_shift_s'][0],arrival_shift_v3a_ms=1000*setting['arrival_shift_s'][1],baseline_sd_pa=setting['baseline_sd_pa'],
        inner_first_early_mae=rows[selected]['first_early_mae'],inner_control_first_early_mae=rows[0]['first_early_mae'],
        final_selected_relative_eligible=training[1]['eligible'])
    result=dict(choice=choice,inner_candidates=[dict(pair='/'.join(names),fold=fold,**r) for r in rows],
        final_training=[dict(pair='/'.join(names),fold=fold,variant=VARIANTS[i],**r) for i,r in enumerate(training)],outer=outer,sources=data['sources'])
    archives={v['archive_path']:v['archive_sha256'] for v in inner_results};archives[final['archive_path']]=final['archive_sha256'];archives[str(parent_archive)]=fit.sha(parent_archive)
    write_json(journal,dict(provenance=expected,output_sha256=fit.sha(path),archive_sha256=archives,result=result))
    print(json_value(dict(status='case_complete',**choice)),flush=True);return result


def verify_parent():
    parent.verify_parent();m=json.loads((parent.OUT/'manifest.json').read_text())
    if m['status']!='complete' or m['rows']['fits']!=16 or m['script_sha256']!=fit.sha(parent.__file__):raise AssertionError('Completed immutable resource parent required')
    for name,digest in m['input_sha256'].items():
        if fit.sha(name)!=digest:raise AssertionError('Parent input differs: '+name)
    for name,digest in m['output_fit_sha256'].items():
        if fit.sha(parent.OUT/name)!=digest:raise AssertionError('Parent fit differs: '+name)
    d=json.loads((parent.OUT/'delivery_manifest.json').read_text())
    if d['status']!='complete':raise AssertionError('Parent delivery incomplete')
    for key in ('source_sha256','artifact_sha256'):
        for name,digest in d[key].items():
            if fit.sha(ROOT/name)!=digest:raise AssertionError('Parent delivery differs: '+name)


def input_paths():
    paths=[Path(__file__),Path(metrics.__file__),PROTOCOL,parent.OUT/'manifest.json',parent.OUT/'delivery_manifest.json']
    m=json.loads((parent.OUT/'manifest.json').read_text());paths.extend(Path(name) for name in m['input_sha256'])
    d=json.loads((parent.OUT/'delivery_manifest.json').read_text())
    for key in ('source_sha256','artifact_sha256'):paths.extend(ROOT/name for name in d[key])
    for names in fit.coarse.PAIRS:
        for fold in range(4):
            path=parent.OUT/f'{"_".join(names)}_fold{fold}_fit.npz';paths.append(path)
            with np.load(path,allow_pickle=False) as z:paths.append(Path(str(z['archive_paths'][1])))
    return list(dict.fromkeys(paths))


def checks():
    definitions=inner_definitions();assert len(definitions)==9 and definitions[0]['name']=='off'
    assert sum(value['baseline_sd_pa']>0 for value in definitions)==4
    assert all(not(value['baseline_sd_pa'] and any(value['arrival_shift_s'])) for value in definitions)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6);parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();checks()
    if args.check_only:print('Nine first-latency arms and independent lag/spread contracts PASS; no outcomes read.');return
    if not 1<=args.workers<=6:raise ValueError('Workers must be1..6')
    verify_parent();hashes={str(path):fit.sha(path) for path in input_paths()};out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    execution=dict(script_sha256=fit.sha(__file__),input_sha256=hashes);execution_path=out/'execution_provenance.json'
    if execution_path.exists() and json.loads(execution_path.read_text())!=execution:raise AssertionError('Execution fingerprint differs')
    write_json(execution_path,execution);start=time.monotonic();jobs=[(pair,fold,out) for pair in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    for field,filename in (('inner_candidates','inner_candidates'),('final_training','final_training'),('outer','outer_metrics')):
        fit.write(out/f'{filename}.csv',[row for result in results for row in result[field]])
    fit.write(out/'selection.csv',[result['choice'] for result in results])
    for name,digest in hashes.items():
        if fit.sha(name)!=digest:raise AssertionError('Frozen source changed: '+name)
    verify_parent();fits={p.name:fit.sha(p) for p in sorted(out.glob('*_fit.npz'))}
    inner={str(p.relative_to(out)):fit.sha(p) for p in sorted((out/'inner_raw').glob('*_raw.npz'))};raw={str(p.relative_to(out)):fit.sha(p) for p in sorted((out/'raw').glob('*_raw.npz'))}
    assert len(fits)==16 and len(inner)==144 and len(raw)==16
    write_json(out/'manifest.json',dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=fits,
        inner_output_sha256=inner,raw_output_sha256=raw,mat_sha256={k:v for r in results for k,v in r['sources'].items()},
        rows=dict(fits=16,inner_archives=144,final_archives=16,inner_candidates=144,final_training=32,outer=64,selection=16),variant_names=VARIANTS,
        actual_network_runs=352,elapsed_seconds=time.monotonic()-start,
        physical='16x(9INNERarms x2TRAINgraphs +4selectedfinaldraws)=352 actual autonomous networks; resource_control is explicitly cached frozen resource-selected raw.',
        selection='Primary firstPOST-spike CDF MAE over5..150ms; fixed rate/Fano and bounded MMD/dependency/shape/legacy/no-spike collateral guards; OFF ties/fallback. Final TRAIN flags report only.',
        scope='Five input-lag/OFF probes cannot change first25ms. Four synthetic mean-zero baseline spread probes can change prestimulus dynamics. No neuron identity fit; resource kappa frozen; repeated exploratory folds, not independent validation.'))
    print(json_value(dict(status='complete',fits=16,inner_archives=144,final_archives=16,physical_runs=352)),flush=True)


if __name__=='__main__':main()
