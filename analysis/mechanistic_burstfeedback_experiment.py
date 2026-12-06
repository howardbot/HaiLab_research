"""Biphasic post-spike feedback with a predeclared full-TRAIN promotion gate.

The first-latency-selected circuit is frozen, including its actual stimulus
schedule, resource multipliers, and synthetic baseline spread. Four new inner
arms are followed by one provisional TRAIN realization and a final OUTER arm.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_firstlatency_experiment as head
import mechanistic_burstfeedback_model as engine
import mechanistic_burstfeedback_metrics as metrics

parent=head.parent
weak=head.weak
fit=head.fit
lif=head.lif
scoring=head.scoring
timing=head.timing
ROOT=head.ROOT
OUT=ROOT/'results/simulation_network/mechanistic_burstfeedback'
PROTOCOL=ROOT/'simulation_network/mechanistic_burstfeedback_protocol_zh.md'
VARIANTS=('firstlatency_control','burst_selected')
FEEDBACK_JUMPS_PA=(0.,50.,100.,150.)
INNER_SEED_OFFSET=89000001
serializable=head.serializable
json_value=head.json_value
write_json=head.write_json
atomic_savez=head.atomic_savez


def inner_definitions():
    return [dict(name=f'b{jump:g}',feedback_jump_pa=jump) for jump in FEEDBACK_JUMPS_PA]


def read_parent(pair_index,fold):
    names=fit.coarse.PAIRS[pair_index];tag='_'.join(names);path=head.OUT/f'{tag}_fold{fold}_fit.npz'
    manifest=json.loads((head.OUT/'manifest.json').read_text())
    if fit.sha(path)!=manifest['output_fit_sha256'][path.name]:raise AssertionError('First-latency head fit differs')
    fields=(*parent.SHARED_FIELDS,'area','readout_indices','parameters_json','mechanism_json','pulses_by_area_json',
        'parent_currents','parent_regional_parameters','parent_family','parent_strength_ns','arrival_s','rise_tau_s',
        'archive_paths','archive_sha256','condition_shrink','state_fraction','state_cross_fraction','state_tau_s','baseline_sd_pa',
        'resource_exc_u','resource_area_gains','resource_common_gain','inner_fit_groups','inner_val_groups','inner_fit_rows','inner_val_rows',
        'inner_bandwidth_json','final_bandwidth_json','mat_sources_json','final_train_relative_eligible')
    with np.load(path,allow_pickle=False) as archive:
        saved={key:archive[key].copy() for key in fields}
        saved.update({key:archive[key].copy() for key in archive.files if key.startswith(('inner_condition_','full_condition_'))})
    raw=Path(str(saved['archive_paths'][1]))
    if fit.sha(raw)!=str(saved['archive_sha256'][1]):raise AssertionError('Cached parent selected raw differs')
    p=lif.Parameters(**json.loads(str(saved['parameters_json'])))
    mechanism=engine.combined.Mechanism(**json.loads(str(saved['mechanism_json'])))
    pulses=tuple(tuple(tuple(value) for value in area) for area in json.loads(str(saved['pulses_by_area_json'])))
    balance=dict(exc_u=float(saved['resource_exc_u']),area_gains=saved['resource_area_gains'][1],
        common_gain=float(saved['resource_common_gain'][1]),mechanism=mechanism)
    return names,tag,path,raw,saved,p,mechanism,pulses,balance


def checkpoint_provenance(parent_path):
    modules=(engine,metrics,head,head.metrics,head.first_helper,parent,parent.model,weak,parent.factorial,
        parent.engine,parent.condition_model,scoring,timing,parent.cross,fit,lif)
    return dict(driver_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_fit_sha256=fit.sha(parent_path),
        parent_manifest_sha256=fit.sha(head.OUT/'manifest.json'),parent_delivery_sha256=fit.sha(head.OUT/'delivery_manifest.json'),
        source_sha256={str(Path(module.__file__)):fit.sha(module.__file__) for module in modules})


def networks(c,seeds):
    return head.transformed_networks(c,seeds,dict(baseline_sd_pa=float(c['saved']['baseline_sd_pa'][1])))


def unsigned_counts(values):
    values=np.asarray(values)
    if np.any(values<0) or np.any(values>np.iinfo(np.uint16).max) or np.any(values!=np.rint(values)):
        raise AssertionError('Short-window counts outside exact unsigned storage range')
    return values.astype(np.uint16)


def evaluate(results,nets,c,split,reference):
    report=head.metric_data(results,nets,c,split,reference);saved=c['saved'];data=c['data'];mask=c[split]
    if split=='inner':conditions=c['inner_conditions'];groups=c['inner_groups'];weights=c['inner_weights']
    elif split=='train':conditions=saved['sim_train_conditions'];groups=saved['sim_train_groups'];weights=saved['sim_train_weights']
    else:conditions=saved['sim_conditions'];groups=saved['sim_groups'];weights=saved['sim_weights']
    balanced=head.first_helper.balanced_weights(conditions,groups,weights)
    real_balanced=head.first_helper.balanced_weights(data['condition'][mask],data['group'][mask],data['weights'][mask])
    generated=np.asarray([unsigned_counts(metrics.generated_window_counts(result,c['p'],len(conditions),len(saved['area']))) for result in results])
    actual=unsigned_counts(c['real_window_counts'][mask])
    profiles=np.asarray([metrics.cluster_profile(value,saved['area'],balanced) for value in generated])
    real_profile=metrics.cluster_profile(actual,saved['area'],real_balanced)
    cluster=metrics.cluster_metrics(profiles,real_profile);report['row'].update(serializable(cluster))
    report['arrays'].update(short_window_counts=generated,real_short_window_counts=actual,cluster_profile=profiles,
        real_cluster_profile=real_profile,window_start_ms=metrics.START_MS,window_width_ms=metrics.WINDOW_MS,
        **cluster,row_json=json_value(report['row']))
    if split=='test':
        for graph,row in enumerate(report['outer']):
            row.update(cluster_mae=float(cluster['graph_cluster_mae'][graph]),
                cluster_post25_mae=float(cluster['graph_cluster_post25_mae'][graph]))
    return report


def raw_header(c,setting,stage):
    saved=c['saved'];profile=engine.regional.vector_profiles(c['p'],c['pulses'],c['mechanism'],saved['rise_tau_s'])
    arrays=dict(pair='/'.join(c['names']),fold=c['fold'],stage=stage,setting_json=json_value(setting),
        source_sha256=fit.sha(__file__),engine_sha256=fit.sha(engine.__file__),metrics_sha256=fit.sha(metrics.__file__),
        parent_fit_sha256=fit.sha(c['parent_path']),parent_raw_archive_path=str(c['parent_archive']),
        parent_raw_archive_sha256=fit.sha(c['parent_archive']),parameters_json=saved['parameters_json'],mechanism_json=saved['mechanism_json'],
        pulses_by_area_json=saved['pulses_by_area_json'],arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],
        area=saved['area'],readout_indices=saved['readout_indices'],parent_currents=saved['parent_currents'],
        parent_regional_parameters=saved['parent_regional_parameters'],parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'],
        resource_exc_u=c['balance']['exc_u'],resource_area_gains=c['balance']['area_gains'],resource_common_gain=c['balance']['common_gain'],
        parent_baseline_sd_pa=saved['baseline_sd_pa'][1],feedback_jump_pa=setting['feedback_jump_pa'],
        feedback_slow_jump_pa=engine.compensating_jump(setting['feedback_jump_pa'],c['p'].dt_s),
        feedback_fast_tau_s=engine.FAST_TAU_S,feedback_slow_tau_s=engine.SLOW_TAU_S,input_profile_times_s=profile['times'])
    for key in parent.model.PROFILE_KEYS:arrays['input_profile_'+key]=profile[key]
    return arrays


def stage_path(c,setting,stage):
    name=f'{c["tag"]}_fold{c["fold"]}'
    if stage=='inner':return c['out']/'inner_raw'/f'{name}_{setting["name"]}_raw.npz'
    if stage=='train':return c['out']/'train_raw'/f'{name}_provisional_train_raw.npz'
    return c['out']/'raw'/f'{name}_selected_outer_raw.npz'


def run_stage(c,setting,stage,reference):
    path=stage_path(c,setting,stage);journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=dict(checkpoint_provenance(c['parent_path']),stage=stage,feedback_jump_pa=setting['feedback_jump_pa'])
    cached=weak.cached_result(path,journal,expected)
    if cached is not None:return cached
    saved=c['saved'];arrays=raw_header(c,setting,stage)
    if stage=='inner':
        seeds=saved['training_seeds']+INNER_SEED_OFFSET;graph_seeds=saved['train_graph_seeds'];conditions=c['inner_conditions'];groups=c['inner_groups'];weights=c['inner_weights'];prefix='graph';fitted=c['inner_fitted']
    elif stage=='train':
        seeds=saved['training_seeds'];graph_seeds=saved['train_graph_seeds'];conditions=saved['sim_train_conditions'];groups=saved['sim_train_groups'];weights=saved['sim_train_weights'];prefix='train_graph';fitted=c['fitted']
    else:
        seeds=saved['test_seeds'];graph_seeds=saved['test_graph_seeds'];conditions=saved['sim_conditions'];groups=saved['sim_groups'];weights=saved['sim_weights'];prefix='outer_graph';fitted=c['fitted']
    parent.pack_fitted(arrays,'condition_fit_',fitted);nets=networks(c,graph_seeds);results=[];replays=[]
    gains=parent.condition_model.condition_gains(fitted,conditions,float(saved['condition_shrink'][1]))
    for graph,(network,seed) in enumerate(zip(nets,seeds)):
        result=engine.simulate(network,c['p'],c['pulses'],len(conditions),int(seed),c['mechanism'],saved['rise_tau_s'],
            condition_gain_by_trial_area=gains,state_fraction=float(saved['state_fraction'][1]),
            state_cross_fraction=float(saved['state_cross_fraction'][1]),state_tau_s=float(saved['state_tau_s'][1]),feedback_jump_pa=setting['feedback_jump_pa'])
        results.append(result);parent.pack_result(arrays,f'{prefix}{graph}_',result);parent.pack_network(arrays,f'{prefix}{graph}_network_',network)
        if stage!='inner' and setting['feedback_jump_pa']==0.:
            with np.load(c['parent_archive'],allow_pickle=False) as old:
                replays.append(dict(graph=graph,stage=stage,**parent.weak_exact(result,old,c['p'],f'{prefix}{graph}_',network)))
    report=evaluate(results,nets,c,stage if stage!='outer' else 'test',reference)
    row=dict(report['row'],setting=setting['name'],feedback_jump_pa=setting['feedback_jump_pa'])
    arrays.update(report['arrays']);arrays.update(row_json=json_value(row),simulation_seeds=seeds,graph_seeds=graph_seeds,
        sim_conditions=conditions,sim_groups=groups,sim_weights=weights,bandwidth_json=json_value(reference['bandwidth']),
        exact_parent_control_json=json_value(replays))
    if stage=='train':arrays['train_counts10ms']=report['arrays']['counts10ms']
    if stage=='outer':arrays['outer_counts5ms']=report['arrays']['counts5ms'];arrays['outer_metrics_json']=json_value(report['outer'])
    atomic_savez(path,arrays);result=dict(row=serializable(row),outer=report['outer'],archive_path=str(path),archive_sha256=fit.sha(path),setting=setting)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json_value(dict(status=stage+'_complete',pair='/'.join(c['names']),fold=c['fold'],setting=setting['name'],first_early_mae=row['first_early_mae'],cluster_mae=row['cluster_mae'])),flush=True)
    return result


def cached_control(c,split,reference):
    saved=c['saved'];prefix='train_graph' if split=='train' else 'outer_graph';seeds=saved['train_graph_seeds'] if split=='train' else saved['test_graph_seeds']
    with np.load(c['parent_archive'],allow_pickle=False) as archive:
        results=[parent.restore_result(archive,c['p'],f'{prefix}{graph}_') for graph in range(2)]
        return evaluate(results,networks(c,seeds),c,split,reference)


def process_job(job):
    pair_index,fold,out=job;names,tag,parent_path,parent_archive,saved,p,mechanism,pulses,balance=read_parent(pair_index,fold)
    path=out/f'{tag}_fold{fold}_fit.npz';journal=out/f'{tag}_fold{fold}_journal.json';expected=checkpoint_provenance(parent_path)
    cached=weak.cached_result(path,journal,expected)
    if cached is not None:return cached
    data=fit.real_data(names);test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test;groups=np.unique(data['group'][train]);inner=train&np.isin(data['group'],groups[[1,4]]);inner_fit=train&~inner
    for key,mask in (('train_rows',train),('test_rows',test),('inner_val_rows',inner),('inner_fit_rows',inner_fit)):
        np.testing.assert_array_equal(saved[key],data['source_rows'][mask])
    if data['sources']!=json.loads(str(saved['mat_sources_json'])):raise AssertionError('Raw recording fingerprints differ')
    real_first,_=head.first_helper.real_first_and_counts(names,data)
    c=dict(names=names,tag=tag,fold=fold,out=out,parent_path=parent_path,parent_archive=parent_archive,saved=saved,p=p,
        mechanism=mechanism,pulses=pulses,balance=balance,data=data,test=test,train=train,inner=inner,real_first=real_first,
        real_window_counts=unsigned_counts(metrics.real_window_counts(names,data)),fitted=weak.fitted_from_saved(saved,'full_condition_'),
        inner_fitted=weak.fitted_from_saved(saved,'inner_condition_'),inner_conditions=np.tile(np.arange(96),2),
        inner_groups=np.repeat(groups[[1,4]],96),inner_weights=np.ones(192))
    raw=timing.real_population_events(names,design=data);fit_raw=timing.subset_recordings(raw,inner_fit);val_raw=timing.subset_recordings(raw,inner)
    band=scoring.prepare_bandwidth(fit_raw['measures'],fit_raw['condition'],fit_raw['group'],fit_raw['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(band)!=json_value(json.loads(str(saved['inner_bandwidth_json']))):raise AssertionError('Inherited inner bandwidth differs')
    reference=scoring.prepare_reference(val_raw['measures'],val_raw['condition'],val_raw['group'],val_raw['weights'],band,required_conditions=np.arange(96))
    definitions=inner_definitions();inner_results=[run_stage(c,setting,'inner',reference) for setting in definitions]
    rows,provisional_index,inner_failed=metrics.choose([value['row'] for value in inner_results],fit.target_statistics(data,inner)['rates'])
    provisional=definitions[provisional_index]
    # Only this provisional winner is tested on full TRAIN. No second proposal.
    train_raw=timing.subset_recordings(raw,train)
    final_band=scoring.prepare_bandwidth(train_raw['measures'],train_raw['condition'],train_raw['group'],train_raw['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(final_band)!=json_value(json.loads(str(saved['final_bandwidth_json']))):raise AssertionError('Inherited final bandwidth differs')
    train_ref=scoring.prepare_reference(train_raw['measures'],train_raw['condition'],train_raw['group'],train_raw['weights'],final_band,required_conditions=np.arange(96))
    control_train=cached_control(c,'train',train_ref)
    train_result=run_stage(c,provisional,'train',train_ref)
    gate_rows,gate_index,gate_failed=metrics.choose([control_train['row'],train_result['row']],fit.target_statistics(data,train)['rates'])
    promotion_required=provisional_index!=0
    promotion_primary_delta=gate_rows[0]['first_early_mae']-gate_rows[1]['first_early_mae']
    promotion_primary_improved=bool(promotion_primary_delta>1e-10)
    promotion_pass=bool(promotion_required and gate_index==1 and promotion_primary_improved)
    final_index=provisional_index if promotion_pass else 0;final_setting=definitions[final_index]
    # The promotion decision is fixed before opening/scoring OUTER recordings.
    test_raw=timing.subset_recordings(raw,test)
    outer_ref=scoring.prepare_reference(test_raw['measures'],test_raw['condition'],test_raw['group'],test_raw['weights'],final_band,required_conditions=np.arange(96))
    selected_outer=run_stage(c,final_setting,'outer',outer_ref);control_outer=cached_control(c,'test',outer_ref)
    if promotion_pass or not promotion_required:
        final_train_path=Path(train_result['archive_path']);final_train_source='provisional_promoted' if promotion_pass else 'provisional_off_replay'
        final_training_row=gate_rows[1]
        with np.load(final_train_path,allow_pickle=False) as archive:final_train_arrays={key:archive[key] for key in ('counts10ms','first_times_s','first_cdf','baseline_unit_rates_hz','short_window_counts','cluster_profile')}
    else:
        final_train_path=parent_archive;final_train_source='cached_parent_gate_fallback';final_training_row=gate_rows[0];final_train_arrays=control_train['arrays']
    outer=[]
    for model_index,values in enumerate((control_outer['outer'],selected_outer['outer'])):
        outer.extend(dict(value,model=VARIANTS[model_index],variant=VARIANTS[model_index],archive_is_cached=model_index==0,
            promotion_pass=promotion_pass,provisional_feedback_jump_pa=provisional['feedback_jump_pa'],
            final_feedback_jump_pa=final_setting['feedback_jump_pa']) for value in values)
    arrays={key:saved[key] for key in parent.SHARED_FIELDS}
    arrays.update(pair='/'.join(names),fold=fold,area=saved['area'],readout_indices=saved['readout_indices'],n_observed=len(saved['area']),n_hidden=20,
        parameters_json=saved['parameters_json'],mechanism_json=saved['mechanism_json'],pulses_by_area_json=saved['pulses_by_area_json'],
        arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],variant_names=np.array(VARIANTS),mechanism_names=np.array(VARIANTS),
        selected_variant_index=1,selected_variant='burst_selected',selected_candidate_index=final_index,selected_candidate=final_setting['name'],
        provisional_candidate_index=provisional_index,provisional_candidate=provisional['name'],provisional_feedback_jump_pa=provisional['feedback_jump_pa'],
        feedback_jump_pa=np.array([0.,final_setting['feedback_jump_pa']]),candidate_feedback_jump_pa=np.asarray(FEEDBACK_JUMPS_PA),
        feedback_fast_tau_s=engine.FAST_TAU_S,feedback_slow_tau_s=engine.SLOW_TAU_S,
        promotion_required=promotion_required,promotion_pass=promotion_pass,promotion_failed=bool(promotion_required and not promotion_pass),
        promotion_primary_delta=promotion_primary_delta,promotion_primary_improved=promotion_primary_improved,
        no_eligible_candidate=inner_failed,promotion_gate_no_eligible=gate_failed,
        parent_firstlatency_fit_path=str(parent_path),parent_firstlatency_fit_sha256=fit.sha(parent_path),parent_selected_training_eligible=saved['final_train_relative_eligible'][1],
        control_parent_archive_path=str(parent_archive),control_parent_archive_sha256=fit.sha(parent_archive),
        provisional_train_archive_path=train_result['archive_path'],provisional_train_archive_sha256=train_result['archive_sha256'],
        final_outer_archive_path=selected_outer['archive_path'],final_outer_archive_sha256=selected_outer['archive_sha256'],
        final_train_archive_path=str(final_train_path),final_train_archive_sha256=fit.sha(final_train_path),
        final_train_archive_prefixes=np.array(['train_graph0_','train_graph1_']),final_train_source=final_train_source,
        final_train_is_cached=final_train_source=='cached_parent_gate_fallback',
        archive_paths=np.array([str(parent_archive),selected_outer['archive_path']]),archive_sha256=np.array([fit.sha(parent_archive),selected_outer['archive_sha256']]),
        archive_is_cached=np.array([True,False]),inner_archive_paths=np.array([v['archive_path'] for v in inner_results]),inner_archive_sha256=np.array([v['archive_sha256'] for v in inner_results]),
        inner_settings_json=json_value(definitions),inner_statistics_json=json_value(rows),promotion_statistics_json=json_value(gate_rows),
        provisional_training_statistics_json=json_value(gate_rows[1]),final_training_statistics_json=json_value([gate_rows[0],final_training_row]),
        inner_candidate_eligible=np.array([r['eligible'] for r in rows]),inner_candidate_first_early_mae=np.array([r['first_early_mae'] for r in rows]),
        inner_fit_groups=saved['inner_fit_groups'],inner_val_groups=saved['inner_val_groups'],inner_fit_rows=saved['inner_fit_rows'],inner_val_rows=saved['inner_val_rows'],
        inner_sim_conditions=c['inner_conditions'],inner_sim_groups=c['inner_groups'],inner_sim_weights=c['inner_weights'],inner_simulation_seeds=saved['training_seeds']+INNER_SEED_OFFSET,
        inner_bandwidth_json=json_value(band),final_bandwidth_json=json_value(final_band),first_thresholds_s=head.metrics.THRESHOLDS_S,
        condition_shrink=saved['condition_shrink'],state_fraction=saved['state_fraction'],state_cross_fraction=saved['state_cross_fraction'],state_tau_s=saved['state_tau_s'],
        parent_baseline_sd_pa=saved['baseline_sd_pa'][1],baseline_sd_pa=saved['baseline_sd_pa'],resource_exc_u=balance['exc_u'],
        resource_area_gains=saved['resource_area_gains'],resource_common_gain=saved['resource_common_gain'],
        parent_currents=saved['parent_currents'],parent_regional_parameters=saved['parent_regional_parameters'],parent_family=saved['parent_family'],parent_strength_ns=saved['parent_strength_ns'],
        final_train_relative_eligible=np.array([gate_rows[0]['eligible'],final_training_row['eligible']]),
        final_train_absolute_rate_closure_pass=np.array([gate_rows[0]['absolute_rate_closure_pass'],final_training_row['absolute_rate_closure_pass']]),
        mat_sources_json=json_value(data['sources']),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
        conditional_parent_training_scope='Explored firstlatency-selected parent, including previously ineligible fullTRAIN heads. Reused TRAIN/INNER groups; new promotion gate is exploratory selection, not independent validation.')
    with np.load(train_result['archive_path'],allow_pickle=False) as archive:arrays['provisional_train_counts']=archive['counts10ms']
    with np.load(selected_outer['archive_path'],allow_pickle=False) as archive:
        arrays['all_train_counts']=np.array([control_train['arrays']['counts10ms'],final_train_arrays['counts10ms']])
        arrays['all_sim_counts5ms']=np.array([control_outer['arrays']['counts5ms'],archive['counts5ms']])
        for key in ('first_times_s','first_cdf','baseline_unit_rates_hz','short_window_counts','cluster_profile'):
            arrays['all_training_'+key]=np.array([control_train['arrays'][key],final_train_arrays[key]])
            arrays['all_outer_'+key]=np.array([control_outer['arrays'][key],archive[key]])
        arrays['outer_real_first_cdf']=archive['real_first_cdf'];arrays['outer_real_cluster_profile']=archive['real_cluster_profile']
    parent.pack_fitted(arrays,'inner_condition_',c['inner_fitted']);parent.pack_fitted(arrays,'full_condition_',c['fitted'])
    arrays['sim_counts5ms']=arrays['all_sim_counts5ms'][1];atomic_savez(path,arrays)
    choice=dict(pair='/'.join(names),fold=fold,provisional_candidate=provisional['name'],provisional_candidate_index=provisional_index,
        selected_candidate=final_setting['name'],selected_candidate_index=final_index,provisional_feedback_jump_pa=provisional['feedback_jump_pa'],
        final_feedback_jump_pa=final_setting['feedback_jump_pa'],promotion_required=promotion_required,promotion_pass=promotion_pass,
        promotion_primary_delta=promotion_primary_delta,promotion_primary_improved=promotion_primary_improved,
        final_train_source=final_train_source,no_eligible_candidate=inner_failed,inner_first_early_mae=rows[provisional_index]['first_early_mae'],
        inner_control_first_early_mae=rows[0]['first_early_mae'],final_train_relative_eligible=final_training_row['eligible'])
    result=dict(choice=choice,inner_candidates=[dict(pair='/'.join(names),fold=fold,**r) for r in rows],
        provisional_training=[dict(pair='/'.join(names),fold=fold,**gate_rows[1])],
        final_training=[dict(pair='/'.join(names),fold=fold,variant=VARIANTS[i],**r) for i,r in enumerate((gate_rows[0],final_training_row))],
        outer=outer,sources=data['sources'])
    archives={v['archive_path']:v['archive_sha256'] for v in [*inner_results,train_result,selected_outer]};archives[str(parent_archive)]=fit.sha(parent_archive)
    write_json(journal,dict(provenance=expected,output_sha256=fit.sha(path),archive_sha256=archives,result=result))
    print(json_value(dict(status='case_complete',**choice)),flush=True);return result


def verify_parent():
    head.verify_parent();manifest=json.loads((head.OUT/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['rows']['fits']!=16 or manifest['script_sha256']!=fit.sha(head.__file__):raise AssertionError('Immutable firstlatency head required')
    for name,digest in manifest['input_sha256'].items():
        if fit.sha(name)!=digest:raise AssertionError('Head input differs: '+name)
    for name,digest in manifest['output_fit_sha256'].items():
        if fit.sha(head.OUT/name)!=digest:raise AssertionError('Head fit differs: '+name)
    delivery=json.loads((head.OUT/'delivery_manifest.json').read_text())
    if delivery['status']!='complete':raise AssertionError('Head delivery incomplete')
    for key in ('source_sha256','artifact_sha256'):
        for name,digest in delivery[key].items():
            if fit.sha(ROOT/name)!=digest:raise AssertionError('Head delivery differs: '+name)


def input_paths():
    paths=[Path(__file__),Path(engine.__file__),Path(metrics.__file__),PROTOCOL,head.OUT/'manifest.json',head.OUT/'delivery_manifest.json']
    manifest=json.loads((head.OUT/'manifest.json').read_text());paths.extend(Path(name) for name in manifest['input_sha256'])
    delivery=json.loads((head.OUT/'delivery_manifest.json').read_text())
    for key in ('source_sha256','artifact_sha256'):paths.extend(ROOT/name for name in delivery[key])
    for names in fit.coarse.PAIRS:
        for fold in range(4):
            path=head.OUT/f'{"_".join(names)}_fold{fold}_fit.npz';paths.append(path)
            with np.load(path,allow_pickle=False) as archive:paths.append(Path(str(archive['archive_paths'][1])))
    return list(dict.fromkeys(paths))


def checks():
    assert [r['feedback_jump_pa'] for r in inner_definitions()]==[0.,50.,100.,150.]
    assert engine.FAST_TAU_S==.008 and engine.SLOW_TAU_S==.080
    np.testing.assert_array_equal(unsigned_counts([0,1,3]),np.array([0,1,3],np.uint16))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6);parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();checks()
    if args.check_only:print('Four burst-feedback candidates and exact unsigned count contracts PASS; no outcomes read.');return
    if not 1<=args.workers<=6:raise ValueError('Workers must be1..6')
    verify_parent();hashes={str(path):fit.sha(path) for path in input_paths()};out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    execution=dict(script_sha256=fit.sha(__file__),input_sha256=hashes);execution_path=out/'execution_provenance.json'
    if execution_path.exists() and json.loads(execution_path.read_text())!=execution:raise AssertionError('Execution fingerprint differs')
    write_json(execution_path,execution);start=time.monotonic();jobs=[(pair,fold,out) for pair in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    for field,filename in (('inner_candidates','inner_candidates'),('provisional_training','provisional_training'),('final_training','final_training'),('outer','outer_metrics')):
        fit.write(out/f'{filename}.csv',[row for result in results for row in result[field]])
    fit.write(out/'selection.csv',[r['choice'] for r in results])
    for name,digest in hashes.items():
        if fit.sha(name)!=digest:raise AssertionError('Frozen source changed: '+name)
    verify_parent();fits={path.name:fit.sha(path) for path in sorted(out.glob('*_fit.npz'))}
    outputs={folder:{str(path.relative_to(out)):fit.sha(path) for path in sorted((out/folder).glob('*_raw.npz'))} for folder in ('inner_raw','train_raw','raw')}
    assert len(fits)==16 and len(outputs['inner_raw'])==64 and len(outputs['train_raw'])==16 and len(outputs['raw'])==16
    write_json(out/'manifest.json',dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=fits,
        inner_output_sha256=outputs['inner_raw'],provisional_train_output_sha256=outputs['train_raw'],raw_output_sha256=outputs['raw'],
        mat_sha256={k:v for r in results for k,v in r['sources'].items()},variant_names=VARIANTS,
        rows=dict(fits=16,inner_archives=64,provisional_train_archives=16,final_outer_archives=16,inner_candidates=64,provisional_training=16,final_training=32,outer=64,selection=16),
        actual_network_runs=192,elapsed_seconds=time.monotonic()-start,
        physical='16x(4INNERarms x2graphs +2provisionalTRAINgraphs +2selectedOUTERgraphs)=192actual autonomous networks; comparator is cached selected firstlatency head.',
        selection='One provisional INNER first-CDF winner with rate/Fano/MMD/dependency/shape/legacy/no-spike and nonworse spontaneous cluster guard; only that candidate is fullTRAIN promotion-tested. Active promotion requires choose index1 and strict primary improvement. Otherwise cached OFF TRAIN and actual OFF OUTER; no runner-up.',
        scope='Observed synthetic E-only8/80ms biphasic post-spike current, equal discrete infinite current-area compensation, no new RNG. All parent schedule/resource/baseline choices frozen; reused exploratory TRAIN/OUTER, not independent confirmation.'))
    print(json_value(dict(status='complete',fits=16,inner_archives=64,train_archives=16,outer_archives=16,physical_runs=192)),flush=True)


if __name__=='__main__':main()
