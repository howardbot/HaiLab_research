"""Stronger feedback with a separately verified observed-E PRE-rate control.

The inherited burst-selected model is the unchanged rate comparator. Each dose
receives only INNER-calibrated uniform E-cell DC offsets. A single finalist is
actually run on TRAIN and OUTER, retaining an explicit diagnostic-only branch
when the predeclared promotion rules fail.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_burstfeedback_experiment as prior
import mechanistic_fastburst_metrics as direct

engine=prior.engine
metrics=prior.metrics
head=prior.head
parent=prior.parent
weak=prior.weak
fit=prior.fit
lif=prior.lif
scoring=prior.scoring
timing=prior.timing
ROOT=prior.ROOT
OUT=ROOT/'results/simulation_network/mechanistic_fastburst'
PROTOCOL=ROOT/'simulation_network/mechanistic_fastburst_protocol_zh.md'
DOSES_PA=(300.,450.,600.)
INNER_SEED_OFFSET=90000001
DC_BOUND_PA=120.
SLOPE_FLOOR=.025
RATE_TOLERANCE_HZ=1.
MARGINS=dict(first_early_mae=.01,mmd=.005,cross_r_error=.02,covariance_error=.05,
    peak_time_error_ms=5.,peak_amplitude_error=.04,postpeak_error=.04,first_no_spike_mae=.005)
VARIANTS=('inherited_control','fast_candidate','effective_selected')
serializable=prior.serializable
json_value=prior.json_value
write_json=prior.write_json
atomic_savez=prior.atomic_savez


def apply_dc(network,offsets):
    offsets=np.asarray(offsets,float)
    if offsets.shape!=(2,) or not np.isfinite(offsets).all() or np.any(abs(offsets)>DC_BOUND_PA+1e-12):raise ValueError('Two bounded finite DC offsets required')
    if not offsets.any():return network
    baseline=network['baseline_current_pa'].copy();nobs=network['n_observed'];area=network['observed_area'];exc=~network['inhibitory'][:nobs]
    baseline[:nobs]+=offsets[area]*exc
    return dict(network,baseline_current_pa=baseline)


def rate_key(row):
    return (float(np.max(abs(np.asarray(row['e_pre_rate_residual_hz'])))),float(np.linalg.norm(row['dc_offsets_pa'])),int(row['probe_index']))


def guarded(rows,target_rates):
    weak.add_guards(rows,target_rates);control=rows[0]
    for row in rows:
        residual=np.asarray(row['e_pre_rate_residual_hz'],float)
        row['rate_matched']=bool(np.isfinite(residual).all() and np.all(abs(residual)<=RATE_TOLERANCE_HZ+1e-10))
        for key,margin in MARGINS.items():
            value,reference=row.get(key),control.get(key)
            row[key+'_within_margin']=bool(weak.finite(value) and weak.finite(reference) and value<=reference+margin+1e-10)
        row['primary_improvement']=control['pre_isi10_mae']-row['pre_isi10_mae'] if weak.finite(control['pre_isi10_mae']) and weak.finite(row['pre_isi10_mae']) else None
        row['primary_improved']=bool(weak.finite(row['primary_improvement']) and row['primary_improvement']>1e-10)
        row['eligible']=bool(row['rate_matched'] and row['relative_rate_guard_pass'] and row['fano_valid'] and row['fano_guard_pass']
            and row['dependency_valid'] and row['shape_valid'] and row['direct_timing_valid'] and row['primary_improved']
            and all(row[key+'_within_margin'] for key in MARGINS))
    return rows


def choose(rows,target_rates):
    rows=guarded(rows,target_rates);active=rows[1:]
    valid=[row for row in active if row['eligible']]
    if valid:chosen=min(valid,key=lambda row:(row['pre_isi10_mae'],row['feedback_jump_pa']));source='eligible_primary'
    else:
        matched=[row for row in active if row['rate_matched'] and row['direct_timing_valid']]
        if matched:chosen=min(matched,key=lambda row:(row['pre_isi10_mae'],row['feedback_jump_pa']));source='matched_diagnostic'
        else:
            chosen=min(active,key=lambda row:(float(np.max(abs(np.asarray(row['e_pre_rate_residual_hz'])))),
                row['pre_isi10_mae'] if weak.finite(row['pre_isi10_mae']) else float('inf'),row['feedback_jump_pa']))
            source='unmatched_diagnostic'
    return rows,next(index for index,row in enumerate(rows) if row is chosen),source


def read_parent(pair,fold):
    names,tag,_,_,saved,p,mechanism,pulses,balance=prior.read_parent(pair,fold)
    path=prior.OUT/f'{tag}_fold{fold}_fit.npz';manifest=json.loads((prior.OUT/'manifest.json').read_text())
    if fit.sha(path)!=manifest['output_fit_sha256'][path.name]:raise AssertionError('Inherited burst-selected fit differs')
    with np.load(path,allow_pickle=False) as z:
        control=dict(feedback_jump_pa=float(z['feedback_jump_pa'][1]),train_archive_path=str(z['final_train_archive_path']),
            train_archive_sha256=str(z['final_train_archive_sha256']),outer_archive_path=str(z['final_outer_archive_path']),
            outer_archive_sha256=str(z['final_outer_archive_sha256']),train_source=str(z['final_train_source']))
    for split in ('train','outer'):
        if fit.sha(control[split+'_archive_path'])!=control[split+'_archive_sha256']:raise AssertionError('Inherited '+split+' control raw differs')
    return names,tag,path,saved,p,mechanism,pulses,balance,control


def checkpoint_provenance(path):
    modules=(direct,prior,engine,metrics,head,head.metrics,parent,parent.model,weak,scoring,timing,fit,lif)
    return dict(driver_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_fit_sha256=fit.sha(path),
        parent_manifest_sha256=fit.sha(prior.OUT/'manifest.json'),parent_delivery_sha256=fit.sha(prior.OUT/'delivery_manifest.json'),
        source_sha256={str(Path(module.__file__)):fit.sha(module.__file__) for module in modules})


def evaluate(results,nets,c,split,reference):
    report=prior.evaluate(results,nets,c,split,reference)
    if split=='inner':conditions,groups,weights=c['inner_conditions'],c['inner_groups'],c['inner_weights']
    else:
        stem='sim_train_' if split=='train' else 'sim_';conditions,groups,weights=(c['saved'][stem+key] for key in ('conditions','groups','weights'))
    generated=[direct.generated(result,network,conditions,groups,weights,c['p']) for result,network in zip(results,nets)]
    extra=direct.summarize(generated,c['direct_references'][split])
    extra['direct_timing_valid']=extra['fastburst_valid']
    extra['observed_e_pre_rates_hz']=np.asarray([value['observed_e_pre_rates_hz'] for value in generated])
    report['row'].update(serializable(extra))
    report['arrays']['direct_reports_json']=json_value(generated);report['arrays']['direct_reference_json']=json_value(c['direct_references'][split])
    report['arrays']['direct_summary_json']=json_value(extra)
    for key,value in extra.items():
        if isinstance(value,(np.ndarray,int,float,bool,np.generic)):report['arrays'][key]=value
    for key in generated[0]:
        values=[value[key] for value in generated]
        if all(isinstance(value,(np.ndarray,int,float,bool,np.generic,list,tuple)) for value in values):
            try:report['arrays']['direct_'+key]=np.asarray(values)
            except (ValueError,TypeError):pass
    if split=='test':
        for graph,row in enumerate(report['outer']):
            row['pre_isi10_mae']=float(extra['graph_pre_isi10_mae'][graph])
            row['direct_timing_valid']=bool(extra['direct_timing_valid'])
    report['arrays']['row_json']=json_value(report['row']);return report


def run(c,setting,stage,reference):
    folder='inner_raw' if stage=='inner' else ('train_raw' if stage=='train' else 'raw')
    path=c['out']/folder/f'{c["tag"]}_fold{c["fold"]}_{setting["name"]}_{stage}_raw.npz';journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=dict(checkpoint_provenance(c['parent_path']),stage=stage,setting=setting);cached=weak.cached_result(path,journal,expected)
    if cached is not None:return cached
    arrays=prior.raw_header(c,setting,stage);arrays.update(dc_offsets_pa=setting['dc_offsets_pa'],inherited_feedback_jump_pa=c['control']['feedback_jump_pa'])
    saved=c['saved']
    if stage=='inner':seeds=saved['training_seeds']+INNER_SEED_OFFSET;graph_seeds=saved['train_graph_seeds'];conditions=c['inner_conditions'];groups=c['inner_groups'];weights=c['inner_weights'];prefix='graph';fitted=c['inner_fitted']
    elif stage=='train':seeds=saved['training_seeds'];graph_seeds=saved['train_graph_seeds'];conditions=saved['sim_train_conditions'];groups=saved['sim_train_groups'];weights=saved['sim_train_weights'];prefix='train_graph';fitted=c['fitted']
    else:seeds=saved['test_seeds'];graph_seeds=saved['test_graph_seeds'];conditions=saved['sim_conditions'];groups=saved['sim_groups'];weights=saved['sim_weights'];prefix='outer_graph';fitted=c['fitted']
    nets=[apply_dc(net,setting['dc_offsets_pa']) for net in prior.networks(c,graph_seeds)];results=[]
    gains=parent.condition_model.condition_gains(fitted,conditions,float(saved['condition_shrink'][1]))
    parent.pack_fitted(arrays,'condition_fit_',fitted)
    for graph,(network,seed) in enumerate(zip(nets,seeds)):
        result=engine.simulate(network,c['p'],c['pulses'],len(conditions),int(seed),c['mechanism'],saved['rise_tau_s'],
            condition_gain_by_trial_area=gains,state_fraction=float(saved['state_fraction'][1]),state_cross_fraction=float(saved['state_cross_fraction'][1]),
            state_tau_s=float(saved['state_tau_s'][1]),feedback_jump_pa=setting['feedback_jump_pa'])
        results.append(result);parent.pack_result(arrays,f'{prefix}{graph}_',result);parent.pack_network(arrays,f'{prefix}{graph}_network_',network)
        original=prior.networks(c,[graph_seeds[graph]])[0]
        arrays[f'{prefix}{graph}_dc_offsets_by_unit_pa']=network['baseline_current_pa']-original['baseline_current_pa']
    report=evaluate(results,nets,c,stage if stage!='outer' else 'test',reference)
    row=dict(report['row'],**setting)
    arrays.update(report['arrays']);arrays.update(row_json=json_value(row),sim_conditions=conditions,sim_groups=groups,sim_weights=weights,
        simulation_seeds=seeds,graph_seeds=graph_seeds,bandwidth_json=json_value(reference['bandwidth']))
    atomic_savez(path,arrays);result=dict(row=serializable(row),outer=report['outer'],archive_path=str(path),archive_sha256=fit.sha(path),setting=setting)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json_value(dict(status=stage+'_complete',pair='/'.join(c['names']),fold=c['fold'],setting=setting['name'],pre_isi10_mae=row['pre_isi10_mae'],dc_offsets_pa=setting['dc_offsets_pa'])),flush=True)
    return result


def rate_values(result):return np.asarray(result['row']['observed_e_pre_rates_hz'],float)


def match_dose(c,dose,control,probe,slope,reference):
    target=rate_values(control).mean(0);values=[];trajectory=[];offset=np.zeros(2);current_slope=slope.copy()
    previous=None
    for index in range(3):
        setting=dict(name=f'b{dose:g}_probe{index}',feedback_jump_pa=dose,dc_offsets_pa=offset.tolist(),probe_index=index)
        result=run(c,setting,'inner',reference);mean=rate_values(result).mean(0);residual=mean-target
        result['row'].update(e_pre_rate_residual_hz=residual.tolist(),graph_e_pre_rate_residual_hz=(rate_values(result)-rate_values(control)).tolist())
        values.append(result);matched=bool(np.all(abs(residual)<=RATE_TOLERANCE_HZ+1e-10))
        if previous is not None:
            delta_offset=offset-previous['offset'];delta_rate=mean-previous['rate']
            secant=np.divide(delta_rate,delta_offset,out=np.full(2,np.nan),where=abs(delta_offset)>=1.)
            reliable=np.isfinite(secant)&(secant>=SLOPE_FLOOR)&(abs(delta_offset)>=1.)
            current_slope=np.where(reliable,secant,slope)
        else:secant=np.full(2,np.nan);reliable=np.zeros(2,bool)
        proposal=np.clip(offset-residual/current_slope,-DC_BOUND_PA,DC_BOUND_PA)
        trajectory.append(dict(probe_index=index,dc_offsets_pa=offset.copy(),mean_e_pre_rates_hz=mean.copy(),
            residual_hz=residual.copy(),slope_hz_per_pa=current_slope.copy(),secant_hz_per_pa=secant,
            secant_reliable=reliable,proposed_dc_offsets_pa=proposal.copy(),matched=matched))
        if matched or index==2 or np.array_equal(proposal,offset):break
        previous=dict(offset=offset.copy(),rate=mean.copy());offset=proposal
    chosen=min(range(len(values)),key=lambda index:rate_key(values[index]['row']))
    return dict(feedback_jump_pa=dose,results=values,trajectory=serializable(trajectory),selected_probe_index=chosen,
        selected=values[chosen],target_e_pre_rates_hz=target.tolist(),initial_slope_hz_per_pa=slope.tolist())


def cached(c,split,reference):
    location=c['control']['train_archive_path' if split=='train' else 'outer_archive_path'];prefix='train_graph' if split=='train' else 'outer_graph'
    graph_seeds=c['saved']['train_graph_seeds'] if split=='train' else c['saved']['test_graph_seeds']
    with np.load(location,allow_pickle=False) as archive:
        results=[parent.restore_result(archive,c['p'],f'{prefix}{graph}_') for graph in range(2)]
        return evaluate(results,prior.networks(c,graph_seeds),c,split,reference)


def process_job(job):
    pair,fold,out=job;names,tag,path,saved,p,mechanism,pulses,balance,control=read_parent(pair,fold)
    destination=out/f'{tag}_fold{fold}_fit.npz';journal=out/f'{tag}_fold{fold}_journal.json';expected=checkpoint_provenance(path)
    existing=weak.cached_result(destination,journal,expected)
    if existing is not None:return existing
    data=fit.real_data(names);test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test;groups=np.unique(data['group'][train]);inner=train&np.isin(data['group'],groups[[1,4]]);inner_fit=train&~inner
    for key,mask in (('train_rows',train),('test_rows',test),('inner_val_rows',inner),('inner_fit_rows',inner_fit)):np.testing.assert_array_equal(saved[key],data['source_rows'][mask])
    if data['sources']!=json.loads(str(saved['mat_sources_json'])):raise AssertionError('Real data fingerprints differ')
    real_first,_=head.first_helper.real_first_and_counts(names,data)
    c=dict(names=names,tag=tag,fold=fold,out=out,parent_path=path,parent_archive=Path(control['outer_archive_path']),saved=saved,p=p,
        mechanism=mechanism,pulses=pulses,balance=balance,control=control,data=data,test=test,train=train,inner=inner,real_first=real_first,
        real_window_counts=prior.unsigned_counts(metrics.real_window_counts(names,data)),fitted=weak.fitted_from_saved(saved,'full_condition_'),
        inner_fitted=weak.fitted_from_saved(saved,'inner_condition_'),inner_conditions=np.tile(np.arange(96),2),inner_groups=np.repeat(groups[[1,4]],96),inner_weights=np.ones(192),
        direct_references={'inner':direct.real_reference(names,data,inner)})
    raw=timing.real_population_events(names,design=data);real_fit=timing.subset_recordings(raw,inner_fit);real_val=timing.subset_recordings(raw,inner)
    band=scoring.prepare_bandwidth(real_fit['measures'],real_fit['condition'],real_fit['group'],real_fit['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(band)!=json_value(json.loads(str(saved['inner_bandwidth_json']))):raise AssertionError('Inner bandwidth differs')
    reference=scoring.prepare_reference(real_val['measures'],real_val['condition'],real_val['group'],real_val['weights'],band,required_conditions=np.arange(96))
    control_setting=dict(name='inherited_control',feedback_jump_pa=control['feedback_jump_pa'],dc_offsets_pa=[0.,0.],probe_index=0)
    control_inner=run(c,control_setting,'inner',reference)
    plus_setting=dict(name='control_plus30',feedback_jump_pa=control['feedback_jump_pa'],dc_offsets_pa=[30.,30.],probe_index=0)
    plus=run(c,plus_setting,'inner',reference)
    raw_slope=(rate_values(plus).mean(0)-rate_values(control_inner).mean(0))/30.
    slope=np.where(np.isfinite(raw_slope),np.maximum(raw_slope,SLOPE_FLOOR),SLOPE_FLOOR)
    doses=[match_dose(c,dose,control_inner,plus,slope,reference) for dose in DOSES_PA]
    target=rate_values(control_inner).mean(0);base_row=dict(control_inner['row'],e_pre_rate_residual_hz=[0.,0.],graph_e_pre_rate_residual_hz=np.zeros((2,2)).tolist())
    rows,chosen,selection_source=choose([base_row,*[dose['selected']['row'] for dose in doses]],fit.target_statistics(data,inner)['rates'])
    selected=doses[chosen-1]['selected'];setting=dict(selected['setting'],name='fast_candidate')
    train_raw=timing.subset_recordings(raw,train)
    final_band=scoring.prepare_bandwidth(train_raw['measures'],train_raw['condition'],train_raw['group'],train_raw['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(final_band)!=json_value(json.loads(str(saved['final_bandwidth_json']))):raise AssertionError('Final bandwidth differs')
    train_ref=scoring.prepare_reference(train_raw['measures'],train_raw['condition'],train_raw['group'],train_raw['weights'],final_band,required_conditions=np.arange(96))
    c['direct_references']['train']=direct.real_reference(names,data,train)
    control_train=cached(c,'train',train_ref);candidate_train=run(c,setting,'train',train_ref)
    train_target=np.asarray(control_train['row']['observed_e_pre_rates_hz']).mean(0)
    control_train['row'].update(e_pre_rate_residual_hz=[0.,0.]);candidate_train['row'].update(
        e_pre_rate_residual_hz=(rate_values(candidate_train).mean(0)-train_target).tolist(),
        graph_e_pre_rate_residual_hz=(rate_values(candidate_train)-np.asarray(control_train['row']['observed_e_pre_rates_hz'])).tolist())
    train_rows=guarded([control_train['row'],candidate_train['row']],fit.target_statistics(data,train)['rates'])
    promoted=bool(rows[chosen]['eligible'] and train_rows[1]['eligible'])
    # Fixed diagnostic finalist is simulated even if it cannot be promoted.
    real_test=timing.subset_recordings(raw,test)
    outer_ref=scoring.prepare_reference(real_test['measures'],real_test['condition'],real_test['group'],real_test['weights'],final_band,required_conditions=np.arange(96))
    c['direct_references']['test']=direct.real_reference(names,data,test)
    candidate_outer=run(c,setting,'outer',outer_ref);control_outer=cached(c,'test',outer_ref)
    effective_train=candidate_train['archive_path'] if promoted else control['train_archive_path']
    effective_outer=candidate_outer['archive_path'] if promoted else control['outer_archive_path']
    with np.load(candidate_train['archive_path'],allow_pickle=False) as z:train_counts=z['counts10ms'].copy()
    with np.load(candidate_outer['archive_path'],allow_pickle=False) as z:outer_counts=z['counts5ms'].copy()
    arrays={key:saved[key] for key in parent.SHARED_FIELDS}
    arrays.update(pair='/'.join(names),fold=fold,area=saved['area'],readout_indices=saved['readout_indices'],parameters_json=saved['parameters_json'],mechanism_json=saved['mechanism_json'],
        pulses_by_area_json=saved['pulses_by_area_json'],arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],
        variant_names=np.array(VARIANTS),selected_variant_index=2,selected_candidate_index=chosen,selected_dose_pa=setting['feedback_jump_pa'],selected_dc_offsets_pa=setting['dc_offsets_pa'],
        promotion_pass=promoted,diagnostic_only=not promoted,selection_source=selection_source,inner_eligible=rows[chosen]['eligible'],train_eligible=train_rows[1]['eligible'],
        parent_burstfeedback_fit_path=str(path),parent_burstfeedback_fit_sha256=fit.sha(path),inherited_feedback_jump_pa=control['feedback_jump_pa'],
        control_train_archive_path=control['train_archive_path'],control_train_archive_sha256=control['train_archive_sha256'],
        control_outer_archive_path=control['outer_archive_path'],control_outer_archive_sha256=control['outer_archive_sha256'],
        candidate_train_archive_path=candidate_train['archive_path'],candidate_train_archive_sha256=candidate_train['archive_sha256'],
        candidate_outer_archive_path=candidate_outer['archive_path'],candidate_outer_archive_sha256=candidate_outer['archive_sha256'],
        effective_train_archive_path=effective_train,effective_train_archive_sha256=fit.sha(effective_train),
        effective_outer_archive_path=effective_outer,effective_outer_archive_sha256=fit.sha(effective_outer),
        archive_paths=np.array([control['outer_archive_path'],candidate_outer['archive_path'],effective_outer]),
        archive_sha256=np.array([control['outer_archive_sha256'],candidate_outer['archive_sha256'],fit.sha(effective_outer)]),archive_is_cached=np.array([True,False,not promoted]),
        all_train_counts=np.array([control_train['arrays']['counts10ms'],train_counts,train_counts if promoted else control_train['arrays']['counts10ms']]),
        all_sim_counts5ms=np.array([control_outer['arrays']['counts5ms'],outer_counts,outer_counts if promoted else control_outer['arrays']['counts5ms']]),
        inner_statistics_json=json_value(rows),final_training_statistics_json=json_value(train_rows),matching_trajectories_json=json_value(doses),
        matching_control_target_e_pre_rates_hz=target,matching_control_raw_slope_hz_per_pa=raw_slope,matching_control_slope_hz_per_pa=slope,
        rate_tolerance_hz=RATE_TOLERANCE_HZ,dc_bound_pa=DC_BOUND_PA,slope_floor_hz_per_pa=SLOPE_FLOOR,guard_margins_json=json_value(MARGINS),
        inner_bandwidth_json=json_value(band),final_bandwidth_json=json_value(final_band),mat_sources_json=json_value(data['sources']),
        inner_fit_groups=saved['inner_fit_groups'],inner_val_groups=saved['inner_val_groups'],inner_fit_rows=saved['inner_fit_rows'],inner_val_rows=saved['inner_val_rows'],
        inner_sim_conditions=c['inner_conditions'],inner_sim_groups=c['inner_groups'],inner_sim_weights=c['inner_weights'],inner_simulation_seeds=saved['training_seeds']+INNER_SEED_OFFSET,
        score_start_s=-.25,bin_s=.005,train_bin_s=.01)
    all_inner=[control_inner,plus,*[result for dose in doses for result in dose['results']]]
    with np.load(candidate_train['archive_path'],allow_pickle=False) as train_archive,np.load(candidate_outer['archive_path'],allow_pickle=False) as outer_archive:
        for split,reference_report,candidate_archive in (('training',control_train,train_archive),('outer',control_outer,outer_archive)):
            for public,key in (('isi_probability','graph_isi_probability'),('isi_density','graph_isi_density'),('band_probability','graph_band_probability'),
                ('band_density','graph_band_density'),('interval_count','graph_interval_count'),('short_interval_count','graph_short_interval_count'),
                ('rate_hz','graph_rate_hz'),('e_rate_hz','graph_e_rate_hz'),('observed_e_pre_rates_hz','observed_e_pre_rates_hz')):
                actual_control=reference_report['arrays'][key];candidate=candidate_archive[key]
                arrays['all_'+split+'_'+public]=np.array([actual_control,candidate,candidate if promoted else actual_control])
    arrays['real_outer_fastburst_json']=json_value(c['direct_references']['test'])
    arrays['real_training_fastburst_json']=json_value(c['direct_references']['train'])
    arrays['inner_matched_control_observed_e_pre_rates_hz']=rate_values(control_inner)
    arrays['inner_selected_observed_e_pre_rates_hz']=rate_values(selected)
    arrays['inner_selected_graph_e_pre_rate_residual_hz']=np.asarray(rows[chosen]['graph_e_pre_rate_residual_hz'])
    arrays['training_selected_graph_e_pre_rate_residual_hz']=np.asarray(train_rows[1]['graph_e_pre_rate_residual_hz'])
    outer_control_e=np.asarray(control_outer['row']['observed_e_pre_rates_hz']);outer_candidate_e=np.asarray(candidate_outer['row']['observed_e_pre_rates_hz'])
    arrays['outer_selected_graph_e_pre_rate_residual_hz']=outer_candidate_e-outer_control_e
    arrays['inner_archive_paths']=np.array([r['archive_path'] for r in all_inner]);arrays['inner_archive_sha256']=np.array([r['archive_sha256'] for r in all_inner])
    parent.pack_fitted(arrays,'inner_condition_',c['inner_fitted']);parent.pack_fitted(arrays,'full_condition_',c['fitted'])
    atomic_savez(destination,arrays)
    outer=[]
    for label,values in ((VARIANTS[0],control_outer['outer']),(VARIANTS[1],candidate_outer['outer']),
        (VARIANTS[2],candidate_outer['outer'] if promoted else control_outer['outer'])):
        outer.extend(dict(row,pair='/'.join(names),fold=fold,model=label,promotion_pass=promoted,diagnostic_only=label==VARIANTS[1] and not promoted) for row in values)
    choice=dict(pair='/'.join(names),fold=fold,selected_dose_pa=setting['feedback_jump_pa'],dc_offsets_pa=setting['dc_offsets_pa'],
        selection_source=selection_source,inner_eligible=rows[chosen]['eligible'],train_eligible=train_rows[1]['eligible'],promotion_pass=promoted,
        inner_pre_isi10_mae=rows[chosen]['pre_isi10_mae'],inner_control_pre_isi10_mae=rows[0]['pre_isi10_mae'],
        max_e_pre_rate_residual_hz=float(np.max(abs(np.asarray(rows[chosen]['e_pre_rate_residual_hz'])))))
    result=dict(choice=choice,inner_candidates=[dict(pair='/'.join(names),fold=fold,candidate_index=i,**row) for i,row in enumerate(rows)],
        matching_probes=[dict(pair='/'.join(names),fold=fold,dose_pa=dose['feedback_jump_pa'],**value['row']) for dose in doses for value in dose['results']],
        final_training=[dict(pair='/'.join(names),fold=fold,model=label,**row) for label,row in zip(VARIANTS[:2],train_rows)],outer=outer,sources=data['sources'],physical_runs=2*(len(all_inner)+2))
    archives={r['archive_path']:r['archive_sha256'] for r in [*all_inner,candidate_train,candidate_outer]}
    write_json(journal,dict(provenance=expected,output_sha256=fit.sha(destination),archive_sha256=archives,result=result))
    print(json_value(dict(status='case_complete',**choice)),flush=True);return result


def verify_parent():
    prior.verify_parent();m=json.loads((prior.OUT/'manifest.json').read_text())
    if m['status']!='complete' or m['rows']['fits']!=16 or m['script_sha256']!=fit.sha(prior.__file__):raise AssertionError('Complete frozen burst parent required')
    for name,digest in m['input_sha256'].items():
        if fit.sha(name)!=digest:raise AssertionError('Frozen burst input differs:'+name)
    for name,digest in m['output_fit_sha256'].items():
        if fit.sha(prior.OUT/name)!=digest:raise AssertionError('Frozen burst fit differs:'+name)
    delivery=json.loads((prior.OUT/'delivery_manifest.json').read_text())
    if delivery['status']!='complete':raise AssertionError('Burst delivery incomplete')
    for key in ('source_sha256','artifact_sha256'):
        for name,digest in delivery[key].items():
            if fit.sha(ROOT/name)!=digest:raise AssertionError('Frozen burst delivery differs:'+name)


def input_paths():
    paths=[Path(__file__),Path(direct.__file__),PROTOCOL,prior.OUT/'manifest.json',prior.OUT/'delivery_manifest.json']
    m=json.loads((prior.OUT/'manifest.json').read_text());paths.extend(Path(name) for name in m['input_sha256'])
    delivery=json.loads((prior.OUT/'delivery_manifest.json').read_text())
    for key in ('source_sha256','artifact_sha256'):paths.extend(ROOT/name for name in delivery[key])
    for pair in range(4):
        for fold in range(4):
            names,tag,path,saved,p,m,pulses,balance,control=read_parent(pair,fold);paths.extend((path,Path(control['train_archive_path']),Path(control['outer_archive_path'])))
    return list(dict.fromkeys(paths))


def checks():
    assert DOSES_PA==(300.,450.,600.) and DC_BOUND_PA==120. and RATE_TOLERANCE_HZ==1.
    assert MARGINS['first_early_mae']==.01 and MARGINS['mmd']==.005


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6);parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();checks()
    if args.check_only:print('Fast-burst fixed doses, rate matching, and guard constants PASS; no outcomes read.');return
    if not 1<=args.workers<=6:raise ValueError('Workers must be1..6')
    verify_parent();hashes={str(path):fit.sha(path) for path in input_paths()};out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    execution=dict(script_sha256=fit.sha(__file__),input_sha256=hashes);ep=out/'execution_provenance.json'
    if ep.exists() and json.loads(ep.read_text())!=execution:raise AssertionError('Execution fingerprints differ')
    write_json(ep,execution);start=time.monotonic();jobs=[(pair,fold,out) for pair in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    for field in ('inner_candidates','matching_probes','final_training','outer'):fit.write(out/(('outer_metrics' if field=='outer' else field)+'.csv'),[row for result in results for row in result[field]])
    fit.write(out/'selection.csv',[r['choice'] for r in results])
    for name,digest in hashes.items():
        if fit.sha(name)!=digest:raise AssertionError('Frozen source changed:'+name)
    verify_parent();fits={p.name:fit.sha(p) for p in sorted(out.glob('*_fit.npz'))}
    outputs={folder:{str(p.relative_to(out)):fit.sha(p) for p in sorted((out/folder).glob('*_raw.npz'))} for folder in ('inner_raw','train_raw','raw')}
    assert len(fits)==16 and len(outputs['train_raw'])==16 and len(outputs['raw'])==16
    write_json(out/'manifest.json',dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=fits,
        inner_output_sha256=outputs['inner_raw'],train_output_sha256=outputs['train_raw'],raw_output_sha256=outputs['raw'],
        mat_sha256={k:v for r in results for k,v in r['sources'].items()},variant_names=VARIANTS,actual_network_runs=sum(r['physical_runs'] for r in results),
        rows=dict(fits=16,inner_archives=len(outputs['inner_raw']),train_archives=16,outer_archives=16,selection=16),elapsed_seconds=time.monotonic()-start,
        rate_tolerance_hz=RATE_TOLERANCE_HZ,dc_bound_pa=DC_BOUND_PA,slope_floor_hz_per_pa=SLOPE_FLOOR,guard_margins=MARGINS,
        matching='OnlyINNER:pairedinheritedcontroland+30pAobservedE;rawactive+upto2clippedDCcorrections;secantreliableiff|deltaDC|>=1pAandfinitepositive>=.025.ChooseevaluatedpointminmaxE-rate-residual,thenDCL2,thenearlierpoint.',
        selection='PrimarymeanareaPREISI<10msprobabilityMAE,grapherrorsbeforeaverage;eligibleimprovingdosepreferred,matchedorunmatchedbestdiagnosticotherwise.OnlyINNEReligibleANDfullTRAINeligiblecasepromotes;physicalsamecandidateOUTERalwaysretained,unpromotedeffectiveselectedmapsinheritedcontrol.',
        scope='Frozen8/80msfeedbackat300/450/600pA;observedEonlyuniformDC.Explicitinheritedratecontrol,actualrateerrorsretained.Etypesarenotrecordedidentity.IndependentlyscoredOUTERsarepreviouslyexplored;notnewconfirmation.'))
    print(json_value(dict(status='complete',fits=16,actual_network_runs=sum(r['physical_runs'] for r in results))),flush=True)


if __name__=='__main__':main()
