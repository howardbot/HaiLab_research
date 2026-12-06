"""Fixed two-compartment structural test with matched-rate passive and active arms.

Only synthetic observed E somata receive the new dendrite. Geometry, backprop-
spike drive, inherited feedback and routing are identical in passive and active
arms; regenerative conductance is disabled only in passive. INNER matching uses
paired inherited 0/+30pA probes and raw plus at most two clipped E-cell DC
corrections, selecting the best evaluated rate residual as in frozen fastburst.

Both matched arms are actually evaluated on full TRAIN and OUTER. Active can
promote only if INNER and TRAIN: E PRE means match inherited within1Hz per area;
all fastburst collateral guards pass; PRE<10ms MAE worsens by at most.01; and
PRE2<=ISI<5ms probability MAE improves by>1e-10 over BOTH inherited and passive.
Passive must be rate matched and direct timing finite. OUTER never selects.
Previously explored folds and all inherited choices remain exploratory.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_fastburst_experiment as fast
import mechanistic_dendritic_model as engine

direct=fast.direct
prior=fast.prior
head=fast.head
parent=fast.parent
weak=fast.weak
fit=fast.fit
lif=fast.lif
scoring=fast.scoring
timing=fast.timing
ROOT=fast.ROOT
OUT=ROOT/'results/simulation_network/mechanistic_dendritic'
INNER_SEED_OFFSET=91000001
VARIANTS=('inherited_control','geometry_matched_passive','active_candidate','effective_selected')
MODES=('passive','active')
RATE_TOLERANCE_HZ=fast.RATE_TOLERANCE_HZ
DC_BOUND_PA=fast.DC_BOUND_PA
SLOPE_FLOOR=fast.SLOPE_FLOOR
ISI10_MARGIN=.01
serializable=fast.serializable
json_value=fast.json_value
write_json=fast.write_json
atomic_savez=fast.atomic_savez


def read_parent(pair,fold):
    names,tag,_,saved,p,mechanism,pulses,balance,control=fast.read_parent(pair,fold)
    path=fast.OUT/f'{tag}_fold{fold}_fit.npz';manifest=json.loads((fast.OUT/'manifest.json').read_text())
    if fit.sha(path)!=manifest['output_fit_sha256'][path.name]:raise AssertionError('Fastburst effective fit differs')
    with np.load(path,allow_pickle=False) as z:
        promoted=bool(z['promotion_pass'])
        inherited_b=float(z['selected_dose_pa']) if promoted else float(z['inherited_feedback_jump_pa'])
        inherited_dc=z['selected_dc_offsets_pa'].copy() if promoted else np.zeros(2)
        control=dict(feedback_jump_pa=inherited_b,inherited_dc_offsets_pa=inherited_dc.tolist(),
            train_archive_path=str(z['effective_train_archive_path']),train_archive_sha256=str(z['effective_train_archive_sha256']),
            outer_archive_path=str(z['effective_outer_archive_path']),outer_archive_sha256=str(z['effective_outer_archive_sha256']))
    for split in ('train','outer'):
        if fit.sha(control[split+'_archive_path'])!=control[split+'_archive_sha256']:raise AssertionError('Effective '+split+' control differs')
    return names,tag,path,saved,p,mechanism,pulses,balance,control


def base_networks(c,seeds):
    return [fast.apply_dc(net,c['control']['inherited_dc_offsets_pa']) for net in prior.networks(c,seeds)]


def checkpoint_provenance(path):
    modules=(engine,fast,direct,prior,head,parent,weak,scoring,timing,fit,lif)
    return dict(driver_sha256=fit.sha(__file__),parent_fit_sha256=fit.sha(path),parent_manifest_sha256=fit.sha(fast.OUT/'manifest.json'),
        parent_delivery_sha256=fit.sha(fast.OUT/'delivery_manifest.json'),
        source_sha256={str(Path(module.__file__)):fit.sha(module.__file__) for module in modules})


def evaluate(results,nets,c,split,reference):
    report=fast.evaluate(results,nets,c,split,reference)
    generated=np.asarray(report['arrays']['graph_band_probability']);actual=c['direct_references'][split]['band_probability']
    probability=generated[:,0,:,1];density=np.asarray(report['arrays']['graph_band_density'])[:,0,:,1]
    graph_error=abs(probability-actual[0,:,1]).mean(1)
    extra=dict(pre_band25_mae=float(graph_error.mean()),graph_pre_band25_mae=graph_error,
        graph_pre_band25_probability=probability,graph_pre_band25_density=density)
    report['row'].update(serializable(extra));report['arrays'].update(extra,row_json=json_value(report['row']))
    if split=='test':
        for graph,row in enumerate(report['outer']):row['pre_band25_mae']=float(graph_error[graph])
    return report


def guard_rows(rows,target_rates):
    fast.guarded(rows,target_rates);control=rows[0]
    for row in rows:
        row['pre_isi10_within_margin']=bool(weak.finite(row['pre_isi10_mae']) and weak.finite(control['pre_isi10_mae'])
            and row['pre_isi10_mae']<=control['pre_isi10_mae']+ISI10_MARGIN+1e-10)
        row['band25_improvement_vs_inherited']=control['pre_band25_mae']-row['pre_band25_mae']
        row['band25_improved_vs_inherited']=bool(row['band25_improvement_vs_inherited']>1e-10)
        row['eligible']=bool(row['rate_matched'] and row['relative_rate_guard_pass'] and row['fano_valid'] and row['fano_guard_pass']
            and row['dependency_valid'] and row['shape_valid'] and row['direct_timing_valid'] and row['pre_isi10_within_margin']
            and row['band25_improved_vs_inherited'] and all(row[key+'_within_margin'] for key in fast.MARGINS))
    active=rows[2];passive=rows[1]
    active['band25_improvement_vs_passive']=passive['pre_band25_mae']-active['pre_band25_mae']
    active['band25_improved_vs_passive']=bool(active['band25_improvement_vs_passive']>1e-10)
    active['passive_comparator_valid']=bool(passive['rate_matched'] and passive['direct_timing_valid'])
    active['eligible']=bool(active['eligible'] and active['band25_improved_vs_passive'] and active['passive_comparator_valid'])
    return rows


def run(c,setting,stage,reference):
    folder='inner_raw' if stage=='inner' else ('train_raw' if stage=='train' else 'raw')
    path=c['out']/folder/f'{c["tag"]}_fold{c["fold"]}_{setting["name"]}_{stage}_raw.npz';journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    expected=dict(checkpoint_provenance(c['parent_path']),stage=stage,setting=setting);cached=weak.cached_result(path,journal,expected)
    if cached is not None:return cached
    arrays=prior.raw_header(c,setting,stage);arrays.update(dendritic_mode=setting['dendritic_mode'],dc_offsets_pa=setting['dc_offsets_pa'],
        inherited_dc_offsets_pa=c['control']['inherited_dc_offsets_pa'],parent_effective_feedback_jump_pa=c['control']['feedback_jump_pa'])
    saved=c['saved']
    if stage=='inner':seeds=saved['training_seeds']+INNER_SEED_OFFSET;graph_seeds=saved['train_graph_seeds'];conditions=c['inner_conditions'];groups=c['inner_groups'];weights=c['inner_weights'];prefix='graph';fitted=c['inner_fitted']
    elif stage=='train':seeds=saved['training_seeds'];graph_seeds=saved['train_graph_seeds'];conditions=saved['sim_train_conditions'];groups=saved['sim_train_groups'];weights=saved['sim_train_weights'];prefix='train_graph';fitted=c['fitted']
    else:seeds=saved['test_seeds'];graph_seeds=saved['test_graph_seeds'];conditions=saved['sim_conditions'];groups=saved['sim_groups'];weights=saved['sim_weights'];prefix='outer_graph';fitted=c['fitted']
    nets=[fast.apply_dc(net,setting['dc_offsets_pa']) for net in base_networks(c,graph_seeds)];results=[]
    gains=parent.condition_model.condition_gains(fitted,conditions,float(saved['condition_shrink'][1]));parent.pack_fitted(arrays,'condition_fit_',fitted)
    for graph,(network,seed) in enumerate(zip(nets,seeds)):
        result=engine.simulate(network,c['p'],c['pulses'],len(conditions),int(seed),c['mechanism'],saved['rise_tau_s'],
            condition_gain_by_trial_area=gains,state_fraction=float(saved['state_fraction'][1]),state_cross_fraction=float(saved['state_cross_fraction'][1]),
            state_tau_s=float(saved['state_tau_s'][1]),feedback_jump_pa=c['control']['feedback_jump_pa'],dendritic_mode=setting['dendritic_mode'])
        results.append(result);parent.pack_result(arrays,f'{prefix}{graph}_',result);parent.pack_network(arrays,f'{prefix}{graph}_network_',network)
        original=base_networks(c,[graph_seeds[graph]])[0];arrays[f'{prefix}{graph}_additional_dc_by_unit_pa']=network['baseline_current_pa']-original['baseline_current_pa']
    report=evaluate(results,nets,c,stage if stage!='outer' else 'test',reference);row=dict(report['row'],**setting)
    arrays.update(report['arrays']);arrays.update(row_json=json_value(row),sim_conditions=conditions,sim_groups=groups,sim_weights=weights,
        simulation_seeds=seeds,graph_seeds=graph_seeds,bandwidth_json=json_value(reference['bandwidth']))
    atomic_savez(path,arrays);result=dict(row=serializable(row),outer=report['outer'],archive_path=str(path),archive_sha256=fit.sha(path),setting=setting)
    write_json(journal,dict(provenance=expected,output_sha256=result['archive_sha256'],result=result))
    print(json_value(dict(status=stage+'_complete',pair='/'.join(c['names']),fold=c['fold'],setting=setting['name'],pre_band25_mae=row['pre_band25_mae'],dc_offsets_pa=setting['dc_offsets_pa'])),flush=True)
    return result


def match_arm(c,mode,control,slope,reference):
    target=fast.rate_values(control).mean(0);values=[];trajectory=[];offset=np.zeros(2);previous=None
    for index in range(3):
        setting=dict(name=f'{mode}_probe{index}',dendritic_mode=mode,feedback_jump_pa=c['control']['feedback_jump_pa'],dc_offsets_pa=offset.tolist(),probe_index=index)
        result=run(c,setting,'inner',reference);mean=fast.rate_values(result).mean(0);residual=mean-target
        result['row'].update(e_pre_rate_residual_hz=residual.tolist(),graph_e_pre_rate_residual_hz=(fast.rate_values(result)-fast.rate_values(control)).tolist())
        values.append(result);matched=bool(np.all(abs(residual)<=RATE_TOLERANCE_HZ+1e-10))
        if previous is not None:
            delta=offset-previous['offset'];secant=np.divide(mean-previous['rate'],delta,out=np.full(2,np.nan),where=abs(delta)>=1.)
            reliable=np.isfinite(secant)&(secant>=SLOPE_FLOOR)&(abs(delta)>=1.);used=np.where(reliable,secant,slope)
        else:secant=np.full(2,np.nan);reliable=np.zeros(2,bool);used=slope.copy()
        proposal=np.clip(offset-residual/used,-DC_BOUND_PA,DC_BOUND_PA)
        trajectory.append(dict(probe_index=index,dc_offsets_pa=offset.copy(),mean_e_pre_rates_hz=mean.copy(),residual_hz=residual.copy(),
            slope_hz_per_pa=used.copy(),secant_hz_per_pa=secant,secant_reliable=reliable,proposed_dc_offsets_pa=proposal.copy(),matched=matched))
        if matched or index==2 or np.array_equal(proposal,offset):break
        previous=dict(offset=offset.copy(),rate=mean.copy());offset=proposal
    selected=min(range(len(values)),key=lambda i:fast.rate_key(values[i]['row']))
    return dict(mode=mode,results=values,trajectory=serializable(trajectory),selected_probe_index=selected,selected=values[selected])


def cached(c,split,reference):
    location=c['control']['train_archive_path' if split=='train' else 'outer_archive_path'];prefix='train_graph' if split=='train' else 'outer_graph'
    seeds=c['saved']['train_graph_seeds'] if split=='train' else c['saved']['test_graph_seeds']
    with np.load(location,allow_pickle=False) as archive:
        results=[parent.restore_result(archive,c['p'],f'{prefix}{graph}_') for graph in range(2)]
        return evaluate(results,base_networks(c,seeds),c,split,reference)


def add_rate_residual(row,control):
    rate=np.asarray(row['observed_e_pre_rates_hz']);reference=np.asarray(control['observed_e_pre_rates_hz'])
    row.update(e_pre_rate_residual_hz=(rate.mean(0)-reference.mean(0)).tolist(),graph_e_pre_rate_residual_hz=(rate-reference).tolist())


def process_job(job):
    pair,fold,out=job;names,tag,path,saved,p,mechanism,pulses,balance,control=read_parent(pair,fold)
    destination=out/f'{tag}_fold{fold}_fit.npz';journal=out/f'{tag}_fold{fold}_journal.json';expected=checkpoint_provenance(path)
    old=weak.cached_result(destination,journal,expected)
    if old is not None:return old
    data=fit.real_data(names);test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test;groups=np.unique(data['group'][train]);inner=train&np.isin(data['group'],groups[[1,4]]);inner_fit=train&~inner
    for key,mask in (('train_rows',train),('test_rows',test),('inner_val_rows',inner),('inner_fit_rows',inner_fit)):np.testing.assert_array_equal(saved[key],data['source_rows'][mask])
    if data['sources']!=json.loads(str(saved['mat_sources_json'])):raise AssertionError('Real recording differs')
    real_first,_=head.first_helper.real_first_and_counts(names,data)
    c=dict(names=names,tag=tag,fold=fold,out=out,parent_path=path,parent_archive=Path(control['outer_archive_path']),saved=saved,p=p,
        mechanism=mechanism,pulses=pulses,balance=balance,control=control,data=data,test=test,train=train,inner=inner,real_first=real_first,
        real_window_counts=prior.unsigned_counts(prior.metrics.real_window_counts(names,data)),fitted=weak.fitted_from_saved(saved,'full_condition_'),
        inner_fitted=weak.fitted_from_saved(saved,'inner_condition_'),inner_conditions=np.tile(np.arange(96),2),inner_groups=np.repeat(groups[[1,4]],96),inner_weights=np.ones(192),
        direct_references={'inner':direct.real_reference(names,data,inner)})
    raw=timing.real_population_events(names,design=data);real_fit=timing.subset_recordings(raw,inner_fit);real_val=timing.subset_recordings(raw,inner)
    band=scoring.prepare_bandwidth(real_fit['measures'],real_fit['condition'],real_fit['group'],real_fit['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(band)!=json_value(json.loads(str(saved['inner_bandwidth_json']))):raise AssertionError('Inherited inner bandwidth differs')
    reference=scoring.prepare_reference(real_val['measures'],real_val['condition'],real_val['group'],real_val['weights'],band,required_conditions=np.arange(96))
    control_setting=dict(name='inherited_control',dendritic_mode='inherited',feedback_jump_pa=control['feedback_jump_pa'],dc_offsets_pa=[0.,0.],probe_index=0)
    control_inner=run(c,control_setting,'inner',reference);plus=run(c,dict(control_setting,name='inherited_plus30',dc_offsets_pa=[30.,30.]),'inner',reference)
    raw_slope=(fast.rate_values(plus).mean(0)-fast.rate_values(control_inner).mean(0))/30.
    slope=np.where(np.isfinite(raw_slope),np.maximum(raw_slope,SLOPE_FLOOR),SLOPE_FLOOR)
    arms=[match_arm(c,mode,control_inner,slope,reference) for mode in MODES]
    base_row=dict(control_inner['row']);add_rate_residual(base_row,base_row)
    inner_rows=guard_rows([base_row,*[dict(arm['selected']['row']) for arm in arms]],fit.target_statistics(data,inner)['rates'])
    settings=[dict(arm['selected']['setting'],name=mode) for arm,mode in zip(arms,MODES)]
    real_train=timing.subset_recordings(raw,train)
    final_band=scoring.prepare_bandwidth(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(final_band)!=json_value(json.loads(str(saved['final_bandwidth_json']))):raise AssertionError('Inherited final bandwidth differs')
    train_ref=scoring.prepare_reference(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],final_band,required_conditions=np.arange(96))
    c['direct_references']['train']=direct.real_reference(names,data,train)
    control_train=cached(c,'train',train_ref);train_arms=[run(c,setting,'train',train_ref) for setting in settings]
    training_rows=[control_train['row'],*[value['row'] for value in train_arms]]
    for row in training_rows:add_rate_residual(row,control_train['row'])
    training_rows=guard_rows(training_rows,fit.target_statistics(data,train)['rates'])
    promoted=bool(inner_rows[2]['eligible'] and training_rows[2]['eligible'])
    # Both fixed structural hypotheses are evaluated regardless of promotion.
    real_test=timing.subset_recordings(raw,test);c['direct_references']['test']=direct.real_reference(names,data,test)
    outer_ref=scoring.prepare_reference(real_test['measures'],real_test['condition'],real_test['group'],real_test['weights'],final_band,required_conditions=np.arange(96))
    outer_arms=[run(c,setting,'outer',outer_ref) for setting in settings];control_outer=cached(c,'test',outer_ref)
    effective_train=train_arms[1]['archive_path'] if promoted else control['train_archive_path'];effective_outer=outer_arms[1]['archive_path'] if promoted else control['outer_archive_path']
    arrays={key:saved[key] for key in parent.SHARED_FIELDS}
    arrays.update(pair='/'.join(names),fold=fold,area=saved['area'],readout_indices=saved['readout_indices'],parameters_json=saved['parameters_json'],mechanism_json=saved['mechanism_json'],
        pulses_by_area_json=saved['pulses_by_area_json'],arrival_s=saved['arrival_s'],rise_tau_s=saved['rise_tau_s'],variant_names=np.array(VARIANTS),selected_variant_index=3,
        promotion_pass=promoted,diagnostic_only=not promoted,inner_active_eligible=inner_rows[2]['eligible'],train_active_eligible=training_rows[2]['eligible'],
        parent_fastburst_fit_path=str(path),parent_fastburst_fit_sha256=fit.sha(path),inherited_feedback_jump_pa=control['feedback_jump_pa'],inherited_dc_offsets_pa=control['inherited_dc_offsets_pa'],
        control_train_archive_path=control['train_archive_path'],control_train_archive_sha256=control['train_archive_sha256'],control_outer_archive_path=control['outer_archive_path'],control_outer_archive_sha256=control['outer_archive_sha256'],
        effective_train_archive_path=effective_train,effective_train_archive_sha256=fit.sha(effective_train),effective_outer_archive_path=effective_outer,effective_outer_archive_sha256=fit.sha(effective_outer),
        archive_paths=np.array([control['outer_archive_path'],*[v['archive_path'] for v in outer_arms],effective_outer]),
        archive_sha256=np.array([control['outer_archive_sha256'],*[v['archive_sha256'] for v in outer_arms],fit.sha(effective_outer)]),archive_is_cached=np.array([True,False,False,not promoted]),
        train_archive_paths=np.array([control['train_archive_path'],*[v['archive_path'] for v in train_arms],effective_train]),
        train_archive_sha256=np.array([control['train_archive_sha256'],*[v['archive_sha256'] for v in train_arms],fit.sha(effective_train)]),
        inner_statistics_json=json_value(inner_rows),final_training_statistics_json=json_value(training_rows),matching_trajectories_json=json_value(arms),
        arm_settings_json=json_value(settings),arm_dc_offsets_pa=np.array([s['dc_offsets_pa'] for s in settings]),matching_control_target_e_pre_rates_hz=fast.rate_values(control_inner).mean(0),
        matching_control_raw_slope_hz_per_pa=raw_slope,matching_control_slope_hz_per_pa=slope,rate_tolerance_hz=RATE_TOLERANCE_HZ,dc_bound_pa=DC_BOUND_PA,slope_floor_hz_per_pa=SLOPE_FLOOR,
        guard_margins_json=json_value(fast.MARGINS),pre_isi10_margin=ISI10_MARGIN,inner_bandwidth_json=json_value(band),final_bandwidth_json=json_value(final_band),
        real_outer_fastburst_json=json_value(c['direct_references']['test']),real_training_fastburst_json=json_value(c['direct_references']['train']),mat_sources_json=json_value(data['sources']),
        inner_fit_groups=saved['inner_fit_groups'],inner_val_groups=saved['inner_val_groups'],inner_fit_rows=saved['inner_fit_rows'],inner_val_rows=saved['inner_val_rows'],
        inner_sim_conditions=c['inner_conditions'],inner_sim_groups=c['inner_groups'],inner_sim_weights=c['inner_weights'],inner_simulation_seeds=saved['training_seeds']+INNER_SEED_OFFSET,
        score_start_s=-.25,bin_s=.005,train_bin_s=.01)
    all_inner=[control_inner,plus,*[result for arm in arms for result in arm['results']]]
    arrays['inner_archive_paths']=np.array([r['archive_path'] for r in all_inner]);arrays['inner_archive_sha256']=np.array([r['archive_sha256'] for r in all_inner])
    for scope,control_report,values in (('training',control_train,train_arms),('outer',control_outer,outer_arms)):
        with np.load(values[0]['archive_path'],allow_pickle=False) as passive,np.load(values[1]['archive_path'],allow_pickle=False) as active:
            archives=(passive,active)
            for public,key in (('isi_probability','graph_isi_probability'),('isi_density','graph_isi_density'),('band_probability','graph_band_probability'),('band_density','graph_band_density'),
                ('interval_count','graph_interval_count'),('short_interval_count','graph_short_interval_count'),('rate_hz','graph_rate_hz'),('e_rate_hz','graph_e_rate_hz'),('observed_e_pre_rates_hz','observed_e_pre_rates_hz')):
                control_values=control_report['arrays'][key];passive_values=passive[key];active_values=active[key]
                arrays['all_'+scope+'_'+public]=np.array([control_values,passive_values,active_values,active_values if promoted else control_values])
            countkey='counts10ms' if scope=='training' else 'counts5ms';public='all_train_counts' if scope=='training' else 'all_sim_counts5ms'
            control_values=control_report['arrays'][countkey];arrays[public]=np.array([control_values,passive[countkey],active[countkey],active[countkey] if promoted else control_values])
    arrays['inner_control_observed_e_pre_rates_hz']=fast.rate_values(control_inner)
    arrays['inner_arm_observed_e_pre_rates_hz']=np.array([fast.rate_values(arm['selected']) for arm in arms])
    arrays['inner_arm_graph_e_pre_rate_residual_hz']=arrays['inner_arm_observed_e_pre_rates_hz']-arrays['inner_control_observed_e_pre_rates_hz']
    for scope in ('training','outer'):
        values=arrays['all_'+scope+'_observed_e_pre_rates_hz'];arrays[scope+'_arm_graph_e_pre_rate_residual_hz']=values[1:3]-values[0]
    parent.pack_fitted(arrays,'inner_condition_',c['inner_fitted']);parent.pack_fitted(arrays,'full_condition_',c['fitted']);atomic_savez(destination,arrays)
    outer=[]
    for label,values in ((VARIANTS[0],control_outer['outer']),(VARIANTS[1],outer_arms[0]['outer']),(VARIANTS[2],outer_arms[1]['outer']),(VARIANTS[3],outer_arms[1]['outer'] if promoted else control_outer['outer'])):
        outer.extend(dict(row,pair='/'.join(names),fold=fold,model=label,promotion_pass=promoted,diagnostic_only=label in VARIANTS[1:3] and not promoted) for row in values)
    choice=dict(pair='/'.join(names),fold=fold,promotion_pass=promoted,inner_active_eligible=inner_rows[2]['eligible'],train_active_eligible=training_rows[2]['eligible'],
        passive_dc_offsets_pa=settings[0]['dc_offsets_pa'],active_dc_offsets_pa=settings[1]['dc_offsets_pa'],
        inner_control_pre_band25_mae=inner_rows[0]['pre_band25_mae'],inner_passive_pre_band25_mae=inner_rows[1]['pre_band25_mae'],inner_active_pre_band25_mae=inner_rows[2]['pre_band25_mae'])
    result=dict(choice=choice,inner_candidates=[dict(pair='/'.join(names),fold=fold,**row) for row in inner_rows],
        matching_probes=[dict(pair='/'.join(names),fold=fold,mode=arm['mode'],**v['row']) for arm in arms for v in arm['results']],
        final_training=[dict(pair='/'.join(names),fold=fold,model=label,**row) for label,row in zip(VARIANTS[:3],training_rows)],outer=outer,sources=data['sources'],physical_runs=2*(len(all_inner)+4))
    archived=[*all_inner,*train_arms,*outer_arms];write_json(journal,dict(provenance=expected,output_sha256=fit.sha(destination),archive_sha256={r['archive_path']:r['archive_sha256'] for r in archived},result=result))
    print(json_value(dict(status='case_complete',**choice)),flush=True);return result


def verify_parent():
    fast.verify_parent();manifest=json.loads((fast.OUT/'manifest.json').read_text())
    if manifest['status']!='complete' or manifest['rows']['fits']!=16 or manifest['script_sha256']!=fit.sha(fast.__file__):raise AssertionError('Frozen fastburst effective parent required')
    for name,digest in manifest['input_sha256'].items():
        if fit.sha(name)!=digest:raise AssertionError('Frozen parentinput differs:'+name)
    for name,digest in manifest['output_fit_sha256'].items():
        if fit.sha(fast.OUT/name)!=digest:raise AssertionError('Frozen parentfit differs:'+name)
    delivery=json.loads((fast.OUT/'delivery_manifest.json').read_text())
    if delivery['status']!='complete':raise AssertionError('Fastburst delivery incomplete')
    for key in ('source_sha256','artifact_sha256'):
        for name,digest in delivery[key].items():
            if fit.sha(ROOT/name)!=digest:raise AssertionError('Frozen delivery differs:'+name)


def input_paths():
    paths=[Path(__file__),Path(engine.__file__),Path(fast.__file__),Path(direct.__file__),fast.OUT/'manifest.json',fast.OUT/'delivery_manifest.json']
    manifest=json.loads((fast.OUT/'manifest.json').read_text());paths.extend(Path(name) for name in manifest['input_sha256'])
    delivery=json.loads((fast.OUT/'delivery_manifest.json').read_text())
    for key in ('source_sha256','artifact_sha256'):paths.extend(ROOT/name for name in delivery[key])
    for pair in range(4):
        for fold in range(4):
            names,tag,path,saved,p,m,pulses,balance,control=read_parent(pair,fold);paths.extend((path,Path(control['train_archive_path']),Path(control['outer_archive_path'])))
    return list(dict.fromkeys(paths))


def checks():
    assert MODES==('passive','active') and len(VARIANTS)==4 and ISI10_MARGIN==.01


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();checks()
    if args.check_only:print('Dendritic passive/active rate matching and promotion contracts PASS; no outcomes read.');return
    if not 1<=args.workers<=6:raise ValueError('Workers must be1..6')
    verify_parent();hashes={str(path):fit.sha(path) for path in input_paths()};out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    execution=dict(script_sha256=fit.sha(__file__),input_sha256=hashes);ep=out/'execution_provenance.json'
    if ep.exists() and json.loads(ep.read_text())!=execution:raise AssertionError('Execution fingerprint differs')
    write_json(ep,execution);start=time.monotonic();jobs=[(pair,fold,out) for pair in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    for key in ('inner_candidates','matching_probes','final_training','outer'):fit.write(out/(('outer_metrics' if key=='outer' else key)+'.csv'),[r for result in results for r in result[key]])
    fit.write(out/'selection.csv',[r['choice'] for r in results])
    for name,digest in hashes.items():
        if fit.sha(name)!=digest:raise AssertionError('Frozen sourcechanged:'+name)
    verify_parent();fits={p.name:fit.sha(p) for p in sorted(out.glob('*_fit.npz'))};outputs={folder:{str(p.relative_to(out)):fit.sha(p) for p in sorted((out/folder).glob('*_raw.npz'))} for folder in ('inner_raw','train_raw','raw')}
    assert len(fits)==16 and len(outputs['train_raw'])==32 and len(outputs['raw'])==32
    write_json(out/'manifest.json',dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=fits,inner_output_sha256=outputs['inner_raw'],train_output_sha256=outputs['train_raw'],raw_output_sha256=outputs['raw'],
        mat_sha256={k:v for r in results for k,v in r['sources'].items()},variant_names=VARIANTS,actual_network_runs=sum(r['physical_runs'] for r in results),elapsed_seconds=time.monotonic()-start,
        rows=dict(fits=16,inner_archives=len(outputs['inner_raw']),train_archives=32,outer_archives=32,selection=16),
        primary='Mean graphwise areaPRE2<=ISI<5ms absolute probabilityerror; parentandpassivebothmustbeimprovedby>1e-10foractivepromotion.',
        matching='ObservedEonlyINNERDCmatchingtoinheritedcontrol;raw+upto2corrections,totaladditionalDC±120pA,1Hzmean-graphtolerance;bestmatchkeymaxresidual,DCL2,earlierprobe.',
        scope='Truegeometry-matchedpassivecontrolandactiveregenerativedendrite,bothphysicalTRAIN+OUTER;inheritedfeedback/schedule/resourceκ/graphsfrozen.NoOUTERselection;unpromotedeffectiveheadrollsback.Exploratorypreviouslyviewedfolds,norecordedcellidentityoruniqueconnectivityclaim.'))
    print(json_value(dict(status='complete',fits=16,actual_network_runs=sum(r['physical_runs'] for r in results))),flush=True)


if __name__=='__main__':main()
