"""Test a fixed mixed population of synthetic active and passive dendrites.

Both E subtypes have the established geometry. Keep the parent circuit and
trial draws, reuse the exact rate controls from the prior structural experiment,
and calibrate four subtype-specific tonic offsets with INNER rates only.
A single mixed hypothesis is always run on TRAIN and OUTER.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_dendritic_experiment as previous
import mechanistic_mixed_dendritic_model as engine


fast = previous.fast
direct = previous.direct
prior = previous.prior
head = previous.head
parent = previous.parent
weak = previous.weak
fit = previous.fit
scoring = previous.scoring
timing = previous.timing
ROOT = previous.ROOT
OUT = ROOT / 'results/simulation_network/mechanistic_mixed_dendritic'
VARIANTS = ('inherited_control', 'geometry_matched_passive', 'all_active_diagnostic',
            'mixed_candidate', 'effective_selected')
AXIS_TYPES = ('passive', 'active')
RATE_TOLERANCE_HZ = previous.RATE_TOLERANCE_HZ
SUBTYPE_TOLERANCE_HZ = 2.
DC_BOUND_PA = previous.DC_BOUND_PA
SLOPE_FLOOR = previous.SLOPE_FLOOR
ISI10_MARGIN = previous.ISI10_MARGIN
json_value = previous.json_value
write_json = previous.write_json
atomic_savez = previous.atomic_savez
DIRECT_ARRAYS = {
    'isi_probability': 'graph_isi_probability', 'isi_density': 'graph_isi_density',
    'band_probability': 'graph_band_probability', 'band_density': 'graph_band_density',
    'interval_count': 'graph_interval_count', 'short_interval_count': 'graph_short_interval_count',
    'rate_hz': 'graph_rate_hz', 'e_rate_hz': 'graph_e_rate_hz',
    'observed_e_pre_rates_hz': 'observed_e_pre_rates_hz', 'subtype_pre_rates_hz': 'subtype_pre_rates_hz',
}


@lru_cache(maxsize=1)
def parent_manifest():
    return json.loads((previous.OUT / 'manifest.json').read_text())


def read_parent(pair, fold):
    names, tag, _, saved, p, mechanism, pulses, balance, control = previous.read_parent(pair, fold)
    path = previous.OUT / f'{tag}_fold{fold}_fit.npz'
    manifest = parent_manifest()
    if fit.sha(path) != manifest['output_fit_sha256'][path.name]:
        raise AssertionError('Frozen dendritic fit differs')
    with np.load(path, allow_pickle=False) as z:
        promoted = bool(z['promotion_pass'])
        choices = json.loads(z['arm_settings_json'].item())
        arms = json.loads(z['matching_trajectories_json'].item())
        inner_raw = {Path(str(name)).name: (str(name), str(sha)) for name, sha in zip(z['inner_archive_paths'], z['inner_archive_sha256'])}
        baseline_inner = inner_raw[f'{tag}_fold{fold}_inherited_control_inner_raw.npz']
        inner_arms = [(arm['selected']['archive_path'], arm['selected']['archive_sha256']) for arm in arms]
        for filename, digest in inner_arms:
            if inner_raw[Path(filename).name] != (filename, digest):
                raise AssertionError('Selected INNER archive differs from frozen inventory')
        sources = {'inner': [inner_arms[1] if promoted else baseline_inner, *inner_arms]}
        for stage, paths, digests in (
            ('train', z['train_archive_paths'], z['train_archive_sha256']),
            ('outer', z['archive_paths'], z['archive_sha256']),
        ):
            sources[stage] = [(str(paths[i]), str(digests[i])) for i in (3, 1, 2)]
        old = dict(promoted=promoted, sources=sources,
                   initial_offsets=np.asarray([choice['dc_offsets_pa'] for choice in choices], float).T,
                   initial_slope=z['matching_control_slope_hz_per_pa'].copy(),
                   inner_seeds=z['inner_simulation_seeds'].copy(),
                   latest_dc=choices[1]['dc_offsets_pa'] if promoted else [0., 0.])
    for filename, digest in {pair for seq in old['sources'].values() for pair in seq}:
        if fit.sha(filename) != digest:
            raise AssertionError('Frozen dendritic comparator raw differs')
    return names, tag, path, saved, p, mechanism, pulses, balance, control, old


def checkpoint_provenance(path):
    modules = (engine, previous, previous.engine, fast, direct, prior, head, parent, weak, scoring, timing, fit)
    return dict(driver_sha256=fit.sha(__file__), parent_fit_sha256=fit.sha(path),
                parent_manifest_sha256=fit.sha(previous.OUT / 'manifest.json'),
                parent_delivery_sha256=fit.sha(previous.OUT / 'delivery_manifest.json'),
                source_sha256={str(Path(module.__file__)): fit.sha(module.__file__) for module in modules})


def subtype_labels(network):
    labels = np.full(len(network['area']), -1, dtype=np.int8)
    labels[engine.feedback_units(network)] = 0
    labels[engine.active_units(network)] = 1
    return labels


def apply_subtype_dc(network, offsets, labels):
    offsets = np.asarray(offsets, float)
    if offsets.shape != (2, 2) or not np.isfinite(offsets).all() or np.any(abs(offsets) > DC_BOUND_PA + 1e-12):
        raise ValueError('Bounded offsets with shape area by subtype required')
    eligible = labels >= 0
    current = network['baseline_current_pa'].copy()
    current[eligible] += offsets[network['area'][eligible], labels[eligible]]
    return dict(network, baseline_current_pa=current)


def subtype_rates(result, network, labels, p, conditions, groups, weights):
    lo, hi = np.rint((np.array([-.25, 0.]) - p.start_s) / p.dt_s).astype(int)
    step = result['spike_step']
    pre = (step >= lo) & (step < hi)
    units = result['spike_unit'][pre]
    trial_weights = direct.balanced_weights(conditions, groups, weights)
    rates = np.bincount(units, weights=trial_weights[result['spike_trial'][pre]], minlength=len(labels)) / .25
    return np.asarray([[rates[(network['area'] == area) & (labels == cell)].mean()
                       for cell in (0, 1)] for area in (0, 1)])


def stage_inputs(c, stage):
    saved = c['saved']
    if stage == 'inner':
        return (c['old']['inner_seeds'], saved['train_graph_seeds'], c['inner_conditions'],
                c['inner_groups'], c['inner_weights'], 'graph', c['inner_fitted'])
    if stage == 'train':
        seeds, graph_seeds, prefix, stem = saved['training_seeds'], saved['train_graph_seeds'], 'train_graph', 'sim_train_'
    else:
        seeds, graph_seeds, prefix, stem = saved['test_seeds'], saved['test_graph_seeds'], 'outer_graph', 'sim_'
    return (seeds, graph_seeds, saved[stem+'conditions'], saved[stem+'groups'], saved[stem+'weights'], prefix, c['fitted'])


def evaluate(results, networks, masks, c, stage, reference, conditions, groups, weights):
    report = previous.evaluate(results, networks, c, 'test' if stage == 'outer' else stage, reference)
    subtype = np.asarray([subtype_rates(r, net, labels, c['p'], conditions, groups, weights)
                          for r, net, labels in zip(results, networks, masks)])
    report['row']['subtype_pre_rates_hz'] = subtype.tolist()
    report['arrays']['subtype_pre_rates_hz'] = subtype
    if stage == 'outer':
        for i, row in enumerate(report['outer']):
            row.update(subtype_pre_rates_hz=subtype[i].tolist(),
                       observed_e_pre_rates_hz=report['arrays']['observed_e_pre_rates_hz'][i].tolist())
    return report


def cached_comparators(c, stage, reference):
    seeds, graph_seeds, conditions, groups, weights, prefix, _ = stage_inputs(c, stage)
    networks = previous.base_networks(c, graph_seeds)
    masks = [subtype_labels(network) for network in networks]
    # In the only promoted parent case, archived effective and all-active are identical.
    reports = {}
    for path, _ in c['old']['sources'][stage]:
        if path in reports:
            continue
        with np.load(path, allow_pickle=False) as z:
            results = [parent.restore_result(z, c['p'], f'{prefix}{i}_') for i in range(2)]
            for i, result in enumerate(results):
                if int(result['simulation_seed']) != int(seeds[i]):
                    raise AssertionError('Cached comparator simulation seed differs')
                np.testing.assert_array_equal(z[f'{prefix}{i}_network_graph_seed'], graph_seeds[i])
                np.testing.assert_array_equal(z[f'{prefix}{i}_network_inhibitory'], networks[i]['inhibitory'])
                np.testing.assert_array_equal(z[f'{prefix}{i}_network_area'], networks[i]['area'])
        reports[path] = evaluate(results, networks, masks, c, stage, reference, conditions, groups, weights)
    return [reports[path] for path, _ in c['old']['sources'][stage]]


def run(c, setting, stage, reference):
    folder = {'inner': 'inner_raw', 'train': 'train_raw', 'outer': 'raw'}[stage]
    path = c['out'] / folder / f'{c["tag"]}_fold{c["fold"]}_{setting["name"]}_{stage}_raw.npz'
    journal = path.with_name(path.name.replace('_raw.npz', '_journal.json'))
    provenance = dict(checkpoint_provenance(c['parent_path']), stage=stage, setting=setting)
    cached = weak.cached_result(path, journal, provenance)
    if cached is not None:
        return cached
    arrays = prior.raw_header(c, setting, stage)
    arrays.update(dendritic_mode='mixed', subtype_dc_offsets_pa=setting['subtype_dc_offsets_pa'],
                  subtype_axis_types=AXIS_TYPES, mask_seed_offset=engine.MASK_SEED_OFFSET,
                  inherited_dc_offsets_pa=c['control']['inherited_dc_offsets_pa'],
                  parent_effective_dendritic_offsets_pa=c['old']['latest_dc'])
    seeds, graph_seeds, conditions, groups, weights, prefix, fitted = stage_inputs(c, stage)
    bases = previous.base_networks(c, graph_seeds)
    masks = [subtype_labels(network) for network in bases]
    networks = [apply_subtype_dc(net, setting['subtype_dc_offsets_pa'], labels) for net, labels in zip(bases, masks)]
    gains = parent.condition_model.condition_gains(fitted, conditions, float(c['saved']['condition_shrink'][1]))
    parent.pack_fitted(arrays, 'condition_fit_', fitted)
    results = []
    for i, (network, labels, seed) in enumerate(zip(networks, masks, seeds)):
        saved = c['saved']
        result = engine.simulate(network, c['p'], c['pulses'], len(conditions), int(seed), c['mechanism'],
            saved['rise_tau_s'], condition_gain_by_trial_area=gains, state_fraction=float(saved['state_fraction'][1]),
            state_cross_fraction=float(saved['state_cross_fraction'][1]), state_tau_s=float(saved['state_tau_s'][1]),
            feedback_jump_pa=setting['feedback_jump_pa'], dendritic_mode='mixed')
        np.testing.assert_array_equal(result['dendritic_active_units'], np.flatnonzero(labels == 1))
        results.append(result)
        stem = f'{prefix}{i}_'
        parent.pack_result(arrays, stem, result)
        parent.pack_network(arrays, stem+'network_', network)
        arrays[stem+'mixed_subtype_labels'] = labels
        arrays[stem+'additional_dc_by_unit_pa'] = network['baseline_current_pa'] - bases[i]['baseline_current_pa']
    report = evaluate(results, networks, masks, c, stage, reference, conditions, groups, weights)
    row = dict(report['row'], **setting)
    arrays.update(report['arrays'], row_json=json_value(row), sim_conditions=conditions, sim_groups=groups,
                  sim_weights=weights, simulation_seeds=seeds, graph_seeds=graph_seeds,
                  bandwidth_json=json_value(reference['bandwidth']))
    atomic_savez(path, arrays)
    result = dict(row=row, outer=report['outer'], archive_path=str(path), archive_sha256=fit.sha(path), setting=setting)
    write_json(journal, dict(provenance=provenance, output_sha256=result['archive_sha256'], result=result))
    print(json_value(dict(status=stage+'_complete', pair='/'.join(c['names']), fold=c['fold'],
                          setting=setting['name'], pre_band25_mae=row['pre_band25_mae'],
                          subtype_dc_offsets_pa=setting['subtype_dc_offsets_pa'])), flush=True)
    return result


def rate_residuals(row, control):
    previous.add_rate_residual(row, control)
    subtype = np.asarray(row['subtype_pre_rates_hz']) - np.asarray(control['subtype_pre_rates_hz'])
    row['graph_subtype_pre_rate_residual_hz'] = subtype.tolist()
    row['subtype_pre_rate_residual_hz'] = subtype.mean(0).tolist()


def match_key(row):
    magnitudes = (np.max(np.abs(row['e_pre_rate_residual_hz'])) / RATE_TOLERANCE_HZ,
                  np.max(np.abs(row['subtype_pre_rate_residual_hz'])) / SUBTYPE_TOLERANCE_HZ)
    return max(magnitudes), np.linalg.norm(row['subtype_dc_offsets_pa']), row['probe_index']


def guarded(rows, target_rates):
    fast.guarded(rows, target_rates)
    control = rows[0]
    for row in rows:
        row['subtype_rate_matched'] = bool(np.all(np.abs(row['subtype_pre_rate_residual_hz']) <= SUBTYPE_TOLERANCE_HZ+1e-10))
        row['pre_isi10_within_margin'] = bool(row['pre_isi10_mae'] <= control['pre_isi10_mae'] + ISI10_MARGIN + 1e-10)
        row['band25_improvement_vs_inherited'] = control['pre_band25_mae'] - row['pre_band25_mae']
        row['band25_improved_vs_inherited'] = bool(row['band25_improvement_vs_inherited'] > 1e-10)
        row['eligible'] = all(row[k] for k in (
            'rate_matched', 'subtype_rate_matched', 'relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass',
            'dependency_valid', 'shape_valid', 'direct_timing_valid', 'pre_isi10_within_margin',
            'band25_improved_vs_inherited', *(k+'_within_margin' for k in fast.MARGINS)))
    return rows


def match_mixed(c, control, reference):
    offsets = c['old']['initial_offsets'].copy()
    initial = np.broadcast_to(c['old']['initial_slope'][:, None], (2, 2)).copy()
    target = np.asarray(control['subtype_pre_rates_hz']).mean(0)
    history, values = [], []
    previous_probe = None
    for index in range(3):
        setting = dict(name=f'mixed_probe{index}', dendritic_mode='mixed',
                       subtype_dc_offsets_pa=offsets.tolist(), probe_index=index,
                       feedback_jump_pa=c['control']['feedback_jump_pa'])
        value = run(c, setting, 'inner', reference)
        row = value['row']
        rate_residuals(row, control)
        rates = np.asarray(row['subtype_pre_rates_hz']).mean(0)
        error = rates - target
        slopes = initial.copy()
        secant = np.full((2, 2), np.nan)
        reliable = np.zeros((2, 2), dtype=bool)
        if previous_probe is not None:
            delta = offsets - previous_probe[0]
            secant = np.divide(rates - previous_probe[1], delta, out=secant, where=np.abs(delta) >= 1.)
            reliable = np.isfinite(secant) & (secant >= SLOPE_FLOOR)
            slopes[reliable] = secant[reliable]
        proposal = np.clip(offsets - error / slopes, -DC_BOUND_PA, DC_BOUND_PA)
        matched = match_key(row)[0] <= 1 + 1e-10
        history.append(dict(probe_index=index, subtype_dc_offsets_pa=offsets.copy(), mean_subtype_pre_rates_hz=rates,
                            residual_hz=error, pooled_residual_hz=row['e_pre_rate_residual_hz'], slope_hz_per_pa=slopes,
                            secant_hz_per_pa=secant, secant_reliable=reliable,
                            proposed_subtype_dc_offsets_pa=proposal.copy(), matched=matched))
        values.append(value)
        if matched or index == 2 or np.array_equal(proposal, offsets):
            break
        previous_probe = offsets.copy(), rates
        offsets = proposal
    index = min(range(len(values)), key=lambda i: match_key(values[i]['row']))
    return dict(history=history, results=values, selected_probe_index=index, selected=values[index])


def process_job(job):
    pair, fold, out = job
    names, tag, path, saved, p, mechanism, pulses, balance, control, old = read_parent(pair, fold)
    destination = out/f'{tag}_fold{fold}_fit.npz'
    journal = out/f'{tag}_fold{fold}_journal.json'
    expected = checkpoint_provenance(path)
    existing = weak.cached_result(destination, journal, expected)
    if existing is not None:
        return existing

    data = fit.real_data(names)
    test = np.isin(data['group'], fit.coarse.FOLDS[fold])
    train = ~test
    groups = np.unique(data['group'][train])
    inner = train & np.isin(data['group'], groups[[1,4]])
    inner_fit = train & ~inner
    for key, mask in (('train_rows', train), ('test_rows', test), ('inner_val_rows', inner), ('inner_fit_rows', inner_fit)):
        np.testing.assert_array_equal(saved[key], data['source_rows'][mask])
    if data['sources'] != json.loads(str(saved['mat_sources_json'])):
        raise AssertionError('Real recording differs')
    real_first, _ = head.first_helper.real_first_and_counts(names, data)
    c = dict(names=names, tag=tag, fold=fold, out=out, parent_path=path, saved=saved, p=p, mechanism=mechanism,
             pulses=pulses, balance=balance, control=control, old=old, data=data, test=test, train=train, inner=inner,
             real_first=real_first, parent_archive=Path(old['sources']['outer'][0][0]),
             real_window_counts=prior.unsigned_counts(prior.metrics.real_window_counts(names,data)),
             fitted=weak.fitted_from_saved(saved,'full_condition_'),
             inner_fitted=weak.fitted_from_saved(saved,'inner_condition_'), inner_conditions=np.tile(np.arange(96), 2),
             inner_groups=np.repeat(groups[[1,4]],96), inner_weights=np.ones(192),
             direct_references={'inner': direct.real_reference(names,data,inner)})
    raw = timing.real_population_events(names, design=data)
    real_fit = timing.subset_recordings(raw, inner_fit)
    real_val = timing.subset_recordings(raw, inner)
    band = scoring.prepare_bandwidth(real_fit['measures'], real_fit['condition'], real_fit['group'],
                                     real_fit['weights'], taus_s=(.005,), required_conditions=np.arange(96))
    if json_value(band) != json_value(json.loads(str(saved['inner_bandwidth_json']))):
        raise AssertionError('Parent INNER bandwidth differs')
    inner_ref = scoring.prepare_reference(real_val['measures'], real_val['condition'], real_val['group'],
                                          real_val['weights'], band, required_conditions=np.arange(96))
    inner_control = cached_comparators(c, 'inner', inner_ref)
    mixed = match_mixed(c, inner_control[0]['row'], inner_ref)
    setting = dict(mixed['selected']['setting'], name='mixed')
    inner_rows = [dict(report['row']) for report in inner_control] + [dict(mixed['selected']['row'])]
    for row in inner_rows:
        rate_residuals(row, inner_rows[0])
    guarded(inner_rows, fit.target_statistics(data,inner)['rates'])

    real_train = timing.subset_recordings(raw,train)
    final_band = scoring.prepare_bandwidth(real_train['measures'],real_train['condition'],real_train['group'],
                                           real_train['weights'],taus_s=(.005,),required_conditions=np.arange(96))
    if json_value(final_band) != json_value(json.loads(str(saved['final_bandwidth_json']))):
        raise AssertionError('Parent TRAIN bandwidth differs')
    train_ref = scoring.prepare_reference(real_train['measures'],real_train['condition'],real_train['group'],
                                          real_train['weights'],final_band,required_conditions=np.arange(96))
    c['direct_references']['train'] = direct.real_reference(names,data,train)
    train_control = cached_comparators(c, 'train', train_ref)
    mixed_train = run(c, setting, 'train', train_ref)
    train_rows = [dict(report['row']) for report in train_control] + [dict(mixed_train['row'])]
    for row in train_rows:
        rate_residuals(row, train_rows[0])
    guarded(train_rows, fit.target_statistics(data,train)['rates'])
    promoted = bool(inner_rows[-1]['eligible'] and train_rows[-1]['eligible'])

    real_test = timing.subset_recordings(raw,test)
    c['direct_references']['test'] = direct.real_reference(names,data,test)
    outer_ref = scoring.prepare_reference(real_test['measures'],real_test['condition'],real_test['group'],
                                          real_test['weights'],final_band,required_conditions=np.arange(96))
    outer_control = cached_comparators(c, 'outer', outer_ref)
    mixed_outer = run(c, setting, 'outer', outer_ref)

    train_sources = [*old['sources']['train'], (mixed_train['archive_path'], mixed_train['archive_sha256'])]
    outer_sources = [*old['sources']['outer'], (mixed_outer['archive_path'], mixed_outer['archive_sha256'])]
    train_sources.append(train_sources[3 if promoted else 0])
    outer_sources.append(outer_sources[3 if promoted else 0])
    archives = [*mixed['results'], mixed_train, mixed_outer]
    arrays = {key:saved[key] for key in parent.SHARED_FIELDS}
    arrays.update(pair='/'.join(names), fold=fold, area=saved['area'], readout_indices=saved['readout_indices'],
        parameters_json=saved['parameters_json'], mechanism_json=saved['mechanism_json'], pulses_by_area_json=saved['pulses_by_area_json'],
        arrival_s=saved['arrival_s'], rise_tau_s=saved['rise_tau_s'], variant_names=VARIANTS, selected_variant_index=4,
        promotion_pass=promoted, diagnostic_only=not promoted, inner_mixed_eligible=inner_rows[-1]['eligible'],
        train_mixed_eligible=train_rows[-1]['eligible'], parent_promotion_pass=old['promoted'],
        parent_dendritic_fit_path=str(path), parent_dendritic_fit_sha256=fit.sha(path), inherited_feedback_jump_pa=control['feedback_jump_pa'],
        inherited_dc_offsets_pa=control['inherited_dc_offsets_pa'], parent_effective_dendritic_offsets_pa=old['latest_dc'],
        subtype_dc_offsets_pa=setting['subtype_dc_offsets_pa'], subtype_axis_types=AXIS_TYPES,
        train_archive_paths=[a for a,_ in train_sources], train_archive_sha256=[b for _,b in train_sources],
        archive_paths=[a for a,_ in outer_sources], archive_sha256=[b for _,b in outer_sources],
        archive_is_cached=[True,True,True,False,not promoted],
        control_train_archive_path=train_sources[0][0], control_train_archive_sha256=train_sources[0][1],
        control_outer_archive_path=outer_sources[0][0], control_outer_archive_sha256=outer_sources[0][1],
        effective_train_archive_path=train_sources[-1][0], effective_train_archive_sha256=train_sources[-1][1],
        effective_outer_archive_path=outer_sources[-1][0], effective_outer_archive_sha256=outer_sources[-1][1],
        arm_settings_json=json_value(setting), matching_trajectory_json=json_value(mixed),
        matching_control_target_e_pre_rates_hz=np.asarray(inner_rows[0]['observed_e_pre_rates_hz']).mean(0),
        matching_control_target_subtype_pre_rates_hz=np.asarray(inner_rows[0]['subtype_pre_rates_hz']).mean(0),
        matching_initial_control_slope_hz_per_pa=old['initial_slope'], matching_initial_subtype_dc_offsets_pa=old['initial_offsets'],
        rate_tolerance_hz=RATE_TOLERANCE_HZ, subtype_rate_tolerance_hz=SUBTYPE_TOLERANCE_HZ,
        dc_bound_pa=DC_BOUND_PA, slope_floor_hz_per_pa=SLOPE_FLOOR, guard_margins_json=json_value(fast.MARGINS),
        pre_isi10_margin=ISI10_MARGIN, mask_seed_offset=engine.MASK_SEED_OFFSET,
        inner_statistics_json=json_value(inner_rows), final_training_statistics_json=json_value(train_rows),
        real_outer_fastburst_json=json_value(c['direct_references']['test']),
        real_training_fastburst_json=json_value(c['direct_references']['train']), mat_sources_json=json_value(data['sources']),
        inner_bandwidth_json=json_value(band), final_bandwidth_json=json_value(final_band),
        inner_fit_groups=saved['inner_fit_groups'], inner_val_groups=saved['inner_val_groups'],
        inner_fit_rows=saved['inner_fit_rows'], inner_val_rows=saved['inner_val_rows'],
        inner_sim_conditions=c['inner_conditions'], inner_sim_groups=c['inner_groups'], inner_sim_weights=c['inner_weights'],
        inner_simulation_seeds=old['inner_seeds'],
        inner_comparator_archive_paths=[a for a,_ in old['sources']['inner']],
        inner_comparator_archive_sha256=[b for _,b in old['sources']['inner']],
        inner_archive_paths=[value['archive_path'] for value in mixed['results']],
        inner_archive_sha256=[value['archive_sha256'] for value in mixed['results']],
        score_start_s=-.25, bin_s=.005, train_bin_s=.01)
    for scope, stage, comparator, candidate in (('training','train',train_control,mixed_train), ('outer','outer',outer_control,mixed_outer)):
        seeds = stage_inputs(c, stage)[1]
        arrays[scope+'_mixed_active_mask'] = np.asarray([subtype_labels(net)[:int(net['n_observed'])] == 1
                                                         for net in previous.base_networks(c,seeds)])
        with np.load(candidate['archive_path'], allow_pickle=False) as z:
            for public, key in DIRECT_ARRAYS.items():
                branches = [report['arrays'][key] for report in comparator] + [z[key]]
                arrays['all_'+scope+'_'+public] = np.asarray([*branches, branches[3 if promoted else 0]])
            key = 'counts10ms' if scope == 'training' else 'counts5ms'
            branches = [report['arrays'][key] for report in comparator] + [z[key]]
            arrays['all_train_counts' if scope == 'training' else 'all_sim_counts5ms'] = np.asarray([*branches,branches[3 if promoted else 0]])
    parent.pack_fitted(arrays, 'inner_condition_', c['inner_fitted'])
    parent.pack_fitted(arrays, 'full_condition_', c['fitted'])
    atomic_savez(destination, arrays)

    outer_branches = [report['outer'] for report in outer_control]+[mixed_outer['outer']]
    outer_branches.append(outer_branches[3 if promoted else 0])
    outer = [dict(row, pair='/'.join(names), fold=fold, model=label, promotion_pass=promoted,
                  diagnostic_only=i in (1,2) or (i == 3 and not promoted))
             for i,(label, values) in enumerate(zip(VARIANTS,outer_branches)) for row in values]
    choice = dict(pair='/'.join(names), fold=fold, promotion_pass=promoted, parent_promotion_pass=old['promoted'],
                  inner_mixed_eligible=inner_rows[-1]['eligible'], train_mixed_eligible=train_rows[-1]['eligible'],
                  subtype_dc_offsets_pa=setting['subtype_dc_offsets_pa'],
                  inner_control_pre_band25_mae=inner_rows[0]['pre_band25_mae'],
                  inner_mixed_pre_band25_mae=inner_rows[-1]['pre_band25_mae'])
    result = dict(choice=choice,
                  inner_candidates=[dict(pair='/'.join(names), fold=fold, model=label, **row) for label,row in zip(VARIANTS,inner_rows)],
                  matching_probes=[dict(pair='/'.join(names), fold=fold, **value['row']) for value in mixed['results']],
                  final_training=[dict(pair='/'.join(names), fold=fold, model=label, **row) for label,row in zip(VARIANTS,train_rows)],
                  outer=outer, sources=data['sources'], physical_runs=2*len(archives))
    write_json(journal, dict(provenance=expected, output_sha256=fit.sha(destination), result=result,
               archive_sha256={item['archive_path']:item['archive_sha256'] for item in archives}))
    print(json_value(dict(status='case_complete', **choice)), flush=True)
    return result


def verify_parent():
    previous.verify_parent()
    manifest = parent_manifest()
    if manifest['status'] != 'complete' or manifest['rows']['fits'] != 16 or manifest['script_sha256'] != fit.sha(previous.__file__):
        raise AssertionError('Frozen dendritic parent required')
    delivery = json.loads((previous.OUT/'delivery_manifest.json').read_text())
    if delivery['status'] != 'complete':
        raise AssertionError('Incomplete dendritic parent delivery')
    for key in ('source_sha256','artifact_sha256'):
        for name, digest in delivery[key].items():
            if fit.sha(ROOT/name) != digest:
                raise AssertionError('Frozen dendritic delivery differs: '+name)


def input_paths():
    paths = [Path(__file__), Path(engine.__file__), Path(previous.__file__), Path(direct.__file__),
             previous.OUT/'manifest.json', previous.OUT/'delivery_manifest.json']
    paths.extend(Path(name) for name in parent_manifest()['input_sha256'])
    delivery = json.loads((previous.OUT/'delivery_manifest.json').read_text())
    for key in ('source_sha256', 'artifact_sha256'):
        paths.extend(ROOT/name for name in delivery[key])
    for pair in range(4):
        for fold in range(4):
            _, _, path, _, _, _, _, _, _, old = read_parent(pair, fold)
            paths.extend([path, *(Path(name) for arms in old['sources'].values() for name,_ in arms)])
    return list(dict.fromkeys(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.check_only:
        row = dict(e_pre_rate_residual_hz=[1., .5], subtype_pre_rate_residual_hz=[[1.,2.],[.5,.6]],
                   subtype_dc_offsets_pa=[[1.,2.],[3.,4.]], probe_index=1)
        assert match_key(row)[0] == 1.
        for pair in range(4):
            for fold in range(4):
                *_, old = read_parent(pair,fold)
                assert old['initial_offsets'].shape == (2,2)
                assert old['initial_slope'].shape == (2,) and np.all(old['initial_slope'] >= SLOPE_FLOOR)
        print('Mixed dendrite archive and rate matching contracts PASS.')
        return
    if not 1 <= args.workers <= 6:
        raise ValueError('Workers must be 1 to 6')
    verify_parent()
    hashes = {str(path):fit.sha(path) for path in input_paths()}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    execution = dict(script_sha256=fit.sha(__file__), input_sha256=hashes)
    execution_path = out/'execution_provenance.json'
    if execution_path.exists() and json.loads(execution_path.read_text()) != execution:
        raise AssertionError('Execution fingerprint differs')
    write_json(execution_path,execution)
    started = time.monotonic()
    jobs = [(pair,fold,out) for pair in range(4) for fold in range(4)]
    if args.workers == 1:
        results = [process_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            results = list(workers.map(process_job,jobs))
    for key in ('inner_candidates','matching_probes','final_training','outer'):
        fit.write(out/(('outer_metrics' if key == 'outer' else key)+'.csv'), [row for result in results for row in result[key]])
    fit.write(out/'selection.csv',[result['choice'] for result in results])
    for name, digest in hashes.items():
        if fit.sha(name) != digest:
            raise AssertionError('Frozen input changed: '+name)
    verify_parent()
    fits = {path.name:fit.sha(path) for path in sorted(out.glob('*_fit.npz'))}
    outputs = {folder:{str(path.relative_to(out)):fit.sha(path) for path in sorted((out/folder).glob('*_raw.npz'))}
               for folder in ('inner_raw','train_raw','raw')}
    assert len(fits) == 16 and len(outputs['train_raw']) == 16 and len(outputs['raw']) == 16
    runs = sum(result['physical_runs'] for result in results)
    write_json(out/'manifest.json',dict(status='complete', script_sha256=fit.sha(__file__), input_sha256=hashes,
        output_fit_sha256=fits, inner_output_sha256=outputs['inner_raw'], train_output_sha256=outputs['train_raw'],
        raw_output_sha256=outputs['raw'], mat_sha256={k:v for result in results for k,v in result['sources'].items()},
        variant_names=VARIANTS, actual_network_runs=runs, elapsed_seconds=time.monotonic()-started,
        rows=dict(fits=16,inner_archives=len(outputs['inner_raw']),train_archives=16,outer_archives=16,selection=16),
        primary='Mean graphwise area PRE 2 <= ISI < 5 ms probability MAE, relative to latest effective model.',
        matching='Fixed graph masks; 2 areas by 2 synthetic subtypes; INNER only; archived previous passive and active offsets and inherited slope as starting guesses; at most two clipped corrections; choose by maximum normalized pooled and subtype rate residual, then DC norm, then earlier probe.',
        scope='Only mixed runs are new. Frozen parent and its passive/all-active diagnostic arms are exact archived controls with paired simulator seeds. Eligibility uses INNER and full TRAIN only; mixed OUTER always measured; previously explored folds.'))
    print(json_value(dict(status='complete', fits=16, actual_network_runs=runs)), flush=True)


if __name__ == '__main__':
    main()
