"""Compare a fixed state-dependent dendrite with the latest effective circuit.

The candidate is always realized on complete TRAIN and held-out OUTER, with
tonic offsets determined only from the INNER observed-E rate residual.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from functools import lru_cache
from pathlib import Path
import time

import numpy as np

import mechanistic_mixed_dendritic_experiment as mixed
import mechanistic_stateburst_metrics as fine
import mechanistic_stateburst_model as engine


previous = mixed.previous
fast = mixed.fast
prior = mixed.prior
direct = mixed.direct
head = mixed.head
parent = mixed.parent
weak = mixed.weak
fit = mixed.fit
scoring = mixed.scoring
timing = mixed.timing
ROOT = mixed.ROOT
OUT = ROOT / 'results/simulation_network/mechanistic_stateburst'
VARIANTS = ('inherited_control', 'mixed_dendritic_diagnostic',
            'stateburst_candidate', 'effective_selected')
RATE_TOLERANCE_HZ = mixed.RATE_TOLERANCE_HZ
DC_BOUND_PA = mixed.DC_BOUND_PA
SLOPE_FLOOR = mixed.SLOPE_FLOOR
ISI10_MARGIN = mixed.ISI10_MARGIN
BAND25_MARGIN = .01
INITIAL_DC_PA = 50.
write_json = mixed.write_json
json_value = mixed.json_value
atomic_savez = mixed.atomic_savez
DIRECT_ARRAYS = {key: name for key, name in mixed.DIRECT_ARRAYS.items() if key != 'subtype_pre_rates_hz'}
FINE_ARRAYS = ('pre_fine_probability', 'pre_fine_density', 'pre_fine_interval_count')
DIRECT_ARRAYS.update({key: 'graph_' + key for key in FINE_ARRAYS})


@lru_cache(maxsize=1)
def parent_manifest():
    return json.loads((mixed.OUT / 'manifest.json').read_text())


def read_parent(pair, fold):
    names, tag, _, saved, p, mechanism, pulses, balance, control, old = mixed.read_parent(pair, fold)
    path = mixed.OUT / f'{tag}_fold{fold}_fit.npz'
    if fit.sha(path) != parent_manifest()['output_fit_sha256'][path.name]:
        raise AssertionError('Frozen mixed fit differs')
    with np.load(path, allow_pickle=False) as z:
        promoted = bool(z['promotion_pass'])
        probe = json.loads(str(z['matching_trajectory_json']))['selected']
        candidate = probe['archive_path'], probe['archive_sha256']
        inner_files = list(zip(map(str, z['inner_archive_paths']), map(str, z['inner_archive_sha256'])))
        if candidate not in inner_files:
            raise AssertionError('Selected prior mixed INNER file differs')
        sources = {'inner': [candidate if promoted else old['sources']['inner'][0], candidate]}
        for stage, paths, hashes in (('train', z['train_archive_paths'], z['train_archive_sha256']),
                                      ('outer', z['archive_paths'], z['archive_sha256'])):
            sources[stage] = [(str(paths[i]), str(hashes[i])) for i in (4, 3)]
        initial_slope = z['matching_initial_control_slope_hz_per_pa'].copy()
        inner_seeds = z['inner_simulation_seeds'].copy()
        parent_mode = 'mixed' if promoted else ('active' if bool(z['parent_promotion_pass']) else 'inherited')
    for name, sha in {item for arms in sources.values() for item in arms}:
        if fit.sha(name) != sha:
            raise AssertionError('Frozen comparator archive differs')
    latest = dict(sources=sources, inner_seeds=inner_seeds, initial_slope=initial_slope, parent_mode=parent_mode)
    return names, tag, path, saved, p, mechanism, pulses, balance, control, latest


def checkpoint_provenance(path):
    modules = (engine, fine, mixed, previous, previous.engine, fast, prior, direct, head, parent, weak, scoring, timing, fit)
    return dict(driver_sha256=fit.sha(__file__), parent_fit_sha256=fit.sha(path),
                parent_manifest_sha256=fit.sha(mixed.OUT / 'manifest.json'),
                parent_delivery_sha256=fit.sha(mixed.OUT / 'delivery_manifest.json'),
                source_sha256={str(Path(module.__file__)):fit.sha(module.__file__) for module in modules})


def fine_metrics(results, networks, c, stage, conditions, groups, weights):
    references = c['fine_references'][stage]
    reports = [fine.generated(result, network, conditions, groups, weights, c['p'])
               for result, network in zip(results, networks)]
    arrays = {'graph_'+key: np.asarray([report[key] for report in reports]) for key in FINE_ARRAYS}
    graph_error = abs(arrays['graph_pre_fine_probability'] - references['pre_fine_probability']).mean((1, 2))
    valid = bool(np.isfinite(graph_error).all())
    row = dict(pre_fine_mae=float(graph_error.mean()) if valid else None, pre_fine_valid=valid)
    arrays.update(graph_pre_fine_mae=graph_error, **{f'real_{key}':references[key] for key in FINE_ARRAYS})
    outer = [dict(pre_fine_mae=float(error) if np.isfinite(error) else None) for error in graph_error]
    return dict(arrays=arrays, row=row, outer=outer)


def evaluate(results, networks, c, stage, reference, conditions, groups, weights):
    report = previous.evaluate(results, networks, c, 'test' if stage == 'outer' else stage, reference)
    fine_summary = fine_metrics(results, networks, c, stage, conditions, groups, weights)
    report['arrays'].update(fine_summary['arrays'])
    report['row'].update(fine_summary['row'])
    if stage == 'outer':
        for row, update in zip(report['outer'], fine_summary['outer']):
            row.update(update)
    return report


def cached_comparators(c, stage, reference):
    seeds, graph_seeds, conditions, groups, weights, prefix, _ = mixed.stage_inputs(c, stage)
    networks = previous.base_networks(c, graph_seeds)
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
        reports[path] = evaluate(results, networks, c, stage, reference, conditions, groups, weights)
    return [reports[path] for path, _ in c['old']['sources'][stage]]


def run(c, setting, stage, reference):
    folder = {'inner': 'inner_raw', 'train': 'train_raw', 'outer': 'raw'}[stage]
    path = c['out'] / folder / f'{c["tag"]}_fold{c["fold"]}_{setting["name"]}_{stage}_raw.npz'
    journal = path.with_name(path.name.replace('_raw.npz', '_journal.json'))
    provenance = dict(checkpoint_provenance(c['parent_path']), stage=stage, setting=setting)
    cached = weak.cached_result(path, journal, provenance)
    if cached is not None:
        return cached
    saved = c['saved']
    arrays = prior.raw_header(c, setting, stage)
    arrays.update(dendritic_mode='stateburst', parent_dendritic_mode=c['old']['parent_mode'],
                  dc_offsets_pa=setting['dc_offsets_pa'],
                  inherited_dc_offsets_pa=c['control']['inherited_dc_offsets_pa'],
                  parent_effective_stage_archive_path=c['old']['sources'][stage][0][0],
                  parent_effective_stage_archive_sha256=c['old']['sources'][stage][0][1])
    seeds, graph_seeds, conditions, groups, weights, prefix, fitted = mixed.stage_inputs(c, stage)
    bases = previous.base_networks(c, graph_seeds)
    networks = [fast.apply_dc(net, setting['dc_offsets_pa']) for net in bases]
    gains = parent.condition_model.condition_gains(fitted, conditions, float(saved['condition_shrink'][1]))
    parent.pack_fitted(arrays, 'condition_fit_', fitted)
    results = []
    for i, (network, seed) in enumerate(zip(networks, seeds)):
        result = engine.simulate(network, c['p'], c['pulses'], len(conditions), int(seed), c['mechanism'],
            saved['rise_tau_s'], condition_gain_by_trial_area=gains, state_fraction=float(saved['state_fraction'][1]),
            state_cross_fraction=float(saved['state_cross_fraction'][1]), state_tau_s=float(saved['state_tau_s'][1]),
            feedback_jump_pa=setting['feedback_jump_pa'], dendritic_mode='stateburst')
        results.append(result)
        stem = f'{prefix}{i}_'
        parent.pack_result(arrays, stem, result)
        parent.pack_network(arrays, stem+'network_', network)
        arrays[stem+'additional_dc_by_unit_pa'] = network['baseline_current_pa'] - bases[i]['baseline_current_pa']
    report = evaluate(results, networks, c, stage, reference, conditions, groups, weights)
    row = dict(report['row'], **setting)
    arrays.update(report['arrays'], row_json=json_value(row), sim_conditions=conditions, sim_groups=groups,
                  sim_weights=weights, simulation_seeds=seeds, graph_seeds=graph_seeds,
                  bandwidth_json=json_value(reference['bandwidth']))
    atomic_savez(path, arrays)
    result = dict(row=row, outer=report['outer'], archive_path=str(path), archive_sha256=fit.sha(path), setting=setting)
    write_json(journal, dict(provenance=provenance, output_sha256=result['archive_sha256'], result=result))
    print(json_value(dict(status=stage+'_complete', pair='/'.join(c['names']), fold=c['fold'],
                          setting=setting['name'], pre_fine_mae=row['pre_fine_mae'],
                          dc_offsets_pa=setting['dc_offsets_pa'])), flush=True)
    return result


def match_stateburst(c, control, reference):
    offsets = np.full(2, INITIAL_DC_PA)
    target = np.asarray(control['observed_e_pre_rates_hz']).mean(0)
    initial = c['old']['initial_slope']
    history, values = [], []
    previous_probe = None
    for index in range(3):
        setting = dict(name=f'stateburst_probe{index}', dendritic_mode='stateburst',
                       dc_offsets_pa=offsets.tolist(), probe_index=index,
                       feedback_jump_pa=c['control']['feedback_jump_pa'])
        value = run(c, setting, 'inner', reference)
        row = value['row']
        previous.add_rate_residual(row, control)
        rates = np.asarray(row['observed_e_pre_rates_hz']).mean(0)
        error = rates - target
        slopes = initial.copy()
        secant = np.full(2, np.nan)
        reliable = np.zeros(2, dtype=bool)
        if previous_probe is not None:
            delta = offsets - previous_probe[0]
            secant = np.divide(rates - previous_probe[1], delta, out=secant, where=np.abs(delta) >= 1.)
            reliable = np.isfinite(secant) & (secant >= SLOPE_FLOOR)
            slopes[reliable] = secant[reliable]
        proposal = np.clip(offsets - error / slopes, -DC_BOUND_PA, DC_BOUND_PA)
        matched = np.all(abs(error) <= RATE_TOLERANCE_HZ+1e-10)
        history.append(dict(probe_index=index, dc_offsets_pa=offsets.copy(), mean_e_pre_rates_hz=rates,
                            residual_hz=error, slope_hz_per_pa=slopes, secant_hz_per_pa=secant,
                            secant_reliable=reliable, proposed_dc_offsets_pa=proposal.copy(), matched=matched))
        values.append(value)
        if matched or index == 2 or np.array_equal(proposal, offsets):
            break
        previous_probe = offsets.copy(), rates
        offsets = proposal
    index = min(range(len(values)), key=lambda i: fast.rate_key(values[i]['row']))
    return dict(history=history, results=values, selected_probe_index=index, selected=values[index])


def guarded(rows, target_rates):
    fast.guarded(rows, target_rates)
    control = rows[0]
    margins = {'pre_isi10_mae': ISI10_MARGIN, 'pre_band25_mae': BAND25_MARGIN}
    for row in rows:
        for metric, margin in margins.items():
            row[metric+'_within_margin'] = bool(weak.finite(row[metric]) and weak.finite(control[metric])
                and row[metric] <= control[metric] + margin + 1e-10)
        valid_fine = row['pre_fine_valid'] and control['pre_fine_valid']
        row['fine_improvement_vs_inherited'] = control['pre_fine_mae'] - row['pre_fine_mae'] if valid_fine else None
        row['fine_improved_vs_inherited'] = bool(valid_fine and row['fine_improvement_vs_inherited'] > 1e-10)
        row['eligible'] = all(row[key] for key in (
            'rate_matched', 'relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass',
            'dependency_valid', 'shape_valid', 'direct_timing_valid', 'fine_improved_vs_inherited',
            *(key+'_within_margin' for key in (*fast.MARGINS, *margins)),
        ))
    return rows


def setup_job(pair, fold, out):
    names, tag, path, saved, p, mechanism, pulses, balance, control, old = read_parent(pair, fold)
    data = fit.real_data(names)
    test = np.isin(data['group'], fit.coarse.FOLDS[fold])
    train = ~test
    groups = np.unique(data['group'][train])
    inner = train & np.isin(data['group'], groups[[1, 4]])
    inner_fit = train & ~inner
    for key, mask in (('train_rows', train), ('test_rows', test), ('inner_val_rows', inner), ('inner_fit_rows', inner_fit)):
        np.testing.assert_array_equal(saved[key], data['source_rows'][mask])
    if data['sources'] != json.loads(str(saved['mat_sources_json'])):
        raise AssertionError('Real recording differs')
    real_first, _ = head.first_helper.real_first_and_counts(names, data)
    return dict(names=names, tag=tag, fold=fold, out=out, parent_path=path, saved=saved, p=p,
        mechanism=mechanism, pulses=pulses, balance=balance, control=control, old=old, data=data,
        test=test, train=train, inner=inner, inner_fit=inner_fit, real_first=real_first,
        parent_archive=Path(old['sources']['outer'][0][0]),
        real_window_counts=prior.unsigned_counts(prior.metrics.real_window_counts(names, data)),
        fitted=weak.fitted_from_saved(saved, 'full_condition_'),
        inner_fitted=weak.fitted_from_saved(saved, 'inner_condition_'), inner_conditions=np.tile(np.arange(96), 2),
        inner_groups=np.repeat(groups[[1, 4]], 96), inner_weights=np.ones(192), direct_references={}, fine_references={})


def build_references(c, step, fit_rows, score_rows, population_events):
    data = c['data']
    fit_events = timing.subset_recordings(population_events, c[fit_rows])
    score_events = timing.subset_recordings(population_events, c[score_rows])
    bandwidth = scoring.prepare_bandwidth(fit_events['measures'], fit_events['condition'], fit_events['group'],
        fit_events['weights'], taus_s=(.005,), required_conditions=np.arange(96))
    key = 'inner_bandwidth_json' if step == 'inner' else 'final_bandwidth_json'
    if json_value(bandwidth) != json_value(json.loads(str(c['saved'][key]))):
        raise AssertionError('Parent bandwidth differs')
    reference = scoring.prepare_reference(score_events['measures'], score_events['condition'], score_events['group'],
        score_events['weights'], bandwidth, required_conditions=np.arange(96))
    if step == 'outer':
        # Existing direct evaluator uses the stage name 'test' for held-out results.
        c['direct_references']['test'] = direct.real_reference(c['names'], data, c[score_rows])
    else:
        c['direct_references'][step] = direct.real_reference(c['names'], data, c[score_rows])
    c['fine_references'][step] = fine.real_reference(c['names'], data, c[score_rows])
    return reference


def stage_arrays(arrays, stage, candidate, comparators, promote):
    scope = 'training' if stage == 'train' else 'outer'
    candidate_index = len(VARIANTS)-2
    with np.load(candidate['archive_path'], allow_pickle=False) as z:
        for public, key in DIRECT_ARRAYS.items():
            branches = [report['arrays'][key] for report in comparators] + [z[key]]
            branches.append(branches[candidate_index if promote else 0])
            arrays[f'all_{scope}_{public}'] = np.asarray(branches)
        key = 'counts10ms' if stage == 'train' else 'counts5ms'
        branches = [report['arrays'][key] for report in comparators] + [z[key]]
        branches.append(branches[candidate_index if promote else 0])
        arrays['all_train_counts' if stage == 'train' else 'all_sim_counts5ms'] = np.asarray(branches)


def process_job(job):
    pair, fold, out = job
    stem = f'{"_".join(fit.coarse.PAIRS[pair])}_fold{fold}'
    destination = out / (stem+'_fit.npz')
    journal = out / (stem+'_journal.json')
    expected = checkpoint_provenance(mixed.OUT / (stem+'_fit.npz'))
    existing = weak.cached_result(destination, journal, expected)
    if existing is not None:
        return existing
    c = setup_job(pair, fold, out)
    old, saved, data = c['old'], c['saved'], c['data']
    raw = timing.real_population_events(c['names'], design=data)

    inner_ref = build_references(c, 'inner', 'inner_fit', 'inner', raw)
    inner_control = cached_comparators(c, 'inner', inner_ref)
    matched = match_stateburst(c, inner_control[0]['row'], inner_ref)
    setting = dict(matched['selected']['setting'], name='stateburst')
    inner_rows = [dict(report['row']) for report in inner_control] + [dict(matched['selected']['row'])]
    for row in inner_rows:
        previous.add_rate_residual(row, inner_rows[0])
    guarded(inner_rows, fit.target_statistics(data, c['inner'])['rates'])

    train_ref = build_references(c, 'train', 'train', 'train', raw)
    train_control = cached_comparators(c, 'train', train_ref)
    candidate_train = run(c, setting, 'train', train_ref)
    train_rows = [dict(report['row']) for report in train_control] + [dict(candidate_train['row'])]
    for row in train_rows:
        previous.add_rate_residual(row, train_rows[0])
    guarded(train_rows, fit.target_statistics(data, c['train'])['rates'])
    promoted = bool(inner_rows[-1]['eligible'] and train_rows[-1]['eligible'])

    outer_ref = build_references(c, 'outer', 'train', 'test', raw)
    outer_control = cached_comparators(c, 'outer', outer_ref)
    candidate_outer = run(c, setting, 'outer', outer_ref)
    train_sources = [*old['sources']['train'], (candidate_train['archive_path'], candidate_train['archive_sha256'])]
    outer_sources = [*old['sources']['outer'], (candidate_outer['archive_path'], candidate_outer['archive_sha256'])]
    train_sources.append(train_sources[-1 if promoted else 0])
    outer_sources.append(outer_sources[-1 if promoted else 0])

    arrays = {key:saved[key] for key in parent.SHARED_FIELDS}
    arrays.update(pair='/'.join(c['names']), fold=fold, area=saved['area'], readout_indices=saved['readout_indices'],
        parameters_json=saved['parameters_json'], mechanism_json=saved['mechanism_json'],
        pulses_by_area_json=saved['pulses_by_area_json'], arrival_s=saved['arrival_s'], rise_tau_s=saved['rise_tau_s'],
        variant_names=VARIANTS, selected_variant_index=len(VARIANTS)-1,
        promotion_pass=promoted, diagnostic_only=not promoted, inner_stateburst_eligible=inner_rows[-1]['eligible'],
        train_stateburst_eligible=train_rows[-1]['eligible'], parent_dendritic_mode=old['parent_mode'],
        parent_mixed_fit_path=str(c['parent_path']), parent_mixed_fit_sha256=fit.sha(c['parent_path']),
        inherited_feedback_jump_pa=c['control']['feedback_jump_pa'],
        inherited_dc_offsets_pa=c['control']['inherited_dc_offsets_pa'],
        stateburst_dc_offsets_pa=setting['dc_offsets_pa'],
        train_archive_paths=[path for path, _ in train_sources], train_archive_sha256=[digest for _, digest in train_sources],
        archive_paths=[path for path, _ in outer_sources], archive_sha256=[digest for _, digest in outer_sources],
        archive_is_cached=[True, True, False, not promoted],
        control_train_archive_path=train_sources[0][0], control_train_archive_sha256=train_sources[0][1],
        control_outer_archive_path=outer_sources[0][0], control_outer_archive_sha256=outer_sources[0][1],
        effective_train_archive_path=train_sources[-1][0], effective_train_archive_sha256=train_sources[-1][1],
        effective_outer_archive_path=outer_sources[-1][0], effective_outer_archive_sha256=outer_sources[-1][1],
        arm_settings_json=json_value(setting), matching_trajectory_json=json_value(matched),
        matching_control_target_e_pre_rates_hz=np.asarray(inner_rows[0]['observed_e_pre_rates_hz']).mean(0),
        matching_initial_control_slope_hz_per_pa=old['initial_slope'], matching_initial_dc_offsets_pa=np.full(2, INITIAL_DC_PA),
        rate_tolerance_hz=RATE_TOLERANCE_HZ, dc_bound_pa=DC_BOUND_PA, slope_floor_hz_per_pa=SLOPE_FLOOR,
        guard_margins_json=json_value(fast.MARGINS), pre_isi10_margin=ISI10_MARGIN, pre_band25_margin=BAND25_MARGIN,
        inner_statistics_json=json_value(inner_rows), final_training_statistics_json=json_value(train_rows),
        real_outer_fastburst_json=json_value(c['direct_references']['test']),
        real_training_fastburst_json=json_value(c['direct_references']['train']),
        real_outer_fine_json=json_value(c['fine_references']['outer']),
        real_training_fine_json=json_value(c['fine_references']['train']),
        mat_sources_json=json_value(data['sources']), fine_band_edges_ms=np.arange(2., 6.),
        inner_bandwidth_json=json_value(inner_ref['bandwidth']), final_bandwidth_json=json_value(train_ref['bandwidth']),
        inner_fit_groups=saved['inner_fit_groups'], inner_val_groups=saved['inner_val_groups'],
        inner_fit_rows=saved['inner_fit_rows'], inner_val_rows=saved['inner_val_rows'],
        inner_sim_conditions=c['inner_conditions'], inner_sim_groups=c['inner_groups'],
        inner_sim_weights=c['inner_weights'], inner_simulation_seeds=old['inner_seeds'],
        inner_comparator_archive_paths=[path for path, _ in old['sources']['inner']],
        inner_comparator_archive_sha256=[digest for _, digest in old['sources']['inner']],
        inner_archive_paths=[value['archive_path'] for value in matched['results']],
        inner_archive_sha256=[value['archive_sha256'] for value in matched['results']],
        score_start_s=-.25, bin_s=.005, train_bin_s=.01)
    stage_arrays(arrays, 'train', candidate_train, train_control, promoted)
    stage_arrays(arrays, 'outer', candidate_outer, outer_control, promoted)
    parent.pack_fitted(arrays, 'inner_condition_', c['inner_fitted'])
    parent.pack_fitted(arrays, 'full_condition_', c['fitted'])
    atomic_savez(destination, arrays)

    outer_branches = [report['outer'] for report in outer_control] + [candidate_outer['outer']]
    outer_branches.append(outer_branches[-1 if promoted else 0])
    outer = [dict(row, pair='/'.join(c['names']), fold=fold, model=label, promotion_pass=promoted,
                  diagnostic_only=(i == 1 or (i == len(VARIANTS)-2 and not promoted)))
             for i, (label, values) in enumerate(zip(VARIANTS, outer_branches)) for row in values]
    choice = dict(pair='/'.join(c['names']), fold=fold, promotion_pass=promoted, parent_dendritic_mode=old['parent_mode'],
                  inner_stateburst_eligible=inner_rows[-1]['eligible'], train_stateburst_eligible=train_rows[-1]['eligible'],
                  stateburst_dc_offsets_pa=setting['dc_offsets_pa'], inner_control_pre_fine_mae=inner_rows[0]['pre_fine_mae'],
                  inner_stateburst_pre_fine_mae=inner_rows[-1]['pre_fine_mae'])
    new_archives = [*matched['results'], candidate_train, candidate_outer]
    result = dict(choice=choice,
        inner_candidates=[dict(pair='/'.join(c['names']), fold=fold, model=label, **row) for label, row in zip(VARIANTS, inner_rows)],
        matching_probes=[dict(pair='/'.join(c['names']), fold=fold, **value['row']) for value in matched['results']],
        final_training=[dict(pair='/'.join(c['names']), fold=fold, model=label, **row) for label, row in zip(VARIANTS, train_rows)],
        outer=outer, sources=data['sources'], physical_runs=2*len(new_archives))
    write_json(journal, dict(provenance=expected, output_sha256=fit.sha(destination), result=result,
        archive_sha256={item['archive_path']:item['archive_sha256'] for item in new_archives}))
    print(json_value(dict(status='case_complete', **choice)), flush=True)
    return result


def verify_parent():
    mixed.verify_parent()
    manifest = parent_manifest()
    if manifest['status'] != 'complete' or manifest['rows']['fits'] != 16 or manifest['script_sha256'] != fit.sha(mixed.__file__):
        raise AssertionError('Frozen mixed parent required')
    delivery = json.loads((mixed.OUT/'delivery_manifest.json').read_text())
    if delivery['status'] != 'complete':
        raise AssertionError('Incomplete mixed parent delivery')
    for key in ('source_sha256', 'artifact_sha256'):
        for name, digest in delivery[key].items():
            if fit.sha(ROOT/name) != digest:
                raise AssertionError('Frozen mixed delivery differs: '+name)


def input_paths():
    paths = [Path(__file__), Path(engine.__file__), Path(fine.__file__), Path(mixed.__file__),
             mixed.OUT/'manifest.json', mixed.OUT/'delivery_manifest.json']
    paths.extend(Path(name) for name in parent_manifest()['input_sha256'])
    delivery = json.loads((mixed.OUT/'delivery_manifest.json').read_text())
    for key in ('source_sha256', 'artifact_sha256'):
        paths.extend(ROOT/name for name in delivery[key])
    for pair in range(4):
        for fold in range(4):
            _, _, path, _, _, _, _, _, _, old = read_parent(pair, fold)
            paths.extend([path, *(Path(name) for arms in old['sources'].values() for name, _ in arms)])
    return list(dict.fromkeys(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.check_only:
        counts = {}
        for pair in range(4):
            for fold in range(4):
                *_, old = read_parent(pair, fold)
                assert old['initial_slope'].shape == (2,) and np.all(old['initial_slope'] >= SLOPE_FLOOR)
                mode = old['parent_mode']
                counts[mode] = counts.get(mode, 0) + 1
        assert counts == {'inherited':14, 'active':1, 'mixed':1}
        print('Stateburst control provenance and rate matching contracts PASS.')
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
    write_json(execution_path, execution)
    started = time.monotonic()
    jobs = [(pair, fold, out) for pair in range(4) for fold in range(4)]
    if args.workers == 1:
        results = [process_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            results = list(workers.map(process_job, jobs))
    for key in ('inner_candidates', 'matching_probes', 'final_training', 'outer'):
        fit.write(out/(('outer_metrics' if key == 'outer' else key)+'.csv'), [row for result in results for row in result[key]])
    fit.write(out/'selection.csv', [result['choice'] for result in results])
    for name, digest in hashes.items():
        if fit.sha(name) != digest:
            raise AssertionError('Frozen input changed: '+name)
    verify_parent()
    fits = {path.name:fit.sha(path) for path in sorted(out.glob('*_fit.npz'))}
    outputs = {folder:{str(path.relative_to(out)):fit.sha(path) for path in sorted((out/folder).glob('*_raw.npz'))}
        for folder in ('inner_raw','train_raw','raw')}
    assert len(fits) == 16 and len(outputs['train_raw']) == 16 and len(outputs['raw']) == 16
    runs = sum(result['physical_runs'] for result in results)
    write_json(out/'manifest.json', dict(status='complete', script_sha256=fit.sha(__file__), input_sha256=hashes,
        output_fit_sha256=fits, inner_output_sha256=outputs['inner_raw'], train_output_sha256=outputs['train_raw'],
        raw_output_sha256=outputs['raw'], mat_sha256={k:v for result in results for k,v in result['sources'].items()},
        variant_names=VARIANTS, actual_network_runs=runs, elapsed_seconds=time.monotonic()-started,
        rows=dict(fits=16, inner_archives=len(outputs['inner_raw']), train_archives=16, outer_archives=16, selection=16),
        primary='PRE 2–3, 3–4, 4–5ms raw interval probability absolute error averaged over graphs, areas and bins against actual recorded.',
        matching='INNER E PRE mean rates by area. Initial +50pA both areas relative to pre-dendritic physical baseline, at most 2 clipped corrections using archived slopes or valid secants; evaluated probe selection by maximum absolute rate residual, DC norm, then earliest.',
        scope='New stateburst candidate only, frozen latest effective and previous mixed paths paired. Strict INNER and TRAIN gates; always actual OUTER diagnostic; previously explored folds.'))
    print(json_value(dict(status='complete', fits=16, actual_network_runs=runs)), flush=True)


if __name__ == '__main__':
    main()
