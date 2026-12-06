"""Test separate fast and slow dendritic plateaus against the frozen latest circuit.

New physics is realized for each fold's INNER, TRAIN, and OUTER. Existing
comparators retain their selected archives. Only INNER rate measurements
choose the bounded uniform-by-area PRE observed-E current offset.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_dualplateau_model as engine
import mechanistic_activityburst_experiment as previous


state = previous.previous
mixed = state.mixed
fast = previous.fast
prior = previous.prior
fit = previous.fit
weak = previous.weak
timing = previous.timing
parent = previous.parent
ROOT = previous.ROOT
OUT = ROOT / 'results/simulation_network/mechanistic_dualplateau'
VARIANTS = ('inherited_control', 'activityburst_diagnostic', 'dualplateau_candidate', 'effective_selected')
RATE_TOLERANCE_HZ = previous.RATE_TOLERANCE_HZ
DC_BOUND_PA = previous.DC_BOUND_PA
SLOPE_FLOOR = previous.SLOPE_FLOOR
FINE_MARGIN = .005
INITIAL_DC_ADJUSTMENT_PA = -15.
DUAL_EDGES_MS = np.array([2., 3., 4., 5., 10.])
DUAL_ARRAYS = ('pre_dual_probability', 'pre_dual_density', 'pre_dual_interval_count')
write_json = previous.write_json
json_value = previous.json_value
atomic_savez = previous.atomic_savez


@lru_cache(maxsize=1)
def parent_manifest():
    return json.loads((previous.OUT/'manifest.json').read_text())


def read_latest(tag, fold, old):
    path = previous.OUT/f'{tag}_fold{fold}_fit.npz'
    if fit.sha(path) != parent_manifest()['output_fit_sha256'][path.name]:
        raise AssertionError('Frozen activityburst fit differs')
    with np.load(path, allow_pickle=False) as z:
        promoted = bool(z['promotion_pass'])
        probe = json.loads(str(z['matching_trajectory_json']))['selected']
        candidate = probe['archive_path'], probe['archive_sha256']
        inventory = list(zip(map(str, z['inner_archive_paths']), map(str, z['inner_archive_sha256'])))
        if candidate not in inventory:
            raise AssertionError('Selected previous activityburst INNER archive differs')
        sources = {'inner': [candidate if promoted else old['sources']['inner'][0], candidate]}
        for stage, paths, digests in (('train', z['train_archive_paths'], z['train_archive_sha256']),
                                      ('outer', z['archive_paths'], z['archive_sha256'])):
            sources[stage] = [(str(paths[i]), str(digests[i])) for i in (3, 2)]
        mode = 'activityburst' if promoted else str(z['parent_dendritic_mode'])
        inner_seeds = z['inner_simulation_seeds'].copy()
        slope = z['matching_initial_control_slope_hz_per_pa'].copy()
        initial_dc = z['activityburst_dc_offsets_pa'].copy()
        np.testing.assert_array_equal(initial_dc, probe['setting']['dc_offsets_pa'])
    for name, digest in {item for comparators in sources.values() for item in comparators}:
        if fit.sha(name) != digest:
            raise AssertionError('Frozen comparator archive differs')
    return path, dict(parent_mode=mode, sources=sources, inner_seeds=inner_seeds,
                      initial_slope=slope, initial_dc_offsets=initial_dc)


def read_parent(pair, fold):
    names, tag, _, saved, p, mechanism, pulses, balance, control, earlier = previous.read_parent(pair, fold)
    path, old = read_latest(tag, fold, earlier)
    return names, tag, path, saved, p, mechanism, pulses, balance, control, old


def checkpoint_provenance(path):
    earlier = previous.checkpoint_provenance(path)
    return dict(driver_sha256=fit.sha(__file__), parent_fit_sha256=fit.sha(path),
                parent_manifest_sha256=fit.sha(previous.OUT/'manifest.json'),
                parent_delivery_sha256=fit.sha(previous.OUT/'delivery_manifest.json'),
                source_sha256={**earlier['source_sha256'], str(Path(engine.__file__)):fit.sha(engine.__file__),
                    str(Path(previous.__file__)):fit.sha(previous.__file__)})


def real_dual_reference(c, stage):
    fine = c['fine_references'][stage]
    coarse = c['direct_references']['test' if stage == 'outer' else stage]
    np.testing.assert_allclose(fine['pre_fine_interval_count'], coarse['interval_count'][0], rtol=0, atol=1e-10)
    return dict(pre_dual_probability=np.concatenate((fine['pre_fine_probability'], coarse['band_probability'][0,:,2:3]), axis=-1),
                pre_dual_density=np.concatenate((fine['pre_fine_density'], coarse['band_density'][0,:,2:3]), axis=-1),
                pre_dual_interval_count=fine['pre_fine_interval_count'])


def append_dual_scores(report, c, stage):
    arrays = report['arrays']
    np.testing.assert_allclose(arrays['graph_pre_fine_interval_count'], arrays['graph_interval_count'][:,0], rtol=0, atol=1e-10)
    arrays.update(graph_pre_dual_probability=np.concatenate((arrays['graph_pre_fine_probability'], arrays['graph_band_probability'][:,0,:,2:3]), axis=-1),
                  graph_pre_dual_density=np.concatenate((arrays['graph_pre_fine_density'], arrays['graph_band_density'][:,0,:,2:3]), axis=-1),
                  graph_pre_dual_interval_count=arrays['graph_pre_fine_interval_count'])
    reference = real_dual_reference(c, stage)
    error = abs(arrays['graph_pre_dual_probability']-reference['pre_dual_probability'])
    dual_error = error.mean((1,2))
    slow_error = error[:,:,3].mean(1)
    valid = bool(np.isfinite(dual_error).all())
    arrays.update(graph_pre_dual_mae=dual_error, graph_pre_slow_mae=slow_error,
                  **{f'real_{key}':reference[key] for key in DUAL_ARRAYS})
    report['row'].update(pre_dual_valid=valid, pre_dual_mae=float(dual_error.mean()) if valid else None,
                         pre_slow_mae=float(slow_error.mean()) if np.isfinite(slow_error).all() else None)
    if stage == 'outer':
        for row, dual, slow in zip(report['outer'], dual_error, slow_error):
            row.update(pre_dual_mae=float(dual) if np.isfinite(dual) else None,
                       pre_slow_mae=float(slow) if np.isfinite(slow) else None)
    return report


def evaluate(results, networks, c, stage, reference, conditions, groups, weights):
    return append_dual_scores(state.evaluate(results, networks, c, stage, reference, conditions, groups, weights), c, stage)


def cached_comparators(c, stage, reference):
    return [append_dual_scores(report, c, stage) for report in state.cached_comparators(c, stage, reference)]


def run(c, setting, stage, reference):
    folder = {'inner': 'inner_raw', 'train': 'train_raw', 'outer': 'raw'}[stage]
    path = c['out']/folder/f'{c["tag"]}_fold{c["fold"]}_{setting["name"]}_{stage}_raw.npz'
    journal = path.with_name(path.name.replace('_raw.npz', '_journal.json'))
    provenance = dict(checkpoint_provenance(c['parent_path']), stage=stage, setting=setting)
    cached = weak.cached_result(path, journal, provenance)
    if cached is not None:
        return cached
    saved = c['saved']
    arrays = prior.raw_header(c, setting, stage)
    arrays.update(dendritic_mode='dualplateau', parent_dendritic_mode=c['old']['parent_mode'],
                  dc_offsets_pa=setting['dc_offsets_pa'], inherited_dc_offsets_pa=c['control']['inherited_dc_offsets_pa'],
                  parent_effective_stage_archive_path=c['old']['sources'][stage][0][0],
                  parent_effective_stage_archive_sha256=c['old']['sources'][stage][0][1])
    seeds, graph_seeds, conditions, groups, weights, prefix, fitted = mixed.stage_inputs(c, stage)
    bases = state.previous.base_networks(c, graph_seeds)
    networks = [fast.apply_dc(net, setting['dc_offsets_pa']) for net in bases]
    gains = parent.condition_model.condition_gains(fitted, conditions, float(saved['condition_shrink'][1]))
    parent.pack_fitted(arrays, 'condition_fit_', fitted)
    results = []
    for i, (network, seed) in enumerate(zip(networks, seeds)):
        result = engine.simulate(network, c['p'], c['pulses'], len(conditions), int(seed), c['mechanism'],
            saved['rise_tau_s'], condition_gain_by_trial_area=gains, state_fraction=float(saved['state_fraction'][1]),
            state_cross_fraction=float(saved['state_cross_fraction'][1]), state_tau_s=float(saved['state_tau_s'][1]),
            feedback_jump_pa=setting['feedback_jump_pa'], dendritic_mode='dualplateau')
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
    print(json_value(dict(status=stage+'_complete', pair='/'.join(c['names']), fold=c['fold'], setting=setting['name'],
                          pre_dual_mae=row['pre_dual_mae'], dc_offsets_pa=setting['dc_offsets_pa'])), flush=True)
    return result


def match_dualplateau(c, control, reference):
    offsets = np.clip(c['old']['initial_dc_offsets']+INITIAL_DC_ADJUSTMENT_PA, -DC_BOUND_PA, DC_BOUND_PA)
    target = np.asarray(control['observed_e_pre_rates_hz']).mean(0)
    initial = c['old']['initial_slope']
    history, values = [], []
    last_point = None
    for index in range(3):
        setting = dict(name=f'dualplateau_probe{index}', dendritic_mode='dualplateau',
                       dc_offsets_pa=offsets.tolist(), probe_index=index,
                       feedback_jump_pa=c['control']['feedback_jump_pa'])
        value = run(c, setting, 'inner', reference)
        row = value['row']
        state.previous.add_rate_residual(row, control)
        rates = np.asarray(row['observed_e_pre_rates_hz']).mean(0)
        error = rates - target
        slopes = initial.copy()
        secant = np.full(2, np.nan)
        reliable = np.zeros(2, dtype=bool)
        if last_point is not None:
            delta = offsets - last_point[0]
            secant = np.divide(rates - last_point[1], delta, out=secant, where=np.abs(delta) >= 1.)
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
        last_point = offsets.copy(), rates
        offsets = proposal
    index = min(range(len(values)), key=lambda i:fast.rate_key(values[i]['row']))
    return dict(history=history, results=values, selected_probe_index=index, selected=values[index])


def evaluate_stage(c, setting, stage, reference):
    comparators = cached_comparators(c, stage, reference)
    candidate = run(c, setting, stage, reference)
    return comparators, candidate


def guarded_stage(comparators, candidate, c, mask):
    rows = [dict(report['row']) for report in comparators] + [dict(candidate['row'])]
    for row in rows:
        state.previous.add_rate_residual(row, rows[0])
    state.guarded(rows, fit.target_statistics(c['data'], c[mask])['rates'])
    control = rows[0]
    for row in rows:
        fine_valid = row['pre_fine_valid'] and control['pre_fine_valid']
        dual_valid = row['pre_dual_valid'] and control['pre_dual_valid']
        row['pre_fine_mae_within_margin'] = bool(fine_valid and row['pre_fine_mae'] <= control['pre_fine_mae']+FINE_MARGIN+1e-10)
        row['dual_improvement_vs_inherited'] = control['pre_dual_mae']-row['pre_dual_mae'] if dual_valid else None
        row['slow_improvement_vs_inherited'] = control['pre_slow_mae']-row['pre_slow_mae'] if dual_valid else None
        row['dual_improved_vs_inherited'] = bool(dual_valid and row['dual_improvement_vs_inherited'] > 1e-10)
        row['slow_improved_vs_inherited'] = bool(dual_valid and row['slow_improvement_vs_inherited'] > 1e-10)
        row['eligible'] = all(row[key] for key in (
            'rate_matched', 'relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass', 'dependency_valid', 'shape_valid',
            'direct_timing_valid', 'pre_fine_mae_within_margin', 'dual_improved_vs_inherited', 'slow_improved_vs_inherited',
            'pre_isi10_mae_within_margin', 'pre_band25_mae_within_margin', *(metric+'_within_margin' for metric in fast.MARGINS)))
    return rows


def stage_arrays(arrays, stage, candidate, comparators, promoted):
    state.stage_arrays(arrays, stage, candidate, comparators, promoted)
    scope = 'training' if stage == 'train' else 'outer'
    with np.load(candidate['archive_path'], allow_pickle=False) as z:
        for key in DUAL_ARRAYS:
            branches = [report['arrays']['graph_'+key] for report in comparators]+[z['graph_'+key]]
            arrays[f'all_{scope}_{key}'] = np.asarray([*branches, branches[-1 if promoted else 0]])


def process_job(job):
    pair, fold, out = job
    stem = f'{"_".join(fit.coarse.PAIRS[pair])}_fold{fold}'
    destination = out/(stem+'_fit.npz')
    journal = out/(stem+'_journal.json')
    expected = checkpoint_provenance(previous.OUT/(stem+'_fit.npz'))
    existing = weak.cached_result(destination, journal, expected)
    if existing is not None:
        return existing
    # Data selection, stimulus timing, and base circuit remain exactly as before.
    c = state.setup_job(pair, fold, out)
    _, activity_sources = previous.read_latest(c['tag'], fold, c['old'])
    c['parent_path'], c['old'] = read_latest(c['tag'], fold, activity_sources)
    old, saved, data = c['old'], c['saved'], c['data']
    c['parent_archive'] = Path(old['sources']['outer'][0][0])
    raw = timing.real_population_events(c['names'], design=data)

    inner_ref = state.build_references(c, 'inner', 'inner_fit', 'inner', raw)
    inner_control = cached_comparators(c, 'inner', inner_ref)
    matched = match_dualplateau(c, inner_control[0]['row'], inner_ref)
    setting = dict(matched['selected']['setting'], name='dualplateau')
    inner_rows = guarded_stage(inner_control, matched['selected'], c, 'inner')

    train_ref = state.build_references(c, 'train', 'train', 'train', raw)
    train_control, candidate_train = evaluate_stage(c, setting, 'train', train_ref)
    train_rows = guarded_stage(train_control, candidate_train, c, 'train')
    promoted = bool(inner_rows[-1]['eligible'] and train_rows[-1]['eligible'])

    outer_ref = state.build_references(c, 'outer', 'train', 'test', raw)
    outer_control, candidate_outer = evaluate_stage(c, setting, 'outer', outer_ref)
    train_sources = [*old['sources']['train'], (candidate_train['archive_path'], candidate_train['archive_sha256'])]
    outer_sources = [*old['sources']['outer'], (candidate_outer['archive_path'], candidate_outer['archive_sha256'])]
    train_sources.append(train_sources[-1 if promoted else 0])
    outer_sources.append(outer_sources[-1 if promoted else 0])

    arrays = {key:saved[key] for key in parent.SHARED_FIELDS}
    arrays.update(pair='/'.join(c['names']), fold=fold, area=saved['area'], readout_indices=saved['readout_indices'],
        parameters_json=saved['parameters_json'], mechanism_json=saved['mechanism_json'],
        pulses_by_area_json=saved['pulses_by_area_json'], arrival_s=saved['arrival_s'], rise_tau_s=saved['rise_tau_s'],
        variant_names=VARIANTS, selected_variant_index=len(VARIANTS)-1,
        promotion_pass=promoted, diagnostic_only=not promoted, inner_dualplateau_eligible=inner_rows[-1]['eligible'],
        train_dualplateau_eligible=train_rows[-1]['eligible'], parent_dendritic_mode=old['parent_mode'],
        parent_activityburst_fit_path=str(c['parent_path']), parent_activityburst_fit_sha256=fit.sha(c['parent_path']),
        inherited_feedback_jump_pa=c['control']['feedback_jump_pa'],
        inherited_dc_offsets_pa=c['control']['inherited_dc_offsets_pa'],
        dualplateau_dc_offsets_pa=setting['dc_offsets_pa'],
        train_archive_paths=[path for path, _ in train_sources], train_archive_sha256=[digest for _, digest in train_sources],
        archive_paths=[path for path, _ in outer_sources], archive_sha256=[digest for _, digest in outer_sources],
        archive_is_cached=[True, True, False, not promoted],
        control_train_archive_path=train_sources[0][0], control_train_archive_sha256=train_sources[0][1],
        control_outer_archive_path=outer_sources[0][0], control_outer_archive_sha256=outer_sources[0][1],
        effective_train_archive_path=train_sources[-1][0], effective_train_archive_sha256=train_sources[-1][1],
        effective_outer_archive_path=outer_sources[-1][0], effective_outer_archive_sha256=outer_sources[-1][1],
        arm_settings_json=json_value(setting), matching_trajectory_json=json_value(matched),
        matching_control_target_e_pre_rates_hz=np.asarray(inner_rows[0]['observed_e_pre_rates_hz']).mean(0),
        matching_initial_control_slope_hz_per_pa=old['initial_slope'], matching_initial_dc_offsets_pa=matched['history'][0]['dc_offsets_pa'],
        matching_parent_candidate_dc_offsets_pa=old['initial_dc_offsets'], matching_initial_dc_adjustment_pa=INITIAL_DC_ADJUSTMENT_PA,
        rate_tolerance_hz=RATE_TOLERANCE_HZ, dc_bound_pa=DC_BOUND_PA, slope_floor_hz_per_pa=SLOPE_FLOOR,
        guard_margins_json=json_value(fast.MARGINS), pre_isi10_margin=state.ISI10_MARGIN, pre_band25_margin=state.BAND25_MARGIN,
        pre_fine_margin=FINE_MARGIN,
        inner_statistics_json=json_value(inner_rows), final_training_statistics_json=json_value(train_rows),
        real_outer_fastburst_json=json_value(c['direct_references']['test']),
        real_training_fastburst_json=json_value(c['direct_references']['train']),
        real_outer_fine_json=json_value(c['fine_references']['outer']),
        real_training_fine_json=json_value(c['fine_references']['train']),
        real_outer_dual_json=json_value(real_dual_reference(c, 'outer')),
        real_training_dual_json=json_value(real_dual_reference(c, 'train')),
        mat_sources_json=json_value(data['sources']), fine_band_edges_ms=state.fine.EDGES_MS, dual_band_edges_ms=DUAL_EDGES_MS,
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
                  inner_dualplateau_eligible=inner_rows[-1]['eligible'], train_dualplateau_eligible=train_rows[-1]['eligible'],
                  dualplateau_dc_offsets_pa=setting['dc_offsets_pa'], inner_control_pre_dual_mae=inner_rows[0]['pre_dual_mae'],
                  inner_dualplateau_pre_dual_mae=inner_rows[-1]['pre_dual_mae'])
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
    previous.verify_parent()
    manifest = parent_manifest()
    if manifest['status'] != 'complete' or manifest['rows']['fits'] != 16 or manifest['script_sha256'] != fit.sha(previous.__file__):
        raise AssertionError('Frozen activityburst parent required')
    delivery = json.loads((previous.OUT/'delivery_manifest.json').read_text())
    if delivery['status'] != 'complete':
        raise AssertionError('Incomplete activityburst parent delivery')
    for key in ('source_sha256', 'artifact_sha256'):
        for name, digest in delivery[key].items():
            if fit.sha(ROOT/name) != digest:
                raise AssertionError('Frozen activityburst delivery differs: '+name)


def input_paths():
    paths = [Path(__file__), Path(engine.__file__), Path(previous.__file__),
             previous.OUT/'manifest.json', previous.OUT/'delivery_manifest.json']
    paths.extend(Path(name) for name in parent_manifest()['input_sha256'])
    delivery = json.loads((previous.OUT/'delivery_manifest.json').read_text())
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
                assert old['initial_dc_offsets'].shape == (2,) and np.all(np.abs(old['initial_dc_offsets']) <= DC_BOUND_PA)
                mode = old['parent_mode']
                counts[mode] = counts.get(mode, 0) + 1
        assert counts == {'inherited':8, 'active':1, 'mixed':1, 'stateburst':6}, counts
        print('Dualplateau control provenance and rate matching contracts PASS.')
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
        primary='PRE 2–3, 3–4, 4–5 and 5–10 ms raw interval probability absolute error averaged over graphs, areas and bins against actual recorded.',
        matching=f'INNER E PRE mean rates by area. Initial offsets are the previous same-case activityburst offsets adjusted {INITIAL_DC_ADJUSTMENT_PA:+g}pA, relative to the pre-dendritic physical baseline. At most 2 clipped corrections use archived slopes or valid secants. Evaluated probes are ranked by maximum absolute rate residual, DC norm, then earliest.',
        eligibility='Dual four-bin MAE and [5,10) ms MAE must improve against the inherited effective model. Existing three-bin [2,5) fine MAE can increase up to 0.005; all earlier coarse and collateral margins remain.',
        scope='New dualplateau candidate only, frozen latest effective and prior activityburst paths paired. Strict INNER and TRAIN gates; always actual OUTER diagnostic; previously explored folds.'))
    print(json_value(dict(status='complete', fits=16, actual_network_runs=runs)), flush=True)


if __name__ == '__main__':
    main()
