"""Test a PRE short-interval sequence mechanism on frozen phasic circuits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_phasicinterneuron_experiment as previous
import mechanistic_sequenceburst_metrics as sequence
import mechanistic_sequenceburst_model as engine


fit = previous.fit
state = previous.state
mixed = previous.mixed
interneuron = previous.previous
coupled = previous.coupled
parent = previous.parent
ROOT = previous.ROOT
OUT = ROOT / 'results/simulation_network/mechanistic_sequenceburst'
VARIANTS = ('inherited_control', 'phasicinterneuron_diagnostic', 'sequenceburst_candidate', 'effective_selected')
RATE_KEY = previous.TYPE_RATE_KEY
SEQUENCE_ARRAYS = ('pre_sequence_density', 'pre_sequence_band_density', 'pre_sequence_area_density',
                   'pre_sequence_area_band_density')
JOINT_MARGIN = .005
DC_BOUND_PA = previous.DC_BOUND_PA
MAX_PROBES = 3
EPS = 1e-10


@lru_cache(maxsize=1)
def parent_manifest():
    return json.loads((previous.OUT / 'manifest.json').read_text())


def read_latest(tag, fold):
    path = previous.OUT / f'{tag}_fold{fold}_fit.npz'
    manifest = parent_manifest()
    if fit.sha(path) != manifest['output_fit_sha256'][path.name]:
        raise AssertionError(f'Frozen phasic fit differs: {path.name}')
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['variant_names'], previous.VARIANTS)
        promoted = bool(saved['promotion_pass'])
        match = json.loads(str(saved['matching_trajectory_json']))
        probe = match['selected']
        exact = probe['archive_path'], probe['archive_sha256']
        prior = str(saved['inner_comparator_archive_paths'][0]), str(saved['inner_comparator_archive_sha256'][0])
        inventory = set(zip(map(str, saved['inner_archive_paths']), map(str, saved['inner_archive_sha256'])))
        if exact not in inventory:
            raise AssertionError('Exact INNER phasic archive is absent from previous fit')
        initial_dc = saved['phasicinterneuron_dc_offsets_pa'].copy()
        np.testing.assert_array_equal(initial_dc, probe['setting']['dc_offsets_pa'])
        initial_slope = np.asarray(match['history'][match['selected_probe_index']]['slope_hz_per_pa'])
        sources = {'inner': [exact if promoted else prior, exact]}
        for stage, keys in (('train', ('train_archive_paths', 'train_archive_sha256')),
                            ('outer', ('archive_paths', 'archive_sha256'))):
            paths, digests = [saved[key] for key in keys]
            sources[stage] = [(str(paths[i]), str(digests[i])) for i in (3, 2)]
        mode = 'phasicinterneuron' if promoted else str(saved['parent_dendritic_mode'])
        seeds = saved['inner_simulation_seeds'].copy()
    for name, digest in {source for comparisons in sources.values() for source in comparisons}:
        if fit.sha(name) != digest:
            raise AssertionError(f'Frozen phasic comparator differs: {name}')
    return path, dict(sources=sources, parent_mode=mode, inner_seeds=seeds,
                      initial_dc_offsets=initial_dc, initial_slope=initial_slope)


def checkpoint_provenance(path):
    return dict(driver_sha256=fit.sha(__file__), engine_sha256=fit.sha(engine.__file__),
                score_sha256=fit.sha(sequence.__file__), parent_fit_sha256=fit.sha(path),
                parent_manifest_sha256=fit.sha(previous.OUT / 'manifest.json'),
                parent_delivery_sha256=fit.sha(previous.OUT / 'delivery_manifest.json'))


def append_sequence_scores(report, profiles, reference, area, stage):
    arrays = report['arrays']
    for key in SEQUENCE_ARRAYS[:2]:
        arrays['graph_' + key] = np.stack([profile[key] for profile in profiles])
        arrays['real_' + key] = reference[key]
    for prefix, axes in (('real_', 0), ('graph_', 1)):
        for per_unit, per_area in zip(SEQUENCE_ARRAYS[:2], SEQUENCE_ARRAYS[2:]):
            values = arrays[prefix + per_unit]
            regional = [np.take(values, np.flatnonzero(area == i), axis=axes).mean(axes) for i in (0, 1)]
            arrays[prefix + per_area] = np.stack(regional, axis=axes)
    error = np.abs(arrays['graph_pre_sequence_area_density'] - arrays['real_pre_sequence_area_density']).mean(axis=1)
    band_error = np.abs(arrays['graph_pre_sequence_area_band_density'] - arrays['real_pre_sequence_area_band_density']).mean(axis=1)
    if not np.isfinite(error).all() or not np.isfinite(band_error).all():
        raise ValueError('Nonfinite PRE sequence score')
    arrays.update(graph_pre_sequence_mae=error, graph_pre_sequence_band_mae=band_error)
    report['row'].update(pre_sequence_mae=float(error.mean()), pre_sequence_band_mae=band_error.mean(0).tolist())
    for key in SEQUENCE_ARRAYS[2:]:
        report['row']['graph_' + key] = arrays['graph_' + key].tolist()
        report['row']['real_' + key] = arrays['real_' + key].tolist()
    if stage == 'outer':
        for graph, row in enumerate(report['outer']):
            row.update(pre_sequence_mae=float(error[graph]), pre_sequence_band_mae=band_error[graph].tolist())
            for key in SEQUENCE_ARRAYS[2:]:
                row[key] = arrays['graph_' + key][graph].tolist()
                row['real_' + key] = arrays['real_' + key].tolist()
    return report


def evaluate(results, networks, c, stage, reference, conditions, groups, weights):
    report = interneuron.evaluate(results, networks, c, stage, reference, conditions, groups, weights)
    profiles = [sequence.generated(result, net, conditions, groups, weights, c['p'])
                for result, net in zip(results, networks)]
    return append_sequence_scores(report, profiles, c['sequence_references'][stage], c['saved']['area'], stage)


def cached_comparators(c, stage, reference):
    seeds, graph_seeds, conditions, groups, weights, prefix, _ = mixed.stage_inputs(c, stage)
    networks = state.previous.base_networks(c, graph_seeds)
    reports = {}
    for path, _ in c['old']['sources'][stage]:
        if path in reports:
            continue
        with np.load(path, allow_pickle=False) as raw:
            results = [parent.restore_result(raw, c['p'], f'{prefix}{i}_') for i in range(2)]
            for i, result in enumerate(results):
                np.testing.assert_array_equal(result['simulation_seed'], seeds[i])
                for key in ('graph_seed', 'inhibitory', 'area', 'readout_indices'):
                    np.testing.assert_array_equal(raw[f'{prefix}{i}_network_{key}'], networks[i][key])
        reports[path] = evaluate(results, networks, c, stage, reference, conditions, groups, weights)
    return [reports[path] for path, _ in c['old']['sources'][stage]]


def run(c, setting, stage, reference):
    folder = {'inner': 'inner_raw', 'train': 'train_raw', 'outer': 'raw'}[stage]
    path = c['out'] / folder / f'{c["tag"]}_fold{c["fold"]}_{setting["name"]}_{stage}_raw.npz'
    journal = path.with_name(path.name.replace('_raw.npz', '_journal.json'))
    provenance = dict(checkpoint_provenance(c['parent_path']), stage=stage, setting=setting)
    cached = previous.weak.cached_result(path, journal, provenance)
    if cached is not None:
        return cached
    arrays = previous.prior.raw_header(c, setting, stage)
    official, exact = c['old']['sources'][stage]
    saved = c['saved']
    arrays.update(source_sha256=provenance['driver_sha256'], engine_sha256=provenance['engine_sha256'],
                  metrics_sha256=provenance['score_sha256'], dendritic_mode='sequenceburst',
                  parent_dendritic_mode=c['old']['parent_mode'], dc_offsets_pa=setting['dc_offsets_pa'],
                  rate_type_names=previous.CLASS_NAMES, inherited_dc_offsets_pa=c['control']['inherited_dc_offsets_pa'],
                  parent_effective_stage_archive_path=official[0], parent_effective_stage_archive_sha256=official[1],
                  parent_phasic_stage_archive_path=exact[0], parent_phasic_stage_archive_sha256=exact[1])
    seeds, graph_seeds, conditions, groups, weights, prefix, fitted = mixed.stage_inputs(c, stage)
    bases = state.previous.base_networks(c, graph_seeds)
    networks = [interneuron.apply_typed_dc(net, setting['dc_offsets_pa']) for net in bases]
    gains = parent.condition_model.condition_gains(fitted, conditions, float(saved['condition_shrink'][1]))
    parent.pack_fitted(arrays, 'condition_fit_', fitted)
    results = []
    for i, (network, seed) in enumerate(zip(networks, seeds)):
        result = engine.simulate(network, c['p'], c['pulses'], len(conditions), int(seed), c['mechanism'],
            saved['rise_tau_s'], condition_gain_by_trial_area=gains, state_fraction=float(saved['state_fraction'][1]),
            state_cross_fraction=float(saved['state_cross_fraction'][1]), state_tau_s=float(saved['state_tau_s'][1]),
            feedback_jump_pa=setting['feedback_jump_pa'], dendritic_mode='sequenceburst')
        results.append(result)
        stem = f'{prefix}{i}_'
        parent.pack_result(arrays, stem, result)
        parent.pack_network(arrays, stem + 'network_', network)
        arrays[stem + 'additional_dc_by_unit_pa'] = network['baseline_current_pa'] - bases[i]['baseline_current_pa']
    report = evaluate(results, networks, c, stage, reference, conditions, groups, weights)
    row = dict(report['row'], **setting)
    arrays.update(report['arrays'], row_json=previous.json_value(row), sim_conditions=conditions, sim_groups=groups,
                  sim_weights=weights, simulation_seeds=seeds, graph_seeds=graph_seeds,
                  bandwidth_json=previous.json_value(reference['bandwidth']))
    previous.atomic_savez(path, arrays)
    result = dict(row=row, outer=report['outer'], archive_path=str(path), archive_sha256=fit.sha(path), setting=setting)
    previous.write_json(journal, dict(provenance=provenance, output_sha256=result['archive_sha256'], result=result))
    print(previous.json_value(dict(status=stage + '_complete', pair='/'.join(c['names']), fold=c['fold'],
          setting=setting['name'], pre_sequence_mae=row['pre_sequence_mae'], dc_offsets_pa=setting['dc_offsets_pa'])),
          flush=True)
    return result


def mean_typed_rates(report):
    return np.asarray(report['row']['graph_' + RATE_KEY]).mean(0)


def match_sequenceburst(c, exact, reference):
    initial = c['old']['initial_dc_offsets']
    offsets = initial.copy()
    target = mean_typed_rates(exact)
    tolerance = previous.TYPE_RATE_TOLERANCE_HZ
    history, results = [], []
    last_point = None
    for index in range(MAX_PROBES):
        setting = dict(name=f'sequenceburst_probe{index}', dendritic_mode='sequenceburst', probe_index=index,
                       dc_offsets_pa=offsets.tolist(), feedback_jump_pa=c['control']['feedback_jump_pa'])
        value = run(c, setting, 'inner', reference)
        interneuron.add_type_rate_residual(value['row'], exact['row'])
        rates = mean_typed_rates(value)
        error = rates - target
        slopes = c['old']['initial_slope'].copy()
        secant = np.full((2, 2), np.nan)
        if last_point is not None:
            delta = offsets - last_point[0]
            np.divide(rates - last_point[1], delta, out=secant, where=np.abs(delta) >= 1.)
        reliable = np.isfinite(secant) & (secant >= previous.SLOPE_FLOOR)
        slopes[reliable] = secant[reliable]
        proposal = np.clip(offsets - error / slopes, -DC_BOUND_PA, DC_BOUND_PA)
        matched = bool(np.all(np.abs(error) <= tolerance + EPS))
        history.append(dict(probe_index=index, dc_offsets_pa=offsets, mean_pre_rates_hz_by_type=rates,
                            residual_hz=error, slope_hz_per_pa=slopes, secant_hz_per_pa=secant,
                            secant_reliable=reliable, proposed_dc_offsets_pa=proposal, matched=matched))
        results.append(value)
        if matched or np.array_equal(proposal, offsets):
            break
        last_point = offsets, rates
        offsets = proposal

    def rate_rank(index):
        step = history[index]
        return (float(np.max(np.abs(step['residual_hz']) / tolerance)),
                float(np.linalg.norm(step['dc_offsets_pa'] - initial)), index)

    selected = min(range(len(results)), key=rate_rank)
    return dict(history=history, results=results, selected_probe_index=selected, selected=results[selected])


def guarded_stage(comparators, candidate, c, stage):
    rows = interneuron.guarded_stage(comparators, candidate, c, stage)
    official, exact, _ = rows
    for row in rows:
        residual = np.asarray(row['graph_' + RATE_KEY]) - np.asarray(exact['graph_' + RATE_KEY])
        row['graph_exact_phasic_type_pre_rate_residual_hz'] = residual.tolist()
        row['exact_phasic_type_rate_matched'] = bool(np.all(np.abs(residual.mean(0)) <= previous.TYPE_RATE_TOLERANCE_HZ + EPS))
        row['joint_mae_within_margin'] = bool(row['pre_joint_valid'] and official['pre_joint_valid']
            and row['pre_joint_mae'] <= official['pre_joint_mae'] + JOINT_MARGIN + EPS)
        row['exact_phasic_joint_mae_within_margin'] = bool(row['pre_joint_valid'] and exact['pre_joint_valid']
            and row['pre_joint_mae'] <= exact['pre_joint_mae'] + JOINT_MARGIN + EPS)
        row['sequence_improved_vs_inherited'] = bool(row['pre_sequence_mae'] < official['pre_sequence_mae'] - EPS)
        row['sequence_improved_vs_exact_phasic'] = bool(row['pre_sequence_mae'] < exact['pre_sequence_mae'] - EPS)
        row['eligible'] = all(row[key] for key in (
            'rate_matched', 'relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass', 'dependency_valid', 'shape_valid',
            'direct_timing_valid', 'pre_fine_mae_within_margin', 'pre_dual_mae_within_margin', 'type_rate_matched',
            'pre_isi10_mae_within_margin', 'pre_band25_mae_within_margin', 'joint_mae_within_margin',
            'exact_phasic_type_rate_matched', 'sequence_improved_vs_inherited', 'sequence_improved_vs_exact_phasic',
            *(metric + '_within_margin' for metric in previous.fast.MARGINS)))
    return rows


def stage_arrays(arrays, stage, candidate, comparators, promoted):
    interneuron.stage_arrays(arrays, stage, candidate, comparators, promoted)
    scope = 'training' if stage == 'train' else 'outer'
    with np.load(candidate['archive_path'], allow_pickle=False) as raw:
        for key in (*SEQUENCE_ARRAYS, 'pre_sequence_mae', 'pre_sequence_band_mae'):
            branches = [report['arrays']['graph_' + key] for report in comparators] + [raw['graph_' + key]]
            arrays[f'all_{scope}_{key}'] = np.stack([*branches, branches[-1 if promoted else 0]])
        for key in SEQUENCE_ARRAYS:
            arrays[f'real_{scope}_{key}'] = raw['real_' + key]


def process_job(job):
    pair, fold, out = job
    tag = '_'.join(fit.coarse.PAIRS[pair])
    destination = out / f'{tag}_fold{fold}_fit.npz'
    journal = out / f'{tag}_fold{fold}_journal.json'
    previous_fit = previous.OUT / destination.name
    expected = checkpoint_provenance(previous_fit)
    existing = previous.weak.cached_result(destination, journal, expected)
    if existing is not None:
        return existing
    c = state.setup_job(pair, fold, out)
    c['parent_path'], c['old'] = read_latest(tag, fold)
    old, saved, data = c['old'], c['saved'], c['data']
    c['parent_archive'] = Path(old['sources']['outer'][0][0])
    c['joint_references'] = {}
    c['sequence_references'] = {}
    raw = previous.timing.real_population_events(c['names'], design=data)

    def reference_for(stage, fit_rows, score_rows):
        c['sequence_references'][stage] = sequence.real_reference(c['names'], data, c[score_rows])
        return coupled.build_references(c, stage, fit_rows, score_rows, raw)

    inner_ref = reference_for('inner', 'inner_fit', 'inner')
    inner_control = cached_comparators(c, 'inner', inner_ref)
    matched = match_sequenceburst(c, inner_control[1], inner_ref)
    setting = dict(matched['selected']['setting'], name='sequenceburst')
    inner_rows = guarded_stage(inner_control, matched['selected'], c, 'inner')

    train_ref = reference_for('train', 'train', 'train')
    train_control = cached_comparators(c, 'train', train_ref)
    candidate_train = run(c, setting, 'train', train_ref)
    train_rows = guarded_stage(train_control, candidate_train, c, 'train')
    promoted = bool(inner_rows[-1]['eligible'] and train_rows[-1]['eligible'])

    outer_ref = reference_for('outer', 'train', 'test')
    outer_control = cached_comparators(c, 'outer', outer_ref)
    candidate_outer = run(c, setting, 'outer', outer_ref)

    arrays = {key: saved[key] for key in parent.SHARED_FIELDS}
    arrays.update({key:saved[key] for key in ('area', 'readout_indices', 'parameters_json', 'mechanism_json',
                  'pulses_by_area_json', 'arrival_s', 'rise_tau_s', 'inner_fit_groups', 'inner_val_groups',
                  'inner_fit_rows', 'inner_val_rows')})
    arrays.update(pair='/'.join(c['names']), fold=fold, variant_names=VARIANTS, selected_variant_index=len(VARIANTS)-1,
        promotion_pass=promoted, diagnostic_only=not promoted, inner_sequenceburst_eligible=inner_rows[-1]['eligible'],
        train_sequenceburst_eligible=train_rows[-1]['eligible'], parent_dendritic_mode=old['parent_mode'],
        parent_phasicinterneuron_fit_path=str(c['parent_path']), parent_phasicinterneuron_fit_sha256=expected['parent_fit_sha256'],
        inherited_feedback_jump_pa=c['control']['feedback_jump_pa'], inherited_dc_offsets_pa=c['control']['inherited_dc_offsets_pa'],
        sequenceburst_dc_offsets_pa=setting['dc_offsets_pa'], arm_settings_json=previous.json_value(setting),
        matching_trajectory_json=previous.json_value(matched),
        matching_control_target_pre_rates_hz_by_type=mean_typed_rates(inner_control[1]),
        matching_initial_control_slope_hz_per_pa=old['initial_slope'], matching_initial_dc_offsets_pa=old['initial_dc_offsets'],
        mat_sources_json=previous.json_value(data['sources']), rate_tolerance_hz=previous.RATE_TOLERANCE_HZ,
        type_rate_tolerance_hz=previous.TYPE_RATE_TOLERANCE_HZ, rate_type_names=previous.CLASS_NAMES,
        dc_bound_pa=DC_BOUND_PA, slope_floor_hz_per_pa=previous.SLOPE_FLOOR, pre_joint_margin=JOINT_MARGIN,
        guard_margins_json=previous.json_value(previous.fast.MARGINS), pre_isi10_margin=state.ISI10_MARGIN,
        pre_band25_margin=state.BAND25_MARGIN, pre_fine_margin=coupled.FINE_MARGIN, pre_dual_margin=coupled.DUAL_MARGIN,
        inner_statistics_json=previous.json_value(inner_rows), final_training_statistics_json=previous.json_value(train_rows),
        inner_bandwidth_json=previous.json_value(inner_ref['bandwidth']), final_bandwidth_json=previous.json_value(train_ref['bandwidth']),
        inner_sim_conditions=c['inner_conditions'], inner_sim_groups=c['inner_groups'],
        inner_sim_weights=c['inner_weights'], inner_simulation_seeds=old['inner_seeds'],
        inner_comparator_archive_paths=[path for path, _ in old['sources']['inner']],
        inner_comparator_archive_sha256=[digest for _, digest in old['sources']['inner']],
        inner_archive_paths=[value['archive_path'] for value in matched['results']],
        inner_archive_sha256=[value['archive_sha256'] for value in matched['results']],
        score_start_s=-.25, bin_s=.005, train_bin_s=.01)
    for stage, prefix, comparators, candidate in (('train', 'train_', train_control, candidate_train),
                                                   ('outer', '', outer_control, candidate_outer)):
        sources = [*old['sources'][stage], (candidate['archive_path'], candidate['archive_sha256'])]
        sources.append(sources[-1 if promoted else 0])
        arrays[prefix + 'archive_paths'], arrays[prefix + 'archive_sha256'] = zip(*sources)
        arrays[f'control_{stage}_archive_path'], arrays[f'control_{stage}_archive_sha256'] = sources[0]
        arrays[f'effective_{stage}_archive_path'], arrays[f'effective_{stage}_archive_sha256'] = sources[-1]
        stage_arrays(arrays, stage, candidate, comparators, promoted)
    arrays['archive_is_cached'] = [True, True, False, not promoted]
    parent.pack_fitted(arrays, 'inner_condition_', c['inner_fitted'])
    parent.pack_fitted(arrays, 'full_condition_', c['fitted'])
    previous.atomic_savez(destination, arrays)

    identity = dict(pair='/'.join(c['names']), fold=fold)
    branches = [report['outer'] for report in outer_control] + [candidate_outer['outer']]
    outer = [dict(row, **identity, model=label, promotion_pass=promoted, diagnostic_only=(i == 1 or (i == 2 and not promoted)))
             for i, (label, rows) in enumerate(zip(VARIANTS, [*branches, branches[-1 if promoted else 0]])) for row in rows]
    choice = dict(**identity, promotion_pass=promoted, parent_dendritic_mode=old['parent_mode'],
                  inner_sequenceburst_eligible=inner_rows[-1]['eligible'], train_sequenceburst_eligible=train_rows[-1]['eligible'],
                  sequenceburst_dc_offsets_pa=setting['dc_offsets_pa'], inner_pre_sequence_mae=[r['pre_sequence_mae'] for r in inner_rows],
                  train_pre_sequence_mae=[r['pre_sequence_mae'] for r in train_rows])
    new_archives = [*matched['results'], candidate_train, candidate_outer]
    result = dict(choice=choice, inner_candidates=[dict(**identity, model=label, **row) for label, row in zip(VARIANTS, inner_rows)],
        matching_probes=[dict(**identity, **value['row']) for value in matched['results']],
        final_training=[dict(**identity, model=label, **row) for label, row in zip(VARIANTS, train_rows)],
        outer=outer, sources=data['sources'], physical_runs=2 * len(new_archives))
    previous.write_json(journal, dict(provenance=expected, output_sha256=fit.sha(destination), result=result,
        archive_sha256={value['archive_path']:value['archive_sha256'] for value in new_archives}))
    print(previous.json_value(dict(status='case_complete', **choice)), flush=True)
    return result


def verify_parent():
    manifest = parent_manifest()
    if (manifest['status'] != 'complete' or manifest['rows']['fits'] != 16
            or manifest['script_sha256'] != fit.sha(previous.__file__)):
        raise AssertionError('Frozen phasic parent required')
    delivery = json.loads((previous.OUT / 'delivery_manifest.json').read_text())
    if delivery['status'] != 'complete' or delivery['validation'] != 'PASS':
        raise AssertionError('Incomplete phasic parent delivery')
    for key in ('source_sha256', 'artifact_sha256'):
        for name, digest in delivery[key].items():
            if fit.sha(ROOT / name) != digest:
                raise AssertionError(f'Frozen phasic delivery differs: {name}')
    return delivery


def input_paths(delivery):
    paths = [Path(__file__), Path(engine.__file__), Path(sequence.__file__), Path(previous.__file__),
             previous.OUT / 'manifest.json', previous.OUT / 'delivery_manifest.json']
    paths.extend(Path(name) for name in parent_manifest()['input_sha256'])
    for key in ('source_sha256', 'artifact_sha256'):
        paths.extend(ROOT / name for name in delivery[key])
    for pair in range(4):
        for fold in range(4):
            path, old = read_latest('_'.join(fit.coarse.PAIRS[pair]), fold)
            assert old['initial_slope'].shape == (2, 2) and np.all(old['initial_slope'] >= previous.SLOPE_FLOOR)
            assert old['initial_dc_offsets'].shape == (2, 2) and np.all(np.abs(old['initial_dc_offsets']) <= DC_BOUND_PA)
            paths.extend([path, *(Path(name) for arms in old['sources'].values() for name, _ in arms)])
    return list(dict.fromkeys(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    paths = input_paths(verify_parent())
    if args.check_only:
        print('Sequence burst comparator provenance and E/I rate matching contracts PASS.')
        return
    hashes = {str(path):fit.sha(path) for path in paths}
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    execution = dict(script_sha256=fit.sha(__file__), input_sha256=hashes)
    execution_path = out / 'execution_provenance.json'
    if execution_path.exists() and json.loads(execution_path.read_text()) != execution:
        raise AssertionError('Execution fingerprint differs')
    previous.write_json(execution_path, execution)
    started = time.monotonic()
    jobs = [(pair, fold, out) for pair in range(4) for fold in range(4)]
    if args.workers == 1:
        results = [process_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            results = list(workers.map(process_job, jobs))
    for filename, key in (('inner_candidates', 'inner_candidates'), ('matching_probes', 'matching_probes'),
                          ('final_training', 'final_training'), ('outer_metrics', 'outer')):
        fit.write(out / (filename + '.csv'), [row for result in results for row in result[key]])
    fit.write(out / 'selection.csv', [result['choice'] for result in results])
    for name, digest in hashes.items():
        if fit.sha(name) != digest:
            raise AssertionError(f'Frozen input changed: {name}')
    fits = {path.name:fit.sha(path) for path in sorted(out.glob('*_fit.npz'))}
    outputs = {folder:{str(path.relative_to(out)):fit.sha(path) for path in sorted((out / folder).glob('*_raw.npz'))}
               for folder in ('inner_raw', 'train_raw', 'raw')}
    assert len(fits) == len(outputs['train_raw']) == len(outputs['raw']) == len(jobs)
    runs = sum(result['physical_runs'] for result in results)
    assert runs == 2 * sum(map(len, outputs.values()))
    previous.write_json(out / 'manifest.json', dict(status='complete', **execution, output_fit_sha256=fits,
        inner_output_sha256=outputs['inner_raw'], train_output_sha256=outputs['train_raw'], raw_output_sha256=outputs['raw'],
        mat_sha256={k:v for result in results for k,v in result['sources'].items()}, variant_names=VARIANTS,
        actual_network_runs=runs, elapsed_seconds=time.monotonic()-started,
        rows=dict(fits=len(fits), inner_archives=len(outputs['inner_raw']), train_archives=len(outputs['train_raw']),
                  outer_archives=len(outputs['raw']), selection=len(jobs)),
        primary='Mean absolute PRE [2,4) then [5,10) ms consecutive same-unit same-trial sequence density error over areas and graphs. All three spikes are within [-250,0) ms.',
        matching='At most three INNER probes targeting both-area typed PRE rates from exact phasic comparator. Rank by largest normalized residual then least DC change from exact phasic then probe index.',
        eligibility='Require INNER and TRAIN sequence improvement against both controls and typed PRE rate matching to both. Preserve previous coarse, fine, collateral and screened joint coverage guards.',
        scope='Only the new candidate is re-simulated in previously explored folds. Exact phasic and previous effective controls remain frozen. Always save actual OUTER candidate, and select using INNER and TRAIN only.'))
    print(previous.json_value(dict(status='complete', fits=len(fits), actual_network_runs=runs)), flush=True)


if __name__ == '__main__':
    main()
