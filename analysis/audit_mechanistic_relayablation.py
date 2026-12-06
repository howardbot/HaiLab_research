"""Audit terminal lesions against raw paired archives and native spike clocks."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_mechanistic_clockrefine import (
    FEATURES, FROZEN_HEADERS, PHASES, ROOT, assert_equal_arrays, burst, edges,
    finalize_values, read_json, real_phase_density, recording, sha, verify_path,
)
from audit_mechanistic_recoveryvoltage import CLOCK, SHARED_DRIVES, classified_metrics, spike_arrays
from audit_mechanistic_resourcerecovery import resource_graph
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_relayablation'
PARENT = ROOT / 'results/simulation_network/mechanistic_resourcerecovery'
OUTPUT = ROOT / 'results/mechanistic_relayablation_audit/final_audit.json'

# Tensor layout is channel, target, source. Indices 0 and 1 are CIP and V3A.
TERMINALS = {'direct_ff': (0, 1), 'ff_from_relay': (0, 2),
             'direct_fb': (1, 0), 'fb_from_relay': (1, 3)}
FORWARD = ('direct_ff', 'ff_from_relay')
BACKWARD = ('direct_fb', 'fb_from_relay')
ARMS = {'resource_recovery_e': (), 'without_v3a_to_cip': FORWARD,
        'without_cip_to_v3a': BACKWARD, 'without_crossarea': (*FORWARD, *BACKWARD)}
ACTIVE = ('network_active_weights_exc_ns', 'network_active_weights_inh_ns')
GRAPH_FIXED = (*SHARED_DRIVES, 'trace_times_s', 'n_trials', 'simulation_seed',
               'condition_gains', 'state_fraction', 'state_cross_fraction', 'state_tau_s',
               'additional_dc_by_unit_pa', 'dendritic_mode', 'phasicinterneuron_units',
               'phasicinterneuron_outward_jump_ratio', 'feedback_enabled_units',
               'feedback_jump_pa', 'feedback_slow_jump_pa', 'feedback_fast_tau_s',
               'feedback_slow_tau_s', 'marginalburst_units', 'marginalburst_peak_pa',
               'marginalburst_outward_jump_ratio', 'marginalburst_state_names',
               'recovery_voltage_scope', 'recovery_voltage_units', 'recovery_voltage_reset_steps',
               'recovery_voltage_decay_s', 'recovery_voltage_jump_ns', 'recovery_voltage_reversal_mv',
               'recovery_history_enabled', 'recovery_history_tau_s', 'recovery_history_retained',
               'recovery_history_threshold', 'recovery_input_enabled', 'recovery_input_reference_mv',
               'recovery_input_fast_tau_s', 'recovery_input_background_tau_s',
               'recovery_input_threshold_pa', 'aftercurrent_resource_enabled',
               'aftercurrent_resource_tau_s', 'aftercurrent_resource_retained')
HEADER_FIXED = (*FROZEN_HEADERS, 'pair', 'fold', 'stage', 'dendritic_mode', 'parent_dendritic_mode',
                'rate_type_names', 'feedback_fast_tau_s', 'feedback_slow_tau_s', 'parameters_json',
                'dt_s', 'refractory_s', 'recovery_scope', 'recovery_history', 'recovery_input',
                'resource_aftercurrent')


def terminal_counts(reference, prefix):
    """Check the targets and sources of every directional terminal in the parent."""
    def get(field):
        return reference[prefix + 'network_' + field]

    names = get('channel_names').tolist()
    observed, area, inhibitory, pools = (get(k) for k in ('readout_indices', 'area', 'inhibitory',
                                                        'hidden_pool_indices'))
    assert len(names) == len(set(names))
    assert not np.intersect1d(observed, pools).size
    exc, inh = (reference[prefix + field] for field in ACTIVE)
    for weights in (exc, inh):
        both_observed = weights[:, observed][:, :, observed]
        assert not np.any(both_observed[:, area[observed, None] != area[observed]]), (
            'Observed-to-observed cross-area edge')
    counts = {}
    for name, (region, pool) in TERMINALS.items():
        channel = names.index(name)
        targets, sources = np.nonzero(exc[channel])
        assert np.all(np.isin(targets, observed[area[observed] == region]))
        assert np.all(np.isin(sources, pools[pool])) and not np.any(inhibitory[sources])
        assert not np.any(inh[channel])
        counts[name] = int(len(targets))
    return counts


def graph_contract(raw, reference, prefix, p, requested):
    """Construct the exact permitted difference from the archival active tensor."""
    network_keys = {key for key in reference.files if key.startswith(prefix + 'network_')}
    assert network_keys == {key for key in raw.files if key.startswith(prefix + 'network_')}
    assert_equal_arrays(raw, reference, sorted(network_keys - {prefix + field for field in ACTIVE}))
    assert_equal_arrays(raw, reference, [prefix + key for key in GRAPH_FIXED])
    delays = raw[prefix + 'network_channel_delays_s']
    assert np.all(delays >= p.dt_s)
    np.testing.assert_allclose(delays / p.dt_s, np.rint(delays / p.dt_s), rtol=0., atol=1e-10)
    channels = reference[prefix + 'network_channel_names'].tolist()
    for field in ACTIVE:
        original = reference[prefix + field]
        expected = original.copy()
        expected[[channels.index(name) for name in requested]] = 0.
        np.testing.assert_array_equal(raw[prefix + field], expected, err_msg=f'{prefix}{field}')


def antecedent_density(step, trial, unit, n_units, weights, dt, origin):
    """Count 2.0–2.2 ms intervals whose earlier spike followed a gap below 12 ms."""
    cell = trial * n_units + unit
    order = np.lexsort((step, cell))
    step, cell = step[order], cell[order]
    gap, same = np.diff(step), np.diff(cell) == 0
    lower, upper, close = edges(dt, (.002, .0022, .012))
    qualifying = same[:-1] & same[1:] & (gap[:-1] < close) & (lower <= gap[1:]) & (gap[1:] < upper)
    left_step, right_step = step[1:-1], step[2:]
    ending_cell = cell[2:]
    by_unit = []
    for left, right in PHASES:
        start, stop = edges(dt, (left - origin, right - origin))
        use = qualifying & (start <= left_step) & (right_step < stop)
        counts = np.bincount(ending_cell[use] % n_units,
                            weights=weights[ending_cell[use] // n_units], minlength=n_units)
        by_unit.append(counts / (right - left))
    return np.stack(by_unit)


def real_antecedent_density(fit):
    weights = burst.first.weights(*(fit['real_' + key] for key in ('conditions', 'groups', 'weights')))
    hashes = json.loads(str(fit['mat_sources_json']))
    rows = []
    for name in str(fit['pair']).split('/'):
        source = recording(name, hashes[name])
        steps, trials, units = [], [], []
        for trial, row in enumerate(fit['test_rows']):
            onset = source['ev'][118][row]
            for unit, spikes in enumerate(source['spikes'][row]):
                absolute = (spikes - onset) * 30_000.
                tick = np.rint(absolute).astype(np.int64)
                np.testing.assert_allclose(absolute, tick, rtol=0., atol=1e-4)
                selected = tick[(tick >= -7860) & (tick < 15000)]
                steps.extend(selected)
                trials.extend([trial] * len(selected))
                units.extend([unit] * len(selected))
        coordinates = [np.asarray(field, dtype=np.int64) for field in (steps, trials, units)]
        counts = antecedent_density(*coordinates, len(source['labels']), weights, 1. / 30_000., 0.)
        rows.append(counts.mean(axis=1))
    return np.stack(rows, axis=1)


def graph_timing(raw, prefix, p, weights):
    step, trial, unit, *_ = spike_arrays(raw, prefix, p, weights)
    overall, typed = classified_metrics(raw, prefix, p, weights, step, trial, unit)
    area = raw[prefix + 'network_area']
    readout = raw[prefix + 'network_readout_indices']
    uses_readout = np.isin(unit, readout)
    antecedent = antecedent_density(step[uses_readout], trial[uses_readout], unit[uses_readout],
                                    len(area), weights, p.dt_s, p.start_s)
    regional = np.stack([antecedent[:, readout[area[readout] == region]].mean(axis=1)
                         for region in range(2)], axis=1)
    # The log sums conductance impulses over trials and time, omitting the special
    # observed-local block. Reconstruct it without the simulator's delay ring.
    n_steps = round((p.end_s - p.start_s) / p.dt_s)
    delays = edges(p.dt_s, raw[prefix + 'network_channel_delays_s'])
    exc, inh = (raw[prefix + field] for field in ACTIVE)
    delivered = raw[prefix + 'delivered_conductance_ns']
    expected = np.zeros_like(delivered)
    for channel, delay in enumerate(delays[1:], start=1):
        emitted = np.bincount(unit[step + delay < n_steps], minlength=len(area))
        expected[channel] = (exc[channel] + inh[channel]) @ emitted
    np.testing.assert_allclose(delivered, expected, rtol=2e-12, atol=2e-9)
    names = raw[prefix + 'network_channel_names'].tolist()
    delivered_terminals = {name: float(delivered[names.index(name)].sum()) for name in TERMINALS}
    return dict(regional_density=overall, class_rates_hz=typed[..., -1], antecedent_density=regional,
                all_spikes=len(step), observed_spikes=int(uses_readout.sum()),
                delivered_terminal_ns=delivered_terminals)


def raw_id(arm):
    return arm['raw_path'], arm['raw_sha256']


def audit_case(case, parent_manifest, manifest, run, replayed):
    pair, fold = case['pair'], int(case['fold'])
    parent_path = verify_path(case['parent_resource_case_path'], case['parent_resource_case_sha256'])
    assert parent_path.parent == PARENT
    assert parent_manifest['case_files_sha256'][parent_path.name] == case['parent_resource_case_sha256']
    parent = read_json(parent_path)
    assert (pair, fold) == (parent['pair'], int(parent['fold']))
    assert (case['parent_fit_path'], case['parent_fit_sha256']) == (parent['parent_fit_path'], parent['parent_fit_sha256'])
    fit = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    original = verify_path(case['resource_path'], case['resource_sha256'])
    assert (case['resource_path'], case['resource_sha256']) == raw_id(parent['variants'][-1])
    assert parent_manifest['raw_output_sha256'][str(original.relative_to(PARENT))] == case['resource_sha256']
    assert tuple(arm['name'] for arm in case['variants']) == tuple(ARMS)
    assert raw_id(case['variants'][0]) == raw_id(parent['variants'][-1])

    graph_stems = ('outer_graph0_', 'outer_graph1_')
    audited, archives, prior_masks = {}, {}, {}
    with np.load(fit, allow_pickle=False) as fit_raw, np.load(original, allow_pickle=False) as reference:
        assert str(fit_raw['pair']) == pair and int(fit_raw['fold']) == fold
        recorded = real_phase_density(fit_raw)
        recorded_antecedent = real_antecedent_density(fit_raw)
        np.testing.assert_allclose(recorded[0, :, 5:7], fit_raw['real_outer_pre_sequence_area_band_density'], rtol=0., atol=1e-10)
        weights = burst.first.weights(*(fit_raw['sim_' + key] for key in ('conditions', 'groups', 'weights')))
        assert_equal_arrays(reference, fit_raw, ['sim_conditions', 'sim_groups', 'sim_weights', 'area', 'readout_indices'])
        p = Parameters(**json.loads(str(reference['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == CLOCK
        assert p.start_s <= PHASES[0][0] - .012 and p.end_s >= PHASES[-1][-1]
        assert bool(reference['resource_aftercurrent']) and bool(reference['recovery_input'])
        assert str(reference['recovery_scope']) == 'e' and not bool(reference['recovery_history'])
        profiles = sorted(key for key in reference.files if key.startswith('input_profile_'))
        terminal_by_graph = [terminal_counts(reference, prefix) for prefix in graph_stems]
        for arm in case['variants']:
            name = arm['name']
            requested = ARMS[name]
            assert set(arm['requested_terminal_channels']) == set(requested)
            counts = [{channel: graph[channel] for channel in requested} for graph in terminal_by_graph]
            assert arm['removed_edge_counts_by_graph'] == counts
            removed_by_graph = [tuple(channel for channel in requested if graph[channel]) for graph in terminal_by_graph]
            assert removed_by_graph[0] == removed_by_graph[1]
            removed = removed_by_graph[0]
            assert set(arm['removed_terminal_channels']) == set(removed)
            assert (arm['dt_s'], arm['refractory_s']) == CLOCK
            assert json.loads(arm['treatment_parameters_json']) == vars(p)
            assert arm['recovery_scope'] == 'e' and arm['recovery_input'] and arm['resource_aftercurrent']
            assert not arm['recovery_history']
            path = verify_path(*raw_id(arm))
            reused = removed in prior_masks
            if not requested:
                assert path == original
                reused = True
            elif reused:
                assert raw_id(arm) == prior_masks[removed]
            else:
                entry = str(path.relative_to(run))
                assert manifest['raw_output_sha256'][entry] == arm['raw_sha256']
                assert entry not in archives
                archives[entry] = arm['raw_sha256']
            assert arm['reused'] == reused and arm['network_runs'] == (0 if reused else 2)
            if removed in prior_masks:
                previous = next(record for record in audited.values() if record['removed_terminal_channels'] == removed)
                graph_records = previous['graphs']
            else:
                graph_records = []
                with np.load(path, allow_pickle=False) as raw:
                    assert str(raw['pair']) == pair and int(raw['fold']) == fold and str(raw['stage']) == 'outer'
                    assert_equal_arrays(raw, reference, (*HEADER_FIXED, *profiles))
                    if not reused:
                        assert str(raw['variant_name']) == name
                        assert str(raw['source_sha256']) == manifest['script_sha256']
                        assert str(raw['engine_sha256']) == manifest['engine_sha256']
                        assert str(raw['parent_resource_archive_path']) == case['resource_path']
                        assert str(raw['parent_resource_archive_sha256']) == case['resource_sha256']
                        assert set(raw['removed_terminal_channels'].tolist()) == set(removed)
                    for graph, prefix in enumerate(graph_stems):
                        assert int(raw[prefix + 'simulation_seed']) == int(fit_raw['test_seeds'][graph])
                        assert int(raw[prefix + 'network_graph_seed']) == int(fit_raw['test_graph_seeds'][graph])
                        graph_contract(raw, reference, prefix, p, requested)
                        record = graph_timing(raw, prefix, p, weights)
                        record['removed_edges'] = {channel: terminal_by_graph[graph][channel] for channel in removed}
                        if requested and removed not in replayed and graph == 0:
                            dense = 'ff_from_relay' in removed
                            record['history_replay'] = resource_graph(raw, raw, prefix, p, weights, dense=dense)
                            np.testing.assert_array_equal(record['history_replay']['regional_density'], record['regional_density'])
                            replayed.add(removed)
                        graph_records.append(record)
            prior_masks[removed] = raw_id(arm)
            audited[name] = dict(name=name, removed_terminal_channels=removed, reused=reused, graphs=graph_records)

    return dict(pair=pair, fold=fold, real_regional_density=recorded, real_antecedent_density=recorded_antecedent,
                baseline_terminal_edges=terminal_by_graph, models=audited), archives


def summarize(cases):
    real = np.stack([case['real_regional_density'] for case in cases])
    real_antecedents = np.stack([case['real_antecedent_density'] for case in cases])
    models = np.array([[[graph['regional_density'] for graph in case['models'][name]['graphs']]
                        for name in ARMS] for case in cases])
    antecedents = np.array([[[graph['antecedent_density'] for graph in case['models'][name]['graphs']]
                             for name in ARMS] for case in cases])
    rates = np.array([[[graph['class_rates_hz'] for graph in case['models'][name]['graphs']]
                        for name in ARMS] for case in cases])
    error = abs(models - real[:, None, None])
    target = FEATURES.index('2_to_2_2')
    antecedent_error = abs(antecedents - real_antecedents[:, None, None])
    comparisons = {}
    for arm_index, name in enumerate(tuple(ARMS)[1:], start=1):
        active = np.array([bool(case['models'][name]['removed_terminal_channels']) for case in cases])[:, None]
        active = np.broadcast_to(active, models.shape[:1] + models.shape[2:3])
        shift = abs(rates[:, arm_index] - rates[:, 0])
        assert not np.any(shift[~active])
        matched = (shift <= 1. + 1e-10).all(axis=(-2, -1))
        comparisons[name] = []
        for phase in range(len(PHASES)):
            included = matched[..., phase] & active
            comparisons[name].append(dict(
                matched_all_graphs=int(matched[..., phase].sum()),
                affected_graphs=int(active.sum()), affected_matched_graphs=int(included.sum()),
                maximum_abs_typed_rate_shift_hz=float(shift[..., phase, :, :].max()),
                affected_fast_mae_reference=error[:, 0, :, phase, :, target][active].mean() if active.any() else None,
                affected_fast_mae_lesion=error[:, arm_index, :, phase, :, target][active].mean() if active.any() else None,
                affected_matched_fast_mae_reference=error[:, 0, :, phase, :, target][included].mean() if included.any() else None,
                affected_matched_fast_mae_lesion=error[:, arm_index, :, phase, :, target][included].mean() if included.any() else None,
            ))
    return dict(real_mean=real.mean(axis=0), real_antecedent_mean=real_antecedents.mean(axis=0),
                model_mean=dict(zip(ARMS, models.mean(axis=(0, 2)), strict=True)),
                mae=dict(zip(ARMS, error.mean(axis=(0, 2, 4)), strict=True)),
                antecedent_mae=dict(zip(ARMS, antecedent_error.mean(axis=(0, 2, 4)), strict=True)),
                rate_matching=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path, provenance_path = run / 'manifest.json', run / 'execution_provenance.json'
    manifest, provenance = read_json(manifest_path), read_json(provenance_path)
    parent_path = PARENT / 'manifest.json'
    parent = read_json(parent_path)
    assert manifest['status'] == parent['status'] == 'complete'
    assert tuple(manifest['variant_names']) == tuple(ARMS)
    assert all(value == manifest[key] for key, value in provenance.items())
    driver = ROOT / 'analysis/mechanistic_relayablation_experiment.py'
    engine = ROOT / 'analysis/mechanistic_resourcerecovery_model.py'
    assert sha(driver) == manifest['script_sha256']
    assert sha(engine) == manifest['engine_sha256'] == parent['engine_sha256']
    inputs = {str(parent_path): sha(parent_path), str(manifest_path): sha(manifest_path),
              str(provenance_path): sha(provenance_path), **manifest['input_sha256']}
    for path, checksum in inputs.items():
        verify_path(path, checksum)
    cases, raw_inventory, replayed, exact_replays = [], {}, set(), []
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / name, checksum)
        meta = read_json(path)
        assert meta['provenance'] == dict(driver_sha256=manifest['script_sha256'], engine_sha256=manifest['engine_sha256'],
                                          parent_resource_case_sha256=meta['parent_resource_case_sha256'],
                                          resource_sha256=meta['resource_sha256'])
        if meta['resource_replay'] is not None:
            exact_replays.append(meta['resource_replay'])
        case, archives = audit_case(meta, parent, manifest, run, replayed)
        assert not (raw_inventory.keys() & archives.keys())
        raw_inventory.update(archives)
        inputs.update({str(path): checksum, **{arm['raw_path']: arm['raw_sha256'] for arm in meta['variants']}})
        cases.append(case)
        print(json.dumps(dict(status='relayablation_case_pass', pair=case['pair'], fold=case['fold'])), flush=True)
    assert raw_inventory == manifest['raw_output_sha256']
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    physical, reused = len(raw_inventory) * 2, len(cases) * 2 * len(ARMS) - len(raw_inventory) * 2
    assert (physical, reused) == (manifest['network_runs'], manifest['reused_network_runs']) == (46, 82)
    assert len(exact_replays) == manifest['verification_runs'] == 1
    assert exact_replays == [manifest['exact_resource_replay']] and exact_replays[0]['identical_fields'] >= 130
    releases = [dict(pair=case['pair'], fold=case['fold'], arm=name, graph=graph_index,
                     **graph['history_replay'])
                for case in cases for name, arm in case['models'].items() if not arm['reused']
                for graph_index, graph in enumerate(arm['graphs']) if 'history_replay' in graph]
    assert len(releases) == len(replayed) and any('dense_voltage_replay' in record for record in releases)
    results = dict(all_checks_passed=True, fits=len(cases), physical_runs=physical, reused_graph_arms=reused,
                   verification_runs=manifest['verification_runs'], cases=cases, feature_names=FEATURES,
                   phase_windows_s=PHASES, summary=summarize(cases), independent_history_replays=releases,
                   input_sha256=inputs, source_sha256={str(path): sha(path) for path in (Path(__file__), driver, engine)},
                   scope=('Independent terminal-mask and shared-input comparison on every raw graph; raw native-clock '
                          'interval counts and E/I rates on every arm; representative private-OU and aftercurrent '
                          'resource replays for each distinct active mask; dense relay voltage replay.'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(args.output)
    print(json.dumps(dict(all_checks_passed=True, fits=len(cases), physical_runs=physical,
                          reused_graph_arms=reused, distinct_history_replays=len(releases))), flush=True)


if __name__ == '__main__':
    main()
