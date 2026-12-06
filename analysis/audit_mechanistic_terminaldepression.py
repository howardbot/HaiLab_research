"""Independently replay trial-specific cross-area terminal release and dose matching."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, assert_equal_arrays, burst, edges, finalize_values,
    read_json, real_phase_density, sha, verify_path,
)
from audit_mechanistic_recoveryvoltage import CLOCK, classified_metrics, spike_arrays
from audit_mechanistic_relayablation import (
    ACTIVE, HEADER_FIXED, TERMINALS, graph_contract, raw_id,
    real_antecedent_density, terminal_counts, antecedent_density,
)
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_terminaldepression'
RELAY = RUN.with_name('mechanistic_relayablation')
RESOURCE = RUN.with_name('mechanistic_resourcerecovery')
OUTPUT = ROOT / 'results/mechanistic_terminaldepression_audit/final_audit.json'
BASE, STATIC, DEPRESSION, CUT = ARMS = ('resource_recovery_e', 'terminal_static_matched',
                                        'terminal_depression', 'without_crossarea')
TAU_S = .30
RETAINED = .75
EPS = 2e-10


def resource_before(step, trial, unit, n_units, dt):
    """Use elapsed-time exponential recovery once per source event, without a ring."""
    cell = trial * n_units + unit
    order = np.lexsort((step, cell))
    sorted_cell = cell[order]
    boundaries = np.r_[np.flatnonzero(np.r_[True, np.diff(sorted_cell) != 0][:len(order)]), len(order)]
    lengths = np.diff(boundaries)
    before = np.ones(len(order), dtype=float)
    for position in range(1, lengths.max(initial=0)):
        index = boundaries[:-1][lengths > position] + position
        current, previous = order[index], order[index - 1]
        recovery = np.exp((step[previous] - step[current]) * dt / TAU_S)
        before[current] = 1. - (1. - RETAINED * before[previous]) * recovery
    assert np.all((0. < before) & (before <= 1.))
    return before


def event_data(raw, prefix, p, weights):
    """Read the simulation's native clock and verify all source spikes."""
    step, trial, unit, _, _, n_steps = spike_arrays(raw, prefix, p, weights)
    return step, trial, unit, n_steps


def release_replay(raw, prefix, p, events, mode, static_scale=None, dense=False):
    """Reconstruct presynaptic dose, every summed channel jump and optional g traces."""
    step, trial, unit, n_steps = events
    exc, inh = (raw[prefix + field] for field in ACTIVE)
    channels, n_units, _ = exc.shape
    names = raw[prefix + 'network_channel_names'].tolist()
    terminal = set(names.index(name) for name in TERMINALS)
    delays_s = raw[prefix + 'network_channel_delays_s']
    delays = np.rint(delays_s / p.dt_s).astype(int)
    np.testing.assert_allclose(delays * p.dt_s, delays_s, rtol=0., atol=2e-13)
    assert np.all(delays > 0)

    count = np.zeros((channels, n_units), dtype=np.int64)
    source_sum = np.zeros((channels, n_units))
    delivered = np.zeros_like(source_sum)
    by_phase = np.zeros((len(PHASES), channels, n_units))
    unscaled_by_phase = np.zeros_like(by_phase)
    jumps = np.zeros((2, n_steps + 1, n_units)) if dense else None
    for channel, delay in enumerate(delays):
        active_sources = (exc[channel] + inh[channel]).any(axis=0)
        arrival = step + delay
        keep = (arrival < n_steps) & active_sources[unit]
        at, tr, un = arrival[keep], trial[keep], unit[keep]
        multiplier = np.ones(len(at))
        if channel in terminal:
            assert not np.any(inh[channel])
            if mode == DEPRESSION:
                multiplier = resource_before(at, tr, un, n_units, p.dt_s)
            elif mode == STATIC:
                multiplier = static_scale[channel, un]
            count[channel] = np.bincount(un, minlength=n_units)
            source_sum[channel] = np.bincount(un, weights=multiplier, minlength=n_units)
            for phase, (left, right) in enumerate(PHASES):
                lo, hi = edges(p.dt_s, (left - p.start_s, right - p.start_s))
                include = (lo <= at) & (at < hi)
                by_phase[phase, channel] = exc[channel] @ np.bincount(
                    un[include], weights=multiplier[include], minlength=n_units)
                unscaled_by_phase[phase, channel] = exc[channel] @ np.bincount(un[include], minlength=n_units)
        if channel:  # Observed-local conductance is integrated but unlogged in this aggregate.
            multiplier_sum = np.bincount(un, weights=multiplier, minlength=n_units)
            delivered[channel] = (exc[channel] + inh[channel]) @ multiplier_sum
        if dense:
            source_jumps = np.zeros_like(jumps[0])
            traced = tr == 0
            np.add.at(source_jumps, (at[traced], un[traced]), multiplier[traced])
            jumps[0] += source_jumps @ exc[channel].T
            jumps[1] += source_jumps @ inh[channel].T
    result = dict(count=count, source_sum=source_sum, delivered=delivered, by_phase=by_phase,
                  unscaled_by_phase=unscaled_by_phase)
    if dense:
        samples = np.rint((raw[prefix + 'trace_times_s'] - p.start_s) / p.dt_s).astype(np.int64)
        np.testing.assert_array_equal(samples, np.r_[np.arange(0, n_steps, p.record_every_n), n_steps])
        for code, target, tau in zip(('exc', 'inh'), jumps, (p.exc_tau_s, p.inh_tau_s), strict=True):
            conductance = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], target, axis=0)
            actual = raw[prefix + 'g_' + code + '_trace_ns']
            np.testing.assert_allclose(actual, conductance[samples], rtol=1e-7, atol=2e-7)
            result[f'max_{code}_trace_error_ns'] = float(np.max(abs(actual - conductance[samples])))
        result['trace_values_checked'] = 2 * len(samples) * n_units
    return result


def require_agreement(raw, prefix, expected, mode, static_scale):
    """Compare saved effective events to separately reconstructed delivery and conductance."""
    delivered = raw[prefix + 'delivered_conductance_ns']
    np.testing.assert_allclose(delivered, expected['delivered'], rtol=2e-11, atol=EPS)
    if mode in (STATIC, DEPRESSION):
        expected_scale = static_scale if mode == STATIC else np.ones_like(static_scale)
        np.testing.assert_equal(bool(raw[prefix + 'terminal_depression_enabled']), mode == DEPRESSION)
        np.testing.assert_array_equal(raw[prefix + 'terminal_arrival_count'], expected['count'])
        np.testing.assert_allclose(raw[prefix + 'terminal_scale_by_channel_source'], expected_scale,
                                   rtol=0., atol=4e-12)
        np.testing.assert_allclose(raw[prefix + 'terminal_arrival_scale_sum'], expected['source_sum'],
                                   rtol=2e-11, atol=EPS)
        np.testing.assert_allclose(raw[prefix + 'terminal_phase_jump_ns'], expected['by_phase'],
                                   rtol=2e-11, atol=EPS)
    return float(np.max(abs(delivered - expected['delivered'])))


def timing(raw, prefix, p, weights, events):
    step, trial, unit, _ = events
    overall, typed = classified_metrics(raw, prefix, p, weights, step, trial, unit)
    area = raw[prefix + 'network_area']
    readout = raw[prefix + 'network_readout_indices']
    observed = np.isin(unit, readout)
    per_unit = antecedent_density(step[observed], trial[observed], unit[observed], len(area),
                                  weights, p.dt_s, p.start_s)
    antecedents = np.stack([per_unit[:, readout[area[readout] == region]].mean(axis=1)
                            for region in range(2)], axis=1)
    return dict(regional_density=overall, class_rates_hz=typed[..., -1], antecedent_density=antecedents)


def base_reference(reference, prefix, p, weights, dense):
    counts = terminal_counts(reference, prefix)
    events = event_data(reference, prefix, p, weights)
    dynamic_given_archived_spikes = release_replay(reference, prefix, p, events, DEPRESSION)
    release_count = dynamic_given_archived_spikes['count']
    scale_sum = dynamic_given_archived_spikes['source_sum']
    matched = np.divide(scale_sum, release_count, out=np.ones_like(scale_sum), where=release_count > 0)
    # Scaling the same events with these source means exactly matches total dose.
    exc = reference[prefix + ACTIVE[0]]
    exact_dose = np.einsum('cts,cs->ct', exc, scale_sum)
    matched_dose = np.einsum('cts,cs->ct', exc, matched * release_count)
    np.testing.assert_allclose(matched_dose, exact_dose, rtol=2e-13, atol=2e-13)
    observed = release_replay(reference, prefix, p, events, BASE, dense=dense)
    static_given_archived_spikes = release_replay(reference, prefix, p, events, STATIC, matched)
    payload = graph_record(reference, prefix, p, weights, events, observed, matched, BASE)
    payload.update(terminal_edges=counts, source_scale_from_archived_spikes=matched,
                   archived_same_event_total_terminal_jump_ns=exact_dose.sum(),
                   archived_same_event_dynamic_phase_jump_ns=dynamic_given_archived_spikes['by_phase'].sum(axis=(1, 2)),
                   archived_same_event_static_phase_jump_ns=static_given_archived_spikes['by_phase'].sum(axis=(1, 2)))
    return matched, payload


def graph_record(raw, prefix, p, weights, events, replay, matched, mode):
    error = require_agreement(raw, prefix, replay, mode, matched)
    result = timing(raw, prefix, p, weights, events)
    labels = raw[prefix + 'network_channel_names'].tolist()
    summed = replay['delivered'].sum(axis=1)
    result.update(delivered_terminal_ns={name: summed[labels.index(name)] for name in TERMINALS},
                  terminal_phase_jump_ns=replay['by_phase'].sum(axis=(1, 2)),
                  unscaled_terminal_phase_jump_ns=replay['unscaled_by_phase'].sum(axis=(1, 2)),
                  arrived_terminal_events=int(replay['count'].sum()),
                  max_delivered_conductance_error_ns=error,
                  trace_values_checked=replay.get('trace_values_checked', 0))
    for kind in ('exc', 'inh'):
        key = f'max_{kind}_trace_error_ns'
        if key in replay:
            result[key] = replay[key]
    return result


def assert_inactive_graph_exact(raw, reference, prefix):
    """A graph with no terminal to manipulate must preserve all archived results."""
    fixed = [field for field in reference.files if field.startswith(prefix)]
    assert_equal_arrays(raw, reference, fixed)


def ancestor(case, parent_dir, field, manifest):
    path = verify_path(case[field + '_path'], case[field + '_sha256'])
    assert path.parent == parent_dir and manifest['case_files_sha256'][path.name] == case[field + '_sha256']
    result = read_json(path)
    assert (result['pair'], result['fold']) == (case['pair'], case['fold'])
    for inherited in ('parent_fit_path', 'parent_fit_sha256'):
        assert result[inherited] == case[inherited]
    return result


def audit_case(case, manifest, relay_manifest, resource_manifest, run, checked_trace_masks):
    pair, fold = case['pair'], case['fold']
    prior = ancestor(case, RELAY, 'parent_relay_case', relay_manifest)
    resource = ancestor(case, RESOURCE, 'parent_resource_case', resource_manifest)
    for key in ('parent_resource_case_path', 'parent_resource_case_sha256', 'resource_path', 'resource_sha256'):
        assert case[key] == prior[key]
    prior_arms = {arm['name']: arm for arm in prior['variants']}
    original_arms = {arm['name']: arm for arm in resource['variants']}
    raw_path = verify_path(case['resource_path'], case['resource_sha256'])
    assert resource_manifest['raw_output_sha256'][str(raw_path.relative_to(RESOURCE))] == case['resource_sha256']
    assert raw_id(original_arms[BASE]) == raw_id(prior_arms[BASE]) == (case['resource_path'], case['resource_sha256'])
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    assert case['provenance'] == dict(driver_sha256=manifest['script_sha256'], engine_sha256=manifest['engine_sha256'],
                                      synapse_sha256=manifest['synapse_sha256'], resource_sha256=case['resource_sha256'],
                                      parent_relay_case_sha256=case['parent_relay_case_sha256'])
    input_fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])

    models, inventory = {}, {}
    prefixes = ('outer_graph0_', 'outer_graph1_')
    with np.load(input_fit_path, allow_pickle=False) as fit, np.load(raw_path, allow_pickle=False) as reference:
        assert (str(fit['pair']), int(fit['fold'])) == (pair, fold)
        assert_equal_arrays(reference, fit, ['sim_conditions', 'sim_groups', 'sim_weights', 'area', 'readout_indices'])
        recorded = real_phase_density(fit)
        recorded_antecedent = real_antecedent_density(fit)
        p = Parameters(**json.loads(str(reference['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == CLOCK
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        terminal_by_graph = [terminal_counts(reference, prefix) for prefix in prefixes]
        active = [any(counts.values()) for counts in terminal_by_graph]
        profiles = sorted(field for field in reference.files if field.startswith('input_profile_'))
        # Trace one representative graph for each active terminal-pattern combination.
        dense = []
        for counts in terminal_by_graph:
            combination = tuple(name for name, count in counts.items() if count)
            dense.append(bool(combination) and combination not in checked_trace_masks)
            if dense[-1]:
                checked_trace_masks.add(combination)
        base = [base_reference(reference, prefix, p, weights, check_trace)
                for prefix, check_trace in zip(prefixes, dense, strict=True)]

        for arm in case['variants']:
            name = arm['name']
            archive = verify_path(*raw_id(arm))
            real_treatment = name in (STATIC, DEPRESSION)
            fresh = real_treatment and any(active)
            assert arm['reused'] == (not fresh)
            assert arm['network_runs'] == (sum(active) if fresh else 0)
            if real_treatment:
                assert arm['terminal_mode'] == ('static' if name == STATIC else 'depression')
                assert arm['treated_edge_counts_by_graph'] == terminal_by_graph
                assert (arm['terminal_depression_use_fraction'], arm['terminal_depression_recovery_s']) == (
                    1. - RETAINED, TAU_S)
            if fresh:
                entry = str(archive.relative_to(run))
                assert entry not in inventory and manifest['raw_output_sha256'][entry] == arm['raw_sha256']
                inventory[entry] = arm['raw_sha256']
            else:
                assert raw_id(arm) == raw_id(prior_arms[CUT if name == CUT else BASE])

            graphs = []
            if name == BASE or (real_treatment and not fresh):
                graphs = [payload for _, payload in base]
            else:
                with np.load(archive, allow_pickle=False) as raw:
                    assert_equal_arrays(raw, reference, (*HEADER_FIXED, *profiles))
                    assert int(raw['fold']) == fold
                    if fresh:
                        assert str(raw['variant_name']) == name
                        assert str(raw['source_sha256']) == manifest['script_sha256']
                        assert str(raw['engine_sha256']) == manifest['engine_sha256']
                        assert str(raw['parent_resource_archive_path']) == case['resource_path']
                        assert str(raw['parent_resource_archive_sha256']) == case['resource_sha256']
                        assert str(raw['terminal_mode']) == arm['terminal_mode']
                        for field in ('terminal_depression_use_fraction', 'terminal_depression_recovery_s'):
                            assert float(raw[field]) == arm[field]
                    expected_cut = tuple(TERMINALS) if name == CUT else ()
                    for index, prefix in enumerate(prefixes):
                        assert int(raw[prefix + 'simulation_seed']) == int(fit['test_seeds'][index])
                        assert int(raw[prefix + 'network_graph_seed']) == int(fit['test_graph_seeds'][index])
                        graph_contract(raw, reference, prefix, p, expected_cut)
                        if not active[index]:
                            assert_inactive_graph_exact(raw, reference, prefix)
                        events = event_data(raw, prefix, p, weights)
                        matched = base[index][0]
                        replay = release_replay(raw, prefix, p, events, name, matched, dense=dense[index])
                        graphs.append(graph_record(raw, prefix, p, weights, events, replay, matched, name))
            models[name] = dict(graphs=graphs, reused=bool(arm['reused']), network_runs=int(arm['network_runs']))
    return dict(pair=pair, fold=fold, active_graphs=active, real_regional_density=recorded,
                real_antecedent_density=recorded_antecedent, models=models), inventory


def summarize(cases):
    real = np.asarray([case['real_regional_density'] for case in cases])
    antecedent_real = np.asarray([case['real_antecedent_density'] for case in cases])
    active = np.asarray([case['active_graphs'] for case in cases])
    model = np.asarray([[[graph['regional_density'] for graph in case['models'][name]['graphs']]
                         for name in ARMS] for case in cases])
    antecedent = np.asarray([[[graph['antecedent_density'] for graph in case['models'][name]['graphs']]
                              for name in ARMS] for case in cases])
    rates = np.asarray([[[graph['class_rates_hz'] for graph in case['models'][name]['graphs']]
                          for name in ARMS] for case in cases])
    mae = abs(model - real[:, None, None])
    antecedent_mae = abs(antecedent - antecedent_real[:, None, None])
    target = FEATURES.index('2_to_2_2')
    out = {}
    for i, name in enumerate(ARMS):
        shift = abs(rates[:, i] - rates[:, 0])
        assert not np.any(shift[~active])
        matched = np.all(shift <= 1. + 1e-10, axis=(-2, -1))
        summed_jump = np.asarray([[graph['terminal_phase_jump_ns'] for graph in case['models'][name]['graphs']]
                                  for case in cases]).sum(axis=(0, 1))
        no_modulation_jump = np.asarray([[graph['unscaled_terminal_phase_jump_ns']
                                          for graph in case['models'][name]['graphs']]
                                         for case in cases]).sum(axis=(0, 1))
        out[name] = dict(all_graph_mae=mae[:, i].mean(axis=(0, 1, 3)),
                         active_graph_mae=mae[:, i][active].mean(axis=(0, 2)),
                         active_graph_antecedent_mae=antecedent_mae[:, i][active].mean(axis=(0, 2)),
                         recording_active_antecedent_mean=np.repeat(antecedent_real[:, None], 2, axis=1)[active].mean(axis=0),
                         model_active_antecedent_mean=antecedent[:, i][active].mean(axis=0),
                         terminal_phase_ns=summed_jump,
                         terminal_phase_ns_given_same_events_and_full_release=no_modulation_jump,
                         phase_rate_matching=[])
        for phase in range(len(PHASES)):
            keep = matched[..., phase] & active
            rows = mae[..., phase, :, target]
            out[name]['phase_rate_matching'].append(dict(
                active_graphs=int(active.sum()), matched_active_graphs=int(keep.sum()),
                baseline_fast_mae=rows[:, 0][keep].mean() if keep.any() else None,
                model_fast_mae=rows[:, i][keep].mean() if keep.any() else None,
                maximum_abs_typed_rate_shift_hz=float(shift[..., phase, :, :].max())))
    return out


def summarize_same_event_dose(cases):
    baseline = [graph for case in cases for graph in case['models'][BASE]['graphs']]
    full, static, dynamic = [np.sum([graph[key] for graph in baseline], axis=0) for key in (
        'terminal_phase_jump_ns', 'archived_same_event_static_phase_jump_ns', 'archived_same_event_dynamic_phase_jump_ns')]
    assert np.all(full > 0)
    return dict(complete_run_matched_terminal_jump_ns=sum(graph['archived_same_event_total_terminal_jump_ns']
                                                          for graph in baseline),
                full_release_phase_jump_ns=full, static_phase_jump_ns=static, dynamic_phase_jump_ns=dynamic,
                static_to_full_by_phase=static / full, dynamic_to_full_by_phase=dynamic / full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path, provenance_path = run / 'manifest.json', run / 'execution_provenance.json'
    relay_manifest_path, resource_manifest_path = RELAY / 'manifest.json', RESOURCE / 'manifest.json'
    manifest, provenance, relay_manifest, resource_manifest = (
        read_json(path) for path in (manifest_path, provenance_path, relay_manifest_path, resource_manifest_path))
    assert manifest['status'] == relay_manifest['status'] == resource_manifest['status'] == 'complete'
    assert tuple(manifest['variant_names']) == ARMS
    assert (manifest['use_fraction'], manifest['recovery_s']) == (1. - RETAINED, TAU_S)
    assert set(manifest['treated_terminals']) == set(TERMINALS)
    assert all(manifest[key] == value for key, value in provenance.items())
    driver = ROOT / 'analysis/mechanistic_terminaldepression_experiment.py'
    engine = ROOT / 'analysis/mechanistic_terminaldepression_model.py'
    synapse = ROOT / 'analysis/mechanistic_terminaldepression_synapse.py'
    assert sha(driver) == manifest['script_sha256'] and sha(engine) == manifest['engine_sha256']
    assert sha(synapse) == manifest['synapse_sha256']
    inputs = {str(path): sha(path) for path in (manifest_path, provenance_path, relay_manifest_path, resource_manifest_path)}
    inputs.update(manifest['input_sha256'])
    for path, checksum in inputs.items():
        verify_path(path, checksum)

    cases, raw_inventory, checked_trace_masks, replays = [], {}, set(), []
    for name, digest in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / name, digest)
        case = read_json(path)
        if case['resource_replay'] is not None:
            replays.append(case['resource_replay'])
        result, inventory = audit_case(case, manifest, relay_manifest, resource_manifest, run, checked_trace_masks)
        assert not raw_inventory.keys() & inventory.keys()
        raw_inventory.update(inventory)
        inputs.update({str(path): digest, **{arm['raw_path']: arm['raw_sha256'] for arm in case['variants']}})
        cases.append(result)
        print(json.dumps(dict(status='terminaldepression_case_pass', pair=result['pair'], fold=result['fold'])), flush=True)

    assert raw_inventory == manifest['raw_output_sha256']
    assert len(replays) == manifest['verification_runs'] == 1
    assert replays == [manifest['exact_resource_replay']] and replays[0]['identical_fields'] >= 130
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    active_graphs = sum(sum(case['active_graphs']) for case in cases)
    physical = sum(arm['network_runs'] for case in cases for arm in case['models'].values())
    reused = len(cases) * 2 * len(ARMS) - physical
    assert active_graphs == 26 and (physical, reused) == (52, 76)
    assert physical == manifest['network_runs'] and reused == manifest['reused_network_runs']
    graph_rows = [graph for case in cases for arm in case['models'].values() for graph in arm['graphs']
                  if not arm['reused']]
    traces = sum(graph['trace_values_checked'] for graph in graph_rows)
    assert traces > 0 and len(checked_trace_masks) >= 4
    phases = summarize(cases)
    source_paths = (Path(__file__), driver, engine, synapse)
    output = dict(all_checks_passed=True, cases=cases, fits=len(cases), active_graphs=active_graphs,
                  physical_runs=physical, reused_graph_arms=reused, feature_names=FEATURES,
                  phase_windows_s=PHASES, summary=phases, same_archived_event_dose=summarize_same_event_dose(cases),
                  replayed_terminal_arrivals=sum(graph['arrived_terminal_events'] for graph in graph_rows),
                  trace_values_checked=traces, trace_masks=sorted(checked_trace_masks), exact_resource_replay=replays[0],
                  maximum_trial0_conductance_trace_residual_ns=max(
                      graph.get(f'max_{kind}_trace_error_ns', 0.) for graph in graph_rows for kind in ('exc', 'inh')),
                  input_sha256=inputs, source_sha256={str(path): sha(path) for path in source_paths},
                  scope=('Independent trial/source release recurrence, exact archived-event mean calibration, '
                         'all summed conductance arrivals, native timing counts and unchanged inputs. '
                         'Representative trial-zero excitatory and inhibitory conductance traces also replayed.'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(args.output)
    print(json.dumps({k: output[k] for k in ('all_checks_passed', 'fits', 'active_graphs', 'physical_runs',
                                             'replayed_terminal_arrivals', 'trace_values_checked')}), flush=True)


if __name__ == '__main__':
    main()
