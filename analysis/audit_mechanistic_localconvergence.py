"""Independently reconstruct local paired delays, raw arrivals and millisecond spike metrics."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, assert_equal_arrays, burst, edges, finalize_values,
    read_json, real_phase_density, sha, verify_path,
)
from audit_mechanistic_inputrecovery import synaptic_graph
from audit_mechanistic_recoveryvoltage import CLOCK
from audit_mechanistic_relayablation import ACTIVE, GRAPH_FIXED, HEADER_FIXED, raw_id, real_antecedent_density
from audit_mechanistic_terminaldepression import event_data, timing
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_localconvergence'
PARENT = RUN.with_name('mechanistic_resourcerecovery')
TERMINAL = RUN.with_name('mechanistic_terminaldepression')
OUTPUT = ROOT / 'results/mechanistic_localconvergence_audit/final_audit.json'
BASE, SPREAD, ALIGNED = ARMS = ('resource_recovery_e', 'local_arrival_spread', 'local_arrival_aligned')
NEW_CHANNELS = ('local_projector_early', 'local_projector_middle', 'local_projector_late')
NEW_DELAYS_S = (.001, .003, .005)
WEIGHT_NS = .6
TARGET_SEED = 43637
COMPARISON_BIN_S = .002
SYNCHRONY_WINDOWS = (*PHASES, (.05, .10))


def local_contacts(target, source, weight, delay, network):
    """Each unique hidden-to-readout contact is excitatory and lies within its assigned area."""
    area = network['area']
    readout, pools, inh = (network[key] for key in ('readout_indices', 'hidden_pool_indices', 'inhibitory'))
    assert len(target) == len(source) == len(weight) == len(delay) > 0
    assert all(vector.ndim == 1 for vector in (target, source, weight, delay))
    assert np.issubdtype(delay.dtype, np.integer) and np.all(delay > 0)
    assert np.issubdtype(source.dtype, np.integer) and np.issubdtype(target.dtype, np.integer)
    assert (source >= 0).all() and (source < len(area)).all() and (target >= 0).all() and (target < len(area)).all()
    assert np.all(np.isfinite(weight)) and np.all(weight > 0.)
    assert not inh[source].any() and not inh[target].any()
    assert np.isin(target, readout).all() and not np.isin(source, readout).any()
    assert len(np.unique(target * len(area) + source)) == len(target)
    for region in range(2):
        recipients = area[target] == region
        assert recipients.any() and np.isin(source[recipients], pools[region]).all()
    assert np.isin(area[target], [0, 1]).all()
    return dict(contacts=len(source), unique_targets=len(np.unique(target)),
                area_contacts=np.bincount(area[target], minlength=2).tolist(),
                source_counts=np.bincount(source, minlength=len(area)),
                incoming_weight_per_target_ns=np.bincount(target, weights=weight, minlength=len(area)))


def frozen_network(raw, reference, prefix, p, mode):
    """Test exact preservation of all old links/inputs and derive new edge geometry from seed."""
    marker = prefix + 'network_'
    inherited = {field.removeprefix(marker): reference[field] for field in reference.files if field.startswith(marker)}
    realized = {field.removeprefix(marker): raw[field] for field in raw.files if field.startswith(marker)}
    assert set(inherited) <= set(realized)
    tensors = ('weights_exc_ns', 'weights_inh_ns', *(field.removeprefix('network_') for field in ACTIVE))
    vectors = ('channel_names', 'channel_delays_s')
    appended_fields = {*tensors, *vectors}
    unchanged = set(inherited) - appended_fields
    assert_equal_arrays(realized, inherited, sorted(unchanged))
    n_inherited = len(inherited['channel_names'])
    n_units = len(inherited['area'])
    for key in appended_fields:
        np.testing.assert_array_equal(realized[key][:n_inherited], inherited[key], err_msg=key)
    assert n_inherited == 10
    np.testing.assert_array_equal(realized['channel_names'][n_inherited:], NEW_CHANNELS)
    np.testing.assert_array_equal(realized['channel_delays_s'][n_inherited:], NEW_DELAYS_S)
    gseed = int(inherited['graph_seed'])
    rng = np.random.default_rng(np.random.SeedSequence([gseed, TARGET_SEED]))
    expected_weights = np.zeros((len(NEW_CHANNELS), n_units, n_units))
    readout, area, inh, pools = (inherited[key] for key in ('readout_indices', 'area', 'inhibitory', 'hidden_pool_indices'))
    selected = []
    for region in range(2):
        candidate = readout[(area[readout] == region) & ~inh[readout]]
        targets = np.sort(rng.choice(candidate, size=(len(candidate) + 2) // 3, replace=False))
        selected.extend(targets)
        sources = pools[region][~inh[pools[region]]]
        assert len(sources) == len(NEW_CHANNELS)
        for target_index, target in enumerate(targets):
            for source_index, source in enumerate(sources):
                channel = 1 if mode == ALIGNED else ((target_index + source_index) % len(NEW_CHANNELS))
                expected_weights[channel, target, source] = WEIGHT_NS
    np.testing.assert_array_equal(raw[prefix + 'local_convergence_targets'], selected)
    for key in ('weights_exc_ns', 'active_weights_exc_ns'):
        np.testing.assert_array_equal(realized[key][n_inherited:], expected_weights, err_msg=key)
    for key in ('weights_inh_ns', 'active_weights_inh_ns'):
        np.testing.assert_array_equal(realized[key][n_inherited:], 0., err_msg=key)

    channel_idx, target, source = np.nonzero(expected_weights)
    weight = expected_weights[channel_idx, target, source]
    ticks = np.rint(np.asarray(NEW_DELAYS_S) / p.dt_s).astype(int)
    contact_count = local_contacts(target, source, weight, ticks[channel_idx], realized)
    assert np.all(np.bincount(target, minlength=n_units)[selected] == 3)
    contact_count.update(targets=selected, mean_input_delay_by_target_s=np.divide(
        np.bincount(target, weights=weight * ticks[channel_idx] * p.dt_s, minlength=n_units),
        contact_count['incoming_weight_per_target_ns'], out=np.zeros(n_units),
        where=contact_count['incoming_weight_per_target_ns'] > 0.))
    return inherited, dict(channel=channel_idx, target=target, source=source, weight=weight,
                           delay=ticks[channel_idx]), contact_count


def local_delivery(events, target, source, weight, delay, p, n_units, dense=False):
    """Each explicit edge receives every source spike once inside the simulation, at START."""
    step, trial, unit, n_steps = events
    per_edge_count = np.zeros(len(source), dtype=np.int64)
    delivered_by_target = np.zeros(n_units)
    by_phase_ns = np.zeros((len(PHASES), n_units))
    by_phase_count = np.zeros((len(PHASES), n_units), dtype=np.int64)
    on_trace = np.zeros((n_steps + 1, n_units)) if dense else None
    arrivals = []
    for index, (post, pre, magnitude, lag) in enumerate(zip(target, source, weight, delay, strict=True)):
        keep = (unit == pre) & (step + lag < n_steps)
        at, tr = step[keep] + lag, trial[keep]
        per_edge_count[index] = len(at)
        delivered_by_target[post] += len(at) * magnitude
        arrivals.append(np.column_stack((at, tr, np.full(len(at), post), np.full(len(at), pre))))
        for phase, (left, right) in enumerate(PHASES):
            lo, hi = edges(p.dt_s, (left - p.start_s, right - p.start_s))
            subtotal = np.count_nonzero((lo <= at) & (at < hi))
            by_phase_count[phase, post] += subtotal
            by_phase_ns[phase, post] += subtotal * magnitude
        if dense:
            np.add.at(on_trace[:, post], at[tr == 0], magnitude)
    coordinates = np.concatenate(arrivals)
    return dict(contacts_checked=int(per_edge_count.sum()), arrival_count_by_edge=per_edge_count,
                delivered_by_target_ns=delivered_by_target, phase_ns_by_target=by_phase_ns,
                phase_arrivals_by_target=by_phase_count, arrivals=coordinates, trial0_jumps=on_trace)


def coincidence_metrics(arrivals, readout_area, p):
    """Count true distinct-source arrivals on the same target and trial, up to 1 ms apart."""
    order = np.lexsort((arrivals[:, 0], arrivals[:, 1], arrivals[:, 2]))
    step, trial, target, source = arrivals[order].T
    same_train = (np.diff(trial) == 0) & (np.diff(target) == 0)
    gaps = np.diff(step)
    assert np.all(gaps[same_train] >= 0)
    step_limit = int(round(.001 / p.dt_s))
    distinct = same_train & (np.diff(source) != 0)
    totals = np.zeros((len(SYNCHRONY_WINDOWS), 2), dtype=np.int64)
    exact = np.zeros_like(totals)
    within = np.zeros_like(totals)
    for phase, (low, high) in enumerate(SYNCHRONY_WINDOWS):
        left, right = edges(p.dt_s, (low - p.start_s, high - p.start_s))
        in_window = (left <= step) & (step < right)
        adjacent = in_window[:-1] & in_window[1:] & distinct
        totals[phase] = np.bincount(readout_area[target[in_window]], minlength=2)
        exact[phase] = np.bincount(readout_area[target[:-1][adjacent & (gaps == 0)]], minlength=2)
        within[phase] = np.bincount(readout_area[target[:-1][adjacent & (gaps <= step_limit)]], minlength=2)
    assert np.all(exact <= within) and np.all(within <= totals)
    return dict(arrivals=totals, tied_distinct_source_neighbors=exact, close_distinct_source_neighbors=within)


def binned_coincidence(arrivals, contacts, area, p, n_trials):
    """Count all paired-source coincidences in fixed 2 ms target/trial bins.

    The within-trial comparison uses the exact number of each source's arrivals
    in the window and uniform independent arrival bins as its reference.
    """
    step, trial, target, source = arrivals.T
    bin_width = round(COMPARISON_BIN_S / p.dt_s)
    observed = np.zeros((len(SYNCHRONY_WINDOWS), 2), dtype=np.int64)
    uniform = np.zeros_like(observed, dtype=float)
    for phase, (low, high) in enumerate(SYNCHRONY_WINDOWS):
        left, right = edges(p.dt_s, (low - p.start_s, high - p.start_s))
        n_bins, remainder = divmod(right - left, bin_width)
        assert remainder == 0
        for recipient in np.unique(contacts['target']):
            actual = (left <= step) & (step < right) & (target == recipient)
            reached = (step[actual] - left) // bin_width
            tr, src = trial[actual], source[actual]
            source_order = np.unique(contacts['source'][contacts['target'] == recipient])
            index = np.searchsorted(source_order, src)
            assert len(source_order) == 3
            ids = n_bins * (len(source_order) * tr + index) + reached
            source_counts = np.bincount(ids, minlength=n_trials * len(source_order) * n_bins)
            source_counts = source_counts.reshape(n_trials, len(source_order), n_bins)
            source_totals = source_counts.sum(axis=2)
            region = area[recipient]
            for i, j in ((0, 1), (0, 2), (1, 2)):
                observed[phase, region] += np.sum(source_counts[:, i] * source_counts[:, j])
                uniform[phase, region] += np.sum(source_totals[:, i] * source_totals[:, j]) / n_bins
    return dict(paired_arrivals_in_same_2ms_bin=observed, uniform_bin_reference_pairs=uniform,
                excess_pairs_over_uniform_bins=observed - uniform)


def observed_conductance_trace(raw, prefix, network, events, local, p):
    """Direct linear filter replay of conductance actually integrated by the simulator."""
    step, trial, unit, n_steps = events
    samples = np.rint((raw[prefix + 'trace_times_s'] - p.start_s) / p.dt_s).astype(np.int64)
    np.testing.assert_array_equal(samples, np.r_[np.arange(0, n_steps, p.record_every_n), n_steps])
    exc, inh = [network[field.removeprefix('network_')] for field in ACTIVE]
    n_units = len(network['area'])
    jumps_exc = np.zeros((n_steps + 1, n_units)) if local is None else local.copy()
    jumps_inh = np.zeros_like(jumps_exc)
    delay_steps = np.rint(network['channel_delays_s'] / p.dt_s).astype(int)
    for channel, delay in enumerate(delay_steps):
        tr0 = (trial == 0) & (step + delay < n_steps)
        impulse = np.zeros_like(jumps_exc)
        np.add.at(impulse, (step[tr0] + delay, unit[tr0]), 1.)
        jumps_exc += impulse @ exc[channel].T
        jumps_inh += impulse @ inh[channel].T
    residual = 0.
    for kind, jumps, tau in (('exc', jumps_exc, p.exc_tau_s), ('inh', jumps_inh, p.inh_tau_s)):
        values = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], jumps, axis=0)[samples]
        saved = raw[prefix + f'g_{kind}_trace_ns']
        np.testing.assert_allclose(values, saved, rtol=1.1e-7, atol=2e-7)
        residual = max(residual, float(np.max(abs(values - saved))))
    return dict(conductance_trace_values_checked=2 * len(samples) * n_units,
                maximum_conductance_trace_error_ns=residual)


def inherited_delivery(raw, prefix, network, events, p):
    """Reconstruct the original fixed circuit's summed arrivals from new endogenous events."""
    step, _, unit, n_steps = events
    n = len(network['area'])
    delay_steps = np.rint(network['channel_delays_s'] / p.dt_s).astype(int)
    exc, inh = [network[field.removeprefix('network_')] for field in ACTIVE]
    dose = np.zeros((len(delay_steps), n))
    for channel in range(1, len(delay_steps)):
        at = step + delay_steps[channel]
        event_counts = np.bincount(unit[at < n_steps], minlength=n)
        dose[channel] = (exc[channel] + inh[channel]) @ event_counts
    stored = raw[prefix + 'delivered_conductance_ns'][:len(delay_steps)]
    np.testing.assert_allclose(stored, dose, rtol=2e-11, atol=2e-9)
    return float(np.max(abs(stored - dose)))


def new_delivery(raw, prefix, inherited, contacts, own_events, frozen_events, p, weights, include_trace):
    area = inherited['area']
    n = len(area)
    per_edge = [contacts[key] for key in ('target', 'source', 'weight', 'delay')]
    replay = local_delivery(own_events, *per_edge, p, n, dense=include_trace)
    frozen_spikes = local_delivery(frozen_events, *per_edge, p, n)
    exact_start_dose = np.zeros((len(NEW_CHANNELS), n))
    np.add.at(exact_start_dose, (contacts['channel'], contacts['target']),
              contacts['weight'] * replay['arrival_count_by_edge'])
    delivery = raw[prefix + 'delivered_conductance_ns']
    assert delivery.shape == (len(inherited['channel_names']) + len(NEW_CHANNELS), n)
    np.testing.assert_allclose(delivery[-len(NEW_CHANNELS):], exact_start_dose, rtol=2e-11, atol=2e-9)
    n_trials = len(weights)
    sources = contacts['source']
    targets = contacts['target']
    longest = int(round(max(NEW_DELAYS_S) / p.dt_s))
    steps, _, units, n_steps = frozen_events
    look_up = np.bincount(units[steps + longest < n_steps], minlength=n)
    fixed_arrival_counts = np.zeros(n, dtype=np.int64)
    np.add.at(fixed_arrival_counts, targets, look_up[sources])
    np.testing.assert_array_equal(contacts['weight'], WEIGHT_NS)
    sum_at_fixed_source_spikes = WEIGHT_NS * fixed_arrival_counts
    own_sync = binned_coincidence(replay['arrivals'], contacts, area, p, n_trials)
    frozen_sync = binned_coincidence(frozen_spikes['arrivals'], contacts, area, p, n_trials)
    checked = dict(arrivals_replayed=replay['contacts_checked'],
                   delivered_by_target_ns=replay['delivered_by_target_ns'],
                   phase_ns_by_target=replay['phase_ns_by_target'],
                   phase_arrivals_by_target=replay['phase_arrivals_by_target'],
                   same_frozen_spikes_dose_common_boundary_ns=sum_at_fixed_source_spikes,
                   same_frozen_spikes_dose_within_run_ns=frozen_spikes['delivered_by_target_ns'],
                   measured_synaptic_synchrony=own_sync | coincidence_metrics(replay['arrivals'], area, p),
                   same_frozen_spikes_synaptic_synchrony=frozen_sync | coincidence_metrics(frozen_spikes['arrivals'], area, p),
                   max_added_dose_residual_ns=float(np.max(abs(delivery[-len(NEW_CHANNELS):] - exact_start_dose))))
    if include_trace:
        checked.update(observed_conductance_trace(raw, prefix, inherited, own_events, replay['trial0_jumps'], p))
    return checked


def original_network(reference, prefix):
    marker = prefix + 'network_'
    return {name.removeprefix(marker): reference[name] for name in reference.files if name.startswith(marker)}


def native_scores(cases):
    truth = np.asarray([x['recorded_timing'] for x in cases])
    archived_antecedent = np.asarray([x['recorded_antecedent'] for x in cases])
    values = np.asarray([[[graph['regional_density'] for graph in case['model'][name]] for name in ARMS]
                         for case in cases])
    antecedent = np.asarray([[[graph['antecedent_density'] for graph in case['model'][name]] for name in ARMS]
                             for case in cases])
    rates = np.asarray([[[graph['class_rates_hz'] for graph in case['model'][name]] for name in ARMS]
                         for case in cases])
    error = abs(values - truth[:, None, None])
    context_error = abs(antecedent - archived_antecedent[:, None, None])
    summaries = {}
    for i, name in enumerate(ARMS):
        summaries[name] = dict(error_by_phase=error[:, i].mean(axis=(0, 1, 3)),
                               context_error_by_phase=context_error[:, i].mean(axis=(0, 1, 3)),
                               rate_by_area_class=rates[:, i].mean(axis=(0, 1)),
                               model_context_by_phase_and_area=antecedent[:, i].mean(axis=(0, 1)))
    comparisons = {}
    metric = FEATURES.index('2_to_2_2')
    for original, alternate in ((BASE, SPREAD), (BASE, ALIGNED), (SPREAD, ALIGNED)):
        i, j = ARMS.index(original), ARMS.index(alternate)
        rates_shift = abs(rates[:, i] - rates[:, j]).max(axis=(-2, -1))
        change_error = error[:, j, ..., metric] - error[:, i, ..., metric]
        matched = rates_shift <= 1. + 1e-10
        comparisons[f'{alternate}_vs_{original}'] = dict(
            change_by_phase=change_error.mean(axis=(0, 1, 3)),
            maximum_rate_shift_by_phase=rates_shift.max(axis=(0, 1)),
            phase_rate_matched_graphs=matched.sum(axis=(0, 1)),
            phase_rate_matched_change=[float(change_error[:, :, k][matched[:, :, k]].mean())
                                      if matched[:, :, k].any() else None for k in range(len(PHASES))])
    return dict(recording_context_by_phase_and_area=archived_antecedent.mean(axis=0),
                models=summaries, contrasts=comparisons)


def synchrony_summary(cases):
    result = {}
    for name in (SPREAD, ALIGNED):
        rows = [g for case in cases for g in case['model'][name]]
        output = {}
        for kind in ('measured_synaptic_synchrony', 'same_frozen_spikes_synaptic_synchrony'):
            counts = [row['local_replay'][kind] for row in rows]
            keys = tuple(counts[0])
            summary = {key: np.sum([record[key] for record in counts], axis=0) for key in keys}
            total = summary['arrivals']
            summary['arrivals_per_graph'] = total / len(rows)
            for key in ('paired_arrivals_in_same_2ms_bin', 'excess_pairs_over_uniform_bins',
                        'tied_distinct_source_neighbors', 'close_distinct_source_neighbors'):
                summary[f'{key}_per_thousand_arrivals'] = np.divide(1000 * summary[key], total,
                    out=np.zeros_like(total, dtype=float), where=total > 0)
            output[kind] = summary
        result[name] = output
    return result


def parent_case(case, name, root, manifest):
    path = verify_path(case[name + '_path'], case[name + '_sha256'])
    assert path.parent == root and manifest['case_files_sha256'][path.name] == case[name + '_sha256']
    result = read_json(path)
    assert (result['pair'], result['fold']) == (case['pair'], case['fold'])
    for field in ('parent_fit_path', 'parent_fit_sha256', 'source_path', 'source_sha256'):
        assert result[field] == case[field]
    return result


def audit_case(case, manifest, terminal_manifest, resource_manifest, run, dense):
    pair, fold = case['pair'], case['fold']
    source = parent_case(case, 'parent_terminal_case', TERMINAL, terminal_manifest)
    prior = parent_case(case, 'parent_resource_case', PARENT, resource_manifest)
    for field in ('resource_path', 'resource_sha256', 'parent_resource_case_path', 'parent_resource_case_sha256'):
        assert source[field] == case[field]
    resource_archive = verify_path(case['resource_path'], case['resource_sha256'])
    assert resource_manifest['raw_output_sha256'][str(resource_archive.relative_to(PARENT))] == case['resource_sha256']
    assert (case['resource_path'], case['resource_sha256']) == raw_id(case['variants'][0])
    assert raw_id(next(arm for arm in source['variants'] if arm['name'] == BASE)) == raw_id(case['variants'][0])
    assert raw_id(next(arm for arm in prior['variants'] if arm['name'] == BASE)) == raw_id(case['variants'][0])
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    assert case['variants'][0]['reused'] and case['variants'][0]['network_runs'] == 0
    assert case['provenance'] == dict(driver_sha256=manifest['script_sha256'], engine_sha256=manifest['engine_sha256'],
                                      resource_sha256=case['resource_sha256'],
                                      parent_terminal_case_sha256=case['parent_terminal_case_sha256'])
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    baseline = []
    inventory, models = {}, {}
    prefixes = ('outer_graph0_', 'outer_graph1_')
    with np.load(resource_archive, allow_pickle=False) as reference, np.load(fit_path, allow_pickle=False) as fit:
        assert (str(fit['pair']), int(fit['fold'])) == (pair, fold)
        assert_equal_arrays(reference, fit, ['sim_conditions', 'sim_groups', 'sim_weights', 'area', 'readout_indices'])
        recorded_timing, recorded_antecedent = real_phase_density(fit), real_antecedent_density(fit)
        p = Parameters(**json.loads(str(reference['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == CLOCK
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        profiles = [field for field in reference.files if field.startswith('input_profile_')]
        frozen_events = [event_data(reference, prefix, p, weights) for prefix in prefixes]
        for prefix, events in zip(prefixes, frozen_events, strict=True):
            graph = timing(reference, prefix, p, weights, events)
            network = original_network(reference, prefix)
            graph['maximum_inherited_dose_residual_ns'] = inherited_delivery(reference, prefix, network, events, p)
            baseline.append(graph)
        models[BASE] = baseline
        for arm in case['variants'][1:]:
            mode = arm['name']
            path = verify_path(*raw_id(arm))
            rel = str(path.relative_to(run))
            assert rel not in inventory and manifest['raw_output_sha256'][rel] == arm['raw_sha256']
            assert not arm['reused'] and arm['network_runs'] == len(prefixes)
            constants = dict(local_arrival_aligned=mode == ALIGNED, local_convergence_edge_weight_ns=WEIGHT_NS,
                             local_convergence_delays_s=list(NEW_DELAYS_S), local_convergence_seed_salt=TARGET_SEED)
            assert all(arm[field] == expected for field, expected in constants.items())
            inventory[rel] = arm['raw_sha256']
            graphs = []
            with np.load(path, allow_pickle=False) as raw:
                assert str(raw['variant_name']) == mode
                assert str(raw['source_sha256']) == manifest['script_sha256']
                assert str(raw['engine_sha256']) == manifest['engine_sha256']
                assert str(raw['parent_resource_archive_path']) == case['resource_path']
                assert str(raw['parent_resource_archive_sha256']) == case['resource_sha256']
                assert_equal_arrays(raw, reference, (*HEADER_FIXED, *profiles))
                for field, expected in constants.items():
                    np.testing.assert_array_equal(raw[field], expected)
                for index, prefix in enumerate(prefixes):
                    assert int(raw[prefix + 'simulation_seed']) == int(fit['test_seeds'][index])
                    assert int(raw[prefix + 'network_graph_seed']) == int(fit['test_graph_seeds'][index])
                    assert_equal_arrays(raw, reference, [prefix + field for field in GRAPH_FIXED])
                    inherited, contacts, geometry = frozen_network(raw, reference, prefix, p, mode)
                    assert geometry['targets'] == arm['targets_by_graph'][index]
                    events = event_data(raw, prefix, p, weights)
                    include_trace = dense and index == 0
                    replay = new_delivery(raw, prefix, inherited, contacts, events, frozen_events[index], p,
                                          weights, include_trace)
                    old_error = inherited_delivery(raw, prefix, inherited, events, p)
                    graph = timing(raw, prefix, p, weights, events)
                    graph.update(contacts=geometry, local_replay=replay, maximum_inherited_dose_residual_ns=old_error)
                    if include_trace:
                        gate = synaptic_graph(raw, raw, prefix, p, weights)
                        np.testing.assert_array_equal(gate['regional_density'], graph['regional_density'])
                        graph['independent_synaptic_gate'] = gate
                    graphs.append(graph)
            models[mode] = graphs
    for spread, aligned in zip(models[SPREAD], models[ALIGNED], strict=True):
        for field in ('source_counts', 'incoming_weight_per_target_ns'):
            np.testing.assert_array_equal(spread['contacts'][field], aligned['contacts'][field])
        np.testing.assert_allclose(spread['contacts']['mean_input_delay_by_target_s'],
                                   aligned['contacts']['mean_input_delay_by_target_s'], rtol=0., atol=1e-12)
        key = 'same_frozen_spikes_dose_common_boundary_ns'
        np.testing.assert_array_equal(spread['local_replay'][key], aligned['local_replay'][key])
    return dict(pair=pair, fold=fold, model=models, recorded_timing=recorded_timing,
                recorded_antecedent=recorded_antecedent), inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path, provenance_path = run / 'manifest.json', run / 'execution_provenance.json'
    terminal_path, resource_path = TERMINAL / 'manifest.json', PARENT / 'manifest.json'
    manifest, provenance, terminal, resource = map(read_json, (manifest_path, provenance_path, terminal_path, resource_path))
    assert manifest['status'] == terminal['status'] == resource['status'] == 'complete'
    assert tuple(manifest['variant_names']) == ARMS and all(manifest[key] == value for key, value in provenance.items())
    assert tuple(manifest['local_channels']) == NEW_CHANNELS and tuple(manifest['local_delays_s']) == NEW_DELAYS_S
    assert manifest['local_edge_weight_ns'] == WEIGHT_NS and manifest['local_target_seed_salt'] == TARGET_SEED
    driver = ROOT / 'analysis/mechanistic_localconvergence_experiment.py'
    engine = ROOT / 'analysis/mechanistic_localconvergence_model.py'
    assert sha(driver) == manifest['script_sha256'] and sha(engine) == manifest['engine_sha256']
    inputs = {str(p): sha(p) for p in (manifest_path, provenance_path, terminal_path, resource_path)}
    inputs.update(manifest['input_sha256'])
    for path, checksum in inputs.items():
        verify_path(path, checksum)
    cases, archives, replays = [], {}, []
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / name, checksum)
        case = read_json(path)
        if case['resource_replay'] is not None:
            replays.append(case['resource_replay'])
        checks, inventory = audit_case(case, manifest, terminal, resource, run, dense=case['fold'] == 0)
        assert not archives.keys() & inventory.keys()
        archives.update(inventory)
        cases.append(checks)
        inputs.update({str(path): checksum, **{arm['raw_path']: arm['raw_sha256'] for arm in case['variants']}})
        print(json.dumps(dict(status='localconvergence_case_pass', pair=checks['pair'], fold=checks['fold'])), flush=True)
    assert archives == manifest['raw_output_sha256']
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert len(replays) == manifest['verification_runs'] == 1 and replays[0]['identical_fields'] >= 130
    assert replays == [manifest['exact_resource_replay']]
    graphs = [graph for case in cases for mode in ARMS[1:] for graph in case['model'][mode]]
    assert len(graphs) == manifest['network_runs'] == 64 and manifest['reused_network_runs'] == 32
    checked_traces = [graph['local_replay'] for graph in graphs if 'independent_synaptic_gate' in graph]
    assert len(checked_traces) == 8
    source = Path(__file__).resolve()
    output = dict(all_checks_passed=True, cases=cases, fits=len(cases), paired_graphs=32,
                  physical_runs=len(graphs), reused_graph_arms=manifest['reused_network_runs'],
                  verification_runs=manifest['verification_runs'], exact_archived_resource_replay=replays[0],
                  arrivals_replayed=sum(g['local_replay']['arrivals_replayed'] for g in graphs),
                  conductance_trace_values_checked=sum(x['conductance_trace_values_checked'] for x in checked_traces),
                  maximum_conductance_trace_error_ns=max(x['maximum_conductance_trace_error_ns'] for x in checked_traces),
                  recovery_gates_replayed=sum(g.get('independent_synaptic_gate', {}).get('input_gates_checked', 0) for g in graphs),
                  phase_windows_s=PHASES, synchrony_windows_s=SYNCHRONY_WINDOWS, feature_names=FEATURES,
                  coincidence_bin_s=COMPARISON_BIN_S,
                  same_bin_definition=('Distinct-source pairs within each half-open 2 ms bin, same target/trial. '
                                       'Uniform reference uses that same trial/window counts by source, divided by bins. '
                                       'The archived spike replay directly isolates delay geometry at identical source times.'),
                  timing=native_scores(cases), synchrony=synchrony_summary(cases),
                  input_sha256=inputs, source_sha256={str(p): sha(p) for p in (source, driver, engine)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, default=finalize_values, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output)
    print(json.dumps({field: output[field] for field in ('all_checks_passed', 'physical_runs', 'arrivals_replayed',
                                                        'conductance_trace_values_checked', 'recovery_gates_replayed')}))


if __name__ == '__main__':
    main()
