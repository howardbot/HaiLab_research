"""Audit coupled pulse histories, source resource availability, and native spike scores."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_clockrefine import ROOT, assert_equal_arrays, finalize_values, read_json, sha, verify_path
from audit_mechanistic_relayablation import ACTIVE, TERMINALS
from audit_mechanistic_terminaldepression import (
    BASE, DEPRESSION, STATIC, RETAINED, TAU_S, resource_before,
)
from mechanistic_lif import Parameters


PARENT = ROOT / 'results/simulation_network/mechanistic_terminaldepression'
RUN = ROOT / 'results/simulation_network/mechanistic_terminalpulse'
OUTPUT = ROOT / 'results/mechanistic_terminalpulse_audit/final_audit.json'
ARMS = (BASE, STATIC, DEPRESSION)
WIDTH_S = .040
FINAL_S = .240
RESPONSE_S = .120
SCHEDULES = {'blank': (), 'final': (FINAL_S,)}
COMPARISONS = {'final': 'blank'}
for label, gap in (('short', .080), ('long', .120)):
    one, two = (FINAL_S - gap,), (FINAL_S - 2. * gap, FINAL_S - gap)
    for length, onsets in (('one', one), ('two', two)):
        name = f'{label}_{length}_prior'
        SCHEDULES[name] = onsets
        SCHEDULES[name + '_final'] = (*onsets, FINAL_S)
        COMPARISONS[name + '_final'] = name


SPIKE_FIELDS = ('spike_step', 'spike_trial', 'spike_unit', 'spike_pre_reset_mv')
NOISE_FIELDS = ('clockrefine_noise_end_step', 'clockrefine_noise_end_private')


def ticks(time, p):
    time = np.asarray(time)
    steps = np.rint((time - p.start_s) / p.dt_s).astype(int)
    np.testing.assert_allclose(time, p.start_s + steps * p.dt_s, rtol=0., atol=2e-13)
    return steps


def canonical_schedule(onsets, arrivals, p):
    starts = ticks(np.asarray(arrivals)[:, None] + np.asarray(onsets), p)
    width = int(round(WIDTH_S / p.dt_s))
    return np.stack((starts, starts + width), axis=-1)


def verify_declared_input(saved, name, arrivals, p):
    """Test every START step overlaps exactly the declared half-open intervals."""
    intended = canonical_schedule(SCHEDULES[name], arrivals, p)
    times = p.start_s + np.arange(int(ticks(p.end_s, p)) + 1) * p.dt_s
    actual = np.zeros((len(times), 2), dtype=int)
    expected = np.zeros_like(actual)
    for area, (pulses, expected_bounds) in enumerate(zip(saved, intended, strict=True)):
        for onset, duration in pulses:
            assert duration > 0
            actual[:, area] += (onset <= times) & (times < onset + duration)
        for first, stop in expected_bounds:
            expected[first:stop, area] += 1
    np.testing.assert_array_equal(actual, expected, err_msg=name)
    return intended


def spike_data(raw, p, trials_count, units_count):
    """Verify integer clock, ordered unique coordinates and the absolute spike gate."""
    values = {key: raw[key] for key in SPIKE_FIELDS}
    step, trial, unit, voltage = values.values()
    assert len(step) == len(trial) == len(unit) == len(voltage)
    assert np.issubdtype(step.dtype, np.integer) and np.issubdtype(trial.dtype, np.integer)
    assert np.issubdtype(unit.dtype, np.integer)
    assert np.all((step > 0) & (step <= ticks(p.end_s, p))) and np.all(np.diff(step) >= 0)
    assert np.all((trial >= 0) & (trial < trials_count)) and np.all((unit >= 0) & (unit < units_count))
    assert np.isfinite(voltage).all() and np.all(voltage >= p.threshold_mv)
    cells = trial.astype(int) * units_count + unit
    by_cell = np.lexsort((step, cells))
    same_cell = np.diff(cells[by_cell]) == 0
    gaps = np.diff(step[by_cell])[same_cell]
    assert np.all(gaps >= int(np.ceil(p.refractory_s / p.dt_s - 1e-12)) + 1)
    return values


def exact_spike_prefix(left, right, onset):
    """A command changed at START k cannot affect a spike stamped END k."""
    before = left['spike_step'] <= onset
    ref_before = right['spike_step'] <= onset
    for key in SPIKE_FIELDS:
        np.testing.assert_array_equal(left[key][before], right[key][ref_before], err_msg=key)
    return int(before.sum())


def verify_prefixes(arms, arrival, p):
    earliest = min((times[0] for times in SCHEDULES.values() if times))
    checked = different = 0
    onset = int(ticks(FINAL_S + min(arrival), p))
    for history in arms.values():
        for name, pre in COMPARISONS.items():
            checked += exact_spike_prefix(history[name], history[pre], onset)
            left, right = history[name], history[pre]
            different += int(any(not np.array_equal(left[key], right[key]) for key in SPIKE_FIELDS[:3]))
        for name, times in SCHEDULES.items():
            if times:
                checked += exact_spike_prefix(history[name], history['blank'], int(ticks(times[0] + min(arrival), p)))
                truncated = tuple(t for t in times if t < times[-1])
                if truncated and name not in COMPARISONS:
                    prior = next((key for key, known in SCHEDULES.items() if known == truncated), None)
                    if prior is not None:
                        checked += exact_spike_prefix(history[name], history[prior], int(ticks(times[-1] + min(arrival), p)))
    return dict(prefix_spikes_checked=checked, final_addition_comparisons_with_spike_changes=different,
                earliest_changed_command_s=earliest)


def graph_arrays(parent, prefix):
    return {key.removeprefix(prefix + 'network_'): parent[key] for key in parent.files
            if key.startswith(prefix + 'network_')}


def archived_static_scale(parent, network, prefix, p):
    """Compute each presynaptic resource mean from the full 192-trial intact archive."""
    names = network['channel_names'].tolist()
    exc, inh = [network[field.removeprefix('network_')] for field in ACTIVE]
    scale = np.ones((len(names), len(network['area'])))
    step, trial, unit = (parent[prefix + field].astype(int) for field in SPIKE_FIELDS[:3])
    nsteps = int(ticks(p.end_s, p))
    for channel in [names.index(name) for name in TERMINALS]:
        assert not inh[channel].any()
        delay = round(network['channel_delays_s'][channel] / p.dt_s)
        arrivals = step + delay
        keep = (arrivals < nsteps) & exc[channel].any(axis=0)[unit]
        multiplier = resource_before(arrivals[keep], trial[keep], unit[keep], scale.shape[1], p.dt_s)
        n = np.bincount(unit[keep], minlength=scale.shape[1])
        total = np.bincount(unit[keep], weights=multiplier, minlength=scale.shape[1])
        np.divide(total, n, out=scale[channel], where=n > 0)
    return scale


def reconstitute_delivery(raw, spike, network, p, n_trials, mode, static_scale, arrival, dense=False):
    """Use raw presynaptic times to retally actually delivered inhibitory and E conductance."""
    step, trial, unit = (spike[key].astype(int) for key in SPIKE_FIELDS[:3])
    names = network['channel_names'].tolist()
    exc, inh = [network[field.removeprefix('network_')] for field in ACTIVE]
    n_steps, n_units = int(ticks(p.end_s, p)), len(network['area'])
    terminal = {names.index(name): region for name, (region, _) in TERMINALS.items()}
    dose = np.zeros((len(names), n_units))
    arrivals_count = np.zeros_like(dose, dtype=np.int64)
    scale_sum = np.zeros_like(dose)
    final_window_jump = np.zeros(2)
    final_window_full_release_jump = np.zeros(2)
    available = np.zeros(2)
    available_total = np.zeros(2)
    jumps = np.zeros((2, n_steps + 1, n_units)) if dense else None
    delays = np.rint(network['channel_delays_s'] / p.dt_s).astype(int)
    for channel, delay in enumerate(delays):
        active_sources = (exc[channel] + inh[channel]).any(axis=0)
        reached = step + delay
        keep = (reached < n_steps) & active_sources[unit]
        at, tr, un = reached[keep], trial[keep], unit[keep]
        multiplier = np.ones(len(at))
        if channel in terminal:
            region = terminal[channel]
            if mode == DEPRESSION:
                multiplier = resource_before(at, tr, un, n_units, p.dt_s)
            elif mode == STATIC:
                multiplier = static_scale[channel, un]
            arrivals_count[channel] = np.bincount(un, minlength=n_units)
            scale_sum[channel] = np.bincount(un, weights=multiplier, minlength=n_units)
            onset = int(ticks(FINAL_S + arrival[region], p))
            selected = (onset <= at) & (at < onset + round(RESPONSE_S / p.dt_s))
            outgoing = exc[channel].sum(axis=0)
            final_window_jump[region] += np.dot(outgoing[un[selected]], multiplier[selected])
            final_window_full_release_jump[region] += outgoing[un[selected]].sum()
            # Availability just before the final ON step, derived independently of later spikes.
            latest = np.full((n_trials, n_units), -1, dtype=int)
            before = at < onset
            np.maximum.at(latest, (tr[before], un[before]), at[before])
            state = np.ones((n_trials, n_units))
            if mode == DEPRESSION:
                prejump = before & (latest[tr, un] == at)
                recovered = 1. - (1. - RETAINED * multiplier[prejump]) * np.exp(
                    -(onset - at[prejump]) * p.dt_s / TAU_S)
                state[tr[prejump], un[prejump]] = recovered
            elif mode == STATIC:
                state[:] = static_scale[channel]
            available[region] += np.sum(state * outgoing)
            available_total[region] += n_trials * np.sum(outgoing)
        if channel:  # Native aggregate intentionally excludes the observed-local channel.
            total_source = np.bincount(un, weights=multiplier, minlength=n_units)
            dose[channel] = (exc[channel] + inh[channel]) @ total_source
        if dense:
            impulses = np.zeros_like(jumps[0])
            take = tr == 0
            np.add.at(impulses, (at[take], un[take]), multiplier[take])
            jumps[0] += impulses @ exc[channel].T
            jumps[1] += impulses @ inh[channel].T
    stored = raw['delivered_conductance_ns']
    np.testing.assert_allclose(stored, dose, rtol=2e-11, atol=2e-9)
    if mode != BASE:
        expected_scales = static_scale if mode == STATIC else np.ones_like(static_scale)
        np.testing.assert_allclose(raw['terminal_scale_by_channel_source'], expected_scales, rtol=0., atol=4e-12)
        np.testing.assert_array_equal(raw['terminal_arrival_count'], arrivals_count)
        np.testing.assert_allclose(raw['terminal_arrival_scale_sum'], scale_sum, rtol=2e-11, atol=2e-9)
    output = dict(terminal_arrivals=int(arrivals_count.sum()), total_terminal_jump_ns=dose[list(terminal)].sum(),
                  final_window_terminal_jump_ns=final_window_jump,
                  final_window_same_events_full_release_jump_ns=final_window_full_release_jump,
                  conductance_weighted_resource_before_final=np.divide(available, available_total,
                      out=np.full_like(available, -1.), where=available_total > 0),
                  maximum_delivery_residual_ns=float(np.max(abs(stored - dose))))
    if dense:
        samples = ticks(raw['trace_times_s'], p)
        np.testing.assert_array_equal(samples, np.r_[np.arange(0, n_steps, p.record_every_n), n_steps])
        maximum = 0.
        for code, signal, tau in zip(('exc', 'inh'), jumps, (p.exc_tau_s, p.inh_tau_s), strict=True):
            conductance = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], signal, axis=0)
            actual = raw[f'g_{code}_trace_ns']
            np.testing.assert_allclose(actual, conductance[samples], rtol=1e-7, atol=2e-7)
            maximum = max(maximum, float(np.max(abs(actual - conductance[samples]))))
        output.update(traces_checked=2 * len(samples) * n_units, maximum_trace_error_ns=maximum)
    return output


def native_response(spike, n_trials, area, arrival, readout, p, *, whole_sequence=False):
    """Count native within-cell events and unsigned first-spike latency distributions."""
    step, trial, unit = (spike[key].astype(int) for key in SPIKE_FIELDS[:3])
    regions, dt = len(arrival), p.dt_s
    length = round(RESPONSE_S / dt)
    bounds = np.asarray([0, 10, 20, 40, 60, 80, 100, 120])
    cutoff_ticks = np.rint(bounds / (1000 * dt)).astype(int)
    take = np.isin(unit, readout)
    step, trial, unit = step[take], trial[take], unit[take]
    cell = trial * len(area) + unit
    order = np.lexsort((step, cell))
    step, unit, cell = step[order], unit[order], cell[order]
    gap = np.diff(step)
    same = np.diff(cell) == 0
    windows = [(0, length), (0, length // 2), (length // 2, length)]
    if whole_sequence:
        windows.append((-round(FINAL_S / dt), length))
    score = np.zeros((regions, len(windows), 4))
    cdf = np.zeros((regions, len(bounds)))
    for region in range(regions):
        n_obs = (area[readout] == region).sum()
        denominator = n_trials * n_obs
        onset = int(ticks(FINAL_S + arrival[region], p))
        preceding = np.r_[False, same[:-1] & (gap[:-1] < round(.012 / dt))]
        for phase, (lo, hi) in enumerate(windows):
            inside = (onset + lo <= step) & (step < onset + hi) & (area[unit] == region)
            gap_inside = same & inside[:-1] & inside[1:]
            narrow = gap_inside & (round(.002 / dt) <= gap) & (gap < round(.0022 / dt))
            broad = gap_inside & (round(.002 / dt) <= gap) & (gap < round(.004 / dt))
            score[region, phase] = np.array([inside.sum(), narrow.sum(), broad.sum(),
                                              (narrow & preceding).sum()]) / denominator
        inside = (onset <= step) & (step < onset + length) & (area[unit] == region)
        registered = inside[:-1] & same & inside[1:]
        first = inside & ~np.r_[False, registered]
        cdf[region] = np.array([(first & (step < onset + cutoff)).sum() for cutoff in cutoff_ticks]) / denominator
    return dict(response_per_unit=score, first_spike_cdf=cdf)


def paired_scores(records):
    """Estimate signed extra response of the final pulse at matched calendar time."""
    def differences(records, field):
        return {target: records[target][field] - records[control][field]
                for target, control in COMPARISONS.items()}

    summary = {}
    for mode, runs in records.items():
        effects = differences(runs, 'response_per_unit')
        cdf_effects = differences(runs, 'first_spike_cdf')
        command = differences(runs, 'command_response_per_unit')
        summary[mode] = {name: dict(spike_and_gap_effect=value, first_spike_cdf_effect=cdf_effects[name],
                                   recovery_vs_isolated_spike_and_gap_effect=value - effects['final'],
                                   recovery_vs_isolated_first_spike_cdf_effect=cdf_effects[name] - cdf_effects['final'],
                                   command_aligned_spike_and_gap_effect=command[name],
                                   command_aligned_recovery_vs_isolated=command[name] - command['final'])
                         for name, value in effects.items()}
    return summary


def expected_selection(parent):
    """Frozen condition/group indexing from the source archive, independent of gains or spikes."""
    conditions, groups = parent['sim_conditions'], parent['sim_groups']
    keys = np.unique(conditions, axis=0)
    group_values = np.unique(groups)
    assert len(keys) == 96 and len(group_values) == 2
    rows = []
    for index, condition in enumerate(keys):
        same_condition = ((conditions == condition).all(axis=1) if conditions.ndim > 1 else conditions == condition)
        keep, = np.flatnonzero(same_condition & (groups == group_values[index % 2]))
        rows.append(int(keep))
    return rows


def ensure_parent_invariants(parent, prefix, network, p):
    area, readout, inh = (network[key] for key in ('area', 'readout_indices', 'inhibitory'))
    observed_area = area[readout]
    assert tuple(observed_area) == tuple(parent['area'])
    np.testing.assert_array_equal(readout, parent['readout_indices'])
    by_channel = network['channel_names'].tolist()
    sources, terminals = network['hidden_pool_indices'], list(TERMINALS)
    exc, inhibition = [network[field.removeprefix('network_')] for field in ACTIVE]
    for weights in (exc, inhibition):
        observed = weights[:, readout][:, :, readout]
        assert not np.any(observed[:, observed_area[:, None] != observed_area])
    for name in terminals:
        region, pool = TERMINALS[name]
        index = by_channel.index(name)
        target, source = np.nonzero(exc[index])
        assert not inhibition[index].any() and not inh[source].any()
        assert np.isin(target, readout[observed_area == region]).all() and np.isin(source, sources[pool]).all()
    np.testing.assert_allclose(network['channel_delays_s'],
                               np.rint(network['channel_delays_s'] / p.dt_s) * p.dt_s, rtol=0., atol=2e-13)
    assert int(parent[prefix + 'n_trials']) == len(parent['sim_groups']) == 192
    return bool(exc[[by_channel.index(name) for name in terminals]].any())


def untouched_paths(events, network):
    """Find cells unreachable from manipulated synaptic targets and prove their exact replay."""
    names = network['channel_names'].tolist()
    exc, inh = [network[field.removeprefix('network_')] for field in ACTIVE]
    terminal = [names.index(name) for name in TERMINALS]
    reachable = (exc[terminal] > 0).any(axis=(0, 2))
    adjacency = ((exc + inh) > 0).any(axis=0)
    for _ in range(len(reachable)):
        next_reachable = reachable | adjacency[:, reachable].any(axis=1)
        if np.array_equal(reachable, next_reachable):
            break
        reachable = next_reachable
    region = network['area']
    readout = network['readout_indices']
    checked = 0
    for treatment in (STATIC, DEPRESSION):
        for name, reference in events[BASE].items():
            other = events[treatment][name]
            take = ~reachable[reference['spike_unit']]
            select = ~reachable[other['spike_unit']]
            for field in SPIKE_FIELDS:
                np.testing.assert_array_equal(reference[field][take], other[field][select], err_msg=field)
            checked += int(take.sum())
    return dict(untouched_spikes_checked=checked,
                untouched_recorded_units=[int(((region[readout] == r) & ~reachable[readout]).sum()) for r in range(2)])


def parent_archive(task, parent_run):
    case_path = verify_path(task['source_case_path'], task['source_case_sha256'])
    assert case_path.parent == PARENT and parent_run['case_files_sha256'][case_path.name] == task['source_case_sha256']
    case = read_json(case_path)
    assert (case['pair'], case['fold']) == (task['pair'], task['fold']) and task['fold'] == 0
    assert task['parent_resource_path'] == case['resource_path']
    assert task['parent_resource_sha256'] == case['resource_sha256']
    arm_spec, = [arm for arm in case['variants'] if arm['name'] == task['arm']]
    assert task['parent_arm_path'] == arm_spec['raw_path'] and task['parent_arm_sha256'] == arm_spec['raw_sha256']
    variant = verify_path(task['parent_arm_path'], task['parent_arm_sha256'])
    return verify_path(task['parent_resource_path'], task['parent_resource_sha256']), variant


def compact_run(path, row, task, p, network, gains, scale, n_trials, run, raw_inventory, noise):
    name, mode = row['name'], task['arm']
    np.testing.assert_allclose(row['commands_s'], SCHEDULES[name], rtol=0., atol=1e-13)
    arrival = task['arrivals_s']
    bounds = verify_declared_input(row['pulses_by_area'], name, arrival, p)
    np.testing.assert_array_equal(row['expected_anchor_steps'], bounds[..., 0])
    key = str(path.relative_to(run))
    assert raw_inventory.get(key, row['raw_sha256']) == row['raw_sha256']
    raw_inventory[key] = row['raw_sha256']
    with np.load(path, allow_pickle=False) as raw:
        assert int(raw['n_trials']) == n_trials
        assert int(raw['simulation_seed']) == task['original_simulation_seed']
        np.testing.assert_array_equal(raw['condition_gains'], gains)
        result = spike_data(raw, p, n_trials, len(network['area']))
        if mode != BASE:
            assert bool(raw['terminal_depression_enabled']) == (mode == DEPRESSION)
        else:
            assert 'terminal_depression_enabled' not in raw
        for field in NOISE_FIELDS:
            value = raw[field]
            digest = sha256(value.tobytes()).hexdigest()
            assert digest == noise.setdefault(field, digest), f'Paired trace changed: {field}'
        delivery = reconstitute_delivery(raw, result, network, p, n_trials, mode, scale, arrival,
                                         dense=name in ('short_two_prior_final', 'long_two_prior_final'))
        response = native_response(result, n_trials, network['area'], arrival, network['readout_indices'], p)
        command = native_response(result, n_trials, network['area'], (0., 0.), network['readout_indices'], p,
                                  whole_sequence=True)
        response.update(command_response_per_unit=command['response_per_unit'])
    return result, dict(**delivery, **response)


def audit_graph(tasks, parent_run, run, raw_inventory):
    assert {row['arm'] for row in tasks} == set(ARMS) and len(tasks) == len(ARMS)
    base, = [row for row in tasks if row['arm'] == BASE]
    resource, _ = parent_archive(base, parent_run)
    prefix = f'outer_graph{base["graph"]}_'
    events, records, noise = {}, {}, {}
    with np.load(resource, allow_pickle=False) as parent:
        p = Parameters(**json.loads(str(parent['parameters_json'])))
        assert (p.start_s, p.end_s, p.dt_s, p.refractory_s) == (-1.25, .5, .0001, .0018)
        stimulus = np.asarray(json.loads(str(parent['pulses_by_area_json'])), dtype=float)
        assert stimulus.shape == (2, 1, 2)
        np.testing.assert_array_equal(stimulus[..., 1], 1.017)
        arrival = stimulus[:, 0, 0]
        np.testing.assert_array_equal(arrival, parent['arrival_s'])
        network = graph_arrays(parent, prefix)
        active = ensure_parent_invariants(parent, prefix, network, p)
        selected = expected_selection(parent)
        gains = parent[prefix + 'condition_gains'][selected]
        scale = archived_static_scale(parent, network, prefix, p)
        for task in tasks:
            for key in ('pair', 'fold', 'graph', 'source_case_path', 'source_case_sha256', 'parameters_json'):
                assert task[key] == base[key]
            assert json.loads(task['parameters_json']) == vars(p)
            np.testing.assert_array_equal(task['arrivals_s'], arrival)
            assert task['trial_rows'] == selected and len(selected) == task['n_trials'] == 96
            assert (task['dt_s'], task['start_s']) == (p.dt_s, p.start_s)
            assert task['original_simulation_seed'] == int(parent[prefix + 'simulation_seed'])
            assert task['graph_seed'] == int(network['graph_seed'])
            mode = task['arm']
            assert task['mode'] == {BASE: None, STATIC: 'static', DEPRESSION: 'depression'}[mode]
            source, variant = parent_archive(task, parent_run)
            assert source == resource
            with np.load(variant, allow_pickle=False) as inherited:
                frozen = [key for key in parent.files if key.startswith(prefix + 'network_')]
                assert_equal_arrays(inherited, parent, frozen + [prefix + 'condition_gains'])
                if mode == STATIC and active:
                    np.testing.assert_allclose(inherited[prefix + 'terminal_scale_by_channel_source'], scale,
                                               rtol=0., atol=4e-12)
            spikes, scores = {}, {}
            assert len(task['runs']) == len(SCHEDULES) and {row['name'] for row in task['runs']} == set(SCHEDULES)
            for row in task['runs']:
                path = verify_path(row['raw_path'], row['raw_sha256'])
                spikes[row['name']], scores[row['name']] = compact_run(
                    path, row, task, p, network, gains, scale, len(selected), run, raw_inventory, noise)
            events[mode], records[mode] = spikes, scores
    checks = verify_prefixes(events, arrival, p)
    assert checks['final_addition_comparisons_with_spike_changes'] == len(COMPARISONS) * len(ARMS)
    return dict(pair=base['pair'], graph=base['graph'], active=active, trial_rows=selected, noise_trace_sha256=noise,
                scores=records, effects=paired_scores(records), **checks, **untouched_paths(events, network))


def summarize(graphs):
    active = [row for row in graphs if row['active']]
    effects = {mode: {target: {k: np.mean([row['effects'][mode][target][k] for row in active], axis=0)
                               for k in active[0]['effects'][mode][target]}
                      for target in COMPARISONS}
               for mode in ARMS}
    recovery = {target: {k: effects[DEPRESSION][target][k] - effects[STATIC][target][k]
                         for k in effects[STATIC][target]}
                for target in COMPARISONS}
    delivered = {}
    for mode in ARMS:
        delivered[mode] = {}
        for name in SCHEDULES:
            slices = [row['scores'][mode][name] for row in active]
            availability = np.stack([row['conductance_weighted_resource_before_final'] for row in slices])
            supported = availability >= 0.
            medians = [float(np.median(availability[supported[:, r], r])) if supported[:, r].any() else None
                       for r in range(2)]
            jumps = np.stack([row['final_window_terminal_jump_ns'] for row in slices])
            delivered[mode][name] = dict(mean_final_window_terminal_jump_ns=jumps.mean(axis=0),
                                         median_supported_resource_before_final=medians,
                                         graphs_supporting_resource=supported.sum(axis=0))
    return dict(mean_active_graph_effects=effects, mean_dynamic_minus_static_active_graph_effects=recovery,
                sector_dose_and_resource=delivered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path = run / 'manifest.json'
    provenance_path = run / 'execution_provenance.json'
    parent_path = PARENT / 'manifest.json'
    manifest, provenance, parent_run = (read_json(path) for path in (manifest_path, provenance_path, parent_path))
    assert manifest['status'] == parent_run['status'] == 'complete'
    assert all(manifest[key] == value for key, value in provenance.items())
    assert tuple(manifest['variant_names']) == ARMS and (manifest['width_s'], manifest['final_s']) == (WIDTH_S, FINAL_S)
    assert set(manifest['schedules_s']) == set(SCHEDULES)
    for name, values in SCHEDULES.items():
        np.testing.assert_allclose(manifest['schedules_s'][name], values, rtol=0., atol=1e-13)
    assert manifest['windows_relative_final_s'] == [[0., .12], [0., .06], [.06, .12]]
    driver = ROOT / 'analysis/mechanistic_terminalpulse_experiment.py'
    assert sha(driver) == manifest['driver_sha256']
    inputs = {str(p): sha(p) for p in (manifest_path, provenance_path, parent_path)}
    inputs.update(manifest['input_sha256'])
    for path, checksum in inputs.items():
        verify_path(path, checksum)

    graph_tasks, raw_inventory = {}, {}
    for name, checksum in manifest['case_files_sha256'].items():
        path = verify_path(run / name, checksum)
        task = read_json(path)
        assert task['driver_sha256'] == manifest['driver_sha256']
        graph_tasks.setdefault((task['pair'], task['graph']), []).append(task)
        inputs[str(path)] = checksum
    assert len(graph_tasks) == manifest['paired_graphs'] == 8
    pairs = {key[0] for key in graph_tasks}
    assert len(pairs) == 4 and set(graph_tasks) == {(pair, graph) for pair in pairs for graph in range(2)}
    graphs = []
    for key, tasks in sorted(graph_tasks.items()):
        graph = audit_graph(tasks, parent_run, run, raw_inventory)
        graphs.append(graph)
        print(json.dumps(dict(status='terminalpulse_graph_pass', pair=key[0], graph=key[1])), flush=True)
    assert raw_inventory == manifest['raw_output_sha256']
    assert len(raw_inventory) == manifest['network_runs'] == 240 and manifest['paired_trials'] == 96
    measurements = [cell for row in graphs for arm in row['scores'].values() for cell in arm.values()]
    trace_count = sum(row.get('traces_checked', 0) for row in measurements)
    pops = set(NOISE_FIELDS)
    assert all(set(g['noise_trace_sha256']) == pops for g in graphs)
    output = dict(all_checks_passed=True, graph_count=len(graphs), graph_count_active=sum(g['active'] for g in graphs),
                  pair_count=len(pairs), network_runs=len(measurements), synthetic_trials_per_graph=manifest['paired_trials'],
                  prefix_spikes_checked=sum(g['prefix_spikes_checked'] for g in graphs),
                  unreachable_from_treatment_spikes_checked=sum(g['untouched_spikes_checked'] for g in graphs),
                  final_comparisons_checked=len(graphs) * len(ARMS) * len(COMPARISONS),
                  terminal_arrivals_checked=sum(row['terminal_arrivals'] for row in measurements),
                  conductance_trace_values_checked=trace_count,
                  maximum_delivery_residual_ns=max(row['maximum_delivery_residual_ns'] for row in measurements),
                  max_conductance_trace_error_ns=max(row.get('maximum_trace_error_ns', 0.) for row in measurements),
                  areas=['CIP', 'V3A'], arrival_windows_relative_s=manifest['windows_relative_final_s'],
                  command_windows_relative_s=[*manifest['windows_relative_final_s'], [-FINAL_S, RESPONSE_S]],
                  score_names=['spike', 'gap_2_to_2_2_ms', 'gap_2_to_4_ms', 'gap_2_to_2_2_ms_after_sub12_ms'],
                  first_cdf_ms=[0, 10, 20, 40, 60, 80, 100, 120], paired_baseline=COMPARISONS,
                  summary=summarize(graphs), graphs=graphs,
                  scope=('No measured multipulse response. Exact same-history prefix with a final-command omission; '
                         'independent arrived terminal-resource and delivered-conductance replay; compact raw events '
                         'recounted on integer ticks in separate command- and regional arrival-aligned clocks. '
                         'A first-spike CDF difference is a signed probability increment.'),
                  input_sha256=inputs | {str(run / name): checksum for name, checksum in raw_inventory.items()},
                  source_sha256={str(path): sha(path) for path in (Path(__file__), driver)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, default=finalize_values, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output)
    print(json.dumps({key: output[key] for key in ('all_checks_passed', 'network_runs', 'prefix_spikes_checked',
                                                  'terminal_arrivals_checked', 'conductance_trace_values_checked')}))


if __name__ == '__main__':
    main()
