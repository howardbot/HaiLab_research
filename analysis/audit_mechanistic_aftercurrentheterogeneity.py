"""Independently replay heterogeneous aftercurrent recruitment and gain application."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, assert_equal_arrays, burst, edges, finalize_values,
    read_json, real_phase_density, recording, sha, verify_path,
)
from audit_mechanistic_inputrecovery import synaptic_graph
from audit_mechanistic_recoveryvoltage import CLOCK
from audit_mechanistic_relayablation import HEADER_FIXED, graph_contract, raw_id, real_antecedent_density
from audit_mechanistic_resourcerecovery import private_drive_replay
from audit_mechanistic_terminaldepression import event_data, timing
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_aftercurrentheterogeneity'
PARENT = RUN.with_name('mechanistic_resourcerecovery')
LOCAL = RUN.with_name('mechanistic_localconvergence')
OUTPUT = ROOT / 'results/mechanistic_aftercurrentheterogeneity_audit/final_audit.json'
BASE, SHUFFLED, RANKED = ARMS = ('resource_recovery_e', 'aftercurrent_gain_shuffled', 'aftercurrent_gain_visual_rank')
GAIN_HIGH = 1.30
SHUFFLE_SALT = 89101
REFERENCE_WINDOWS = ((-.100, -.050), (.050, .100))
DRIVE_MIN = .9
DRIVE_FRACTION = .65
DRIVE_SCALE = .7
RETENTION = .30
STOCK_TAU_S = .020
FILTER_TAUS_S = np.array([.0018, .0038, .020])


def grouped_order(steps, serial):
    order = np.lexsort((steps, serial))
    rows = serial[order]
    first = np.flatnonzero(np.r_[True, np.diff(rows) != 0][:len(rows)])
    return order, first, np.r_[first, len(rows)]


def history_stock(steps, serial, n_cells, last_own_step, dt):
    """Evaluate depleted resource analytically only at logged aftercurrent step ends."""
    order, first, borders = grouped_order(steps, serial)
    sizes = np.diff(borders)
    resource = np.ones(len(steps))
    for lag in range(1, sizes.max(initial=0)):
        right = first[sizes > lag] + lag
        current, previous = order[right], order[right - 1]
        gap = (steps[current] - steps[previous]) * dt
        resource[current] = 1. - (1. - RETENTION * resource[previous]) * np.exp(-gap / STOCK_TAU_S)
    latest = np.ones(n_cells)
    last_trigger = order[borders[1:] - 1]
    ready_since = (last_own_step[serial[last_trigger]] - steps[last_trigger]) * dt
    assert np.all(ready_since >= 0.)
    latest[serial[last_trigger]] = 1. - (1. - RETENTION * resource[last_trigger]) * np.exp(-ready_since / STOCK_TAU_S)
    return resource, latest


def own_spike_history(events, targets, n_units, n_trials, dt):
    steps, trials, units, _ = events
    lookup = np.full(n_units, -1, dtype=np.int64)
    lookup[targets] = np.arange(len(targets))
    is_target = lookup[units] >= 0
    s, t, u = steps[is_target], trials[is_target], units[is_target]
    serial = t * len(targets) + lookup[u]
    order, first, borders = grouped_order(s, serial)
    initial_lag = int(edges(dt, .012))
    previous = np.r_[-initial_lag, s[order][:-1]][:len(order)]
    previous[first] = -initial_lag
    gap = np.empty(len(order), dtype=np.int64)
    gap[order] = s[order] - previous
    last = np.full(n_trials * len(targets), -initial_lag, dtype=np.int64)
    endpoints = order[borders[1:] - 1]
    last[serial[endpoints]] = s[endpoints]
    return dict(step=s, trial=t, unit=u, serial=serial, gap=gap, last=last, lookup=lookup)


def matched_triggers(raw, prefix, p, own, n_steps, replay_noise):
    """Bind each logged nonzero jump to an actual eligible observed-E spike."""
    def get(field):
        return raw[prefix + 'marginalburst_' + field]

    trigger = {field: get(field).astype(np.int64) for field in ('step', 'trial', 'unit')}
    step, trial, unit = trigger.values()
    assert np.all(own['lookup'][unit] >= 0)
    assert np.all(np.diff(step) >= 0)
    stride = n_steps + 1
    own_size = int((own['lookup'] >= 0).sum())
    trigger['serial'] = serial = trial * own_size + own['lookup'][unit]
    key = own['serial'] * stride + own['step']
    match = serial * stride + step
    sorted_key = np.argsort(key)
    index = np.searchsorted(key[sorted_key], match)
    assert len(np.unique(match)) == len(match) and np.all(index < len(key))
    sources = sorted_key[index]
    np.testing.assert_array_equal(key[sources], match)
    np.testing.assert_array_equal(own['gap'][sources], get('gap_steps'))
    logged_drive = get('drive')
    assert np.isfinite(logged_drive).all() and np.all(logged_drive >= DRIVE_MIN)
    if replay_noise:
        private = private_drive_replay(raw, prefix, p, own['step'], own['trial'], own['unit'])
        np.testing.assert_array_equal(np.flatnonzero(private >= DRIVE_MIN), sources)
        np.testing.assert_allclose(logged_drive, private[sources], rtol=0., atol=2e-12)
    return dict(**trigger, gap=own['gap'][sources], drive=logged_drive)


def waveform_peak_factor():
    rise, inward, _ = FILTER_TAUS_S
    at_peak = np.log(inward / rise) / (1. / rise - 1. / inward)
    return np.exp(-at_peak / inward) - np.exp(-at_peak / rise)


def verify_aftercurrent(raw, reference, prefix, p, events, gain_by_unit, replay_noise):
    """Replay source gate, resource scale, amplitude, passive states and stored end values."""
    def get(field):
        return raw[prefix + field]

    _, _, _, n_steps = events
    area, types, readout = (get('network_' + field) for field in ('area', 'inhibitory', 'readout_indices'))
    targets = get('marginalburst_units')
    n_trials, n_targets = int(get('n_trials')), len(targets)
    np.testing.assert_array_equal(targets, readout[~types[readout]])
    np.testing.assert_array_equal(gain_by_unit[~np.isin(np.arange(len(area)), targets)], 1.)
    assert (float(get('aftercurrent_resource_tau_s')), float(get('aftercurrent_resource_retained'))) == (STOCK_TAU_S, RETENTION)
    assert bool(get('aftercurrent_resource_enabled'))
    np.testing.assert_array_equal(get('marginalburst_peak_pa'), reference[prefix + 'marginalburst_peak_pa'])
    np.testing.assert_array_equal(get('marginalburst_outward_jump_ratio'), reference[prefix + 'marginalburst_outward_jump_ratio'])
    own = own_spike_history(events, targets, len(area), n_trials, p.dt_s)
    trigger = matched_triggers(raw, prefix, p, own, n_steps, replay_noise)
    assigned = gain_by_unit[trigger['unit']]
    stock, latest = history_stock(trigger['step'], trigger['serial'], n_trials * n_targets, own['last'], p.dt_s)
    np.testing.assert_allclose(get('aftercurrent_resource_before'), stock, rtol=0., atol=2e-13)
    np.testing.assert_allclose(get('aftercurrent_resource_latest_state').ravel(), latest, rtol=0., atol=2e-13)
    fraction = 1. - (1. - DRIVE_FRACTION) * np.exp(-(trigger['drive'] - DRIVE_MIN) / DRIVE_SCALE)
    ungained = fraction * stock * float(get('marginalburst_peak_pa')) / waveform_peak_factor()
    jump = ungained * assigned
    np.testing.assert_allclose(get('marginalburst_jump_pa'), jump, rtol=0., atol=6e-10)
    positions = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    np.testing.assert_array_equal(positions, np.r_[np.arange(0, n_steps, p.record_every_n), n_steps])
    sample, end = get('marginalburst_state_trace'), get('marginalburst_state_final')
    impulse = np.zeros((n_steps + 1, n_targets))
    tr0 = trigger['trial'] == 0
    impulse[trigger['step'][tr0], own['lookup'][trigger['unit'][tr0]]] = jump[tr0]
    residuals = []
    for i, kinetics in enumerate(FILTER_TAUS_S):
        time_factor = np.exp(-p.dt_s / kinetics)
        trajectory = lfilter([1.], [1., -time_factor], impulse, axis=0)[positions]
        np.testing.assert_allclose(sample[:, i], trajectory, rtol=0., atol=1.5e-9)
        residuals.append(float(np.max(abs(sample[:, i] - trajectory), initial=0.)))
        at_end = jump * np.exp(-(n_steps - trigger['step']) * p.dt_s / kinetics)
        summed = np.bincount(trigger['serial'], weights=at_end, minlength=n_trials * n_targets)
        np.testing.assert_allclose(end[i].ravel(), summed, rtol=0., atol=1.5e-9)
    tr0 = own['trial'] == 0
    first = np.full_like(impulse, -int(edges(p.dt_s, .012)))
    first[own['step'][tr0], own['lookup'][own['unit'][tr0]]] = own['step'][tr0]
    np.testing.assert_array_equal(sample[:, 3], np.maximum.accumulate(first, axis=0)[positions])
    np.testing.assert_array_equal(end[3].ravel(), own['last'])
    counts = dict(triggers_checked=len(jump), private_spikes_replayed=len(own['step']) if replay_noise else 0,
                  waveform_states_checked=int(sample.size + end.size),
                  max_waveform_trace_error_pa=max(residuals),
                  max_jump_error_pa=float(np.max(abs(jump - get('marginalburst_jump_pa')), initial=0.)))
    return trigger, ungained, counts


def contrast_from_archived_spikes(events, area, eligible, weights, p):
    step, trial, unit, _ = events
    phase_rates = []
    for left, right in REFERENCE_WINDOWS:
        lo, hi = edges(p.dt_s, (left - p.start_s, right - p.start_s))
        take = (lo <= step) & (step < hi) & eligible[unit]
        phase_rates.append(np.bincount(unit[take], weights=weights[trial[take]], minlength=len(area)) / (right - left))
    return phase_rates[1] - phase_rates[0]


def check_gain_assignment(raw, reference, prefix, p, stable_spikes, mode, weights):
    """Infer the fixed rank/shuffle map from frozen synthetic spikes and graph seed."""
    n = len(reference[prefix + 'network_area'])
    area, inh, readout = (reference[prefix + 'network_' + f] for f in ('area', 'inhibitory', 'readout_indices'))
    observed_e = np.isin(np.arange(n), readout) & ~inh
    contrast = contrast_from_archived_spikes(stable_spikes, area, observed_e, weights, p)
    np.testing.assert_allclose(raw[prefix + 'aftercurrent_gain_visual_contrast_hz'], contrast, rtol=0., atol=1e-12)
    np.testing.assert_array_equal(contrast[~observed_e], 0.)
    gain = np.ones(n)
    seed = int(reference[prefix + 'network_graph_seed'])
    shuffled = np.random.default_rng(np.random.SeedSequence([seed, SHUFFLE_SALT]))
    high, means, histograms = [], [], []
    for region in range(2):
        e = np.flatnonzero(observed_e & (area == region))
        if len(e) < 2:
            continue
        count = (len(e) + 2) // 3
        selected = (shuffled.choice(e, count, replace=False) if mode == SHUFFLED else
                    np.asarray(sorted(e, key=lambda unit: (-contrast[unit], unit))[:count]))
        gain[e] = 1. - .30 * count / (len(e) - count)
        gain[selected] = GAIN_HIGH
        means.append(gain[e].mean())
        histograms.append(np.sort(gain[e]))
        high.extend(sorted(selected))
    np.testing.assert_allclose(gain, raw[prefix + 'aftercurrent_gain_by_unit'], rtol=0., atol=1e-14)
    np.testing.assert_array_equal(np.sort(raw[prefix + 'aftercurrent_gain_high_units']), np.sort(high))
    np.testing.assert_allclose(means, 1., rtol=0., atol=2e-15)
    return gain, dict(high_units=high, area_means=means, histograms=histograms, contrast_hz=contrast)


def jump_profile(events, jump, area, dt, origin):
    """Sum pA launch amplitudes by phase; terms are a dose proxy, not integrated net charge."""
    step, unit = events['step'], events['unit']
    areas = area[unit]
    phases = []
    for left, right in PHASES:
        lo, hi = edges(dt, (left - origin, right - origin))
        take = (lo <= step) & (step < hi)
        phases.append(np.bincount(areas[take], weights=jump[take], minlength=2))
    return np.asarray(phases)


def chained_focal_density(step, trial, unit, weights, n_units, dt, origin):
    """Native 2.0–2.2 ms intervals preceded by <12 ms, scored by the anchor spike."""
    serial = trial * n_units + unit
    order = np.lexsort((step, serial))
    step, trial, unit, serial = (f[order] for f in (step, trial, unit, serial))
    same = np.diff(serial) == 0
    gaps = np.diff(step)
    lo, hi, prior = edges(dt, (.002, .0022, .012))
    begin, end, phase_end = edges(dt, (.05 - origin, .10 - origin, .25 - origin))
    eligible = (same[:-1] & same[1:] & (gaps[:-1] < prior) & (lo <= gaps[1:]) & (gaps[1:] < hi)
                & (begin <= step[1:-1]) & (step[1:-1] < end) & (step[2:] < phase_end))
    return np.bincount(unit[1:-1][eligible], weights=weights[trial[1:-1][eligible]], minlength=n_units) / .05


def recorded_focal(fit):
    weights = burst.first.weights(*(fit['real_' + key] for key in ('conditions', 'groups', 'weights')))
    sources = json.loads(str(fit['mat_sources_json']))
    area = fit['area']
    values = np.zeros(len(area))
    for region, name in enumerate(str(fit['pair']).split('/')):
        rows = recording(name, sources[name])
        units = np.flatnonzero(area == region)
        packed = []
        for trial, row in enumerate(fit['test_rows']):
            onset = rows['ev'][118][row]
            for unit, times in zip(units, rows['spikes'][row], strict=True):
                original = (times - onset) * 30_000.
                step = np.rint(original).astype(np.int64)
                np.testing.assert_allclose(original, step, atol=1e-4, rtol=0.)
                included = step[(step >= 0) & (step < 7500)]
                packed.append(np.column_stack((included, np.full(len(included), trial), np.full(len(included), unit))))
        step, trial, unit = np.concatenate(packed).T
        rates = chained_focal_density(step, trial, unit, weights, len(area), 1. / 30_000., 0.)
        values[units] = rates[units]
    return values


def summarize_candidates(cases):
    reports = {}
    for name in ARMS:
        summary = {}
        calculated = []
        for case in cases:
            for graph in case['model'][name]:
                width = len(case['observed_area'])
                for name_area in range(2):
                    area = np.array(case['observed_area']) == name_area
                    assert len(graph['focal_per_unit']) == width
                    calculated.append(dict(region=name_area, density=graph['focal_per_unit'][area].mean(),
                                           truth=case['real_focal_density'][area].mean(),
                                           jump=graph['jump_dose_pa'][:, name_area],
                                           same_events=graph['jump_dose_on_frozen_events_pa'][:, name_area]))
        for region in range(2):
            subset = [row for row in calculated if row['region'] == region]
            densities = np.asarray([row['density'] for row in subset])
            true = np.asarray([row['truth'] for row in subset])
            summary['CIP' if region == 0 else 'V3A'] = dict(mean_focal_density=densities.mean(),
                mean_recorded_focal_density=true.mean(), focal_mae=abs(densities - true).mean(),
                mean_realized_phase_jump_dose_pa=np.mean([row['jump'] for row in subset], axis=0),
                mean_same_frozen_events_phase_jump_dose_pa=np.mean([row['same_events'] for row in subset], axis=0))
        reports[name] = summary
    return reports


def parent_record(case, stem, location, manifest):
    path = verify_path(case[stem + '_path'], case[stem + '_sha256'])
    assert path.parent == location and manifest['case_files_sha256'][path.name] == case[stem + '_sha256']
    data = read_json(path)
    assert (data['pair'], data['fold']) == (case['pair'], case['fold'])
    for key in ('source_path', 'source_sha256', 'parent_fit_path', 'parent_fit_sha256'):
        assert data[key] == case[key]
    return data


def event_and_timing(raw, prefix, p, events, weights, observed_area):
    base = timing(raw, prefix, p, weights, events)
    step, trial, unit, _ = events
    readout = raw[prefix + 'network_readout_indices']
    assert len(readout) == len(observed_area)
    scores = chained_focal_density(step, trial, unit, weights, len(raw[prefix + 'network_area']), p.dt_s, p.start_s)
    base['focal_per_unit'] = scores[readout]
    return base


def audit_case(case, manifest, local_manifest, resource_manifest, run, representative):
    local = parent_record(case, 'parent_local_case', LOCAL, local_manifest)
    resource = parent_record(case, 'parent_resource_case', PARENT, resource_manifest)
    for key in ('resource_path', 'resource_sha256', 'parent_resource_case_path', 'parent_resource_case_sha256'):
        assert local[key] == case[key]
    archived = verify_path(case['resource_path'], case['resource_sha256'])
    assert resource_manifest['raw_output_sha256'][str(archived.relative_to(PARENT))] == case['resource_sha256']
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    assert case['provenance'] == dict(driver_sha256=manifest['script_sha256'], engine_sha256=manifest['engine_sha256'],
                                      resource_sha256=case['resource_sha256'],
                                      parent_local_case_sha256=case['parent_local_case_sha256'])
    base_arm = case['variants'][0]
    assert raw_id(base_arm) == (case['resource_path'], case['resource_sha256'])
    assert base_arm['reused'] and base_arm['network_runs'] == 0
    for row in (local, resource):
        assert raw_id(next(arm for arm in row['variants'] if arm['name'] == BASE)) == raw_id(base_arm)
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    staged = {}
    inventory = {}
    prefixes = ('outer_graph0_', 'outer_graph1_')
    with np.load(archived, allow_pickle=False) as reference, np.load(fit_path, allow_pickle=False) as fit:
        timing_real = real_phase_density(fit)
        prior_real = real_antecedent_density(fit)
        focal_real = recorded_focal(fit)
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        p = Parameters(**json.loads(str(reference['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == CLOCK
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        assert_equal_arrays(reference, fit, ['sim_conditions', 'sim_groups', 'sim_weights', 'area', 'readout_indices'])
        profiles = [name for name in reference.files if name.startswith('input_profile_')]
        observed_area = fit['area']
        reference_events = [event_data(reference, prefix, p, weights) for prefix in prefixes]
        archived_jumps = []
        for arm in case['variants']:
            name = arm['name']
            path = verify_path(*raw_id(arm))
            if name != BASE:
                rel = str(path.relative_to(run))
                assert rel not in inventory and manifest['raw_output_sha256'][rel] == arm['raw_sha256']
                inventory[rel] = arm['raw_sha256']
                assert not arm['reused'] and arm['network_runs'] == 2
                assert arm['aftercurrent_high_gain'] == GAIN_HIGH
            graphs = []
            with np.load(path, allow_pickle=False) as raw:
                assert str(raw['variant_name']) == name
                assert_equal_arrays(raw, reference, (*HEADER_FIXED, *profiles))
                if name != BASE:
                    assert str(raw['source_sha256']) == manifest['script_sha256']
                    assert str(raw['engine_sha256']) == manifest['engine_sha256']
                    assert str(raw['parent_resource_archive_path']) == case['resource_path']
                    assert str(raw['parent_resource_archive_sha256']) == case['resource_sha256']
                    assert float(raw['aftercurrent_high_gain']) == GAIN_HIGH
                    assert int(raw['aftercurrent_gain_seed_salt']) == SHUFFLE_SALT
                    np.testing.assert_array_equal(raw['aftercurrent_rank_windows_s'], REFERENCE_WINDOWS)
                for index, prefix in enumerate(prefixes):
                    graph_contract(raw, reference, prefix, p, ())
                    assert int(raw[prefix + 'simulation_seed']) == int(fit['test_seeds'][index])
                    assert int(raw[prefix + 'network_graph_seed']) == int(fit['test_graph_seeds'][index])
                    area = raw[prefix + 'network_area']
                    train = event_data(raw, prefix, p, weights)
                    if name == BASE:
                        gain, assignment = np.ones(len(area)), {}
                    else:
                        gain, assignment = check_gain_assignment(raw, reference, prefix, p,
                                                                 reference_events[index], name, weights)
                        assert assignment['high_units'] == arm['high_gain_units_by_graph'][index]
                    dense_check = representative and index == 0
                    trigger, base_jump, verified = verify_aftercurrent(raw, reference, prefix, p, train, gain, dense_check)
                    if name == BASE:
                        archived_jumps.append((trigger, base_jump))
                    control_trigger, control_jump = archived_jumps[index]
                    replay_profile = jump_profile(control_trigger, gain[control_trigger['unit']] * control_jump,
                                                  area, p.dt_s, p.start_s)
                    true_profile = jump_profile(trigger, gain[trigger['unit']] * base_jump, area, p.dt_s, p.start_s)
                    row = event_and_timing(raw, prefix, p, train, weights, observed_area)
                    row.update(gain_assignment=assignment, verified=verified, gain_by_unit=gain,
                               jump_dose_pa=true_profile, jump_dose_on_frozen_events_pa=replay_profile)
                    if dense_check and name != BASE:
                        gate = synaptic_graph(raw, reference, prefix, p, weights)
                        np.testing.assert_array_equal(gate['regional_density'], row['regional_density'])
                        row['synaptic_gate'] = gate
                    graphs.append(row)
            staged[name] = graphs
    for matched, ranked in zip(staged[SHUFFLED], staged[RANKED], strict=True):
        left, right = (row['gain_assignment'] for row in (matched, ranked))
        np.testing.assert_array_equal(left['contrast_hz'], right['contrast_hz'])
        for a, b in zip(left['histograms'], right['histograms'], strict=True):
            np.testing.assert_array_equal(a, b)
    return dict(pair=case['pair'], fold=case['fold'], observed_area=observed_area, real_timing=timing_real,
                real_antecedent=prior_real, real_focal_density=focal_real, model=staged), inventory


def timing_summary(cases):
    real = np.asarray([case['real_timing'] for case in cases])
    real_antecedent = np.asarray([case['real_antecedent'] for case in cases])
    reference_focal = np.asarray([[np.mean(row['real_focal_density'][row['observed_area'] == r])
                                   for r in range(2)] for row in cases])
    values = np.asarray([[[g['regional_density'] for g in row['model'][name]] for name in ARMS] for row in cases])
    antecedent = np.asarray([[[g['antecedent_density'] for g in row['model'][name]] for name in ARMS] for row in cases])
    rates = np.asarray([[[g['class_rates_hz'] for g in row['model'][name]] for name in ARMS] for row in cases])
    focal = np.asarray([[[[np.mean(g['focal_per_unit'][row['observed_area'] == r]) for r in range(2)]
                           for g in row['model'][name]] for name in ARMS] for row in cases])
    error = abs(values - real[:, None, None])
    error_antecedent = abs(antecedent - real_antecedent[:, None, None])
    focal_error = abs(focal - reference_focal[:, None, None])
    summaries = {}
    for i, name in enumerate(ARMS):
        summaries[name] = dict(error_by_phase=error[:, i].mean(axis=(0, 1, 3)),
                               context_error_by_phase=error_antecedent[:, i].mean(axis=(0, 1, 3)),
                               context_density_by_phase_and_area=antecedent[:, i].mean(axis=(0, 1)),
                               focal_density_by_area=focal[:, i].mean(axis=(0, 1)),
                               focal_mae_by_area=focal_error[:, i].mean(axis=(0, 1)))
    comparisons = {}
    for before, after in ((BASE, SHUFFLED), (BASE, RANKED), (SHUFFLED, RANKED)):
        i, j = ARMS.index(before), ARMS.index(after)
        shifts = abs(rates[:, i] - rates[:, j]).max(axis=(-2, -1))
        matches = shifts <= 1. + 1e-10
        target = FEATURES.index('2_to_2_2')
        maeshift = (error[:, j] - error[:, i])[..., target]
        comparisons[f'{after}_vs_{before}'] = dict(
            all_narrow_mae_shift=maeshift.mean(axis=(0, 1, 3)),
            rate_matched_graphs_by_phase=matches.sum(axis=(0, 1)),
            rate_matched_narrow_mae_shift=[maeshift[..., phase, :][matches[..., phase]].mean()
                                           if matches[..., phase].any() else None for phase in range(len(PHASES))],
            maximum_abs_ei_class_shift_hz=shifts.max(axis=(0, 1)))
    return dict(recording_focal_density_by_area=reference_focal.mean(axis=0), models=summaries,
                contrasts=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path, provenance_path = run / 'manifest.json', run / 'execution_provenance.json'
    local_path, source_path = LOCAL / 'manifest.json', PARENT / 'manifest.json'
    manifest, provenance, local, resource = map(read_json, (manifest_path, provenance_path, local_path, source_path))
    assert manifest['status'] == local['status'] == resource['status'] == 'complete'
    assert tuple(manifest['variant_names']) == ARMS and all(manifest[key] == value for key, value in provenance.items())
    assert manifest['high_gain'] == GAIN_HIGH and manifest['shuffle_seed_salt'] == SHUFFLE_SALT
    np.testing.assert_array_equal(manifest['rank_windows_s'], REFERENCE_WINDOWS)
    driver = ROOT / 'analysis/mechanistic_aftercurrentheterogeneity_experiment.py'
    engine = ROOT / 'analysis/mechanistic_aftercurrentheterogeneity_model.py'
    assert sha(driver) == manifest['script_sha256'] and sha(engine) == manifest['engine_sha256']
    inputs = {str(p): sha(p) for p in (manifest_path, provenance_path, local_path, source_path)}
    inputs.update(manifest['input_sha256'])
    for path, checksum in inputs.items():
        verify_path(path, checksum)

    cases, archives, replays = [], {}, []
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / name, checksum)
        case = read_json(path)
        if case['resource_replay'] is not None:
            replays.append(case['resource_replay'])
        result, inventory = audit_case(case, manifest, local, resource, run, case['fold'] == 0)
        assert not archives.keys() & inventory.keys()
        archives.update(inventory)
        inputs.update({str(path): checksum, **{arm['raw_path']: arm['raw_sha256'] for arm in case['variants']}})
        cases.append(result)
        print(json.dumps(dict(status='aftercurrentheterogeneity_case_pass', pair=result['pair'], fold=result['fold'])),
              flush=True)
    assert archives == manifest['raw_output_sha256']
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert len(replays) == manifest['verification_runs'] == 1 and replays[0]['identical_fields'] >= 130
    assert replays == [manifest['exact_resource_replay']]
    all_graphs = [g for case in cases for mode in ARMS for g in case['model'][mode]]
    new_graphs = [g for case in cases for mode in ARMS[1:] for g in case['model'][mode]]
    assert len(new_graphs) == manifest['network_runs'] == 64 and manifest['reused_network_runs'] == 32
    assert sum('synaptic_gate' in graph for graph in new_graphs) == 8
    source = Path(__file__).resolve()
    payload = dict(all_checks_passed=True, cases=cases, fits=len(cases), paired_graphs=32,
                   physical_runs=len(new_graphs), reused_graph_arms=manifest['reused_network_runs'],
                   verification_runs=manifest['verification_runs'], exact_unit_gain_resource_replay=replays[0],
                   aftercurrent_triggers_checked=sum(g['verified']['triggers_checked'] for g in new_graphs),
                   private_gate_eligibility_replayed_on=sum(g['verified']['private_spikes_replayed'] for g in all_graphs),
                   waveform_states_checked=sum(g['verified']['waveform_states_checked'] for g in new_graphs),
                   maximum_jump_error_pa=max(g['verified']['max_jump_error_pa'] for g in new_graphs),
                   maximum_state_trace_error_pa=max(g['verified']['max_waveform_trace_error_pa'] for g in new_graphs),
                   synaptic_gate_decisions_replayed=sum(g.get('synaptic_gate', {}).get('input_gates_checked', 0)
                                                        for g in new_graphs),
                   feature_names=FEATURES, phase_windows_s=PHASES, rank_windows_s=REFERENCE_WINDOWS,
                   timing=timing_summary(cases), focal_and_same_archived_event_dose=summarize_candidates(cases),
                   scope=('Independent intrinsic waveform, stock and launch-dose replay. Mean gain is fixed by area; '
                          'the sum of pA jump amplitudes is independently measured and cannot be presumed fixed. '
                          'The rank uses archived synthetic spikes only. Timing uses native whole-phase and focal counts.'),
                   input_sha256=inputs, source_sha256={str(p): sha(p) for p in (source, driver, engine)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(args.output)
    fields = ('all_checks_passed', 'physical_runs', 'aftercurrent_triggers_checked',
              'private_gate_eligibility_replayed_on', 'waveform_states_checked', 'synaptic_gate_decisions_replayed')
    print(json.dumps({field: payload[field] for field in fields}), flush=True)


if __name__ == '__main__':
    main()
