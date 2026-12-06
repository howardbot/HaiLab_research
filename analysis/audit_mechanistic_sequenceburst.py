"""Recount same-cell PRE spike triplets and audit the sequence-burst comparison."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_coupledplateau import (
    MARGINS, PREFIXES, Parameters, balanced_weights, burst, close, csv_check, events,
    exact, incumbent_paths, journal_path, read_json, recording_profile, sha, stage_weights,
    verify_no_cross_edges,
)
from audit_mechanistic_interneuron import (
    BOUND_PA, SLOPE_FLOOR, TYPE_TOLERANCE_HZ, physical_type_report, raw_row_checks, subtype_rates,
)
from paired_area_followup import load


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/mechanistic_sequenceburst_audit'
EXPERIMENT = ROOT / 'results/simulation_network/mechanistic_sequenceburst'
PARENT = ROOT / 'results/simulation_network/mechanistic_phasicinterneuron'
ENGINE = ROOT / 'analysis/mechanistic_sequenceburst_model.py'
DRIVER = ROOT / 'analysis/mechanistic_sequenceburst_experiment.py'
STAGES = ('inner', 'train', 'outer')
MODES = ('inherited_control', 'phasicinterneuron_diagnostic', 'sequenceburst_candidate', 'effective_selected')
FEATURES = ('fast', 'slow', 'fast_then_slow', 'slow_then_fast', 'fast_then_fast',
            'slow_then_slow', 'fast_then_slow_isi_shuffle_expected')
PAIRS = (('CIP_1', 'V3A_3'), ('CIP_2', 'V3A_2'), ('CIP_3', 'V3A_1'), ('CIP_4', 'V3A_4'))
PRE_SECONDS = .25


def integer_edges(dt):
    """The first included integer tick at each of the four half-open edges."""
    return np.ceil(np.array([.002, .004, .005, .010]) / dt - 1e-10).astype(int)


def single_train_features(gaps, edges):
    fast = (edges[0] <= gaps) & (gaps < edges[1])
    slow = (edges[2] <= gaps) & (gaps < edges[3])
    nf, ns = int(fast.sum()), int(slow.sum())
    # In a uniform permutation, there are n-1 chances to observe an ordered
    # pair across different interval bands, each with P=nf*ns/(n*(n-1)).
    return (nf, ns, (fast[:-1] & slow[1:]).sum(), (slow[:-1] & fast[1:]).sum(),
            (fast[:-1] & fast[1:]).sum(), (slow[:-1] & slow[1:]).sum(),
            nf * ns / len(gaps) if len(gaps) else 0.)


@lru_cache(maxsize=8)
def recording_counts(name, digest):
    session = load(name)
    assert session['sha256'] == digest
    counts = np.zeros((len(session['spikes']), len(session['labels']), len(FEATURES)))
    edges = integer_edges(1 / 30_000)
    for t, (row, onset) in enumerate(zip(session['spikes'], session['ev'][118])):
        if np.isfinite(onset):
            for cell, spikes in enumerate(row):
                ticks = np.rint((spikes - onset) * 30_000).astype(np.int64)
                inside = (ticks >= -7500) & (ticks < 0)
                counts[t, cell] = single_train_features(np.diff(ticks[inside]), edges)
    return counts


def recording_sequence(fit, stage):
    prefix = 'real_' if stage == 'outer' else 'real_train_'
    rows = fit[{'inner': 'inner_val_rows', 'train': 'train_rows', 'outer': 'test_rows'}[stage]]
    select = np.isin(fit['train_rows'], rows) if stage == 'inner' else slice(None)
    weights = burst.first.weights(*(fit[prefix + key][select] for key in ('conditions', 'groups', 'weights')))
    paths = json.loads(str(fit['mat_sources_json']))
    unit_features = [np.einsum('t,tud->ud', weights, recording_counts(name, paths[name])[rows])
                     for name in str(fit['pair']).split('/')]
    rates = np.array([values.mean(0) / PRE_SECONDS for values in unit_features])
    return rates, np.concatenate(unit_features) / PRE_SECONDS


def sequence_rates(result, areas, params, weights):
    steps, trials, units = result
    nobs = len(areas)
    start, end = np.ceil((np.array([-PRE_SECONDS, 0.]) - params.start_s) / params.dt_s - 1e-10).astype(int)
    inside = (units < nobs) & (steps >= start) & (steps < end)
    order = np.lexsort((steps[inside], units[inside], trials[inside]))
    steps, trials, units = (values[inside][order] for values in result)
    serial = trials.astype(np.int64) * nobs + units
    same = serial[:-1] == serial[1:]
    same_triplet = same[:-1] & same[1:]
    gaps = np.diff(steps)
    edges = integer_edges(params.dt_s)
    fast = same & (edges[0] <= gaps) & (gaps < edges[1])
    slow = same & (edges[2] <= gaps) & (gaps < edges[3])
    match = (fast, slow, same_triplet & fast[:-1] & slow[1:], same_triplet & slow[:-1] & fast[1:],
             same_triplet & fast[:-1] & fast[1:], same_triplet & slow[:-1] & slow[1:])
    features = [np.bincount(units[:len(mask)][mask], weights=weights[trials[:len(mask)][mask]], minlength=nobs)
                for mask in match]
    nserial = nobs * len(weights)
    totals = np.bincount(serial[:-1][same], minlength=nserial)
    nf = np.bincount(serial[:-1][fast], minlength=nserial)
    ns = np.bincount(serial[:-1][slow], minlength=nserial)
    expected = np.divide(nf * ns, totals, out=np.zeros_like(totals, dtype=float), where=totals != 0)
    features.append(weights @ expected.reshape(len(weights), nobs))
    unit = np.column_stack(features) / PRE_SECONDS
    return np.array([unit[areas == region].mean(0) for region in range(2)]), unit


def assert_splits(current, old):
    for key in ('area', 'readout_indices', 'mat_sources_json', 'parameters_json', 'pulses_by_area_json',
                'train_rows', 'test_rows', 'inner_fit_rows', 'inner_val_rows', 'inner_fit_groups', 'inner_val_groups',
                'real_conditions', 'real_train_conditions', 'real_groups', 'real_train_groups', 'real_weights',
                'real_train_weights', 'sim_conditions', 'sim_train_conditions', 'inner_sim_conditions',
                'sim_groups', 'sim_train_groups', 'inner_sim_groups', 'sim_weights', 'sim_train_weights',
                'inner_sim_weights', 'inner_simulation_seeds'):
        exact(current[key], old[key], 'same existing data partition and exposure ' + key)
    train, test = map(lambda key: set(current[key]), ('train_rows', 'test_rows'))
    inner_fit, inner_val = map(lambda key: set(current[key]), ('inner_fit_rows', 'inner_val_rows'))
    assert inner_fit.isdisjoint(inner_val) and inner_fit | inner_val == train
    assert train.isdisjoint(test)
    assert set(current['inner_fit_groups']).isdisjoint(current['inner_val_groups'])
    assert set(current['real_groups']).isdisjoint(current['real_train_groups'])


def report_graph(z, stem, p, weights):
    area, inhibitory = z[stem + 'network_observed_area'], z[stem + 'network_inhibitory']
    result = events(z, stem)
    report = physical_type_report(result, area, inhibitory, p, weights)
    rates, unit = sequence_rates(result, area, p, weights)
    report['sequence'] = rates
    report['unit_sequence'] = unit
    report['class_sequence'] = np.array([[unit[(area == region) & (inhibitory[:len(area)] == is_i)].mean(0)
                                         for is_i in (False, True)] for region in range(2)])
    return report


def old_reports(path, stage, p, weights):
    with np.load(path, allow_pickle=False) as z:
        if 'sim_conditions' in z.files:
            close(balanced_weights(z), weights, 'comparator exposure weights')
        # The older selected-latency TRAIN archive stores trials only in its
        # graph records. Its exposure comes from the fingerprinted parent fit.
        stems = [f'{PREFIXES[stage]}{i}_' for i in range(2)]
        assert all(int(z[stem + 'n_trials']) == len(weights) for stem in stems)
        return [report_graph(z, stem, p, weights) for stem in stems]


def rate_probes(probes, history, target, initial, slopes):
    """Re-derive every correction and the final selection from raw INNER spike counts."""
    assert 1 <= len(probes) == len(history) <= 3
    offsets = initial.copy()
    previous = None
    keys = []
    for index, (probe, row) in enumerate(zip(probes, history)):
        actual = subtype_rates(probe['reports']).mean(0)
        delta = actual - target
        secant = np.full((2, 2), np.nan)
        if previous is not None:
            visited, measured = previous
            difference = offsets - visited
            secant = np.divide(actual - measured, difference, out=secant, where=abs(difference) >= 1.)
        reliable = np.isfinite(secant) & (secant >= SLOPE_FLOOR)
        slope = np.where(reliable, secant, slopes)
        proposal = np.clip(offsets - delta / slope, -BOUND_PA, BOUND_PA)
        worst = np.max(abs(delta) / TYPE_TOLERANCE_HZ)
        match = worst <= 1. + 1e-10
        keys.append((worst, np.linalg.norm(offsets - initial), index))
        assert index == row['probe_index'] == probe['setting']['probe_index']
        close(probe['setting']['dc_offsets_pa'], offsets, 'bounded INNER graph offsets')
        for key, expected in (('dc_offsets_pa', offsets), ('mean_pre_rates_hz_by_type', actual),
                              ('residual_hz', delta), ('slope_hz_per_pa', slope),
                              ('proposed_dc_offsets_pa', proposal), ('secant_hz_per_pa', secant)):
            close(np.asarray(row[key], dtype=float), expected, 'raw rate-only trajectory ' + key)
        exact(row['secant_reliable'], reliable, 'secant acceptance')
        assert bool(row['matched']) == match
        assert (match or index == 2 or np.array_equal(proposal, offsets)) == (index == len(probes) - 1)
        previous, offsets = (offsets.copy(), actual), proposal
    return min(keys)[-1]


def audit_physics(z, stem, result, p):
    """Replay all E aftercurrent gate decisions and reconstruct independent current traces."""
    def get(key):
        return z[stem + key]

    def sequence(key):
        return get('sequenceburst_' + key)

    nobs = len(get('network_observed_area'))
    targets = np.flatnonzero(~get('network_inhibitory')[:nobs])
    exact(targets, sequence('units'), 'aftercurrent restricted to observed E')
    nsteps = round((p.end_s - p.start_s) / p.dt_s)
    ntrials = int(get('n_trials'))
    clock = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    assert clock[0] == 0 and clock[-1] == nsteps
    step, trial, unit = result
    owned = np.isin(unit, targets)
    s, t, u = (v[owned] for v in result)
    e = np.searchsorted(targets, u)
    refractory = int(np.ceil(p.refractory_s / p.dt_s - 1e-12))
    sorted_e = np.lexsort((s, e, t))
    same = (np.diff(t[sorted_e]) == 0) & (np.diff(e[sorted_e]) == 0)
    assert np.all(np.diff(s[sorted_e])[same] >= refractory + 1)
    assert np.all(get('spike_pre_reset_mv')[owned] >= p.threshold_mv)
    tg, tr, ug = (sequence(key) for key in ('step', 'trial', 'unit'))
    first = tr == 0
    jumps = np.searchsorted(targets, ug)
    interval_tau, recovery_tau = .005, .035
    last_spike = np.full((ntrials, len(targets)), -np.inf)
    last_gate = last_spike.copy()
    replay_step, replay_trial, replay_unit, replay_recent = [], [], [], []
    starts = np.searchsorted(s, np.arange(1, nsteps + 2))
    for k, i, j in zip(np.arange(1, nsteps + 1), starts[:-1], starts[1:]):
        a, b = t[i:j], e[i:j]
        recent = np.exp(-(k - last_spike[a, b]) * p.dt_s / interval_tau)
        ready = -np.expm1(-(k - last_gate[a, b]) * p.dt_s / recovery_tau)
        accept = (recent >= .35) & (ready >= .55)
        last_spike[a, b] = k
        last_gate[a[accept], b[accept]] = k
        if accept.any():
            replay_step.extend(s[i:j][accept])
            replay_trial.extend(a[accept])
            replay_unit.extend(u[i:j][accept])
            replay_recent.extend(recent[accept])
    for observed, expected in ((tg, replay_step), (tr, replay_trial), (ug, replay_unit)):
        exact(observed, expected, 'complete independent own-spike gate replay')
    close(sequence('preceding_trace'), replay_recent, 'prior own-spike trace at each gate', atol=2e-12)

    exact(sequence('state_names'), ['rise_pa', 'decay_pa', 'outward_decay_pa', 'recent', 'ready'],
          'ordered state labels')
    state = sequence('state_trace')
    final = sequence('state_final')
    jump = float(sequence('jump_pa'))
    ratio = float(sequence('outward_jump_ratio'))
    assert jump == 1400. and 0. < ratio < 1.
    impulses = np.zeros((nsteps + 1, len(targets)))
    impulses[tg[first], jumps[first]] = jump
    taus = np.array([.0028, .009, .036])
    time_area = -p.dt_s / np.expm1(-p.dt_s / taus)
    close(ratio, (time_area[1] - time_area[0]) / (time_area[2] - time_area[0]),
          'discrete charge balance coefficient')
    for j, tau in enumerate(taus):
        x = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], impulses, axis=0)
        close(state[:, j], x[clock], 'own END aftercurrent recurrence', atol=1e-10)
        endpoint = np.zeros((ntrials, len(targets)))
        np.add.at(endpoint, (tr, jumps), jump * np.exp(-(nsteps - tg) * p.dt_s / tau))
        close(final[j], endpoint, 'all-trial endpoint from gate history', atol=1e-10)
    close(final[3], np.exp(-(nsteps - last_spike) * p.dt_s / interval_tau), 'recent endpoint', atol=2e-12)
    close(final[4], -np.expm1(-(nsteps - last_gate) * p.dt_s / recovery_tau), 'recovery endpoint', atol=2e-12)
    expected = (get('network_baseline_current_pa') + get('visual_current_trace_pa').astype(float)
                + p.noise_sd_pa * get('noise_trace') - get('adaptation_trace_pa').astype(float))
    expected += get('feedback_fast_trace_pa') - get('feedback_slow_trace_pa')
    expected[:, targets] += get('dendritic_axial_to_soma_trace_pa')
    expected[:, targets] += state[:, 1] - state[:, 0] - ratio * (state[:, 2] - state[:, 0])
    expected[:, get('phasicinterneuron_units')] += (get('phasicinterneuron_in_trace_pa')
                                                  - get('phasicinterneuron_out_trace_pa'))
    close(get('current_trace_pa')[:-1], expected[:-1], 'START integration current and E-only aftercurrent', atol=3e-4)
    if np.all(np.diff(clock) == 1):
        ge, gi = (get('g_' + kind + '_trace_ns')[:-1, targets].astype(float) for kind in ('exc', 'inh'))
        voltage = get('voltage_trace_mv')[:, targets].astype(float)
        conductance = p.leak_ns + ge + gi
        hold = (p.leak_ns * p.rest_mv + ge * p.exc_reversal_mv + gi * p.inh_reversal_mv
                + expected[:-1, targets]) / conductance
        next_voltage = hold + (voltage[:-1] - hold) * np.exp(-conductance * p.dt_s * 1000. / p.capacitance_pf)
        spiked = np.zeros_like(next_voltage, dtype=bool)
        spiked[s[t == 0] - 1, e[t == 0]] = True
        blocked = np.zeros_like(spiked)
        for k, j in zip(s[t == 0], e[t == 0]):
            blocked[k:k + refractory, j] = True
        exact(spiked, (next_voltage >= p.threshold_mv) & ~blocked, 'ordinary E threshold decisions')
        close(get('spike_pre_reset_mv')[owned][t == 0], next_voltage[spiked], 'true E crossing voltages', atol=2e-5)
        next_voltage[spiked | blocked] = p.reset_mv
        close(voltage[1:], next_voltage, 'E soma step including firing and refractory resets', atol=2e-5)
    return dict(e_spikes=int(owned.sum()), release_events=len(tg), jump_pa=jump)


def audit_raw(path, digest, stage, p, baselines, weights, real, engine_path, inspect_physics):
    path = Path(path)
    assert sha(path) == digest
    sidecar = read_json(journal_path(path))
    assert sidecar['output_sha256'] == digest
    assert sidecar['provenance']['engine_sha256'] == sha(engine_path)
    reports, details = [], []
    with np.load(path, allow_pickle=False) as z, np.load(baselines[1], allow_pickle=False) as original:
        setting = json.loads(str(z['setting_json']))
        assert str(z['stage']) == stage == sidecar['provenance']['stage']
        assert setting == sidecar['provenance']['setting']
        for label, prev in zip(('effective', 'phasic'), baselines):
            assert str(z[f'parent_{label}_stage_archive_path']) == str(prev)
            assert str(z[f'parent_{label}_stage_archive_sha256']) == sha(prev)
        assert float(z['feedback_jump_pa']) == float(original['feedback_jump_pa'])
        offsets = np.asarray(setting['dc_offsets_pa'])
        assert offsets.shape == (2, 2) and np.all(np.isfinite(offsets)) and np.all(abs(offsets) <= BOUND_PA)
        for key in ('sim_conditions', 'sim_groups', 'sim_weights', 'graph_seeds', 'simulation_seeds',
                    'rise_tau_s', 'pulses_by_area_json', 'area', 'readout_indices'):
            exact(z[key], original[key], 'paired archive input ' + key)
        close(balanced_weights(z), weights, 'paired exposure')
        area = z['area']
        observed = len(area)
        for graph in range(2):
            stem = f'{PREFIXES[stage]}{graph}_'
            inhibitory = z[stem + 'network_inhibitory']
            extra = np.zeros(len(inhibitory))
            extra[:observed] = offsets[area, inhibitory[:observed].astype(int)]
            close(z[stem + 'additional_dc_by_unit_pa'], extra, 'typed prescribed offsets only')
            fixed = original[stem + 'network_baseline_current_pa'] - original[stem + 'additional_dc_by_unit_pa']
            close(z[stem + 'network_baseline_current_pa'], fixed + extra, 'same base and typed offsets')
            for key in ('area', 'inhibitory', 'active_weights_exc_ns', 'active_weights_inh_ns', 'observed_area',
                        'readout_indices', 'graph_seed', 'channel_delays_s', 'visual_current_exc_pa', 'visual_current_inh_pa'):
                exact(z[stem + 'network_' + key], original[stem + 'network_' + key], 'paired circuit ' + key)
            verify_no_cross_edges(z, stem, area)
            for key in ('condition_gains', 'state_fraction', 'state_cross_fraction', 'state_tau_s',
                        'private_noise_trace', 'noise_trace'):
                exact(z[stem + key], original[stem + key], 'paired input realization ' + key)
            reports.append(report_graph(z, stem, p, weights))
            if inspect_physics:
                details.append(audit_physics(z, stem, events(z, stem), p))
        close(z['graph_observed_pre_rates_hz_by_type'], subtype_rates(reports), 'raw E/I rate')
        close(z['graph_pre_joint_coverage'], [r['joint_probability'] for r in reports], 'raw joint coverage')
        close(z['graph_pre_joint_density'], [r['joint_unit_density'] for r in reports], 'raw joint density')
        for key, (generated, recorded) in endpoint_arrays(reports, real).items():
            close(z['graph_' + key], generated, 'candidate raw ' + key)
            if recorded is not None:
                close(z['real_' + key], recorded, 'recording MAT ' + key)
        coarse = json.loads(str(z['direct_reference_json']))
    return dict(reports=reports, setting=setting, archive=str(path), physics=details, coarse=coarse)


def endpoint_arrays(reports, real):
    trajectory = np.array([r['sequence'] for r in reports])
    unit = np.array([r['unit_sequence'] for r in reports])
    real_region, real_unit = real
    return {
        'pre_sequence_density': (unit[..., 2], real_unit[:, 2]),
        'pre_sequence_band_density': (unit[..., :2], real_unit[:, :2]),
        'pre_sequence_area_density': (trajectory[..., 2], real_region[:, 2]),
        'pre_sequence_area_band_density': (trajectory[..., :2], real_region[:, :2]),
        'pre_sequence_mae': (abs(trajectory[..., 2] - real_region[:, 2]).mean(axis=1), None),
        'pre_sequence_band_mae': (abs(trajectory[..., :2] - real_region[:, :2]).mean(axis=1), None),
    }


def check_eligibility(rows, reports, true, coarse, real, joint_margin):
    control, previous_exact, candidate = rows
    type_actual = [subtype_rates(draws) for draws in reports]
    for i, (row, draw) in enumerate(zip(rows, reports, strict=True)):
        raw_row_checks(row, draw, true, coarse)
        raw = endpoint_arrays(draw, real)
        for key, (predicted, recorded) in raw.items():
            if key.endswith('_mae'):
                close(row[key], predicted.mean(0), 'independent rate of interval error ' + key)
            elif '_area_' in key:
                close(row['graph_' + key], predicted, 'independent area metric ' + key)
                close(row['real_' + key], recorded, 'independent real area metric ' + key)
        official = (type_actual[i] - type_actual[0]).mean(0)
        against_exact = type_actual[i] - type_actual[1]
        close(row['type_pre_rate_residual_hz'], official, 'official typed-rate gate residual')
        close(row['graph_exact_phasic_type_pre_rate_residual_hz'], against_exact, 'paired phasic rate residual')
        assert bool(row['type_rate_matched']) == bool(np.all(abs(official) <= TYPE_TOLERANCE_HZ + 1e-10))
        assert bool(row['exact_phasic_type_rate_matched']) == bool(
            np.all(abs(against_exact.mean(0)) <= TYPE_TOLERANCE_HZ + 1e-10))
    within = dict(MARGINS, pre_dual_mae=.005, pre_fine_mae=.005,
                  pre_band25_mae=.01, pre_isi10_mae=.01, pre_joint_mae=joint_margin)
    mandatory = ('relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass', 'dependency_valid',
                 'shape_valid', 'direct_timing_valid', 'pre_dual_valid', 'pre_fine_valid', 'pre_joint_valid')
    for row in rows:
        gates = [row['type_rate_matched'], row['exact_phasic_type_rate_matched'],
                 all(row[key] for key in mandatory),
                 row['pre_sequence_mae'] < control['pre_sequence_mae'] - 1e-10,
                 row['pre_sequence_mae'] < previous_exact['pre_sequence_mae'] - 1e-10,
                 all(row[key] <= control[key] + delta + 1e-10 for key, delta in within.items())]
        assert bool(row['eligible']) == all(gates), ('inconsistent INNER or TRAIN guard', gates, row)
    return bool(candidate['eligible'])


def audit_case(path, digest, inventory, parents, engine_path, inspect_physics):
    assert sha(path) == digest
    sidecar = read_json(journal_path(path))
    assert sidecar['output_sha256'] == digest
    assert sidecar['provenance']['engine_sha256'] == sha(engine_path)
    with np.load(path, allow_pickle=False) as fit:
        pair, fold = str(fit['pair']), int(fit['fold'])
        parent = Path(str(fit['parent_phasicinterneuron_fit_path']))
        assert parent.name == path.name
        assert sha(parent) == parents['output_fit_sha256'][parent.name] == str(fit['parent_phasicinterneuron_fit_sha256'])
        with np.load(parent, allow_pickle=False) as older:
            assert_splits(fit, older)
            sources = {stage: incumbent_paths(older, stage) for stage in STAGES}
            initial = older['phasicinterneuron_dc_offsets_pa']
            trajectory = json.loads(str(older['matching_trajectory_json']))
            slopes = trajectory['history'][trajectory['selected_probe_index']]['slope_hz_per_pa']
        p = Parameters(**json.loads(str(fit['parameters_json'])))
        exact(fit['variant_names'], MODES, 'fixed experiment arms')
        close(fit['matching_initial_dc_offsets_pa'], initial, 'prior selected phasic offsets')
        close(fit['matching_initial_control_slope_hz_per_pa'], slopes, 'prior selected phasic slopes')
        assert float(fit['pre_joint_margin']) == .005
        sequence = {stage: recording_sequence(fit, stage) for stage in STAGES}
        weights = {stage: stage_weights(fit, stage) for stage in STAGES}
        draws = {stage: [old_reports(src, stage, p, weights[stage]) for src in paths]
                 for stage, (paths, _) in sources.items()}
        raw_paths = list(map(str, fit['inner_archive_paths']))
        exact(fit['inner_archive_sha256'], [inventory[src] for src in raw_paths], 'INNER candidate archive inventory')
        exact(fit['inner_comparator_archive_paths'], list(map(str, sources['inner'][0])), 'unmodified INNER controls')
        exact(fit['inner_comparator_archive_sha256'], sources['inner'][1], 'unmodified INNER control digests')
        probes = [audit_raw(src, inventory[src], 'inner', p, sources['inner'][0], weights['inner'],
                            sequence['inner'], engine_path, False) for src in raw_paths]
        target = subtype_rates(draws['inner'][1]).mean(0)
        close(target, fit['matching_control_target_pre_rates_hz_by_type'], 'rate target exclusively from exact INNER control')
        history = json.loads(str(fit['matching_trajectory_json']))
        idx = rate_probes(probes, history['history'], target, initial, slopes)
        assert idx == int(history['selected_probe_index'])
        assert probes[idx]['archive'] == history['selected']['archive_path']
        dc = probes[idx]['setting']['dc_offsets_pa']
        exact(fit['sequenceburst_dc_offsets_pa'], dc, 'frozen final selected offset')
        draws['inner'].append(probes[idx]['reports'])
        inner_ok = check_eligibility(json.loads(str(fit['inner_statistics_json'])), draws['inner'],
                                     recording_profile(fit, 'inner'), probes[idx]['coarse'], sequence['inner'], .005)

        phys = []
        promoted = bool(fit['promotion_pass'])
        expected_selected = 2 if promoted else 0
        for stage in ('train', 'outer'):
            scope = 'training' if stage == 'train' else 'outer'
            names = fit[('train_' if stage == 'train' else '') + 'archive_paths']
            hashes = fit[('train_' if stage == 'train' else '') + 'archive_sha256']
            exact(names[:2], list(map(str, sources[stage][0])), 'no regenerated comparator ' + stage)
            exact(hashes[:2], sources[stage][1], 'paired archived control hashes ' + stage)
            src = str(names[2])
            raw_paths.append(src)
            assert inventory[src] == str(hashes[2])
            fresh = audit_raw(src, inventory[src], stage, p, sources[stage][0], weights[stage],
                              sequence[stage], engine_path, inspect_physics and stage == 'outer')
            phys.extend(fresh['physics'])
            exact(fresh['setting']['dc_offsets_pa'], dc, 'no refitting on TRAIN or OUTER')
            assert names[-1] == names[expected_selected] == str(fit[f'effective_{stage}_archive_path'])
            assert hashes[-1] == hashes[expected_selected] == str(fit[f'effective_{stage}_archive_sha256'])
            draws[stage].append(fresh['reports'])
            if stage == 'train':
                train_ok = check_eligibility(json.loads(str(fit['final_training_statistics_json'])), draws[stage],
                                             recording_profile(fit, stage), fresh['coarse'], sequence[stage], .005)
            draws[stage].append(draws[stage][expected_selected])
            all_profiles = [endpoint_arrays(arm, sequence[stage]) for arm in draws[stage]]
            for key in all_profiles[0]:
                close(fit[f'all_{scope}_{key}'], [arm[key][0] for arm in all_profiles], 'used arm metric ' + key)
                if all_profiles[0][key][1] is not None:
                    close(fit[f'real_{scope}_{key}'], all_profiles[0][key][1], 'original MAT score ' + key)
        assert inner_ok == bool(fit['inner_sequenceburst_eligible'])
        assert train_ok == bool(fit['train_sequenceburst_eligible'])
        assert promoted == (inner_ok and train_ok)
        assert set(raw_paths) == set(sidecar['archive_sha256'])
        assert all(inventory[src] == digest for src, digest in sidecar['archive_sha256'].items())
        outer = [endpoint_arrays(draw, sequence['outer']) for draw in draws['outer']]
        for i, arm in enumerate(outer):
            for j, row in enumerate(sidecar['result']['outer'][2*i:2*i+2]):
                assert row['model'] == MODES[i] and bool(row['promotion_pass']) == promoted
                close(row['pre_sequence_mae'], arm['pre_sequence_mae'][0][j], 'public held-out sequence error')
                close(row['observed_pre_rates_hz_by_type'], subtype_rates(draws['outer'][i])[j], 'public typed rate')
    return dict(pair=pair, fold=fold, promoted=promoted, inner_eligible=inner_ok, train_eligible=train_ok,
                representative_physics=phys, measured_sequence=sequence['outer'][0].tolist(),
                sequence_by_model={label: [r['sequence'].tolist() for r in arm]
                                   for label, arm in zip(MODES, draws['outer'])},
                sequence_mae_by_model={label: entry['pre_sequence_mae'][0].tolist()
                                       for label, entry in zip(MODES, outer)},
                types_by_model={label: subtype_rates(arm).tolist() for label, arm in zip(MODES, draws['outer'])}), raw_paths, sidecar['result']


def summarize(cases):
    rates = {branch: np.array([case['types_by_model'][branch] for case in cases]) for branch in MODES}
    data = {branch: np.array([case['sequence_by_model'][branch] for case in cases]) for branch in MODES}
    target = np.array([case['measured_sequence'] for case in cases])
    target = np.broadcast_to(target[:, None], next(iter(data.values())).shape)
    data = {'recording': target, **data}
    typed_delta = {key: abs(rates[MODES[2]] - rates[key]) for key in MODES[:2]}
    match = {key: (delta <= TYPE_TOLERANCE_HZ + 1e-10).all((2, 3)) for key, delta in typed_delta.items()}
    subsets = dict(all_graphs=np.ones_like(match[MODES[0]]), exact_phasic_rate_matched=match[MODES[1]],
                   both_controls_rate_matched=match[MODES[0]] & match[MODES[1]])
    return {
        'typed_rate_diagnostics': {key: dict(maximum_delta_hz=float(delta.max()),
                                           graphs_matched=int(match[key].sum())) for key, delta in typed_delta.items()},
        'subsets': {name: dict(graphs=int(mask.sum()), by_model={
            arm: dict(average_by_area_and_feature=value[mask].mean(0).tolist(),
                      sequence_density_mae=float(abs(value[mask, :, 2] - target[mask, :, 2]).mean()),
                      sequence_minus_shuffle_per_area=(value[mask, :, 2] - value[mask, :, -1]).mean(0).tolist())
            for arm, value in data.items()}) if mask.any() else dict(graphs=0, by_model={})
            for name, mask in subsets.items()},
    }


def audit_fixed_dc(parent_manifest):
    """Confirm paired mechanism toggles at identical DC without relying on scoring arrays."""
    folder = EXPERIMENT / 'fixed_dc'
    summary = folder / 'summary.json'
    fixed = read_json(summary)
    assert fixed['status'] == 'complete'
    sources = {Path(name): digest for name, digest in fixed['input_sha256'].items()}
    assert all(sha(path) == digest for path, digest in sources.items())
    inputs = {str(summary): sha(summary)}
    branches = ('off', 'on')
    all_profiles = {branch: [] for branch in branches}
    hits = 0
    for names, case in zip(PAIRS, fixed['cases'], strict=True):
        tag = '_'.join(names)
        assert case['pair'] == tag
        fit = PARENT / f'{tag}_fold0_fit.npz'
        assert sha(fit) == case['old_fit_sha256'] == parent_manifest['output_fit_sha256'][fit.name]
        with np.load(fit, allow_pickle=False) as f:
            (_, previous), (_, digest) = incumbent_paths(f, 'outer')
            p = Parameters(**json.loads(str(f['parameters_json'])))
            weights = stage_weights(f, 'outer')
        archive = folder / case['spike_archive']
        assert sha(archive) == case['spike_archive_sha256'] and sha(previous) == digest == case['old_archive_sha256']
        inputs[str(archive)] = sha(archive)
        with np.load(archive, allow_pickle=False) as z, np.load(previous, allow_pickle=False) as baseline:
            assert str(z['source_archive_path']) == str(previous) and str(z['source_archive_sha256']) == digest
            exact(z['dc_offsets_pa'], baseline['dc_offsets_pa'], 'fixed-DC paired offsets')
            area = baseline['area']
            for i, row in enumerate(case['graphs']):
                assert i == int(row['graph'])
                stem = f'{PREFIXES["outer"]}{i}_'
                old_result = events(baseline, stem)
                inhibitory = baseline[stem + 'network_inhibitory']
                profiles = []
                for branch in branches:
                    result = events(z, stem + branch + '_')
                    if branch == 'off':
                        for actual, expected in zip(result, old_result):
                            exact(actual, expected, 'byte-identical prior spike replay at zero aftercurrent')
                    count, _ = sequence_rates(result, area, p, weights)
                    physical = physical_type_report(result, area, inhibitory, p, weights)
                    for key, expected in (('rates_hz', physical['type_rates_hz']), ('sequence_density', count[:, 2]),
                                          ('interval_density', count[:, :2]), ('joint_coverage', physical['joint_probability'])):
                        close(row[branch][key], expected, 'fixed-DC raw ' + key)
                    all_profiles[branch].append(count)
                    profiles.append(physical['type_rates_hz'])
                delta = profiles[1] - profiles[0]
                close(row['mean_rate_difference_hz'], delta, 'fixed-DC independently counted rate change')
                same = bool(np.all(abs(delta) <= TYPE_TOLERANCE_HZ + 1e-10))
                assert bool(row['within_one_hz']) == same
                hits += same
    assert fixed['graphs'] == fixed['exact_zero_current_replays'] == len(all_profiles['off']) == 8
    assert hits == fixed['graphs_matched'] and fixed['physical_runs'] == 16
    for branch in branches:
        close(fixed['mean_sequence_density'][branch], np.asarray(all_profiles[branch])[:, :, 2].mean(0),
              'fixed-DC aggregate triplet density')
    return dict(graphs=fixed['graphs'], physical_runs=fixed['physical_runs'],
                exact_zero_current_replays=fixed['exact_zero_current_replays'], graphs_matched=hits,
                average_by_area_and_feature={branch: np.asarray(values).mean(0).tolist()
                                             for branch, values in all_profiles.items()}), inputs


def main():
    manifest_path = EXPERIMENT / 'manifest.json'
    provenance_path = EXPERIMENT / 'execution_provenance.json'
    manifest = read_json(manifest_path)
    parent_manifest = read_json(PARENT / 'manifest.json')
    assert manifest['status'] == 'complete' and manifest['script_sha256'] == sha(DRIVER)
    assert manifest['input_sha256'][str(ENGINE)] == sha(ENGINE)
    assert read_json(provenance_path) == {key: manifest[key] for key in ('script_sha256', 'input_sha256')}
    inventory = {str(EXPERIMENT / name): digest for key in ('inner_output_sha256', 'train_output_sha256',
                 'raw_output_sha256') for name, digest in manifest[key].items()}
    fits = manifest['output_fit_sha256']
    tables = {key: [] for key in ('inner_candidates', 'matching_probes', 'final_training', 'outer_metrics', 'selection')}
    cases, seen = [], set()
    for names in PAIRS:
        for fold in range(4):
            filename = f'{"_".join(names)}_fold{fold}_fit.npz'
            case, paths, source = audit_case(EXPERIMENT / filename, fits[filename], inventory, parent_manifest,
                                             ENGINE, inspect_physics=fold == 0)
            cases.append(case)
            seen.update(paths)
            for key in ('inner_candidates', 'matching_probes', 'final_training'):
                tables[key].extend(source[key])
            tables['outer_metrics'].extend(source['outer'])
            tables['selection'].append(source['choice'])
            print(json.dumps(dict(status='sequenceburst_case_pass', pair=case['pair'], fold=fold,
                                  promoted=case['promoted'])), flush=True)
    assert seen == set(inventory) and len(cases) == len(fits) == 16
    assert manifest['actual_network_runs'] == 2 * len(inventory)
    for key, rows in tables.items():
        csv_check(EXPERIMENT / (key + '.csv'), rows)
    inputs = {**inventory, **{str(EXPERIMENT / name): digest for name, digest in fits.items()}}
    for name in tuple(inputs):
        sidecar = journal_path(Path(name))
        inputs[str(sidecar)] = sha(sidecar)
    for path in (manifest_path, provenance_path, *[EXPERIMENT / f'{name}.csv' for name in tables]):
        inputs[str(path)] = sha(path)
    fixed_dc, fixed_inputs = audit_fixed_dc(parent_manifest)
    inputs.update(fixed_inputs)
    physics = [entry for case in cases for entry in case['representative_physics']]
    output = dict(all_checks_passed=True, fits=len(cases), raw_archives=len(inventory),
                  physical_runs=2 * len(inventory), promotion_count=sum(case['promoted'] for case in cases),
                  inner_eligible=sum(case['inner_eligible'] for case in cases),
                  train_eligible=sum(case['train_eligible'] for case in cases), cases=cases,
                  representative_physics_graphs=len(physics),
                  e_aftercurrent_gates_audited=sum(entry['release_events'] for entry in physics),
                  observed_e_spikes_audited=sum(entry['e_spikes'] for entry in physics),
                  order_features=FEATURES, fixed_dc=fixed_dc, csv_rows={name: len(rows) for name, rows in tables.items()},
                  input_sha256=inputs,
                  source_sha256={str(path): sha(path) for path in (Path(__file__), ENGINE, DRIVER)},
                  scope=('Independent original MAT and integer-clock spike-triplet recount, raw E/I rates and prior timing '
                         'guards, paired topology and RNG, INNER-only DC proposals and sealed TRAIN/OUTER use. '
                         'All E gate decisions, aftercurrent states, sampled integration currents, and observed '
                         'threshold/refractory constraints were checked in eight representative held-out graphs. '
                         'Other collateral scores were checked against persisted metrics. The ISI '
                         'permutation expectation preserves each cell’s within-trial multiset of PRE intervals.'))
    output.update(summarize(cases))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'final_audit.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    temp.replace(path)
    print(json.dumps({key: output[key] for key in ('all_checks_passed', 'fits', 'raw_archives', 'physical_runs',
                     'promotion_count', 'representative_physics_graphs', 'e_aftercurrent_gates_audited')}), flush=True)


if __name__ == '__main__':
    main()
