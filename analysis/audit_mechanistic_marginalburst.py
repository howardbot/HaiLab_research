"""Audit short-interval marginals, firing order, and train-only model selection from raw events."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_sequenceburst import (
    BOUND_PA, FEATURES, MARGINS, PAIRS, PREFIXES, Parameters, STAGES, TYPE_TOLERANCE_HZ,
    assert_splits, balanced_weights, burst, close, csv_check, events, exact, journal_path,
    rate_probes, raw_row_checks, read_json, recording_profile, recording_sequence,
    report_graph, sha, stage_weights, subtype_rates, verify_no_cross_edges,
)
from paired_area_followup import load


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / 'results/simulation_network/mechanistic_marginalburst'
PARENT = ROOT / 'results/simulation_network/mechanistic_sequenceburst'
ENGINE = ROOT / 'analysis/mechanistic_marginalburst_model.py'
DRIVER = ROOT / 'analysis/mechanistic_marginalburst_experiment.py'
OUTPUT = ROOT / 'results/mechanistic_marginalburst_audit/final_audit.json'
EPS = 1e-10


@lru_cache(maxsize=None)
def file_hash(path):
    return sha(path)


def comparators(previous, stage):
    if stage == 'inner':
        matched = json.loads(str(previous['matching_trajectory_json']))['selected']
        candidate = matched['archive_path'], matched['archive_sha256']
        stored = list(zip(map(str, previous['inner_comparator_archive_paths']),
                          map(str, previous['inner_comparator_archive_sha256']), strict=True))
        entries = [candidate if bool(previous['promotion_pass']) else stored[0], stored[1], candidate]
    else:
        prefix = 'train_' if stage == 'train' else ''
        entries = [(str(previous[prefix + 'archive_paths'][i]), str(previous[prefix + 'archive_sha256'][i]))
                   for i in (3, 1, 2)]
    for path, digest in entries:
        assert file_hash(path) == digest
    return entries


def endpoints(reports, recording):
    """Independent densities and errors, including a conditional permutation expectation."""
    predicted = np.asarray([r['sequence'] for r in reports])
    predicted_unit = np.asarray([r['unit_sequence'] for r in reports])
    measured, measured_unit = recording
    bands = abs(predicted[..., :2] - measured[:, :2]).mean(axis=1)
    order = predicted[..., 2] - predicted[..., -1]
    observed_order = measured[:, 2] - measured[:, -1]
    return {
        'pre_sequence_density': (predicted_unit[..., 2], measured_unit[:, 2]),
        'pre_sequence_band_density': (predicted_unit[..., :2], measured_unit[:, :2]),
        'pre_sequence_shuffle_density': (predicted_unit[..., -1], measured_unit[:, -1]),
        'pre_sequence_order_excess_density': (predicted_unit[..., 2] - predicted_unit[..., -1],
                                              measured_unit[:, 2] - measured_unit[:, -1]),
        'pre_sequence_area_density': (predicted[..., 2], measured[:, 2]),
        'pre_sequence_area_band_density': (predicted[..., :2], measured[:, :2]),
        'pre_sequence_shuffle_area_density': (predicted[..., -1], measured[:, -1]),
        'pre_sequence_order_excess_area_density': (order, observed_order),
        'pre_sequence_mae': (abs(predicted[..., 2] - measured[:, 2]).mean(axis=1), None),
        'pre_sequence_band_mae': (bands, None),
        'pre_fast_density_mae': (bands[..., 0], None),
        'pre_slow_density_mae': (bands[..., 1], None),
        'pre_sequence_order_excess_mae': (abs(order - observed_order).mean(axis=1), None),
    }


def gap_floor(p):
    return int(np.ceil(p.refractory_s / p.dt_s - 1e-12)) + 1


@lru_cache(maxsize=8)
def recording_unsupported(name, digest, upper_tick):
    """Counts below the solver's time support, inside the declared 2–4 ms band."""
    session = load(name)
    assert session['sha256'] == digest
    counts = np.zeros((len(session['spikes']), len(session['labels'])), dtype=int)
    for trial, (row, onset) in enumerate(zip(session['spikes'], session['ev'][118], strict=True)):
        if np.isfinite(onset):
            for unit, spikes in enumerate(row):
                ticks = np.rint((spikes - onset) * 30000).astype(np.int64)
                intervals = np.diff(ticks[(ticks >= -7500) & (ticks < 0)])
                counts[trial, unit] = np.count_nonzero((intervals >= 60) & (intervals < upper_tick))
    return counts


def observed_unsupported_density(fit, p):
    # Zero-order integration uses one additional tick after the refractory hold.
    upper_tick = min(120, int(np.ceil(gap_floor(p) * p.dt_s * 30_000. - 1e-10)))
    actual = json.loads(str(fit['mat_sources_json']))
    w = burst.first.weights(*(fit['real_' + key] for key in ('conditions', 'groups', 'weights')))
    rows = fit['test_rows']
    return [float(w @ recording_unsupported(name, actual[name], upper_tick)[rows].mean(axis=1) / .25)
            for name in str(fit['pair']).split('/')]


def raw_graph(raw, stem, p, weights):
    report = report_graph(raw, stem, p, weights)
    step, trial, unit = events(raw, stem)
    area = raw[stem + 'network_observed_area']
    lo, hi = np.rint((np.array([-.25, 0.]) - p.start_s) / p.dt_s).astype(int)
    keep = (step >= lo) & (step < hi) & (unit < len(area))
    order = np.lexsort((step[keep], unit[keep], trial[keep]))
    s, t, u = (x[keep][order] for x in (step, trial, unit))
    gaps = np.diff(s)
    matching = (np.diff(t) == 0) & (np.diff(u) == 0)
    lower = int(np.ceil(.002 / p.dt_s - 1e-10))
    upper = min(gap_floor(p), int(np.ceil(.004 / p.dt_s - 1e-10)))
    unsupported = matching & (gaps >= lower) & (gaps < upper)
    density = np.bincount(u[1:][unsupported], weights=weights[t[1:][unsupported]], minlength=len(area)) / .25
    report['unsupported'] = [float(density[area == region].mean()) for region in (0, 1)]
    return report


def old_reports(path, stage, p, weights):
    with np.load(path, allow_pickle=False) as z:
        if 'sim_conditions' in z:
            close(balanced_weights(z), weights, 'comparator exposure weights')
        stems = [f'{PREFIXES[stage]}{i}_' for i in range(2)]
        assert all(int(z[stem + 'n_trials']) == len(weights) for stem in stems)
        return [raw_graph(z, stem, p, weights) for stem in stems]


def audit_geometry(candidate, original, stem, offsets):
    area = candidate['area']
    cell_type = candidate[stem + 'network_inhibitory']
    extra = np.zeros(len(cell_type))
    extra[:len(area)] = offsets[area, cell_type[:len(area)].astype(int)]
    close(candidate[stem + 'additional_dc_by_unit_pa'], extra, 'typed DC on observed cells only')
    base = original[stem + 'network_baseline_current_pa'] - original[stem + 'additional_dc_by_unit_pa']
    close(candidate[stem + 'network_baseline_current_pa'], base + extra, 'unchanged base plus typed DC')
    for key in ('area', 'inhibitory', 'active_weights_exc_ns', 'active_weights_inh_ns', 'observed_area',
                'readout_indices', 'graph_seed', 'channel_delays_s', 'visual_current_exc_pa', 'visual_current_inh_pa'):
        exact(candidate[stem + 'network_' + key], original[stem + 'network_' + key], 'paired graph ' + key)
    verify_no_cross_edges(candidate, stem, area)
    for key in ('simulation_seed', 'condition_gains', 'state_fraction', 'state_cross_fraction', 'state_tau_s',
                'private_noise_trace', 'noise_trace'):
        exact(candidate[stem + key], original[stem + key], 'paired realized input ' + key)


def audit_physics(raw, prefix, p, expected_peak=1400.):
    """Replay own-spike recruitment and integration without the simulator's mechanism code."""
    def get(key):
        return raw[prefix + key]

    def current_data(key):
        return get('marginalburst_' + key)

    nobs = len(get('network_observed_area'))
    ntrials = int(get('n_trials'))
    targets = np.flatnonzero(~get('network_inhibitory')[:nobs])
    exact(targets, current_data('units'), 'new current targets observed E cells only')
    exact(current_data('state_names'), ['rise_pa', 'decay_pa', 'outward_decay_pa', 'last_step'], 'archived state order')
    tick_stop = round((p.end_s - p.start_s) / p.dt_s)
    isolation = int(np.ceil(.012 / p.dt_s - 1e-12))
    refractory = int(np.ceil(p.refractory_s / p.dt_s - 1e-12))
    clock = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    assert clock[0] == 0 and clock[-1] == tick_stop
    step, trial, unit = events(raw, prefix)
    owned = np.isin(unit, targets)
    assert np.all(get('spike_pre_reset_mv')[owned] >= p.threshold_mv)
    estep, etrial, eunit = step[owned], trial[owned], unit[owned]
    ordered = np.lexsort((estep, eunit, etrial))
    same = (np.diff(etrial[ordered]) == 0) & (np.diff(eunit[ordered]) == 0)
    assert np.all(np.diff(estep[ordered])[same] >= refractory + 1)

    rise_tau, in_tau, out_tau = .0018, .0038, .020
    peak = float(current_data('peak_pa'))
    assert peak == expected_peak
    peak_t = np.log(in_tau / rise_tau) / (1. / rise_tau - 1. / in_tau)
    peak_scaling = np.exp(-peak_t / in_tau) - np.exp(-peak_t / rise_tau)
    taus = np.array([rise_tau, in_tau, out_tau])
    areas = np.exp(-refractory * p.dt_s / taus) / -np.expm1(-p.dt_s / taus)
    ratio = float(current_data('outward_jump_ratio'))
    close(ratio, (areas[1] - areas[0]) / (areas[2] - areas[0]), 'balance calculated over unclamped samples only')

    seed = int(get('simulation_seed'))
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((ntrials, nobs))
    rng.standard_normal((ntrials, 1))
    rho = np.exp(-p.dt_s / p.noise_tau_s)
    sd = np.sqrt(1. - rho * rho)
    last = np.full((ntrials, nobs), -isolation, dtype=int)
    bounds = np.searchsorted(estep, np.arange(1, tick_stop + 2))
    gate_steps, gate_trials, gate_units, gate_gaps, gate_drives = [], [], [], [], []
    for k, left, right in zip(range(1, tick_stop + 1), bounds[:-1], bounds[1:], strict=True):
        z = rho * z + sd * rng.standard_normal(z.shape)
        rng.standard_normal((ntrials, 1))
        t, u = etrial[left:right], eunit[left:right]
        gap, drive = k - last[t, u], z[t, u]
        released = (gap >= isolation) & (drive >= .9)
        if released.any():
            gate_steps.extend(estep[left:right][released])
            gate_trials.extend(t[released])
            gate_units.extend(u[released])
            gate_gaps.extend(gap[released])
            gate_drives.extend(drive[released])
        last[t, u] = k
    gate_drives = np.asarray(gate_drives)
    jump = peak * (1. - .35 * np.exp(-(gate_drives - .9) / .7)) / peak_scaling
    for name, values in (('step', gate_steps), ('trial', gate_trials), ('unit', gate_units), ('gap_steps', gate_gaps)):
        exact(current_data(name), values, 'independent replay of every own-spike gate ' + name)
    close(current_data('drive'), gate_drives, 'same private OU state at each release', atol=2e-12)
    close(current_data('jump_pa'), jump, 'amplitude follows private endogenous drive', atol=2e-10)

    gstep, gtrial, gunit = (current_data(key) for key in ('step', 'trial', 'unit'))
    first = gtrial == 0
    pos = np.searchsorted(targets, gunit)
    shape = (tick_stop + 1, len(targets))
    impulses = np.zeros(shape)
    impulses[gstep[first], pos[first]] = jump[first]
    state = current_data('state_trace')
    final = current_data('state_final')
    for i, tau in enumerate(taus):
        x = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], impulses, axis=0)
        close(state[:, i], x[clock], 'independent first-trial current recurrence', atol=2e-10)
        expected = np.zeros((ntrials, len(targets)))
        np.add.at(expected, (gtrial, pos), jump * np.exp(-(tick_stop - gstep) * p.dt_s / tau))
        close(final[i], expected, 'terminal current in all trials', atol=2e-10)
    sampled_last = np.full(shape, -isolation, dtype=int)
    kept = etrial == 0
    sampled_last[estep[kept], np.searchsorted(targets, eunit[kept])] = estep[kept]
    exact(state[:, 3], np.maximum.accumulate(sampled_last, axis=0)[clock], 'causal last-spike state at each sample')
    exact(final[3], last[:, targets], 'last-spike state across all trials')

    incoming = (get('network_baseline_current_pa') + get('visual_current_trace_pa').astype(float)
                + p.noise_sd_pa * get('noise_trace') - get('adaptation_trace_pa').astype(float))
    incoming += get('feedback_fast_trace_pa') - get('feedback_slow_trace_pa')
    incoming[:, targets] += get('dendritic_axial_to_soma_trace_pa')
    incoming[:, get('phasicinterneuron_units')] += (get('phasicinterneuron_in_trace_pa')
                                                  - get('phasicinterneuron_out_trace_pa'))
    incoming[:, targets] += state[:, 1] - state[:, 0] - ratio * (state[:, 2] - state[:, 0])
    close(get('current_trace_pa')[:-1], incoming[:-1], 'new current enters passive-voltage input before spikes', atol=4e-4)
    full_voltage = bool(np.all(np.diff(clock) == 1))
    if full_voltage:
        ge, gi = (get(f'g_{key}_trace_ns')[:-1, targets].astype(float) for key in ('exc', 'inh'))
        voltage = get('voltage_trace_mv')[:, targets].astype(float)
        leak = p.leak_ns + ge + gi
        equilibrium = (p.leak_ns*p.rest_mv + ge*p.exc_reversal_mv + gi*p.inh_reversal_mv + incoming[:-1, targets]) / leak
        v_next = equilibrium + (voltage[:-1] - equilibrium) * np.exp(-leak * p.dt_s * 1000. / p.capacitance_pf)
        fired = np.zeros_like(v_next, dtype=bool)
        blocked = np.zeros_like(fired)
        for tick, column in zip(estep[kept], np.searchsorted(targets, eunit[kept]), strict=True):
            fired[tick - 1, column] = True
            blocked[tick:tick+refractory, column] = True
        exact(fired, ~blocked & (v_next >= p.threshold_mv), 'all observed E voltage-step threshold crossings')
        close(v_next[fired], get('spike_pre_reset_mv')[owned][kept], 'crossing voltages before reset', atol=2e-5)
        v_next[blocked | fired] = p.reset_mv
        close(v_next, voltage[1:], 'observed E voltage transitions', atol=2e-5)
    return dict(releases=len(gstep), observed_e_spikes=int(owned.sum()), full_voltage_trace_checked=full_voltage,
                sampled_current_steps=len(clock)-1, current_peak_pa=peak)


def audit_candidate(path, digest, stage, p, controls, weights, recording, physics):
    path = Path(path)
    assert file_hash(str(path)) == digest
    sidecar = read_json(journal_path(path))
    assert sidecar['output_sha256'] == digest
    assert sidecar['provenance']['engine_sha256'] == file_hash(str(ENGINE))
    reports, physics_results = [], []
    with np.load(path, allow_pickle=False) as z, np.load(controls[1][0], allow_pickle=False) as original:
        setting = json.loads(str(z['setting_json']))
        assert str(z['stage']) == stage == sidecar['provenance']['stage']
        assert setting == sidecar['provenance']['setting']
        for label, (source, expected_hash) in zip(('effective', 'phasic', 'sequence'), controls, strict=True):
            assert str(z[f'parent_{label}_stage_archive_path']) == source
            assert str(z[f'parent_{label}_stage_archive_sha256']) == expected_hash
        assert float(z['feedback_jump_pa']) == float(original['feedback_jump_pa'])
        for key in ('sim_conditions', 'sim_groups', 'sim_weights', 'graph_seeds', 'simulation_seeds',
                    'rise_tau_s', 'pulses_by_area_json', 'area', 'readout_indices'):
            exact(z[key], original[key], 'paired outer design ' + key)
        close(balanced_weights(z), weights, 'paired design weights')
        offsets = np.asarray(setting['dc_offsets_pa'])
        assert offsets.shape == (2, 2) and np.all(np.isfinite(offsets)) and np.all(abs(offsets) <= BOUND_PA)
        for graph in range(2):
            stem = f'{PREFIXES[stage]}{graph}_'
            audit_geometry(z, original, stem, offsets)
            reports.append(raw_graph(z, stem, p, weights))
            if physics:
                physics_results.append(audit_physics(z, stem, p))
        close(z['graph_observed_pre_rates_hz_by_type'], subtype_rates(reports), 'candidate raw E/I rates')
        close(z['graph_pre_joint_coverage'], [r['joint_probability'] for r in reports], 'candidate joint coverage')
        for key, (predicted, measured) in endpoints(reports, recording).items():
            close(z['graph_' + key], predicted, 'candidate raw ' + key)
            if measured is not None:
                close(z['real_' + key], measured, 'raw MAT score ' + key)
        coarse = json.loads(str(z['direct_reference_json']))
    return dict(reports=reports, setting=setting, archive=str(path), physics=physics_results, coarse=coarse)


def audit_rows(rows, draws, recorded, fine, coarse):
    official, phasic, sequence, candidate = rows
    for row, reports in zip(rows, draws, strict=True):
        raw_row_checks(row, reports, fine, coarse)
        for key, (predicted, _) in endpoints(reports, recorded).items():
            if key.endswith('_mae'):
                close(row[key], predicted.mean(0), 'raw stage score ' + key)
    typed = np.array([subtype_rates(group).mean(0) for group in draws])
    exact_rate = np.all(abs(typed[-1] - typed[1]) <= TYPE_TOLERANCE_HZ + EPS)
    official_rate = np.all(abs(typed[-1] - typed[0]) <= TYPE_TOLERANCE_HZ + EPS)
    assert bool(candidate['exact_phasic_type_rate_matched']) == exact_rate
    assert bool(candidate['type_rate_matched']) == official_rate
    limits = dict(MARGINS, pre_dual_mae=.005, pre_fine_mae=.005,
                  pre_band25_mae=.01, pre_isi10_mae=.01, pre_joint_mae=.005,
                  pre_slow_density_mae=.25, pre_sequence_mae=.25)
    required = ('rate_matched', 'relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass',
                'dependency_valid', 'shape_valid', 'direct_timing_valid', 'pre_joint_valid',
                'pre_fine_valid', 'pre_dual_valid')
    statistics = (
        candidate['pre_fast_density_mae'] < official['pre_fast_density_mae'] - EPS,
        candidate['pre_fast_density_mae'] < phasic['pre_fast_density_mae'] - EPS,
        candidate['pre_sequence_order_excess_mae'] <= phasic['pre_sequence_order_excess_mae'] + .05 + EPS,
        candidate['pre_sequence_order_excess_mae'] <= sequence['pre_sequence_order_excess_mae'] + EPS,
    )
    eligible = bool(exact_rate and official_rate and all(statistics) and all(candidate[key] for key in required)
                    and all(candidate[key] <= official[key] + margin + EPS for key, margin in limits.items()))
    assert bool(candidate['eligible']) == eligible, ('train guard mismatch', candidate)
    return eligible


def audit_fit(path, digest, inventory, ancestors, modes):
    assert file_hash(str(path)) == digest
    sidecar = read_json(journal_path(path))
    assert sidecar['output_sha256'] == digest
    assert sidecar['provenance']['engine_sha256'] == file_hash(str(ENGINE))
    previous = PARENT / path.name
    previous_digest = ancestors['output_fit_sha256'][previous.name]
    assert file_hash(str(previous)) == previous_digest == sidecar['provenance']['parent_fit_sha256']
    with np.load(path, allow_pickle=False) as fit, np.load(previous, allow_pickle=False) as prior:
        assert str(fit['parent_sequenceburst_fit_path']) == str(previous)
        assert str(fit['parent_sequenceburst_fit_sha256']) == previous_digest
        assert_splits(fit, prior)
        pair, fold = str(fit['pair']), int(fit['fold'])
        exact(fit['variant_names'], modes, 'frozen experiment arms')
        assert float(fit['pre_joint_margin']) == .005
        assert float(fit['pre_slow_sequence_density_margin']) == .25
        assert float(fit['pre_order_phasic_margin']) == .05
        p = Parameters(**json.loads(str(fit['parameters_json'])))
        initial = prior['matching_initial_dc_offsets_pa']
        slopes = prior['matching_initial_control_slope_hz_per_pa']
        close(fit['matching_initial_dc_offsets_pa'], initial, 'exact phasic DC as starting point')
        close(fit['matching_initial_control_slope_hz_per_pa'], slopes, 'locked starting rate slopes')
        refs = {stage: recording_sequence(fit, stage) for stage in STAGES}
        sources = {stage: comparators(prior, stage) for stage in STAGES}
        weights = {stage: stage_weights(fit, stage) for stage in STAGES}
        draws = {stage: [old_reports(path, stage, p, weights[stage]) for path, _ in sources[stage]]
                 for stage in STAGES}

        raw_paths = list(map(str, fit['inner_archive_paths']))
        exact(fit['inner_archive_sha256'], [inventory[item] for item in raw_paths], 'locked INNER archives')
        paths, hashes = zip(*sources['inner'])
        exact(fit['inner_comparator_archive_paths'], paths, 'correct INNER controls')
        exact(fit['inner_comparator_archive_sha256'], hashes, 'locked INNER control digests')
        probes = [audit_candidate(item, inventory[item], 'inner', p, sources['inner'], weights['inner'], refs['inner'], False)
                  for item in raw_paths]
        history = json.loads(str(fit['matching_trajectory_json']))
        target = subtype_rates(draws['inner'][1]).mean(0)
        close(fit['matching_control_target_pre_rates_hz_by_type'], target, 'INNER only exact-phasic rate target')
        selected_probe = rate_probes(probes, history['history'], target, initial, slopes)
        assert selected_probe == int(history['selected_probe_index'])
        assert probes[selected_probe]['archive'] == history['selected']['archive_path']
        dc = probes[selected_probe]['setting']['dc_offsets_pa']
        exact(fit['marginalburst_dc_offsets_pa'], dc, 'locked rate correction')
        draws['inner'].append(probes[selected_probe]['reports'])
        inner_good = audit_rows(json.loads(str(fit['inner_statistics_json'])), draws['inner'], refs['inner'],
                                recording_profile(fit, 'inner'), probes[selected_probe]['coarse'])

        physics_results = []
        promoted = bool(fit['promotion_pass'])
        selected = 3 if promoted else 0
        for stage in ('train', 'outer'):
            scope = 'training' if stage == 'train' else 'outer'
            prefix = 'train_' if stage == 'train' else ''
            paths, hashes = fit[prefix + 'archive_paths'], fit[prefix + 'archive_sha256']
            expected_paths, expected_hashes = zip(*sources[stage])
            exact(paths[:3], expected_paths, 'archive path of each frozen control')
            exact(hashes[:3], expected_hashes, 'frozen control SHA-256')
            current = str(paths[3])
            raw_paths.append(current)
            assert str(hashes[3]) == inventory[current]
            fresh = audit_candidate(current, inventory[current], stage, p, sources[stage], weights[stage], refs[stage],
                                    fold == 0 and stage == 'outer')
            physics_results.extend(fresh['physics'])
            exact(fresh['setting']['dc_offsets_pa'], dc, 'TRAIN and OUTER reuse rate correction')
            draws[stage].append(fresh['reports'])
            if stage == 'train':
                train_good = audit_rows(json.loads(str(fit['final_training_statistics_json'])), draws['train'], refs['train'],
                                        recording_profile(fit, 'train'), fresh['coarse'])
            assert paths[-1] == paths[selected] == str(fit[f'effective_{stage}_archive_path'])
            assert hashes[-1] == hashes[selected] == str(fit[f'effective_{stage}_archive_sha256'])
            draws[stage].append(draws[stage][selected])
            profiles = [endpoints(group, refs[stage]) for group in draws[stage]]
            for key, (_, measured) in profiles[0].items():
                close(fit[f'all_{scope}_{key}'], [r[key][0] for r in profiles], 'report matches raw ' + key)
                if measured is not None:
                    close(fit[f'real_{scope}_{key}'], measured, 'report matches acquisition ' + key)
        assert inner_good == bool(fit['inner_marginalburst_eligible'])
        assert train_good == bool(fit['train_marginalburst_eligible'])
        assert promoted == (inner_good and train_good)
        assert set(raw_paths) == set(sidecar['archive_sha256'])
        for raw_path in raw_paths:
            assert inventory[raw_path] == sidecar['archive_sha256'][raw_path]

        published = sidecar['result']['outer']
        for i, model in enumerate(modes):
            group = draws['outer'][i]
            profiles = endpoints(group, refs['outer'])
            for graph, row in enumerate(published[2*i:2*i+2]):
                assert row['model'] == model and bool(row['promotion_pass']) == promoted
                close(row['observed_pre_rates_hz_by_type'], subtype_rates(group)[graph], 'published typed rate')
                for key, (predicted, _) in profiles.items():
                    if key.endswith('_mae'):
                        close(row[key], predicted[graph], 'published raw ' + key)
        return dict(pair=pair, fold=fold, promoted=promoted, inner_eligible=inner_good, train_eligible=train_good,
                    representative_physics=physics_results, measured_features=refs['outer'][0].tolist(),
                    gap_floor_ms=gap_floor(p) * p.dt_s * 1000,
                    acquisition_density_below_gap_floor=observed_unsupported_density(fit, p),
                    outer={mode: [dict(features=draw['sequence'].tolist(), typed_rate=draw['type_rates_hz'].tolist(),
                                       joint_coverage=draw['joint_probability'].tolist(),
                                       density_below_gap_floor=draw['unsupported']) for draw in group]
                           for mode, group in zip(modes, draws['outer'], strict=True)}), raw_paths, sidecar['result']


def summarize(cases, modes):
    candidate = modes[3]
    typed = {mode: np.array([[g['typed_rate'] for g in c['outer'][mode]] for c in cases]) for mode in modes}
    simulated = {mode: np.array([[g['features'] for g in c['outer'][mode]] for c in cases]) for mode in modes}
    recording = np.broadcast_to(np.asarray([case['measured_features'] for case in cases])[:, None],
                                simulated[candidate].shape)
    unsupported_real = np.asarray([case['acquisition_density_below_gap_floor'] for case in cases])
    unsupported = {mode: np.array([[g['density_below_gap_floor'] for g in c['outer'][mode]] for c in cases])
                   for mode in modes}
    assert np.all(unsupported[candidate] == 0.)
    measured_common = recording[..., 0] - unsupported_real[:, None]
    order = recording[..., 2] - recording[..., -1]
    differences = {mode: abs(typed[candidate] - typed[mode]) for mode in modes[:3]}
    matching = {mode: (change <= TYPE_TOLERANCE_HZ + EPS).all(axis=(-1,-2))
                for mode, change in differences.items()}
    subsets = dict(all=np.ones_like(matching[modes[1]]), phasic=matching[modes[1]],
                   both=matching[modes[0]] & matching[modes[1]], sequence=matching[modes[2]],
                   all_controls=matching[modes[0]] & matching[modes[1]] & matching[modes[2]])
    by_subset = {}
    for name, mask in subsets.items():
        branches = {}
        if mask.any():
            for mode, values in dict(recording=recording, **simulated).items():
                excess = values[..., 2] - values[..., -1]
                errors = abs(values - recording)[mask]
                branches[mode] = dict(average_by_area_and_feature=values[mask].mean(0).tolist(),
                                      fast_density_mae=float(errors[..., 0].mean()),
                                      slow_density_mae=float(errors[..., 1].mean()),
                                      sequence_density_mae=float(errors[..., 2].mean()),
                                      order_excess_mae=float(abs(excess - order)[mask].mean()),
                                      average_order_excess_by_area=excess[mask].mean(0).tolist())
        by_subset[name] = dict(graphs=int(mask.sum()), by_model=branches)
    pair_summaries = {}
    for pair in sorted(set(c['pair'] for c in cases)):
        in_pair = [case['pair'] == pair for case in cases]
        real = recording[in_pair]
        pair_summaries[pair] = {}
        for mode, values in dict(recording=recording, **simulated).items():
            sample = values[in_pair]
            pair_summaries[pair][mode] = dict(
                mean_fast_density_by_area=sample[..., 0].mean((0, 1)).tolist(),
                fast_density_mae=float(abs(sample[..., 0] - real[..., 0]).mean()),
            )
    return dict(subsets=by_subset, rate_matching={mode: dict(graphs_matched=int(matching[mode].sum()),
                                                            maximum_abs_difference_hz=float(delta.max()))
                                                  for mode, delta in differences.items()},
                regional_pair_fast_density=pair_summaries,
                gap_support=dict(floor_ms=sorted(set(c['gap_floor_ms'] for c in cases)),
                                 measured_density_below_floor_by_area=unsupported_real.mean(0).tolist(),
                                 measured_fraction_below_floor_by_area=(unsupported_real.mean(0) /
                                                                         recording[..., 0].mean((0, 1))).tolist(),
                                 all_fast_mae_restricted_to_common_support={
                                     mode: float(abs(values[..., 0] - unsupported[mode] - measured_common).mean())
                                     for mode, values in simulated.items()},
                                 peak_density_below_floor_in_graph={mode: float(v.max()) for mode, v in unsupported.items()}))


def main():
    manifest_path = EXPERIMENT / 'manifest.json'
    execution_path = EXPERIMENT / 'execution_provenance.json'
    manifest = read_json(manifest_path)
    previous = read_json(PARENT / 'manifest.json')
    assert manifest['status'] == previous['status'] == 'complete'
    assert manifest['script_sha256'] == file_hash(str(DRIVER))
    assert manifest['input_sha256'][str(ENGINE)] == file_hash(str(ENGINE))
    assert read_json(execution_path) == {key: manifest[key] for key in ('script_sha256', 'input_sha256',
                                                                       'parent_final_audit_sha256')}
    inventory = {str(EXPERIMENT / name): digest for key in ('inner_output_sha256', 'train_output_sha256',
                 'raw_output_sha256') for name, digest in manifest[key].items()}
    modes = tuple(manifest['variant_names'])
    assert len(modes) == 5 and len(set(modes)) == 5 and 'marginalburst' in modes[3]
    cases, seen = [], set()
    metrics = {name: [] for name in ('inner_candidates', 'matching_probes', 'final_training', 'outer_metrics', 'selection')}
    fits = manifest['output_fit_sha256']
    for names in PAIRS:
        for fold in range(4):
            filename = f'{"_".join(names)}_fold{fold}_fit.npz'
            case, paths, source = audit_fit(EXPERIMENT / filename, fits[filename], inventory, previous, modes)
            cases.append(case)
            seen.update(paths)
            for name in ('inner_candidates', 'matching_probes', 'final_training'):
                metrics[name].extend(source[name])
            metrics['outer_metrics'].extend(source['outer'])
            metrics['selection'].append(source['choice'])
            print(json.dumps(dict(status='marginalburst_case_pass', pair=case['pair'], fold=fold,
                                  promoted=case['promoted'])), flush=True)
    assert seen == set(inventory) and len(cases) == len(fits) == 16
    assert manifest['actual_network_runs'] == 2 * len(inventory)
    for name, rows in metrics.items():
        csv_check(EXPERIMENT / f'{name}.csv', rows)
    files = [manifest_path, execution_path, *[EXPERIMENT / f'{name}.csv' for name in metrics]]
    raw_and_fit_paths = [*map(Path, inventory), *[EXPERIMENT / name for name in fits]]
    files.extend([*raw_and_fit_paths, *[journal_path(p) for p in raw_and_fit_paths]])
    physics = [row for case in cases for row in case['representative_physics']]
    audit = dict(all_checks_passed=True, fits=len(cases), raw_archives=len(inventory), cases=cases,
                 physical_runs=2*len(inventory), promotion_count=sum(c['promoted'] for c in cases),
                 inner_eligible=sum(c['inner_eligible'] for c in cases), train_eligible=sum(c['train_eligible'] for c in cases),
                 representative_physics_graphs=len(physics),
                 gated_events_checked=sum(r['releases'] for r in physics),
                 feature_order=FEATURES, csv_rows={k: len(v) for k, v in metrics.items()},
                 source_sha256={str(path): sha(path) for path in (Path(__file__), DRIVER, ENGINE)},
                 input_sha256={str(path): file_hash(str(path)) for path in files},
                 scope=('Raw acquisition and integer simulation clocks were independent of the driver score. '
                        'Checked exact study arms, native exposure, typed rate-only matching, paired drives and wiring, '
                        'selection gates, and the representative short-current mechanism. '
                        'Collateral statistics beyond the raw timing/rate checks use persisted values.'))
    audit.update(summarize(cases, modes))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    staged = OUTPUT.with_suffix('.tmp')
    staged.write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    staged.replace(OUTPUT)
    print(json.dumps({name:audit[name] for name in ('all_checks_passed','fits','raw_archives','physical_runs',
                                                   'promotion_count','representative_physics_graphs','gated_events_checked')}),
          flush=True)


if __name__ == '__main__':
    main()
