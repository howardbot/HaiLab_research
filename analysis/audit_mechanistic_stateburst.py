"""Independent raw-interval and online state checks for dynamic dendrites."""

from pathlib import Path
from functools import lru_cache
import json

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_adaptation import close, exact
from audit_mechanistic_fastburst import MARGINS
from audit_mechanistic_firstlatency_cases import csv_check
from audit_mechanistic_mixed_dendritic import (
    PREFIXES, balanced_weights, burst, events, journal_path, read_json, sha, stage_weights, verify_no_cross_edges,
)
from mechanistic_lif import Parameters
from paired_area_followup import load


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/mechanistic_stateburst_audit'
MODES = ('inherited_control', 'mixed_dendritic_diagnostic', 'stateburst_candidate', 'effective_selected')
BANDS = ((.002, .003), (.003, .004), (.004, .005))
CONSTANTS = dict(READINESS_TAU_S=.036, RECRUITMENT_TAU_S=.004, READINESS_THRESHOLD=.70,
                 DRIVE_THRESHOLD=1.70, DRIVE_SCALE=.7, RECRUITMENT_MIN=.43,
                 BAP_JUMP_NS=30., BAP_TAU_S=.00045, NAP_MAX_NS=315., AXIAL_NS=65.,
                 activation_midpoint_mv=-43., activation_slope_mv=3.)


def event_stats(result, areas, inhibitory, parameters, weights):
    """Weighted PRE same-cell intervals, short-interval density and E rate."""
    intervals = {}
    step, trial, unit = result
    observed = len(areas)
    dt = parameters.dt_s
    left = round((-.25 - parameters.start_s) / dt)
    right = round(-parameters.start_s / dt)
    take = (unit < observed) & (step >= left) & (step < right)
    step, trial, unit = step[take], trial[take], unit[take]
    assert not np.any(np.bincount(trial, minlength=len(weights))[len(weights):])
    eligible = ~inhibitory[:observed]
    area_e = np.bincount(areas[eligible], minlength=2)
    event_is_e = eligible[unit]
    rates = np.bincount(areas[unit[event_is_e]], weights=weights[trial[event_is_e]],
                        minlength=2) / (.25 * area_e)
    order = np.lexsort((step, unit, trial))
    step, trial, unit = step[order], trial[order], unit[order]
    keep = (unit[:-1] == unit[1:]) & (trial[:-1] == trial[1:])
    gap = np.diff(step)[keep]
    area = areas[unit[1:][keep]]
    weight = weights[trial[1:][keep]]
    assert np.all(gap >= int(np.ceil(parameters.refractory_s / dt - 1e-12)))
    denominator = np.bincount(area, weights=weight, minlength=2)
    assert np.all(denominator > 0.)
    exposure = .25 * np.bincount(areas, minlength=2)
    for lo, hi in (*BANDS, (.002, .005), (0., .010)):
        within = (gap >= lo / dt - 1e-10) & (gap < hi / dt - 1e-10)
        count = np.bincount(area[within], weights=weight[within], minlength=2)
        intervals[lo, hi] = (count / denominator, count / exposure)
    return dict(intervals=intervals, rate_hz=rates, weighted_intervals=denominator)


def fine_arrays(rows):
    return {
        'probability': np.asarray([[r['intervals'][band][0] for band in BANDS] for r in rows]).transpose(0, 2, 1),
        'density': np.asarray([[r['intervals'][band][1] for band in BANDS] for r in rows]).transpose(0, 2, 1),
        'interval_count': np.asarray([r['weighted_intervals'] for r in rows]),
    }


@lru_cache(maxsize=8)
def recording_counts(name, digest):
    """Build per-trial raw 30-kHz counts independently of the candidate scorer."""
    source = load(name)
    assert source['sha256'] == digest
    counts = np.zeros((len(source['spikes']), 3), dtype=int)
    total = np.zeros(len(counts), dtype=int)
    anchors = source['ev'][118]
    for t, units in enumerate(source['spikes']):
        if not np.isfinite(anchors[t]):
            continue
        for events_t in units:
            raw = (events_t - anchors[t]) * 30_000
            ticks = np.rint(raw).astype(np.int64)
            gaps = np.diff(ticks[(ticks >= -7500) & (ticks < 0)])
            total[t] += len(gaps)
            for i, (lo, hi) in enumerate(((60, 90), (90, 120), (120, 150))):
                counts[t, i] += np.count_nonzero((gaps >= lo) & (gaps < hi))
    return counts, total, len(source['labels'])


def recording_reference(fit, stage):
    """Use saved original-trial indices and their balanced real weights."""
    rows_key = {'inner': 'inner_val_rows', 'train': 'train_rows', 'outer': 'test_rows'}[stage]
    key = 'real_' if stage == 'outer' else 'real_train_'
    rows = fit[rows_key]
    selected = slice(None)
    if stage == 'inner':
        selected = np.isin(fit['train_rows'], rows)
        assert np.array_equal(rows, fit['train_rows'][selected])
    weights = burst.first.weights(*(fit[key + x][selected] for x in ('conditions', 'groups', 'weights')))
    arrays = {k: [] for k in ('probability', 'density', 'interval_count')}
    fingerprints = json.loads(str(fit['mat_sources_json']))
    for name in str(fit['pair']).split('/'):
        counts, total, number = recording_counts(name, fingerprints[name])
        numerator = weights @ counts[rows]
        denominator = weights @ total[rows]
        arrays['probability'].append(numerator / denominator)
        arrays['density'].append(numerator / (.25 * number))
        arrays['interval_count'].append(denominator)
    return arrays


def raw_reports(path, stage, parameters, weights):
    reports = []
    with np.load(path, allow_pickle=False) as z:
        for g in (0, 1):
            prefix = f'{PREFIXES[stage]}{g}_'
            area = z[prefix + 'network_observed_area']
            inhibitory = z[prefix + 'network_inhibitory']
            exact(z[prefix + 'network_readout_indices'], np.arange(len(area)), 'observed readout identity')
            reports.append(event_stats(events(z, prefix), area, inhibitory, parameters, weights))
    return reports


def rate(rows):
    return np.asarray([row['rate_hz'] for row in rows])


def passes_gate(control, candidate, dc_residual):
    return bool(np.all(abs(dc_residual) <= 1. + 1e-10)
                and all(candidate[k] for k in ('relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass',
                                               'dependency_valid', 'shape_valid', 'direct_timing_valid'))
                and control['pre_fine_mae'] - candidate['pre_fine_mae'] > 1e-10
                and all(candidate[k] <= control[k] + limit + 1e-10
                        for k, limit in dict(MARGINS, pre_isi10_mae=.01, pre_band25_mae=.01).items()))


def area_trajectory(probes, history, target, initial_offsets, initial_slope):
    """Reconstruct the rate-only bounded candidate choices with graph-averaged rates."""
    assert 1 <= len(probes) == len(history) <= 3
    offsets = initial_offsets
    last = None
    keys = []
    for index, (probe, row) in enumerate(zip(probes, history)):
        current = rate(probe['reports']).mean(0)
        residual = current - target
        slope = initial_slope
        if last is not None:
            last_offsets, last_rates = last
            delta = offsets - last_offsets
            secant = np.divide(current - last_rates, delta, out=np.full(2, np.nan), where=abs(delta) >= 1.)
            slope = np.where(np.isfinite(secant) & (secant >= .025), secant, initial_slope)
        proposal = np.clip(offsets - residual / slope, -120., 120.)
        worst = np.max(abs(residual))
        matched = worst <= 1. + 1e-10
        keys.append((worst, np.linalg.norm(offsets), index))
        assert row['probe_index'] == probe['setting']['probe_index'] == index
        close(row['dc_offsets_pa'], offsets, 'trajectory offsets')
        close(probe['setting']['dc_offsets_pa'], offsets, 'physical probe offsets')
        close(row['mean_e_pre_rates_hz'], current, 'trajectory raw observed-E rates')
        close(row['residual_hz'], residual, 'trajectory rate residual')
        close(row['slope_hz_per_pa'], slope, 'trajectory slope')
        close(row['proposed_dc_offsets_pa'], proposal, 'bounded next proposal')
        assert bool(row['matched']) == matched
        stop = matched or index == 2 or np.array_equal(proposal, offsets)
        assert stop == (index == len(probes) - 1)
        last = (offsets, current)
        offsets = proposal
    return keys.index(min(keys))


def recruitment_dynamics(archive, prefix, result, parameters, constants, replay_noise):
    """Audit END spike recruitment, START-state traces and dendritic current."""
    def get(key):
        return archive[prefix + key]

    dt = parameters.dt_s
    nsteps = int(round((parameters.end_s - parameters.start_s) / dt))
    targets = get('dendritic_target_units')
    ntrials = int(get('n_trials'))
    nobs = len(get('network_observed_area'))
    inhibitory = get('network_inhibitory')
    exact(targets, np.flatnonzero(~inhibitory[:nobs]), 'stateburst assigned to every observed E cell')
    step, trial, unit = result
    recruited = tuple(get('dendritic_recruitment_' + name) for name in ('step', 'trial', 'unit'))
    rs, rt, ru = recruited
    strengths = get('dendritic_recruitment_strength')
    total = len(inhibitory)

    def key(s, t, u):
        return (s.astype(np.int64) * ntrials + t) * total + u

    assert np.all(np.isin(ru, targets)) and len(np.unique(key(*recruited))) == len(rs)
    assert strengths.shape == rs.shape and np.all((strengths >= constants['RECRUITMENT_MIN']) & (strengths <= 1.))
    assert np.all(np.isin(key(*recruited), key(*result), assume_unique=True))
    saved = np.rint((get('trace_times_s') - parameters.start_s) / dt).astype(int)

    # Last recruitment event sets availability to zero. A cell is eligible
    # only when its START state has recovered from that earlier event.
    cell = rt.astype(np.int64) * total + ru
    order = np.lexsort((rs, cell))
    same = cell[order][1:] == cell[order][:-1]
    prior_age = np.diff(rs[order])[same] - 1
    readiness_tau = constants['READINESS_TAU_S']
    recruitment_tau = constants['RECRUITMENT_TAU_S']
    assert np.all(-np.expm1(-prior_age * dt / readiness_tau) >= constants['READINESS_THRESHOLD'])
    last_event = np.full((ntrials, total), -1, dtype=int)
    np.maximum.at(last_event, (rt, ru), rs)
    last_strength = np.zeros((ntrials, total))
    is_latest = rs == last_event[rt, ru]
    last_strength[rt[is_latest], ru[is_latest]] = strengths[is_latest]
    age = nsteps - last_event[:, targets]
    valid = last_event[:, targets] >= 0
    final_r = last_strength[:, targets] * np.exp(-age * dt / recruitment_tau)
    final_h = np.where(valid, -np.expm1(-age * dt / readiness_tau), 1.)
    close(get('dendritic_recruitment_final'), final_r, 'all-trial recruitment decay', atol=1e-12)
    close(get('dendritic_readiness_final'), final_h, 'all-trial readiness recovery', atol=1e-12)

    first_trial = rt == 0
    last = np.full((nsteps + 1, len(targets)), -1, dtype=int)
    strength_grid = np.zeros_like(last, dtype=float)
    last[rs[first_trial], np.searchsorted(targets, ru[first_trial])] = rs[first_trial]
    strength_grid[rs[first_trial], np.searchsorted(targets, ru[first_trial])] = strengths[first_trial]
    last = np.maximum.accumulate(last, axis=0)
    age = saved[:, None] - last[saved]
    valid = last[saved] >= 0
    last_strength_trace = strength_grid[np.maximum(last[saved], 0), np.arange(len(targets))]
    expected_r = last_strength_trace * np.exp(-age * dt / recruitment_tau)
    expected_h = np.where(valid, -np.expm1(-age * dt / readiness_tau), 1.)
    close(get('dendritic_recruitment_trace'), expected_r, 'first trial START recruitment trace', atol=1e-12)
    close(get('dendritic_readiness_trace'), expected_h, 'first trial START readiness trace', atol=1e-12)
    own = (trial == 0) & np.isin(unit, targets)
    bap_impulse = np.zeros_like(last, dtype=float)
    bap_impulse[step[own], np.searchsorted(targets, unit[own])] = constants['BAP_JUMP_NS']
    bap = lfilter([1.], [1., -np.exp(-dt / constants['BAP_TAU_S'])], bap_impulse, axis=0)
    close(get('dendritic_bap_trace_ns'), bap[saved], 'own-spike END-to-START bAP', atol=1e-10)
    voltage = get('dendritic_voltage_trace_mv')
    availability = get('dendritic_availability_trace')
    assert np.isfinite(voltage).all() and np.all((availability >= 0.) & (availability <= 1.))
    midpoint, slope = constants['activation_midpoint_mv'], constants['activation_slope_mv']
    nap = constants['NAP_MAX_NS'] / (1. + np.exp(-(voltage - midpoint) / slope))
    nap *= availability * expected_r
    close(get('dendritic_nap_trace_ns'), nap, 'voltage-dependent recruitment conductance', atol=1e-10)
    soma = get('voltage_trace_mv')[:, targets]
    coupling = constants['AXIAL_NS']
    axial = get('dendritic_axial_to_soma_trace_pa')
    assert np.all(abs(axial - coupling * (voltage - soma)) <= coupling * np.abs(np.spacing(soma)) * .5 + 1e-9)
    expected_current = (get('network_baseline_current_pa') + get('visual_current_trace_pa') +
                        parameters.noise_sd_pa * get('noise_trace') - get('adaptation_trace_pa') +
                        get('feedback_fast_trace_pa') - get('feedback_slow_trace_pa'))
    expected_current[:, targets] += axial
    np.testing.assert_allclose(get('current_trace_pa')[:-1], expected_current[:-1], atol=2e-4, rtol=2e-6)

    if replay_noise:
        # Replay only RNG draws and the scalar gate, leaving all spike times
        # fixed to the immutable recorded simulation output.
        rng = np.random.default_rng(int(get('simulation_seed')))
        private = rng.normal(size=(ntrials, nobs))
        rng.normal(size=(ntrials, 1))
        rho = np.exp(-dt / parameters.noise_tau_s)
        innovation = np.sqrt(1. - rho * rho)
        own = np.isin(unit, targets)
        committed = dict(zip(key(*recruited).tolist(), strengths.tolist()))
        boundaries = np.searchsorted(step[own], np.arange(nsteps + 2))
        tr, un = trial[own], unit[own]
        last_end = np.full((ntrials, nobs), -1, dtype=int)
        for k in range(nsteps):
            private = rho * private + innovation * rng.normal(size=private.shape)
            rng.normal(size=(ntrials, 1))
            t = tr[boundaries[k + 1]:boundaries[k + 2]]
            u = un[boundaries[k + 1]:boundaries[k + 2]]
            if len(t):
                earlier = last_end[t, u]
                ready = np.where(earlier >= 0, -np.expm1(-(k - earlier) * dt / readiness_tau), 1.)
                use = (ready >= constants['READINESS_THRESHOLD']) & (private[t, u] >= constants['DRIVE_THRESHOLD'])
                keys = key(np.full(np.count_nonzero(use), k + 1), t[use], u[use])
                drive = private[t[use], u[use]] - constants['DRIVE_THRESHOLD']
                actual_strength = constants['RECRUITMENT_MIN'] + (1. - constants['RECRUITMENT_MIN']) * (
                    -np.expm1(-drive / constants['DRIVE_SCALE']))
                close([committed.pop(int(code)) for code in keys], actual_strength, 'END gate strength', atol=1e-12)
                last_end[t[use], u[use]] = k + 1
        assert not committed
    return int(len(rs))


def audit_raw(path, digest, parameters, effective_source, comparison_source, base_source,
              model_source, inspect_states=False, replay_noise=False):
    path = Path(path)
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    assert journal['provenance']['source_sha256'][str(model_source)] == sha(model_source)
    reports = []
    reconstructed_events = 0
    with (np.load(path, allow_pickle=False) as z, np.load(comparison_source, allow_pickle=False) as comparison,
          np.load(base_source, allow_pickle=False) as base):
        stage = str(z['stage'])
        setting = json.loads(str(z['setting_json']))
        assert journal['provenance']['stage'] == stage and journal['provenance']['setting'] == setting
        assert str(z['parent_effective_stage_archive_path']) == str(effective_source)
        assert str(z['parent_effective_stage_archive_sha256']) == sha(effective_source)
        offsets = np.asarray(setting['dc_offsets_pa'])
        assert offsets.shape == (2,) and np.all(np.isfinite(offsets)) and np.all(abs(offsets) <= 120.)
        for key in ('sim_conditions', 'sim_groups', 'sim_weights', 'graph_seeds', 'simulation_seeds'):
            exact(z[key], comparison[key], f'shared pairing {key}')
        weights = balanced_weights(z)
        for g in (0, 1):
            prefix = f'{PREFIXES[stage]}{g}_'
            area = z['area']
            inhibitory = z[prefix + 'network_inhibitory']
            assert str(z[prefix + 'dendritic_mode']) == 'stateburst'
            exact(z[prefix + 'network_readout_indices'], np.arange(len(area)), 'observed readout identity')
            for key in ('area', 'inhibitory', 'active_weights_exc_ns', 'active_weights_inh_ns', 'readout_indices',
                        'graph_seed', 'channel_delays_s', 'visual_current_exc_pa', 'visual_current_inh_pa'):
                exact(z[prefix + 'network_' + key], comparison[prefix + 'network_' + key], 'retained graph ' + key)
            verify_no_cross_edges(z, prefix, area)
            additional = np.zeros(len(inhibitory))
            additional[:len(area)] = (~inhibitory[:len(area)]) * offsets[area]
            close(z[prefix + 'additional_dc_by_unit_pa'], additional, 'DC applied only to observed E')
            original = base[prefix + 'network_baseline_current_pa'].copy()
            delta_key = prefix + 'additional_dc_by_unit_pa'
            if delta_key in base:
                original -= base[delta_key]
            close(z[prefix + 'network_baseline_current_pa'], original + additional, 'frozen soma input plus bounded DC')
            result = events(z, prefix)
            reports.append(event_stats(result, area, inhibitory, parameters, weights))
            if inspect_states:
                for key in ('private_noise_trace', 'noise_trace', 'state_global_trace', 'state_regional_trace'):
                    exact(z[prefix + key], comparison[prefix + key], f'paired noise trace {key}')
                reconstructed_events += recruitment_dynamics(z, prefix, result, parameters, CONSTANTS,
                                                             replay_noise and g == 0)
        for key, value in fine_arrays(reports).items():
            close(z['graph_pre_fine_' + key], value, 'saved raw fine interval ' + key)
        close(z['observed_e_pre_rates_hz'], rate(reports), 'saved raw observed E PRE rates')
    return dict(reports=reports, setting=setting, reconstructed_events=reconstructed_events, archive=path)


def previous_inputs(fit, stage):
    """Get stage-matched effective and diagnostic branches from the frozen fit."""
    if stage == 'inner':
        selected = json.loads(str(fit['matching_trajectory_json']))['selected']
        candidate = selected['archive_path'], selected['archive_sha256']
        target = candidate if bool(fit['promotion_pass']) else (
            str(fit['inner_comparator_archive_paths'][0]), str(fit['inner_comparator_archive_sha256'][0]))
        branches = target, candidate
    else:
        path_key, hash_key = ('train_archive_paths', 'train_archive_sha256') if stage == 'train' else ('archive_paths', 'archive_sha256')
        branches = [(str(fit[path_key][i]), str(fit[hash_key][i])) for i in (4, 3)]
    for filename, digest in branches:
        assert sha(filename) == digest
    return [Path(file) for file, _ in branches], [digest for _, digest in branches]


def pre_dendritic_base(fit):
    """Recover the untouched soma baseline from the older passive branch."""
    old = Path(str(fit['parent_dendritic_fit_path']))
    assert sha(old) == str(fit['parent_dendritic_fit_sha256'])
    with np.load(old, allow_pickle=False) as z:
        basename = old.name.replace('_fit.npz', '_inherited_control_inner_raw.npz')
        paths = dict(inner=next(Path(str(p)) for p in z['inner_archive_paths'] if Path(str(p)).name == basename),
                     train=Path(str(z['train_archive_paths'][1])), outer=Path(str(z['archive_paths'][1])))
        hashes = {str(p): str(h) for pp, hh in (('inner_archive_paths', 'inner_archive_sha256'),
                    ('train_archive_paths', 'train_archive_sha256'), ('archive_paths', 'archive_sha256'))
                  for p, h in zip(z[pp], z[hh])}
    for path in paths.values():
        assert sha(path) == hashes[str(path)]
    return paths


def check_row(row, draws, reference, coarse):
    fine = fine_arrays(draws)['probability']
    close(row['pre_fine_mae'], abs(fine - reference['probability']).mean(), 'raw fine training MAE')
    close(row['observed_e_pre_rates_hz'], rate(draws), 'raw training E rate')
    for key, bands, reference_band in (('pre_band25_mae', (.002, .005), coarse['band_probability']),
                                       ('pre_isi10_mae', (0., .010), coarse['isi_probability'])):
        index = 1 if bands[0] == .002 else 3
        observed = np.asarray([r['intervals'][bands][0] for r in draws])
        close(row[key], abs(observed - np.asarray(reference_band)[0, :, index]).mean(), 'raw coarse training MAE')


def check_stage_rows(saved_rows, branches, reference, coarse):
    for row, draws in zip(saved_rows, branches):
        check_row(row, draws, reference, coarse)
        delta = (rate(draws) - rate(branches[0])).mean(0)
        close(row['e_pre_rate_residual_hz'], delta, 'raw gate rate residual')
        assert passes_gate(saved_rows[0], row, delta) == bool(row['eligible'])
    return bool(saved_rows[-1]['eligible'])


def audit_case(path, digest, inventory, parent_manifest, model_source, inspect_states, replay_noise):
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    with np.load(path, allow_pickle=False) as fit:
        p = Parameters(**json.loads(str(fit['parameters_json'])))
        previous = Path(str(fit['parent_mixed_fit_path']))
        assert sha(previous) == parent_manifest['output_fit_sha256'][previous.name] == str(fit['parent_mixed_fit_sha256'])
        with np.load(previous, allow_pickle=False) as old:
            former = {stage: previous_inputs(old, stage) for stage in ('inner', 'train', 'outer')}
            bases = pre_dendritic_base(old)
            initial_slope = old['matching_initial_control_slope_hz_per_pa']
            for key in ('area', 'readout_indices', 'train_rows', 'test_rows', 'inner_fit_rows', 'inner_val_rows',
                        'sim_weights', 'sim_train_weights', 'inner_simulation_seeds', 'real_outer_fastburst_json',
                        'real_training_fastburst_json'):
                exact(fit[key], old[key], 'frozen parent ' + key)
        exact(fit['variant_names'], MODES, 'public arms')
        exact(fit['fine_band_edges_ms'], [2., 3., 4., 5.], 'three locked timing bands')
        assert json.loads(str(fit['guard_margins_json'])) == MARGINS
        close(fit['matching_initial_control_slope_hz_per_pa'], initial_slope, 'frozen initial rate slopes')
        initial_offsets = fit['matching_initial_dc_offsets_pa']
        exact(initial_offsets, [50., 50.], 'initial offsets frozen before fitting')
        real = {stage: recording_reference(fit, stage) for stage in former}
        comp = {stage: [raw_reports(file, stage, p, stage_weights(fit, stage)) for file in paths]
                for stage, (paths, _) in former.items()}
        paths, digests = former['inner']
        exact(fit['inner_comparator_archive_paths'], list(map(str, paths)), 'actual INNER comparator paths')
        exact(fit['inner_comparator_archive_sha256'], digests, 'actual INNER comparator hashes')
        raw_paths = list(map(str, fit['inner_archive_paths']))
        probes = [audit_raw(name, inventory[name], p, *paths, bases['inner'], model_source) for name in raw_paths]
        targets = rate(comp['inner'][0]).mean(0)
        close(fit['matching_control_target_e_pre_rates_hz'], targets, 'cached effective raw INNER target')
        trajectory = json.loads(str(fit['matching_trajectory_json']))
        chosen = area_trajectory(probes, trajectory['history'], targets, initial_offsets, initial_slope)
        assert chosen == int(trajectory['selected_probe_index'])
        assert str(probes[chosen]['archive']) == trajectory['selected']['archive_path']
        selected = probes[chosen]['setting']['dc_offsets_pa']
        exact(fit['stateburst_dc_offsets_pa'], selected, 'selected INNER offset')
        with np.load(probes[chosen]['archive'], allow_pickle=False) as z:
            inner_coarse = json.loads(str(z['direct_reference_json']))
            for key, value in real['inner'].items():
                close(z['real_pre_fine_' + key], value, 'MAT-independent fine INNER target')
        inner = [*comp['inner'], probes[chosen]['reports']]
        inner_ok = check_stage_rows(json.loads(str(fit['inner_statistics_json'])), inner, real['inner'], inner_coarse)
        promoted = bool(fit['promotion_pass'])
        reconstructed = 0
        for stage, scope, key, hash_key in (('train', 'training', 'train_archive_paths', 'train_archive_sha256'),
                                             ('outer', 'outer', 'archive_paths', 'archive_sha256')):
            paths, digests = former[stage]
            exact(fit[key][:2], list(map(str, paths)), 'frozen cached comparator sources')
            exact(fit[hash_key][:2], digests, 'frozen cached comparator hashes')
            candidate = str(fit[key][2])
            raw_paths.append(candidate)
            assert str(fit[hash_key][2]) == inventory[candidate]
            output = audit_raw(candidate, inventory[candidate], p, *paths, bases[stage], model_source,
                               inspect_states=inspect_states and stage == 'outer',
                               replay_noise=replay_noise and stage == 'outer')
            reconstructed += output['reconstructed_events']
            exact(output['setting']['dc_offsets_pa'], selected, 'fixed INNER offsets in TRAIN/OUTER')
            draws = [*comp[stage], output['reports']]
            expected_use = 2 if promoted else 0
            assert str(fit[key][-1]) == str(fit[key][expected_use]) == str(fit[f'effective_{stage}_archive_path'])
            assert sha(str(fit[key][-1])) == str(fit[f'effective_{stage}_archive_sha256'])
            draws.append(draws[expected_use])
            for metric in ('probability', 'density', 'interval_count'):
                saved = json.loads(str(fit[f'real_{scope}_fine_json']))['pre_fine_' + metric]
                close(saved, real[stage][metric], 'independent MAT fine ' + metric)
                actual = [fine_arrays(arm)[metric] for arm in draws]
                close(fit[f'all_{scope}_pre_fine_{metric}'], actual, f'independent raw {scope} {metric}')
            close(fit[f'all_{scope}_observed_e_pre_rates_hz'], [rate(arm) for arm in draws], 'public observed-E PRE rates')
            if stage == 'train':
                coarse = json.loads(str(fit['real_training_fastburst_json']))
                train_ok = check_stage_rows(json.loads(str(fit['final_training_statistics_json'])), draws[:3], real[stage], coarse)
            else:
                for i, arm in enumerate(draws):
                    fine = fine_arrays(arm)['probability']
                    mae = abs(fine - real[stage]['probability']).mean((1, 2))
                    for g, row in enumerate(journal['result']['outer'][i*2:i*2+2]):
                        assert row['model'] == MODES[i]
                        close(row['pre_fine_mae'], mae[g], 'public OUTER PRE fine MAE')
        assert promoted == (inner_ok and train_ok)
        assert inner_ok == bool(fit['inner_stateburst_eligible'])
        assert train_ok == bool(fit['train_stateburst_eligible'])
        assert set(raw_paths) == set(journal['archive_sha256'])
        for name, digest in journal['archive_sha256'].items():
            assert inventory[name] == digest
        return dict(pair=str(fit['pair']), fold=int(fit['fold']), promotion=promoted, inner_eligible=inner_ok,
                    train_eligible=train_ok, number_of_probes=len(probes), state_events_audited=reconstructed), raw_paths, journal['result']


def main():
    import mechanistic_stateburst_experiment as experiment

    model_source = Path(experiment.engine.__file__)
    folder = experiment.OUT
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    assert manifest['status'] == 'complete' and manifest['script_sha256'] == sha(experiment.__file__)
    assert manifest['input_sha256'][str(model_source)] == sha(model_source)
    provenance = folder / 'execution_provenance.json'
    assert read_json(provenance) == {key: manifest[key] for key in ('script_sha256', 'input_sha256')}
    ancestor_manifest = read_json(experiment.mixed.OUT / 'manifest.json')
    inventory = {str(folder / name): digest
                 for key in ('inner_output_sha256', 'train_output_sha256', 'raw_output_sha256')
                 for name, digest in manifest[key].items()}
    fits = manifest['output_fit_sha256']
    tables = {key: [] for key in ('inner_candidates', 'matching_probes', 'final_training', 'outer_metrics', 'selection')}
    cases, audited = [], set()
    for i, pair in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            name = f'{"_".join(pair)}_fold{fold}_fit.npz'
            case, archives, result = audit_case(folder / name, fits[name], inventory, ancestor_manifest, model_source,
                                                 inspect_states=fold == 0, replay_noise=i == 0 and fold == 0)
            cases.append(case)
            audited.update(archives)
            tables['selection'].append(result['choice'])
            for key in ('inner_candidates', 'matching_probes', 'final_training'):
                tables[key].extend(result[key])
            tables['outer_metrics'].extend(result['outer'])
            print(json.dumps(dict(status='stateburst_case_pass', **case)), flush=True)
    assert len(cases) == len(fits) == 16 and audited == set(inventory)
    assert 2 * len(inventory) == manifest['actual_network_runs']
    for key, rows in tables.items():
        csv_check(folder / (key + '.csv'), rows)
    inputs = dict(inventory)
    inputs.update({str(folder / name): digest for name, digest in fits.items()})
    for path in tuple(inputs):
        sidecar = journal_path(Path(path))
        inputs[str(sidecar)] = sha(sidecar)
    for path in (manifest_path, provenance, *[folder / (key + '.csv') for key in tables]):
        inputs[str(path)] = sha(path)
    summary = dict(all_checks_passed=True, fits=len(cases), raw_archives=len(inventory), physical_runs=2 * len(inventory),
                   representative_physics_graphs=8, full_private_rng_replays=1,
                   state_events_audited=sum(c['state_events_audited'] for c in cases),
                   promotion_count=sum(c['promotion'] for c in cases),
                   inner_eligible=sum(c['inner_eligible'] for c in cases),
                   train_eligible=sum(c['train_eligible'] for c in cases), cases=cases,
                   csv_rows={key: len(rows) for key, rows in tables.items()},
                   source_sha256={str(path): sha(path) for path in (__file__, model_source, experiment.__file__)},
                   input_sha256=inputs,
                   scope='Independent original MAT and simulated PRE timing bands, raw E PRE rates, fixed graph and bounded E DC, '
                         'rate-only probe search and both train gates, exact cached comparator and effective source maps. '
                         'Eight representative OUTER graphs check recruitment subset, readiness, NaP, bAP, axial and soma currents; '
                         'one replays every private-noise gate decision and strength on frozen actual spikes. '
                         'Other collateral measures use persisted values when independently applying the locked guards.')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'final_audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: summary[key] for key in ('all_checks_passed', 'fits', 'raw_archives', 'physical_runs',
                       'representative_physics_graphs', 'full_private_rng_replays', 'promotion_count')}), flush=True)


if __name__ == '__main__':
    main()
