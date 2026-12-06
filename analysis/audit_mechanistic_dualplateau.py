"""Independently verify dual dendritic recruitment, timing and effective sources."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_activityburst import (
    ACTIVITY_HALF_HZ, ACTIVITY_TAU_S, CONSTANTS, FACILITATION_FLOOR,
    MARGINS, PREFIXES, Parameters, area_trajectory, balanced_weights,
    close, csv_check, events, exact, exact_activity_dynamics, journal_path,
    rate, read_json, recruitment_dynamics, sha, stage_weights, verify_no_cross_edges,
)
from audit_mechanistic_stateburst import burst
from paired_area_followup import load


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/mechanistic_dualplateau_audit'
MODES = ('inherited_control', 'activityburst_diagnostic', 'dualplateau_candidate', 'effective_selected')
EDGES = np.array([.002, .003, .004, .005, .010])
PLATEAU = dict(PLATEAU_RISE_S=.0025, PLATEAU_DECAY_S=.006, PLATEAU_RECOVERY_S=.045,
               PLATEAU_READY_THRESHOLD=.65, PLATEAU_MAX_NS=9., PLATEAU_DRIVE_MIN=.55,
               PLATEAU_DRIVE_SCALE=.8, PLATEAU_BASE_STRENGTH=.65, PLATEAU_ACTIVITY_FLOOR=.48,
               PLATEAU_ACTIVATION_MV=-60., PLATEAU_ACTIVATION_SLOPE_MV=5.)


def profile(intervals, counts, area_sizes):
    return dict(probability=counts / intervals[..., None],
                density=counts / (.25 * area_sizes[..., None]), interval_count=intervals)


def raw_profile(result, area, inhibitory, p, weights):
    """Use integer event steps and assign only same-unit, same-trial PRE gaps."""
    step, trial, unit = result
    lo, hi = np.rint((np.array([-.25, 0.]) - p.start_s) / p.dt_s).astype(int)
    take = (unit < len(area)) & (step >= lo) & (step < hi)
    step, trial, unit = step[take], trial[take], unit[take]
    exc = ~inhibitory[:len(area)]
    take = exc[unit]
    rate_hz = np.bincount(area[unit[take]], weights=weights[trial[take]], minlength=2) / (
        .25 * np.bincount(area[exc], minlength=2))
    order = np.lexsort((step, unit, trial))
    t, u, s = trial[order], unit[order], step[order]
    same = (t[1:] == t[:-1]) & (u[1:] == u[:-1])
    gaps = np.diff(s)[same]
    assert np.all(gaps >= int(np.ceil(p.refractory_s / p.dt_s - 1e-12)))
    groups = area[u[1:][same]]
    weight = weights[t[1:][same]]
    intervals = np.bincount(groups, weights=weight, minlength=2)
    assert np.all(intervals > 0)
    counts = np.column_stack([
        np.bincount(groups[take], weights=weight[take], minlength=2)
        for low, high in zip(EDGES[:-1], EDGES[1:])
        for take in [(gaps >= low / p.dt_s - 1e-10) & (gaps < high / p.dt_s - 1e-10)]
    ])
    out = profile(intervals, counts, np.bincount(area, minlength=2))
    short = gaps < .01 / p.dt_s - 1e-10
    out['pre_isi10_probability'] = np.bincount(groups[short], weights=weight[short], minlength=2) / intervals
    out['rate_hz'] = rate_hz
    return out


@lru_cache(maxsize=8)
def true_counts(name, digest):
    session = load(name)
    assert session['sha256'] == digest
    totals = np.zeros(len(session['spikes']), dtype=int)
    counts = np.zeros((len(totals), 4), dtype=int)
    edges = np.rint(30_000 * EDGES).astype(np.int64)
    for i, (onset, row) in enumerate(zip(session['ev'][118], session['spikes'])):
        if not np.isfinite(onset):
            continue
        for unit in row:
            ticks = np.rint((unit - onset) * 30_000).astype(np.int64)
            gaps = np.diff(ticks[(-7500 <= ticks) & (ticks < 0)])
            totals[i] += len(gaps)
            counts[i] += np.histogram(gaps, bins=np.r_[edges[:-1], edges[-1] - .5])[0]
    return totals, counts, len(session['labels'])


def true_profile(fit, stage):
    split = 'real_' if stage == 'outer' else 'real_train_'
    index = fit[{'outer': 'test_rows', 'train': 'train_rows', 'inner': 'inner_val_rows'}[stage]]
    selected = np.isin(fit['train_rows'], index) if stage == 'inner' else slice(None)
    w = burst.first.weights(*(fit[split + key][selected] for key in ('conditions', 'groups', 'weights')))
    source = json.loads(str(fit['mat_sources_json']))
    raw = [true_counts(name, source[name]) for name in str(fit['pair']).split('/')]
    return profile(np.array([w @ t[index] for t, _, _ in raw]),
                   np.array([w @ c[index] for _, c, _ in raw]),
                   np.array([n for _, _, n in raw]))


def incumbent_paths(older, stage):
    if stage == 'inner':
        selection = json.loads(str(older['matching_trajectory_json']))['selected']
        candidate = selection['archive_path'], selection['archive_sha256']
        selected = candidate if bool(older['promotion_pass']) else (
            str(older['inner_comparator_archive_paths'][0]), str(older['inner_comparator_archive_sha256'][0]))
        pairs = [selected, candidate]
    else:
        keys = ('train_archive_paths', 'train_archive_sha256') if stage == 'train' else ('archive_paths', 'archive_sha256')
        pairs = [(str(older[keys[0]][i]), str(older[keys[1]][i])) for i in (3, 2)]
    for path, digest in pairs:
        assert sha(path) == digest
    return [Path(path) for path, _ in pairs], [digest for _, digest in pairs]


def read_profiles(path, stage, p, w):
    with np.load(path, allow_pickle=False) as z:
        return [raw_profile(events(z, stem), z[stem + 'network_observed_area'],
                            z[stem + 'network_inhibitory'], p, w)
                for graph in range(2) for stem in [f'{PREFIXES[stage]}{graph}_']]


def independent_gate(control, candidate, rate_residual):
    common = ('relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass',
              'dependency_valid', 'shape_valid', 'direct_timing_valid')
    limits = dict(MARGINS, pre_fine_mae=.005, pre_band25_mae=.01, pre_isi10_mae=.01)
    return bool(np.all(abs(rate_residual) <= 1. + 1e-10) and all(candidate[k] for k in common)
                and control['pre_dual_mae'] - candidate['pre_dual_mae'] > 1e-10
                and control['pre_slow_mae'] - candidate['pre_slow_mae'] > 1e-10
                and all(candidate[k] <= control[k] + value + 1e-10 for k, value in limits.items()))


def dual_errors(reports, true):
    return abs(np.array([r['probability'] for r in reports]) - true['probability']).mean((1, 2))


def check_gate_rows(rows, raw, true, coarse):
    ref_band = np.asarray(coarse['band_probability'])[0, :, 1]
    ref_ten = np.asarray(coarse['isi_probability'])[0, :, 3]
    for row, reports in zip(rows, raw):
        values = np.array([r['probability'] for r in reports])
        close(row['pre_dual_mae'], dual_errors(reports, true).mean(), 'raw four-bin PRE error')
        close(row['pre_slow_mae'], abs(values[..., 3] - true['probability'][..., 3]).mean(), 'raw PRE 5–10 ms error')
        close(row['pre_fine_mae'], abs(values[..., :3] - true['probability'][..., :3]).mean(), 'raw three-bin PRE error')
        close(row['pre_band25_mae'], abs(values[..., :3].sum(-1) - ref_band).mean(), 'coarse PRE [2,5) error')
        close(row['pre_isi10_mae'], abs(np.array([r['pre_isi10_probability'] for r in reports]) - ref_ten).mean(), 'coarse PRE <10 error')
        delta = (rate(reports) - rate(raw[0])).mean(0)
        close(row['observed_e_pre_rates_hz'], rate(reports), 'raw training E rate')
        close(row['e_pre_rate_residual_hz'], delta, 'raw training E rate residual')
        assert independent_gate(rows[0], row, delta) == bool(row['eligible'])
    return bool(rows[-1]['eligible'])


def plateau_dynamics(z, prefix, result, p, constants, replay_noise):
    """Check both slow exponential modes, readiness, voltage gating and source keys."""
    def get(name):
        return z[prefix + name]

    steps = int(round((p.end_s - p.start_s) / p.dt_s))
    trials = int(get('n_trials'))
    area = get('network_observed_area')
    targets = get('dendritic_target_units')
    nobs = len(area)
    step, trial, unit = result
    ps, pt, pu, amp = (get('dendritic_plateau_' + key) for key in ('step', 'trial', 'unit', 'strength'))
    low_amp = constants['PLATEAU_BASE_STRENGTH'] * constants['PLATEAU_ACTIVITY_FLOOR']
    assert np.all(np.isfinite(amp)) and np.all((amp >= low_amp) & (amp <= 1.))

    def key(s, t, u):
        return (s.astype(np.int64) * trials + t) * nobs + u

    plateau_keys = key(ps, pt, pu)
    fast_keys = key(*(get('dendritic_recruitment_' + k) for k in ('step', 'trial', 'unit')))
    assert np.all(np.isin(pu, targets)) and len(np.unique(plateau_keys)) == len(plateau_keys)
    assert not np.intersect1d(plateau_keys, fast_keys, assume_unique=True).size
    own = np.isin(unit, targets)
    assert np.all(np.isin(plateau_keys, key(step[own], trial[own], unit[own]), assume_unique=True))

    dt = p.dt_s
    saved = np.rint((get('trace_times_s') - p.start_s) / dt).astype(int)
    one = pt == 0
    ranks = np.searchsorted(targets, pu)
    impulse = np.zeros((steps + 1, len(targets)))
    np.add.at(impulse, (ps[one], ranks[one]), amp[one])
    traces = {}
    for part in ('rise', 'decay'):
        tau = constants['PLATEAU_' + part.upper() + '_S']
        expected = lfilter([1.], [1., -np.exp(-dt / tau)], impulse, axis=0)
        close(get('dendritic_plateau_' + part + '_trace'), expected[saved], 'slow ' + part + ' trace', atol=1e-12)
        traces[part] = expected[saved]
        final = np.zeros((trials, len(targets)))
        np.add.at(final, (pt, ranks), amp * np.exp(-(steps - ps) * dt / tau))
        close(get('dendritic_plateau_' + part + '_final'), final, 'slow ' + part + ' all-trial endpoint', atol=1e-12)

    recovery = constants['PLATEAU_RECOVERY_S']
    ids = pt * nobs + pu
    order = np.lexsort((ps, ids))
    before = np.diff(ps[order])[np.diff(ids[order]) == 0] - 1
    assert np.all(-np.expm1(-before * dt / recovery) >= constants['PLATEAU_READY_THRESHOLD'])
    last = np.full((trials, len(targets)), -1, dtype=int)
    np.maximum.at(last, (pt, ranks), ps)
    expected_final = np.where(last >= 0, -np.expm1(-(steps - last) * dt / recovery), 1.)
    close(get('dendritic_plateau_ready_final'), expected_final, 'slow all-trial readiness', atol=1e-12)
    seen = np.full_like(impulse, -1, dtype=int)
    seen[ps[one], ranks[one]] = ps[one]
    seen = np.maximum.accumulate(seen, axis=0)[saved]
    expected_ready = np.where(seen >= 0, -np.expm1(-(saved[:, None] - seen) * dt / recovery), 1.)
    close(get('dendritic_plateau_ready_trace'), expected_ready, 'slow START readiness', atol=1e-12)

    rise, decay = (constants['PLATEAU_' + kind + '_S'] for kind in ('RISE', 'DECAY'))
    assert 0. < rise < decay
    peak = np.log(decay / rise) / (1. / rise - 1. / decay)
    scale = constants['PLATEAU_MAX_NS'] / (np.exp(-peak / decay) - np.exp(-peak / rise))
    voltage = get('dendritic_voltage_trace_mv')
    activate = 1. / (1. + np.exp(-(voltage - constants['PLATEAU_ACTIVATION_MV']) / constants['PLATEAU_ACTIVATION_SLOPE_MV']))
    slow_ns = scale * (traces['decay'] - traces['rise']) * activate
    assert np.min(slow_ns) >= -1e-12
    close(get('dendritic_plateau_conductance_trace_ns'), slow_ns, 'normalized voltage-gated slow conductance', atol=1e-11)

    if np.all(np.diff(saved) == 1):
        # The full-rate synthetic fixture allows direct verification that both
        # conductances drive the physical dendrite integrator.
        bap = get('dendritic_bap_trace_ns')[:-1].copy()
        ratio = dt / CONSTANTS['BAP_TAU_S']
        bap *= -np.expm1(-ratio) / ratio
        active = (get('dendritic_nap_trace_ns') + slow_ns)[:-1]
        total = 5. + bap + active
        equilibrium = (5. * p.rest_mv + bap * 35. + active * 55. - get('dendritic_axial_to_soma_trace_pa')[:-1]) / total
        actual = equilibrium + (voltage[:-1] - equilibrium) * np.exp(-total * dt * 1000. / 40.)
        close(voltage[1:], actual, 'dendritic integration includes fast and slow conductances', atol=1e-11)

    if replay_noise:
        replay_slow_gate(z, prefix, result, p, constants, plateau_keys, amp)
    return int(len(ps))


def replay_slow_gate(z, prefix, result, p, constants, plateau_keys, amplitudes):
    """Replay private OU noise and slow own-spike state against archived spike keys."""
    step, trial, unit = result
    targets = z[prefix + 'dendritic_target_units']
    nobs = len(z[prefix + 'network_observed_area'])
    trials = int(z[prefix + 'n_trials'])
    steps = int(round((p.end_s - p.start_s) / p.dt_s))
    rng = np.random.default_rng(int(z[prefix + 'simulation_seed']))
    private = rng.normal(size=(trials, nobs))
    rng.normal(size=(trials, 1))
    rho = np.exp(-p.dt_s / p.noise_tau_s)
    innovation = np.sqrt(1. - rho * rho)
    retained = np.exp(-p.dt_s / ACTIVITY_TAU_S)
    jump = -np.expm1(-p.dt_s / ACTIVITY_TAU_S) / p.dt_s
    activity = np.zeros_like(private)
    latest = np.full((trials, nobs), -1, dtype=int)
    needed = dict(zip(plateau_keys.tolist(), amplitudes))
    is_own = np.isin(unit, targets)
    slices = np.searchsorted(step[is_own], np.arange(steps + 2))
    own_trial, own_unit = trial[is_own], unit[is_own]
    for k in range(steps):
        private = rho * private + innovation * rng.normal(size=private.shape)
        rng.normal(size=(trials, 1))
        t, u = (value[slices[k + 1]:slices[k + 2]] for value in (own_trial, own_unit))
        value = private[t, u]
        earlier = latest[t, u]
        ready = np.where(earlier >= 0, -np.expm1(-(k - earlier) * p.dt_s / constants['PLATEAU_RECOVERY_S']), 1.)
        keep = ((value >= constants['PLATEAU_DRIVE_MIN']) & (value < CONSTANTS['DRIVE_THRESHOLD'])
                & (ready >= constants['PLATEAU_READY_THRESHOLD']))
        if np.any(keep):
            x = activity[t[keep], u[keep]] ** 5
            gain_fast = FACILITATION_FLOOR + (1. - FACILITATION_FLOOR) * x / (x + ACTIVITY_HALF_HZ ** 5)
            gain = constants['PLATEAU_ACTIVITY_FLOOR'] + (1. - constants['PLATEAU_ACTIVITY_FLOOR']) * gain_fast
            drive = value[keep] - constants['PLATEAU_DRIVE_MIN']
            floor = constants['PLATEAU_BASE_STRENGTH']
            prototype = floor + (1. - floor) * -np.expm1(-drive / constants['PLATEAU_DRIVE_SCALE'])
            keys = ((k + 1) * trials + t[keep]) * nobs + u[keep]
            close([needed.pop(int(code)) for code in keys], prototype * gain, 'complete causal dual branch gate replay')
            latest[t[keep], u[keep]] = k + 1
        activity *= retained
        activity[t, u] += jump
    assert not needed


def audit_raw(path, digest, p, incumbent, diagnostic, model_source, inspect_states=False, replay_noise=False):
    path = Path(path)
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    assert journal['provenance']['source_sha256'][str(model_source)] == sha(model_source)
    reports = []
    slow_events = fast_events = 0
    with np.load(path, allow_pickle=False) as z, np.load(diagnostic, allow_pickle=False) as paired:
        stage = str(z['stage'])
        setting = json.loads(str(z['setting_json']))
        assert journal['provenance']['stage'] == stage and journal['provenance']['setting'] == setting
        assert str(z['parent_effective_stage_archive_path']) == str(incumbent)
        assert str(z['parent_effective_stage_archive_sha256']) == sha(incumbent)
        offsets = np.asarray(setting['dc_offsets_pa'])
        assert offsets.shape == (2,) and np.all(np.isfinite(offsets)) and np.all(abs(offsets) <= 120.)
        for key in ('sim_conditions', 'sim_groups', 'sim_weights', 'graph_seeds', 'simulation_seeds'):
            exact(z[key], paired[key], 'same stimulus and graph/noise stream ' + key)
        area = z['area']
        weights = balanced_weights(z)
        for graph in range(2):
            stem = f'{PREFIXES[stage]}{graph}_'
            inhibitory = z[stem + 'network_inhibitory']
            assert str(z[stem + 'dendritic_mode']) == 'dualplateau'
            exact(z[stem + 'network_readout_indices'], np.arange(len(area)), 'physical observed-unit mapping')
            for key in ('area', 'inhibitory', 'active_weights_exc_ns', 'active_weights_inh_ns', 'readout_indices',
                        'graph_seed', 'channel_delays_s', 'visual_current_exc_pa', 'visual_current_inh_pa'):
                exact(z[stem + 'network_' + key], paired[stem + 'network_' + key], 'unchanged network ' + key)
            verify_no_cross_edges(z, stem, area)
            extra = np.zeros(len(inhibitory))
            extra[:len(area)] = (~inhibitory[:len(area)]) * offsets[area]
            close(z[stem + 'additional_dc_by_unit_pa'], extra, 'candidate DC applied only to observed E')
            common = paired[stem + 'network_baseline_current_pa'] - paired[stem + 'additional_dc_by_unit_pa']
            close(z[stem + 'network_baseline_current_pa'], common + extra, 'frozen shared baseline plus bounded DC')
            result = events(z, stem)
            reports.append(raw_profile(result, area, inhibitory, p, weights))
            if inspect_states:
                replay = replay_noise and graph == 0
                for key in ('private_noise_trace', 'noise_trace', 'state_global_trace', 'state_regional_trace'):
                    exact(z[stem + key], paired[stem + key], 'paired noise trace ' + key)
                constants = dict(CONSTANTS, RECRUITMENT_MIN=CONSTANTS['RECRUITMENT_MIN'] * FACILITATION_FLOOR)
                fast_events += recruitment_dynamics(z, stem, result, p, constants, False)
                exact_activity_dynamics(z, stem, result, p, replay)
                slow_events += plateau_dynamics(z, stem, result, p, PLATEAU, replay)
        for key in ('probability', 'density', 'interval_count'):
            close(z['graph_pre_dual_' + key], [r[key] for r in reports], 'saved raw four-bin interval ' + key)
        close(z['observed_e_pre_rates_hz'], rate(reports), 'saved raw observed E PRE rates')
    return dict(reports=reports, setting=setting, archive=path, fast_events=fast_events, slow_events=slow_events)


def audit_case(path, digest, inventory, ancestors, model_source, inspect_states, replay_noise):
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    with np.load(path, allow_pickle=False) as fit:
        p = Parameters(**json.loads(str(fit['parameters_json'])))
        previous = Path(str(fit['parent_activityburst_fit_path']))
        assert sha(previous) == ancestors['output_fit_sha256'][previous.name] == str(fit['parent_activityburst_fit_sha256'])
        with np.load(previous, allow_pickle=False) as old:
            former = {stage: incumbent_paths(old, stage) for stage in ('inner', 'train', 'outer')}
            initial_slope = old['matching_initial_control_slope_hz_per_pa']
            old_offsets = old['activityburst_dc_offsets_pa']
            for key in ('area', 'readout_indices', 'train_rows', 'test_rows', 'inner_fit_rows', 'inner_val_rows',
                        'sim_weights', 'sim_train_weights', 'inner_simulation_seeds', 'real_outer_fastburst_json',
                        'real_training_fastburst_json', 'real_outer_fine_json', 'real_training_fine_json'):
                exact(fit[key], old[key], 'frozen parent ' + key)
        exact(fit['variant_names'], MODES, 'public arms')
        exact(fit['dual_band_edges_ms'], EDGES * 1000., 'four locked timing bands')
        assert json.loads(str(fit['guard_margins_json'])) == MARGINS
        close(fit['matching_initial_control_slope_hz_per_pa'], initial_slope, 'frozen initial rate slopes')
        exact(fit['matching_parent_candidate_dc_offsets_pa'], old_offsets, 'previous candidate DC reference')
        assert float(fit['matching_initial_dc_adjustment_pa']) == -15.
        initial_offsets = fit['matching_initial_dc_offsets_pa']
        exact(initial_offsets, np.clip(old_offsets - 15., -120., 120.), 'fixed clipped initial proposal')
        real = {stage: true_profile(fit, stage) for stage in former}
        comp = {stage: [read_profiles(file, stage, p, stage_weights(fit, stage)) for file in paths]
                for stage, (paths, _) in former.items()}
        paths, hashes = former['inner']
        exact(fit['inner_comparator_archive_paths'], list(map(str, paths)), 'exact INNER comparator paths')
        exact(fit['inner_comparator_archive_sha256'], hashes, 'exact INNER comparator hashes')
        raw_paths = list(map(str, fit['inner_archive_paths']))
        probes = [audit_raw(name, inventory[name], p, *paths, model_source) for name in raw_paths]
        targets = rate(comp['inner'][0]).mean(0)
        close(fit['matching_control_target_e_pre_rates_hz'], targets, 'cached effective raw INNER target')
        trajectory = json.loads(str(fit['matching_trajectory_json']))
        choice = area_trajectory(probes, trajectory['history'], targets, initial_offsets, initial_slope)
        assert choice == int(trajectory['selected_probe_index'])
        assert str(probes[choice]['archive']) == trajectory['selected']['archive_path']
        selected = probes[choice]['setting']['dc_offsets_pa']
        exact(fit['dualplateau_dc_offsets_pa'], selected, 'selected INNER offset')
        with np.load(probes[choice]['archive'], allow_pickle=False) as z:
            inner_coarse = json.loads(str(z['direct_reference_json']))
            for key, value in real['inner'].items():
                close(z['real_pre_dual_' + key], value, 'original MAT fine INNER metrics')
        inner = [*comp['inner'], probes[choice]['reports']]
        inner_ok = check_gate_rows(json.loads(str(fit['inner_statistics_json'])), inner, real['inner'], inner_coarse)
        promoted = bool(fit['promotion_pass'])
        fast_events = slow_events = 0
        for stage, scope, key, hash_key in (('train', 'training', 'train_archive_paths', 'train_archive_sha256'),
                                             ('outer', 'outer', 'archive_paths', 'archive_sha256')):
            paths, hashes = former[stage]
            exact(fit[key][:2], list(map(str, paths)), 'frozen cached comparator sources')
            exact(fit[hash_key][:2], hashes, 'frozen cached comparator hashes')
            candidate = str(fit[key][2])
            raw_paths.append(candidate)
            assert str(fit[hash_key][2]) == inventory[candidate]
            output = audit_raw(candidate, inventory[candidate], p, *paths, model_source,
                               inspect_states=inspect_states and stage == 'outer',
                               replay_noise=replay_noise and stage == 'outer')
            fast_events += output['fast_events']
            slow_events += output['slow_events']
            exact(output['setting']['dc_offsets_pa'], selected, 'fixed INNER offsets in TRAIN/OUTER')
            draws = [*comp[stage], output['reports']]
            use = 2 if promoted else 0
            assert str(fit[key][-1]) == str(fit[key][use]) == str(fit[f'effective_{stage}_archive_path'])
            assert sha(str(fit[key][-1])) == str(fit[f'effective_{stage}_archive_sha256'])
            draws.append(draws[use])
            original = json.loads(str(fit[f'real_{scope}_dual_json']))
            for metric in ('probability', 'density', 'interval_count'):
                close(original['pre_dual_' + metric], real[stage][metric], 'raw original MAT ' + metric)
                close(fit[f'all_{scope}_pre_dual_{metric}'], [[r[metric] for r in arm] for arm in draws],
                      f'independent {scope} {metric}')
            close(fit[f'all_{scope}_observed_e_pre_rates_hz'], [rate(arm) for arm in draws], 'public observed E rates')
            if stage == 'train':
                coarse = json.loads(str(fit['real_training_fastburst_json']))
                train_ok = check_gate_rows(json.loads(str(fit['final_training_statistics_json'])), draws[:3], real[stage], coarse)
            else:
                for i, arm in enumerate(draws):
                    error = dual_errors(arm, real[stage])
                    for graph, row in enumerate(journal['result']['outer'][i*2:i*2+2]):
                        assert row['model'] == MODES[i]
                        close(row['pre_dual_mae'], error[graph], 'public held-out PRE four-bin error')
        assert promoted == (inner_ok and train_ok)
        assert inner_ok == bool(fit['inner_dualplateau_eligible'])
        assert train_ok == bool(fit['train_dualplateau_eligible'])
        assert set(raw_paths) == set(journal['archive_sha256'])
        for name, hashed in journal['archive_sha256'].items():
            assert inventory[name] == hashed
        return dict(pair=str(fit['pair']), fold=int(fit['fold']), promotion=promoted, inner_eligible=inner_ok,
                    train_eligible=train_ok, number_of_probes=len(probes), fast_events_audited=fast_events,
                    slow_events_audited=slow_events), raw_paths, journal['result']


def main():
    import mechanistic_dualplateau_experiment as experiment

    model_source = Path(experiment.engine.__file__)
    folder = experiment.OUT
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    assert manifest['status'] == 'complete' and manifest['script_sha256'] == sha(experiment.__file__)
    assert manifest['input_sha256'][str(model_source)] == sha(model_source)
    for name, value in PLATEAU.items():
        assert float(getattr(experiment.engine, name)) == value
    provenance = folder / 'execution_provenance.json'
    assert read_json(provenance) == {key: manifest[key] for key in ('script_sha256', 'input_sha256')}
    ancestors = read_json(experiment.previous.OUT / 'manifest.json')
    inventory = {str(folder / name): digest
                 for key in ('inner_output_sha256', 'train_output_sha256', 'raw_output_sha256')
                 for name, digest in manifest[key].items()}
    fits = manifest['output_fit_sha256']
    tables = {key: [] for key in ('inner_candidates', 'matching_probes', 'final_training', 'outer_metrics', 'selection')}
    cases, audited = [], set()
    for pair in experiment.fit.coarse.PAIRS:
        for fold in range(4):
            name = f'{"_".join(pair)}_fold{fold}_fit.npz'
            case, archives, result = audit_case(folder / name, fits[name], inventory, ancestors, model_source,
                                                 inspect_states=fold == 0,
                                                 replay_noise=pair == experiment.fit.coarse.PAIRS[-1] and fold == 0)
            cases.append(case)
            audited.update(archives)
            tables['selection'].append(result['choice'])
            for key in ('inner_candidates', 'matching_probes', 'final_training'):
                tables[key].extend(result[key])
            tables['outer_metrics'].extend(result['outer'])
            print(json.dumps(dict(status='dualplateau_case_pass', **case)), flush=True)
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
                   fast_events_audited=sum(c['fast_events_audited'] for c in cases),
                   slow_events_audited=sum(c['slow_events_audited'] for c in cases),
                   promotion_count=sum(c['promotion'] for c in cases),
                   inner_eligible=sum(c['inner_eligible'] for c in cases),
                   train_eligible=sum(c['train_eligible'] for c in cases), cases=cases,
                   csv_rows={key: len(rows) for key, rows in tables.items()},
                   source_sha256={str(path): sha(path) for path in (__file__, model_source, experiment.__file__)},
                   input_sha256=inputs,
                   scope='Independent recording and simulation PRE four-bin intervals and observed E rates. '
                         'Exact frozen graph/DC checks, stage choices, rate-only probes, both train gates and cached source links. '
                         'Eight representative OUTER graphs checked separate fast and slow event clocks, readiness and conductances, '
                         'with a complete private noise gate replay for both branches on one sparse-pair graph. '
                         'Other collateral gate metrics use persisted values.')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'final_audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: summary[key] for key in ('all_checks_passed', 'fits', 'raw_archives', 'physical_runs',
                       'representative_physics_graphs', 'full_private_rng_replays', 'promotion_count')}), flush=True)


if __name__ == '__main__':
    main()
