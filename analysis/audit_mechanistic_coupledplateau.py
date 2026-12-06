"""Independent unit density, causal history and branch verification."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from audit_mechanistic_dualplateau import (
    ACTIVITY_HALF_HZ, ACTIVITY_TAU_S, CONSTANTS, EDGES, FACILITATION_FLOOR, MARGINS,
    PLATEAU, PREFIXES, Parameters, area_trajectory, balanced_weights, burst, close,
    csv_check, dual_errors, events, exact, exact_activity_dynamics, journal_path,
    plateau_dynamics, rate, raw_profile, read_json, recruitment_dynamics, sha,
    stage_weights, true_profile, verify_no_cross_edges,
)
from paired_area_followup import load


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/mechanistic_coupledplateau_audit'
MODES = ('inherited_control', 'dualplateau_diagnostic', 'coupledplateau_candidate', 'effective_selected')
BOUND = .5


def joint_summary(unit_density, areas):
    qualifies = np.column_stack(((unit_density > 0.).all(-1), (unit_density >= BOUND - 1e-12).all(-1)))
    joint = np.array([qualifies[areas == a].mean(0) for a in range(2)])
    return dict(unit_density=unit_density, probability=joint)


def physical_report(result, area, inhibitory, p, weights):
    """Independent integer spike clock with two gaps from the same trial/unit."""
    step, trial, unit = result
    lo, hi = np.rint((np.array([-.25, 0.]) - p.start_s) / p.dt_s).astype(int)
    inside = (unit < len(area)) & (step >= lo) & (step < hi)
    order = np.lexsort((step[inside], unit[inside], trial[inside]))
    s, u, t = (x[inside][order] for x in (step, unit, trial))
    same = (u[1:] == u[:-1]) & (t[1:] == t[:-1])
    gap = np.diff(s)[same]
    u, t = u[1:][same], t[1:][same]
    unit_rates = []
    for lower, upper in ((.002, .004), (.005, .010)):
        take = (gap >= lower / p.dt_s - 1e-10) & (gap < upper / p.dt_s - 1e-10)
        unit_rates.append(np.bincount(u[take], weights=weights[t[take]], minlength=len(area)) / .25)
    part = joint_summary(np.column_stack(unit_rates), area)
    return dict(raw_profile(result, area, inhibitory, p, weights), **{'joint_' + k: v for k, v in part.items()})


@lru_cache(maxsize=8)
def recording_unit_counts(name, digest):
    session = load(name)
    assert session['sha256'] == digest
    ns = len(session['spikes'])
    nu = len(session['labels'])
    counts = np.zeros((ns, nu, 2), dtype=int)
    for i, (onset, row) in enumerate(zip(session['ev'][118], session['spikes'])):
        if not np.isfinite(onset):
            continue
        for u, events_u in enumerate(row):
            ticks = np.rint((events_u - onset) * 30_000).astype(np.int64)
            pre = ticks[(ticks >= -7500) & (ticks < 0)]
            gaps = np.diff(pre)
            counts[i, u, 0] = np.count_nonzero((gaps >= 60) & (gaps < 120))
            counts[i, u, 1] = np.count_nonzero((gaps >= 150) & (gaps < 300))
    return counts


def recording_profile(fit, stage):
    split = 'real_' if stage == 'outer' else 'real_train_'
    rows = fit[{'outer': 'test_rows', 'train': 'train_rows', 'inner': 'inner_val_rows'}[stage]]
    selection = np.isin(fit['train_rows'], rows) if stage == 'inner' else slice(None)
    w = burst.first.weights(*(fit[split + name][selection] for name in ('conditions', 'groups', 'weights')))
    fingerprints = json.loads(str(fit['mat_sources_json']))
    densities = []
    for name in str(fit['pair']).split('/'):
        counts = recording_unit_counts(name, fingerprints[name])[rows]
        densities.append(np.einsum('j,jub->ub', w, counts) / .25)
    answer = joint_summary(np.concatenate(densities, axis=0), fit['area'])
    return dict(true_profile(fit, stage), **{'joint_' + k: v for k, v in answer.items()})


def physical_profiles(path, stage, p, w):
    with np.load(path, allow_pickle=False) as z:
        profiles = []
        for g in range(2):
            stem = f'{PREFIXES[stage]}{g}_'
            profiles.append(physical_report(events(z, stem), z[stem + 'network_observed_area'],
                                            z[stem + 'network_inhibitory'], p, w))
    return profiles


def incumbent_paths(older, stage):
    """Resolve observed prior treatment on each stage without reusing score labels."""
    if stage == 'inner':
        selection = json.loads(str(older['matching_trajectory_json']))['selected']
        candidate = selection['archive_path'], selection['archive_sha256']
        latest = candidate if bool(older['promotion_pass']) else (
            str(older['inner_comparator_archive_paths'][0]), str(older['inner_comparator_archive_sha256'][0]))
        pairs = [latest, candidate]
    else:
        keys = ('train_archive_paths', 'train_archive_sha256') if stage == 'train' else ('archive_paths', 'archive_sha256')
        pairs = [(str(older[keys[0]][i]), str(older[keys[1]][i])) for i in (3, 2)]
    for path, digest in pairs:
        assert sha(path) == digest
    return [Path(path) for path, _ in pairs], [digest for _, digest in pairs]


def passes_gate(control, candidate, residual):
    common = ('relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass',
              'dependency_valid', 'shape_valid', 'direct_timing_valid')
    limits = dict(MARGINS, pre_dual_mae=.005, pre_fine_mae=.005, pre_band25_mae=.01, pre_isi10_mae=.01)
    return bool(np.all(abs(residual) <= 1. + 1e-10) and all(candidate[k] for k in common)
                and control['pre_joint_mae'] - candidate['pre_joint_mae'] > 1e-10
                and all(candidate[k] <= control[k] + delta + 1e-10 for k, delta in limits.items()))


def check_gate_rows(rows, draws, true, coarse):
    ref_25 = np.asarray(coarse['band_probability'])[0, :, 1]
    ref_10 = np.asarray(coarse['isi_probability'])[0, :, 3]
    for row, physical in zip(rows, draws):
        value = np.asarray([r['probability'] for r in physical])
        joint = np.asarray([r['joint_probability'] for r in physical])
        close(row['pre_joint_mae'], abs(joint - true['joint_probability']).mean(), 'raw PRE joint coverage error')
        close(row['pre_dual_mae'], dual_errors(physical, true).mean(), 'raw four-bin PRE error')
        close(row['pre_fine_mae'], abs(value[..., :3] - true['probability'][..., :3]).mean(), 'raw three-bin PRE error')
        close(row['pre_band25_mae'], abs(value[..., :3].sum(-1) - ref_25).mean(), 'raw PRE [2,5) error')
        close(row['pre_isi10_mae'], abs(np.array([r['pre_isi10_probability'] for r in physical]) - ref_10).mean(),
              'raw PRE <10 ms error')
        residual = (rate(physical) - rate(draws[0])).mean(0)
        close(row['observed_e_pre_rates_hz'], rate(physical), 'raw training E rate')
        close(row['e_pre_rate_residual_hz'], residual, 'raw training E rate residual')
        assert bool(row['eligible']) == passes_gate(rows[0], row, residual)
    return bool(rows[-1]['eligible'])


def audit_raw(path, digest, p, incumbent, diagnostic, model_source, inspect_states=False, replay_noise=False):
    path = Path(path)
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    assert journal['provenance']['source_sha256'][str(model_source)] == sha(model_source)
    reports = []
    slow_events = fast_events = coupled_events = 0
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
            assert str(z[stem + 'dendritic_mode']) == 'coupledplateau'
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
            reports.append(physical_report(result, area, inhibitory, p, weights))
            if inspect_states:
                replay = replay_noise and graph == 0
                for key in ('private_noise_trace', 'noise_trace', 'state_global_trace', 'state_regional_trace'):
                    exact(z[stem + key], paired[stem + key], 'paired noise trace ' + key)
                constants = dict(CONSTANTS, RECRUITMENT_MIN=CONSTANTS['RECRUITMENT_MIN'] * FACILITATION_FLOOR)
                fast_events += recruitment_dynamics(z, stem, result, p, constants, False)
                exact_activity_dynamics(z, stem, result, p, replay)
                slow_events += plateau_dynamics(z, stem, result, p, PLATEAU, False)
                coupled_events += priming_dynamics(z, stem, result, p, replay)
        for key in ('probability', 'density', 'interval_count'):
            close(z['graph_pre_dual_' + key], [r[key] for r in reports], 'saved raw four-bin interval ' + key)
        for key, actual in (('coverage', 'joint_probability'), ('density', 'joint_unit_density')):
            close(z['graph_pre_joint_' + key], [r[actual] for r in reports], 'saved raw joint ' + key)
        close(z['observed_e_pre_rates_hz'], rate(reports), 'saved raw observed E PRE rates')
    return dict(reports=reports, setting=setting, archive=path, fast_events=fast_events, slow_events=slow_events,
                coupled_events=coupled_events)


def audit_case(path, digest, inventory, ancestors, model_source, inspect_states, replay_noise):
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    with np.load(path, allow_pickle=False) as fit:
        p = Parameters(**json.loads(str(fit['parameters_json'])))
        former_path = Path(str(fit['parent_dualplateau_fit_path']))
        assert sha(former_path) == ancestors['output_fit_sha256'][former_path.name] == str(fit['parent_dualplateau_fit_sha256'])
        with np.load(former_path, allow_pickle=False) as old:
            former = {stage: incumbent_paths(old, stage) for stage in ('inner', 'train', 'outer')}
            initial_slope = old['matching_initial_control_slope_hz_per_pa']
            old_offsets = old['dualplateau_dc_offsets_pa']
            for key in ('area', 'readout_indices', 'train_rows', 'test_rows', 'inner_fit_rows', 'inner_val_rows',
                        'sim_weights', 'sim_train_weights', 'inner_simulation_seeds', 'real_outer_fastburst_json',
                        'real_training_fastburst_json', 'real_outer_fine_json', 'real_training_fine_json',
                        'real_outer_dual_json', 'real_training_dual_json'):
                exact(fit[key], old[key], 'frozen parent ' + key)
        exact(fit['variant_names'], MODES, 'public arms')
        exact(fit['dual_band_edges_ms'], EDGES * 1000., 'four locked timing bands')
        exact(fit['joint_bands_ms'], [[2., 4.], [5., 10.]], 'per-unit coverage intervals')
        exact(fit['joint_density_cutoffs_per_unit_s'], [0., BOUND], 'separate any and density cutoffs')
        assert json.loads(str(fit['guard_margins_json'])) == MARGINS
        assert float(fit['pre_dual_margin']) == .005
        close(fit['matching_initial_control_slope_hz_per_pa'], initial_slope, 'frozen initial rate slopes')
        exact(fit['matching_parent_candidate_dc_offsets_pa'], old_offsets, 'previous candidate DC reference')
        assert float(fit['matching_initial_dc_adjustment_pa']) == INITIAL_DC_ADJUSTMENT_PA
        initial_offsets = fit['matching_initial_dc_offsets_pa']
        exact(initial_offsets, np.clip(old_offsets + INITIAL_DC_ADJUSTMENT_PA, -120., 120.), 'fixed clipped initial proposal')
        real = {stage: recording_profile(fit, stage) for stage in former}
        comp = {stage: [physical_profiles(file, stage, p, stage_weights(fit, stage)) for file in paths]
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
        exact(fit['coupledplateau_dc_offsets_pa'], selected, 'selected INNER offset')
        with np.load(probes[choice]['archive'], allow_pickle=False) as z:
            inner_coarse = json.loads(str(z['direct_reference_json']))
            for key, actual in (('coverage', 'joint_probability'), ('density', 'joint_unit_density')):
                close(z['real_pre_joint_' + key], real['inner'][actual], 'MAT-independent raw INNER joint ' + key)
        inner = [*comp['inner'], probes[choice]['reports']]
        inner_ok = check_gate_rows(json.loads(str(fit['inner_statistics_json'])), inner, real['inner'], inner_coarse)
        promoted = bool(fit['promotion_pass'])
        fast_events = slow_events = coupled_events = 0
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
            coupled_events += output['coupled_events']
            exact(output['setting']['dc_offsets_pa'], selected, 'fixed INNER offsets in TRAIN/OUTER')
            draws = [*comp[stage], output['reports']]
            use = 2 if promoted else 0
            assert str(fit[key][-1]) == str(fit[key][use]) == str(fit[f'effective_{stage}_archive_path'])
            assert sha(str(fit[key][-1])) == str(fit[f'effective_{stage}_archive_sha256'])
            draws.append(draws[use])
            for metric in ('probability', 'density', 'interval_count'):
                close(fit[f'all_{scope}_pre_dual_{metric}'], [[r[metric] for r in arm] for arm in draws],
                      f'independent {scope} {metric}')
            real_joint = json.loads(str(fit[f'real_{scope}_joint_json']))
            for metric, actual in (('coverage', 'joint_probability'), ('density', 'joint_unit_density')):
                close(real_joint['pre_joint_' + metric], real[stage][actual], 'original MAT joint ' + metric)
                close(fit[f'all_{scope}_pre_joint_{metric}'], [[r[actual] for r in arm] for arm in draws],
                      'simulated ' + scope + ' joint ' + metric)
            close(fit[f'all_{scope}_observed_e_pre_rates_hz'], [rate(arm) for arm in draws], 'public observed E rates')
            if stage == 'train':
                train_coarse = json.loads(str(fit['real_training_fastburst_json']))
                train_ok = check_gate_rows(json.loads(str(fit['final_training_statistics_json'])), draws[:3], real[stage],
                                           train_coarse)
            else:
                for i, arm in enumerate(draws):
                    error = abs(np.asarray([r['joint_probability'] for r in arm]) - real[stage]['joint_probability']).mean((1, 2))
                    for graph, row in enumerate(journal['result']['outer'][i*2:i*2+2]):
                        assert row['model'] == MODES[i]
                        close(row['pre_joint_mae'], error[graph], 'public held-out PRE joint error')
        assert promoted == (inner_ok and train_ok)
        assert inner_ok == bool(fit['inner_coupledplateau_eligible'])
        assert train_ok == bool(fit['train_coupledplateau_eligible'])
        assert set(raw_paths) == set(journal['archive_sha256'])
        for name, hashed in journal['archive_sha256'].items():
            assert inventory[name] == hashed
        return dict(pair=str(fit['pair']), fold=int(fit['fold']), promotion=promoted, inner_eligible=inner_ok,
                    train_eligible=train_ok, number_of_probes=len(probes), fast_events_audited=fast_events,
                    slow_events_audited=slow_events, coupled_events_audited=coupled_events), raw_paths, journal['result']


INITIAL_DC_ADJUSTMENT_PA = 0.
PRIMING = dict(PRIMING_TAU_S=.008, PRIMING_THRESHOLD=.18, PRIMING_DRIVE_MIN=.15,
               PRIMING_ACTIVITY_MIN_HZ=14.)


def priming_dynamics(z, stem, result, p, replay_noise, enabled=True):
    """Reconstruct slow consumption and fast END increments from earlier events."""
    def get(key):
        return z[stem + key]

    targets = get('dendritic_target_units')
    nobs = len(get('network_observed_area'))
    trials = int(get('n_trials'))
    steps = int(round((p.end_s - p.start_s) / p.dt_s))
    trace_steps = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    retained = np.exp(-p.dt_s / PRIMING['PRIMING_TAU_S'])
    ss, st, su, sa = (get('dendritic_plateau_' + name) for name in ('step', 'trial', 'unit', 'strength'))
    fs, ft, fu, fa = (get('dendritic_recruitment_' + name) for name in ('step', 'trial', 'unit', 'strength'))
    tags = get('dendritic_plateau_primed')
    assert tags.dtype.kind == 'b' and tags.shape == ss.shape
    cell = np.r_[st.astype(np.int64) * nobs + su, ft.astype(np.int64) * nobs + fu]
    event_step = np.r_[ss, fs]
    strength = np.r_[sa, fa]
    order = np.lexsort((event_step, cell))
    final = np.zeros((trials, nobs))
    pre_slow = np.zeros(len(ss))
    traces = np.zeros((len(trace_steps), len(targets)))
    groups = np.r_[0, np.flatnonzero(np.diff(cell[order])) + 1, len(order)]
    for lower, upper in zip(groups[:-1], groups[1:]):
        if lower == upper:
            continue
        take = order[lower:upper]
        ident = int(cell[take[0]])
        previous = 0
        state = 0.
        recorded = ident < nobs
        ci = np.searchsorted(targets, ident) if recorded else -1
        for i in take:
            at = int(event_step[i])
            if recorded:
                span = (trace_steps >= previous) & (trace_steps < at)
                traces[span, ci] = state * retained ** (trace_steps[span] - previous)
            pre = state * retained ** (at - 1 - previous)
            if i >= len(ss):
                state = min(1., pre * retained + strength[i])
            else:
                pre_slow[i] = pre
                state = 0.
            previous = at
        if recorded:
            span = trace_steps >= previous
            traces[span, ci] = state * retained ** (trace_steps[span] - previous)
        final.flat[ident] = state * retained ** (steps - previous)
    close(get('dendritic_priming_final'), final[:, targets], 'all-trial fast-to-slow priming endpoint', atol=1e-12)
    close(get('dendritic_priming_trace'), traces, 'first-trial START priming state', atol=1e-12)
    close(get('dendritic_plateau_pre_priming'), pre_slow, 'pre-event priming excluding current END', atol=1e-12)
    assert np.all(pre_slow[tags] >= PRIMING['PRIMING_THRESHOLD'] - 1e-12)
    assert enabled or not tags.any()
    if replay_noise:
        replay_coupled(z, stem, result, p, (fs, ft, fu, fa), (ss, st, su, sa, tags), enabled)
    return int(tags.sum())


def replay_coupled(z, stem, result, p, fast_events, slow_events, enabled):
    """Replay private OU noise and ordinary/primed routing at each own END."""
    step, trial, unit = result
    targets = z[stem + 'dendritic_target_units']
    nobs = len(z[stem + 'network_observed_area'])
    trials = int(z[stem + 'n_trials'])
    ns = int(round((p.end_s - p.start_s) / p.dt_s))
    rng = np.random.default_rng(int(z[stem + 'simulation_seed']))
    private = rng.normal(size=(trials, nobs))
    rng.normal(size=(trials, 1))
    rho = np.exp(-p.dt_s / p.noise_tau_s)
    innovation = np.sqrt(1. - rho * rho)
    priming_decay = np.exp(-p.dt_s / PRIMING['PRIMING_TAU_S'])
    activity_decay = np.exp(-p.dt_s / ACTIVITY_TAU_S)
    activity_jump = -np.expm1(-p.dt_s / ACTIVITY_TAU_S) / p.dt_s
    activity, priming = np.zeros_like(private), np.zeros_like(private)
    latest = np.full((trials, nobs), -1, dtype=int)

    def key(s, t, u):
        return (s.astype(np.int64) * trials + t) * nobs + u

    ss, st, su, sa, tags = slow_events
    fs, ft, fu, fa = fast_events
    expected = dict(zip(key(ss, st, su).tolist(), zip(sa.tolist(), tags.tolist())))
    fast = dict(zip(key(fs, ft, fu).tolist(), fa.tolist()))
    own = np.isin(unit, targets)
    index = np.searchsorted(step[own], np.arange(ns + 2))
    t_own, u_own = trial[own], unit[own]
    for k in range(ns):
        private = rho * private + innovation * rng.normal(size=private.shape)
        rng.normal(size=(trials, 1))
        t, u = (x[index[k + 1]:index[k + 2]] for x in (t_own, u_own))
        code = key(np.full_like(t, k + 1), t, u)
        is_fast = np.array([int(c) in fast for c in code], dtype=bool)
        v = private[t, u]
        prior = latest[t, u]
        ready = np.where(prior >= 0, -np.expm1(-(k - prior) * p.dt_s / PLATEAU['PLATEAU_RECOVERY_S']), 1.)
        recovered = ready >= PLATEAU['PLATEAU_READY_THRESHOLD']
        ordinary = recovered & (v >= PLATEAU['PLATEAU_DRIVE_MIN']) & (v < CONSTANTS['DRIVE_THRESHOLD'])
        extra = (enabled & recovered & ~is_fast & ~ordinary & (v >= PRIMING['PRIMING_DRIVE_MIN'])
                 & (priming[t, u] >= PRIMING['PRIMING_THRESHOLD'])
                 & (activity[t, u] >= PRIMING['PRIMING_ACTIVITY_MIN_HZ']))
        slow = ordinary | extra
        if np.any(slow):
            saved = [expected.pop(int(c)) for c in code[slow]]
            exact([tag for _, tag in saved], extra[slow], 'all-graph causal priming route tags')
            x = activity[t[slow], u[slow]] ** 5
            gain = FACILITATION_FLOOR + (1. - FACILITATION_FLOOR) * x / (x + ACTIVITY_HALF_HZ ** 5)
            drive = np.clip(v[slow], PLATEAU['PLATEAU_DRIVE_MIN'], CONSTANTS['DRIVE_THRESHOLD']) - PLATEAU['PLATEAU_DRIVE_MIN']
            base = PLATEAU['PLATEAU_BASE_STRENGTH']
            amplitude = (base + (1. - base) * -np.expm1(-drive / PLATEAU['PLATEAU_DRIVE_SCALE']))
            amplitude *= PLATEAU['PLATEAU_ACTIVITY_FLOOR'] + (1. - PLATEAU['PLATEAU_ACTIVITY_FLOOR']) * gain
            close([strength for strength, _ in saved], amplitude, 'replayed coupled recruitment amplitudes', atol=1e-12)
            latest[t[slow], u[slow]] = k + 1
        priming *= priming_decay
        priming[t[slow], u[slow]] = 0.
        gain_fast = np.asarray([fast.pop(int(c)) for c in code[is_fast]])
        priming[t[is_fast], u[is_fast]] = np.minimum(1., priming[t[is_fast], u[is_fast]] + gain_fast)
        activity *= activity_decay
        activity[t, u] += activity_jump
    assert not expected and not fast


def main():
    import mechanistic_coupledplateau_experiment as experiment

    model_source = Path(experiment.engine.__file__)
    folder = experiment.OUT
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    assert manifest['status'] == 'complete' and manifest['script_sha256'] == sha(experiment.__file__)
    assert manifest['input_sha256'][str(model_source)] == sha(model_source)
    for name, value in PRIMING.items():
        assert float(getattr(experiment.engine, name)) == value
    assert experiment.engine.PRIMING_ENABLED
    provenance = folder / 'execution_provenance.json'
    assert read_json(provenance) == {key: manifest[key] for key in ('script_sha256', 'input_sha256')}
    ancestors = read_json(experiment.previous.OUT / 'manifest.json')
    inventory = {str(folder / name): digest
                 for key in ('inner_output_sha256', 'train_output_sha256', 'raw_output_sha256')
                 for name, digest in manifest[key].items()}
    fits = manifest['output_fit_sha256']
    tables = {key: [] for key in ('inner_candidates', 'matching_probes', 'final_training', 'outer_metrics', 'selection')}
    cases, used = [], set()
    for i, pair in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            name = f'{"_".join(pair)}_fold{fold}_fit.npz'
            case, archives, result = audit_case(folder / name, fits[name], inventory, ancestors, model_source,
                                                 inspect_states=fold == 0, replay_noise=i == 1 and fold == 0)
            cases.append(case)
            used.update(archives)
            tables['selection'].append(result['choice'])
            for key in ('inner_candidates', 'matching_probes', 'final_training'):
                tables[key].extend(result[key])
            tables['outer_metrics'].extend(result['outer'])
            print(json.dumps(dict(status='coupledplateau_case_pass', **case)), flush=True)
    assert len(cases) == len(fits) == 16 and used == set(inventory)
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
    summary = dict(all_checks_passed=True, fits=len(cases), raw_archives=len(inventory),
                   physical_runs=2 * len(inventory), representative_physics_graphs=8, full_private_rng_replays=1,
                   **{key: sum(c[key] for c in cases) for key in
                      ('fast_events_audited', 'slow_events_audited', 'coupled_events_audited')},
                   promotion_count=sum(c['promotion'] for c in cases),
                   inner_eligible=sum(c['inner_eligible'] for c in cases),
                   train_eligible=sum(c['train_eligible'] for c in cases), cases=cases,
                   csv_rows={key: len(rows) for key, rows in tables.items()},
                   source_sha256={str(path): sha(path) for path in (
                       __file__, model_source, experiment.__file__, experiment.joint.__file__)},
                   input_sha256=inputs,
                   scope='Independent recorded and simulated PRE four-bin intervals, E rates, both joint unit density cutoffs and physical graph checks. '
                         'Verified locked stage choices, rate-only probes, both TRAIN gates and cached route links. '
                         'Eight representative OUTER graphs checked fast/slow event clocks, spikes, states and conductances, '
                         'all-trial endpoints and priming after fast END. One paired graph fully replays private OU for both gates '
                         'and priming. Other collateral gate metrics use persisted values.')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'final_audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: summary[key] for key in ('all_checks_passed', 'fits', 'raw_archives', 'physical_runs',
                       'representative_physics_graphs', 'full_private_rng_replays', 'promotion_count')}), flush=True)


if __name__ == '__main__':
    main()
