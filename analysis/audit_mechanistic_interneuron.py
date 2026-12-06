"""Check causal observed-I states, subtype matching and autonomous spike clocks."""

import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_coupledplateau import (
    BOUND, CONSTANTS, EDGES, FACILITATION_FLOOR, MARGINS, PLATEAU, PREFIXES, Parameters,
    balanced_weights, close, csv_check, dual_errors, events, exact, exact_activity_dynamics,
    journal_path, physical_report, plateau_dynamics, rate, read_json, recording_profile,
    recruitment_dynamics, sha, stage_weights, verify_no_cross_edges,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/mechanistic_interneuron_audit'
MODES = ('inherited_control', 'dualplateau_diagnostic', 'interneuron_candidate', 'effective_selected')
TYPE_TOLERANCE_HZ = np.array([1., 1.])
BOUND_PA = 120.
SLOPE_FLOOR = .025
I_INITIAL_DC_PA = -90.
I_INITIAL_SLOPE_HZ_PER_PA = .20
INHIBITORY = dict(
    INHIBITORY_CAPACITANCE_PF=90., REBOUND_MAX_NS=34., REBOUND_REV_MV=100.,
    REBOUND_ACTIVATION_MV=-57., REBOUND_ACTIVATION_SLOPE_MV=2.,
    REBOUND_RECOVERY_MV=-66., REBOUND_RECOVERY_SLOPE_MV=2.4,
    REBOUND_INACTIVATION_S=.008, REBOUND_RECOVERY_S=.085, REBOUND_OPEN_S=.0007,
    REBOUND_CLOSE_S=.007, REBOUND_SPIKE_DRIVE=1.05, REBOUND_SPIKE_AVAILABILITY=.06,
    REBOUND_SPIKE_MIN_NS=9., REBOUND_SPIKE_MAX_NS=17., REBOUND_SPIKE_TAU_S=.004, REBOUND_SPIKE_SLOPE_NS=40.,
    REBOUND_SPIKE_RECOVERY_NS=.04,
)


def inhibitory_dynamics(z, stem, result, p, constants, replay_noise=False):
    """Check observed-only current, exact integration, threshold and refractory."""
    def get(key):
        return z[stem + key]

    area = get('network_observed_area')
    targets = get('interneuron_units')
    inhibitory = get('network_inhibitory')[:len(area)]
    exact(targets, np.flatnonzero(inhibitory), 'observed I cell indices')
    assert float(get('interneuron_capacitance_pf')) == constants['INHIBITORY_CAPACITANCE_PF']
    voltage32 = get('voltage_trace_mv')[:, targets]
    v = voltage32.astype(float)
    h = get('interneuron_rebound_h_trace')
    m = get('interneuron_rebound_m_trace')
    g = get('interneuron_rebound_g_trace_ns')
    after = get('interneuron_rebound_after_trace_ns')
    assert np.all((h >= 0.) & (h <= 1.)) and np.all((m >= 0.) & (m <= 1.))
    assert np.all(np.isfinite(g)) and np.all(g >= 0.)
    target = 1. / (1. + np.exp((v - constants['REBOUND_RECOVERY_MV']) / constants['REBOUND_RECOVERY_SLOPE_MV']))
    alpha = 1. / (1. + np.exp(-(v - constants['REBOUND_ACTIVATION_MV']) / constants['REBOUND_ACTIVATION_SLOPE_MV']))
    close(g, constants['REBOUND_MAX_NS'] * m**2 * h + after, 'voltage-dependent observed-I conductance', atol=1e-12)
    for key, trace in (('h', h), ('m', m)):
        final = get(f'interneuron_rebound_{key}_final')
        assert final.shape == (int(get('n_trials')), len(targets)) and np.all((final >= 0.) & (final <= 1.))
        exact(final[0], trace[-1], 'observed first-trial rebound ' + key + ' endpoint')
    steps, trials, units = result
    owned = np.isin(units, targets)
    order = np.lexsort((steps[owned], units[owned], trials[owned]))
    s, t, u = (a[owned][order] for a in (steps, trials, units))
    same = (t[:-1] == t[1:]) & (u[:-1] == u[1:])
    minimum = int(np.ceil(p.refractory_s / p.dt_s - 1e-12)) + 1
    assert np.all(np.diff(s)[same] >= minimum)
    assert np.all(get('spike_pre_reset_mv')[owned] >= p.threshold_mv)
    clock = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    trigger_step, trigger_trial, trigger_unit = tuple(get('interneuron_rebound_' + k) for k in ('step', 'trial', 'unit'))
    jump = get('interneuron_rebound_jump_ns')
    nobs, ntrials = len(area), int(get('n_trials'))
    nstep = round((p.end_s - p.start_s) / p.dt_s)

    def key(s, t, u):
        return (s.astype(np.int64) * ntrials + t) * nobs + u

    trigger_key = key(trigger_step, trigger_trial, trigger_unit)
    assert np.all(np.isin(trigger_unit, targets)) and len(np.unique(trigger_key)) == len(trigger_key)
    assert np.all(np.isin(trigger_key, key(steps[owned], trials[owned], units[owned]), assume_unique=True))
    assert np.all((jump >= constants['REBOUND_SPIKE_MIN_NS']) & (jump <= constants['REBOUND_SPIKE_MAX_NS']))
    first_trigger = trigger_trial == 0
    all_cols = np.searchsorted(targets, trigger_unit)
    impulse = np.zeros((nstep + 1, len(targets)))
    impulse[trigger_step[first_trigger], all_cols[first_trigger]] = jump[first_trigger]
    impulse_tau = constants['REBOUND_SPIKE_TAU_S']
    expected_after = lfilter([1.], [1., -np.exp(-p.dt_s / impulse_tau)], impulse, axis=0)
    close(after, expected_after[clock], 'observed-I causal END-conductance recurrence', atol=1e-12)
    expected_final = np.zeros((ntrials, len(targets)))
    np.add.at(expected_final, (trigger_trial, all_cols), jump * np.exp(-(nstep - trigger_step) * p.dt_s / impulse_tau))
    close(get('interneuron_rebound_after_final_ns'), expected_final, 'observed-I all-trial after-conductance endpoint', atol=1e-12)
    trigger_saved = (trigger_trial == 0) & np.isin(trigger_step - 1, clock[:-1])
    sampled = np.searchsorted(clock, trigger_step[trigger_saved] - 1)
    cols = np.searchsorted(targets, trigger_unit[trigger_saved])
    assert np.all(h[sampled, cols] >= constants['REBOUND_SPIKE_AVAILABILITY'])
    assert np.all(after[sampled, cols] <= constants['REBOUND_SPIKE_RECOVERY_NS'])
    assert np.all(get('private_noise_trace')[sampled, trigger_unit[trigger_saved]] >= constants['REBOUND_SPIKE_DRIVE'])
    expected_jump = np.minimum(constants['REBOUND_SPIKE_MAX_NS'], constants['REBOUND_SPIKE_MIN_NS'] + (
        constants['REBOUND_SPIKE_SLOPE_NS'] * (h[sampled, cols] - constants['REBOUND_SPIKE_AVAILABILITY'])))
    close(jump[trigger_saved], expected_jump, 'own END amplitude from available START channel')
    if replay_noise:
        replay_observed_i_private(z, stem, result, p, constants, nobs, ntrials, key, trigger_key, targets)
    if not np.all(np.diff(clock) == 1):
        return int(owned.sum())

    tau = constants['REBOUND_INACTIVATION_S'] + (
        constants['REBOUND_RECOVERY_S'] - constants['REBOUND_INACTIVATION_S']) * target[:-1]
    h_next = target[:-1] + (h[:-1] - target[:-1]) * np.exp(-p.dt_s / tau)
    close(h[1:], h_next, 'per-step START observed-I availability', atol=1e-7)
    tau_open = constants['REBOUND_CLOSE_S'] + (constants['REBOUND_OPEN_S'] - constants['REBOUND_CLOSE_S']) * alpha[:-1]
    m_next = alpha[:-1] + (m[:-1] - alpha[:-1]) * np.exp(-p.dt_s / tau_open)
    close(m[1:], m_next, 'per-step START observed-I open gate', atol=2e-7)
    ext = get('current_trace_pa')[:-1, targets].astype(float)
    exc = get('g_exc_trace_ns')[:-1, targets].astype(float)
    inh = get('g_inh_trace_ns')[:-1, targets].astype(float)
    conductance = p.leak_ns + exc + inh + g[:-1]
    equilibrium = (p.leak_ns * p.rest_mv + exc * p.exc_reversal_mv + inh * p.inh_reversal_mv
                   + ext + g[:-1] * constants['REBOUND_REV_MV']) / conductance
    new_voltage = equilibrium + (v[:-1] - equilibrium) * np.exp(
        -conductance * p.dt_s * 1000. / constants['INHIBITORY_CAPACITANCE_PF'])
    first = owned & (trials == 0)
    actual_spike = np.zeros_like(new_voltage, dtype=bool)
    actual_spike[steps[first] - 1, np.searchsorted(targets, units[first])] = True
    blocked = np.zeros_like(actual_spike)
    for sn, un in zip(steps[first], units[first]):
        col = np.searchsorted(targets, un)
        blocked[sn:sn + minimum - 1, col] = True
    gate = (actual_spike & (get('private_noise_trace')[:-1, targets] >= constants['REBOUND_SPIKE_DRIVE'])
            & (h[:-1] >= constants['REBOUND_SPIKE_AVAILABILITY']) & (after[:-1] <= constants['REBOUND_SPIKE_RECOVERY_NS']))
    logged = np.zeros_like(gate, dtype=bool)
    logged[trigger_step[first_trigger] - 1, all_cols[first_trigger]] = True
    exact(gate, logged, 'independently reconstructed all first-trial spike gates')
    close(get('spike_pre_reset_mv')[first], new_voltage[actual_spike], 'exact threshold integration on observed-I spikes', atol=2e-5)
    assert np.array_equal(actual_spike, (new_voltage >= p.threshold_mv) & ~blocked)
    new_voltage[actual_spike | blocked] = p.reset_mv
    close(v[1:], new_voltage, 'per-step physical observed-I voltage after ordinary reset', atol=2e-5)
    return int(owned.sum())


def replay_observed_i_private(z, stem, result, p, constants, nobs, trials, key, trigger_key, targets):
    """Replay paired START private drive without resolving somatic output."""
    step, trial, unit = result
    nstep = round((p.end_s - p.start_s) / p.dt_s)
    is_i = np.isin(unit, targets)
    bounds = np.searchsorted(step[is_i], np.arange(nstep + 2))
    trial_i, unit_i = trial[is_i], unit[is_i]
    remaining = set(trigger_key.tolist())
    rng = np.random.default_rng(int(z[stem + 'simulation_seed']))
    private = rng.normal(size=(trials, nobs))
    rng.normal(size=(trials, 1))
    rho = np.exp(-p.dt_s / p.noise_tau_s)
    innovation = np.sqrt(1. - rho * rho)
    for k in range(nstep):
        private = rho * private + innovation * rng.normal(size=private.shape)
        rng.normal(size=(trials, 1))
        t, u = (a[bounds[k + 1]:bounds[k + 2]] for a in (trial_i, unit_i))
        codes = key(np.full_like(t, k + 1), t, u)
        selected = [i for i, c in enumerate(codes) if int(c) in remaining]
        if selected:
            assert np.all(private[t[selected], u[selected]] >= constants['REBOUND_SPIKE_DRIVE'])
            remaining.difference_update(codes[selected].tolist())
    assert not remaining


def type_rates(result, area, inhibitory, p, weights):
    """Rate matrix by area and observed E/I only; expose subgroup denominators."""
    steps, trials, units = result
    lo, hi = np.rint((np.array([-.25, 0.]) - p.start_s) / p.dt_s).astype(int)
    keep = (units < len(area)) & (steps >= lo) & (steps < hi)
    exposure = np.bincount(area * 2 + inhibitory[:len(area)], minlength=4) * .25
    assert np.all(exposure > 0)
    category = area[units[keep]] * 2 + inhibitory[units[keep]]
    count = np.bincount(category, weights=weights[trials[keep]], minlength=4)
    return (count / exposure).reshape(2, 2)


def physical_type_report(result, area, inhibitory, p, weights):
    result_stats = physical_report(result, area, inhibitory, p, weights)
    result_stats['type_rates_hz'] = type_rates(result, area, inhibitory, p, weights)
    return result_stats


def physical_profiles(path, stage, p, w):
    with np.load(path, allow_pickle=False) as z:
        profiles = []
        for graph in range(2):
            stem = f'{PREFIXES[stage]}{graph}_'
            profiles.append(physical_type_report(events(z, stem), z[stem + 'network_observed_area'],
                                                 z[stem + 'network_inhibitory'], p, w))
    return profiles


def subtype_rates(profiles):
    return np.asarray([r['type_rates_hz'] for r in profiles])


def passes_gate(control, candidate, residual):
    common = ('relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass',
              'dependency_valid', 'shape_valid', 'direct_timing_valid')
    limits = dict(MARGINS, pre_dual_mae=.005, pre_fine_mae=.005, pre_band25_mae=.01, pre_isi10_mae=.01)
    return bool(np.all(abs(residual) <= TYPE_TOLERANCE_HZ + 1e-10) and all(candidate[k] for k in common)
                and control['pre_joint_mae'] - candidate['pre_joint_mae'] > 1e-10
                and all(candidate[k] <= control[k] + delta + 1e-10 for k, delta in limits.items()))


def raw_row_checks(row, reports, observed, old_coarse):
    phys = np.array([r['probability'] for r in reports])
    joint = np.array([r['joint_probability'] for r in reports])
    close(row['pre_joint_mae'], abs(joint - observed['joint_probability']).mean(), 'raw joint PRE error')
    close(row['pre_dual_mae'], dual_errors(reports, observed).mean(), 'raw four-bin PRE error')
    close(row['pre_fine_mae'], abs(phys[..., :3] - observed['probability'][..., :3]).mean(), 'raw fine PRE error')
    ref = np.asarray(old_coarse['band_probability'])[0, :, 1]
    close(row['pre_band25_mae'], abs(phys[..., :3].sum(-1) - ref).mean(), 'raw 2–5 ms PRE error')
    ref = np.asarray(old_coarse['isi_probability'])[0, :, 3]
    close(row['pre_isi10_mae'], abs(np.array([r['pre_isi10_probability'] for r in reports]) - ref).mean(), 'raw <10 ms PRE error')
    close(row['observed_e_pre_rates_hz'], rate(reports), 'raw physical PRE E rate')
    close(row['graph_observed_pre_rates_hz_by_type'], subtype_rates(reports), 'raw physical PRE E/I rates')


def check_gate_rows(rows, draws, true, coarse):
    anchor = subtype_rates(draws[0])
    for row, physical in zip(rows, draws):
        raw_row_checks(row, physical, true, coarse)
        residual = (subtype_rates(physical) - anchor).mean(0)
        close(row['type_pre_rate_residual_hz'], residual, 'raw training E/I rate residual')
        close(row['e_pre_rate_residual_hz'], residual[:, 0], 'raw training E rate residual')
        assert bool(row['eligible']) == passes_gate(rows[0], row, residual)
    return bool(rows[-1]['eligible'])


def probe_trajectory(probes, history, target, offsets, seed_slope):
    """Choose among executed bounded proposals using only four rate residuals."""
    assert 1 <= len(probes) == len(history) <= 3
    previous = None
    keys = []
    for index, (probe, record) in enumerate(zip(probes, history)):
        measured = subtype_rates(probe['reports']).mean(0)
        delta = measured - target
        slope = seed_slope
        secant = np.full((2, 2), np.nan)
        reliable = np.zeros((2, 2), bool)
        if previous is not None:
            old_offsets, old_rates = previous
            shift = offsets - old_offsets
            secant = np.divide(measured - old_rates, shift, out=secant, where=abs(shift) >= 1.)
            reliable = np.isfinite(secant) & (secant >= SLOPE_FLOOR)
            slope = np.where(reliable, secant, seed_slope)
        q = np.max(abs(delta) / TYPE_TOLERANCE_HZ)
        proposal = np.clip(offsets - delta / slope, -BOUND_PA, BOUND_PA)
        matched = q <= 1. + 1e-10
        keys.append((q, np.linalg.norm(offsets), index))
        assert record['probe_index'] == probe['setting']['probe_index'] == index
        for key, expected in (('dc_offsets_pa', offsets), ('mean_pre_rates_hz_by_type', measured),
                              ('residual_hz', delta), ('slope_hz_per_pa', slope),
                              ('proposed_dc_offsets_pa', proposal), ('secant_hz_per_pa', secant)):
            close(np.asarray(record[key], dtype=float), expected, 'raw rate-only trajectory ' + key)
        exact(record['secant_reliable'], reliable, 'independently verified secant usability')
        close(probe['setting']['dc_offsets_pa'], offsets, 'physical probe DC')
        assert bool(record['matched']) == matched
        stop = matched or index == 2 or np.array_equal(proposal, offsets)
        assert stop == (index == len(probes) - 1)
        previous = (offsets, measured)
        offsets = proposal
    return keys.index(min(keys))


def incumbent_paths(parent_fit, stage):
    """Bind prior effective branch and the paired dualplateau diagnostic."""
    if stage == 'inner':
        keys = ('inner_comparator_archive_paths', 'inner_comparator_archive_sha256')
        assert not bool(parent_fit['promotion_pass'])
        indices = (0, 1)
    elif stage == 'train':
        keys = ('train_archive_paths', 'train_archive_sha256')
        indices = (3, 1)
    else:
        keys = ('archive_paths', 'archive_sha256')
        indices = (3, 1)
    pairs = [(Path(str(parent_fit[keys[0]][i])), str(parent_fit[keys[1]][i])) for i in indices]
    for path, digest in pairs:
        assert sha(path) == digest
    return [path for path, _ in pairs], [digest for _, digest in pairs]


def audit_raw(path, digest, p, control, diagnostic, model_src, constants, inspect_states, replay_noise):
    path = Path(path)
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    assert journal['provenance']['source_sha256'][str(model_src)] == sha(model_src)
    reports = []
    observed_i_spikes = 0
    observed_i_gates = 0
    with np.load(path, allow_pickle=False) as z, np.load(diagnostic, allow_pickle=False) as paired:
        stage, setting = str(z['stage']), json.loads(str(z['setting_json']))
        assert journal['provenance']['stage'] == stage and journal['provenance']['setting'] == setting
        assert str(z['parent_effective_stage_archive_path']) == str(control)
        assert str(z['parent_effective_stage_archive_sha256']) == sha(control)
        offsets = np.asarray(setting['dc_offsets_pa'])
        assert offsets.shape == (2, 2) and np.all(np.isfinite(offsets)) and np.all(abs(offsets) <= BOUND_PA)
        exact(z['rate_type_names'], ['E', 'I'], 'recorded rate type order')
        for key in ('sim_conditions', 'sim_groups', 'sim_weights', 'graph_seeds', 'simulation_seeds'):
            exact(z[key], paired[key], 'paired graph/stimulus/noise metadata ' + key)
        area = z['area']
        weights = balanced_weights(z)
        for graph in range(2):
            stem = f'{PREFIXES[stage]}{graph}_'
            inhibitory = z[stem + 'network_inhibitory']
            assert str(z[stem + 'dendritic_mode']) == 'interneuron'
            exact(z[stem + 'network_readout_indices'], np.arange(len(area)), 'physical readout indices')
            exact(z[stem + 'interneuron_units'], np.flatnonzero(inhibitory[:len(area)]), 'observed I-only state support')
            for key in ('area', 'inhibitory', 'active_weights_exc_ns', 'active_weights_inh_ns', 'readout_indices',
                        'graph_seed', 'channel_delays_s', 'visual_current_exc_pa', 'visual_current_inh_pa'):
                exact(z[stem + 'network_' + key], paired[stem + 'network_' + key], 'unchanged circuit ' + key)
            verify_no_cross_edges(z, stem, area)
            extra = np.zeros(len(inhibitory))
            extra[:len(area)] = offsets[area, inhibitory[:len(area)].astype(int)]
            close(z[stem + 'additional_dc_by_unit_pa'], extra, 'typed observed-cell DC only')
            common = paired[stem + 'network_baseline_current_pa'] - paired[stem + 'additional_dc_by_unit_pa']
            close(z[stem + 'network_baseline_current_pa'], common + extra, 'frozen shared baseline plus typed DC')
            result = events(z, stem)
            reports.append(physical_type_report(result, area, inhibitory, p, weights))
            if inspect_states:
                replay = replay_noise and graph == 0
                for key in ('private_noise_trace', 'noise_trace', 'state_global_trace', 'state_regional_trace'):
                    exact(z[stem + key], paired[stem + key], 'paired noise stream ' + key)
                observed_i_spikes += inhibitory_dynamics(z, stem, result, p, constants, replay_noise=replay)
                observed_i_gates += len(z[stem + 'interneuron_rebound_step'])
                fast = dict(CONSTANTS, RECRUITMENT_MIN=CONSTANTS['RECRUITMENT_MIN'] * FACILITATION_FLOOR)
                recruitment_dynamics(z, stem, result, p, fast, False)
                exact_activity_dynamics(z, stem, result, p, replay)
                plateau_dynamics(z, stem, result, p, PLATEAU, replay)
        for key in ('probability', 'density', 'interval_count'):
            close(z['graph_pre_dual_' + key], [r[key] for r in reports], 'raw four-bin interval ' + key)
        for key, actual in (('coverage', 'joint_probability'), ('density', 'joint_unit_density')):
            close(z['graph_pre_joint_' + key], [r[actual] for r in reports], 'raw joint ' + key)
        close(z['graph_observed_pre_rates_hz_by_type'], subtype_rates(reports), 'raw E/I rates')
        close(z['observed_e_pre_rates_hz'], rate(reports), 'raw E rates')
    return dict(reports=reports, setting=setting, archive=path, observed_i_spikes=observed_i_spikes,
                observed_i_gates=observed_i_gates)


def audit_case(path, digest, inventory, ancestors, model_source, constants, inspect_states, replay_noise):
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    with np.load(path, allow_pickle=False) as fit:
        p = Parameters(**json.loads(str(fit['parameters_json'])))
        former_path = Path(str(fit['parent_coupledplateau_fit_path']))
        assert sha(former_path) == ancestors['output_fit_sha256'][former_path.name] == str(fit['parent_coupledplateau_fit_sha256'])
        with np.load(former_path, allow_pickle=False) as old:
            former = {stage: incumbent_paths(old, stage) for stage in ('inner', 'train', 'outer')}
            seed_slope = old['matching_initial_control_slope_hz_per_pa']
            archived_e_offset = old['matching_parent_candidate_dc_offsets_pa']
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
        exact(fit['rate_type_names'], ['E', 'I'], 'saved rate class order')
        close(fit['type_rate_tolerance_hz'], TYPE_TOLERANCE_HZ, 'four matched rate tolerances')
        close(fit['matching_parent_candidate_dc_offsets_pa'], archived_e_offset, 'old dual E DC reference')
        initial_offsets = fit['matching_initial_dc_offsets_pa']
        initial_slope = fit['matching_initial_control_slope_hz_per_pa']
        close(initial_slope[:, 0], seed_slope, 'unchanged old E slope')
        close(initial_slope[:, 1], np.full(2, I_INITIAL_SLOPE_HZ_PER_PA), 'synthetic reference I slope')
        close(initial_offsets[:, 0], archived_e_offset, 'old dual E initial offset')
        close(fit['matching_initial_i_dc_pa'], I_INITIAL_DC_PA, 'locked scalar initial I DC')
        close(initial_offsets[:, 1], np.full(2, I_INITIAL_DC_PA), 'fixed initial I offset')
        real = {stage: recording_profile(fit, stage) for stage in former}
        comp = {stage: [physical_profiles(file, stage, p, stage_weights(fit, stage)) for file in paths]
                for stage, (paths, _) in former.items()}
        paths, hashes = former['inner']
        exact(fit['inner_comparator_archive_paths'], list(map(str, paths)), 'exact INNER comparator paths')
        exact(fit['inner_comparator_archive_sha256'], hashes, 'exact INNER comparator hashes')
        raw_paths = list(map(str, fit['inner_archive_paths']))
        probes = [audit_raw(name, inventory[name], p, *paths, model_source, constants, False, False) for name in raw_paths]
        targets = subtype_rates(comp['inner'][0]).mean(0)
        close(fit['matching_control_target_pre_rates_hz_by_type'], targets, 'cached effective raw INNER E/I target')
        close(fit['matching_control_target_e_pre_rates_hz'], targets[:,0], 'cached raw E target')
        trajectory = json.loads(str(fit['matching_trajectory_json']))
        choice = probe_trajectory(probes, trajectory['history'], targets, initial_offsets, initial_slope)
        assert choice == int(trajectory['selected_probe_index'])
        assert str(probes[choice]['archive']) == trajectory['selected']['archive_path']
        selected = probes[choice]['setting']['dc_offsets_pa']
        exact(fit['interneuron_dc_offsets_pa'], selected, 'selected INNER offset')
        with np.load(probes[choice]['archive'], allow_pickle=False) as z:
            inner_coarse = json.loads(str(z['direct_reference_json']))
            for key, actual in (('coverage', 'joint_probability'), ('density', 'joint_unit_density')):
                close(z['real_pre_joint_' + key], real['inner'][actual], 'MAT-independent raw INNER joint ' + key)
        inner = [*comp['inner'], probes[choice]['reports']]
        inner_ok = check_gate_rows(json.loads(str(fit['inner_statistics_json'])), inner, real['inner'], inner_coarse)
        promoted = bool(fit['promotion_pass'])
        observed_i_spikes = observed_i_gates = 0
        rate_residuals = {}
        for stage, scope, key, hash_key in (('train', 'training', 'train_archive_paths', 'train_archive_sha256'),
                                             ('outer', 'outer', 'archive_paths', 'archive_sha256')):
            paths, hashes = former[stage]
            exact(fit[key][:2], list(map(str, paths)), 'frozen cached comparator sources')
            exact(fit[hash_key][:2], hashes, 'frozen cached comparator hashes')
            candidate = str(fit[key][2])
            raw_paths.append(candidate)
            assert str(fit[hash_key][2]) == inventory[candidate]
            output = audit_raw(candidate, inventory[candidate], p, *paths, model_source, constants,
                               inspect_states=inspect_states and stage == 'outer',
                               replay_noise=replay_noise and stage == 'outer')
            observed_i_spikes += output['observed_i_spikes']
            observed_i_gates += output['observed_i_gates']
            exact(output['setting']['dc_offsets_pa'], selected, 'fixed INNER offsets in TRAIN/OUTER')
            draws = [*comp[stage], output['reports']]
            typed = [subtype_rates(arm) for arm in draws]
            rate_residuals[stage] = {'incumbent': (typed[2] - typed[0]).tolist(), 'dualplateau': (typed[2] - typed[1]).tolist()}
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
            close(fit[f'all_{scope}_observed_pre_rates_hz_by_type'], [subtype_rates(arm) for arm in draws],
                  'public observed E/I rates')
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
                        close(row['observed_pre_rates_hz_by_type'], subtype_rates(arm)[graph], 'public held-out E/I rates')
        assert promoted == (inner_ok and train_ok)
        assert inner_ok == bool(fit['inner_interneuron_eligible'])
        assert train_ok == bool(fit['train_interneuron_eligible'])
        assert set(raw_paths) == set(journal['archive_sha256'])
        for name, hashed in journal['archive_sha256'].items():
            assert inventory[name] == hashed
        return dict(pair=str(fit['pair']), fold=int(fit['fold']), promotion=promoted, inner_eligible=inner_ok,
                    train_eligible=train_ok, number_of_probes=len(probes),
                    observed_i_spikes_audited=observed_i_spikes,
                    observed_i_gates_audited=observed_i_gates,
                    type_rate_residuals_hz=rate_residuals), raw_paths, journal['result']


def main():
    import mechanistic_interneuron_experiment as experiment

    model_source = Path(experiment.engine.__file__)
    folder = experiment.OUT
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    assert manifest['status'] == 'complete' and manifest['script_sha256'] == sha(experiment.__file__)
    assert manifest['input_sha256'][str(model_source)] == sha(model_source)
    for name, value in INHIBITORY.items():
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
            case, archives, result = audit_case(folder / name, fits[name], inventory, ancestors, model_source, INHIBITORY,
                                                 inspect_states=fold == 0,
                                                 replay_noise=pair == experiment.fit.coarse.PAIRS[-1] and fold == 0)
            cases.append(case)
            audited.update(archives)
            tables['selection'].append(result['choice'])
            for key in ('inner_candidates', 'matching_probes', 'final_training'):
                tables[key].extend(result[key])
            tables['outer_metrics'].extend(result['outer'])
            print(json.dumps(dict(status='interneuron_case_pass', **case)), flush=True)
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
                   observed_i_spikes_audited=sum(c['observed_i_spikes_audited'] for c in cases),
                   observed_i_gates_audited=sum(c['observed_i_gates_audited'] for c in cases),
                   promotion_count=sum(c['promotion'] for c in cases),
                   inner_eligible=sum(c['inner_eligible'] for c in cases),
                   train_eligible=sum(c['train_eligible'] for c in cases), cases=cases,
                   csv_rows={key: len(rows) for key, rows in tables.items()},
                   source_sha256={str(path): sha(path) for path in (__file__, model_source, experiment.__file__)},
                   input_sha256=inputs,
                   scope='Independent original 30-kHz recording and simulated PRE same-unit joint coverage and densities. '
                         'Verified both E/I rates, typed observed-unit DC, fixed physical graph and exact timing/source selection. '
                         'Eight representative OUTER graphs checked observed-I gates, END conductance, emitted spikes and refractory, '
                         'with paired private OU replay for logged gate eligibility on one sparse-pair graph. '
                         'Other collateral gate metrics use persisted values.')
    summary['type_rate_match_diagnostics'] = diagnostics = {}
    for stage in ('train', 'outer'):
        diagnostics[stage] = {}
        for name in ('incumbent', 'dualplateau'):
            delta = np.asarray([r['type_rate_residuals_hz'][stage][name] for r in cases])
            hit = abs(delta) <= TYPE_TOLERANCE_HZ + 1e-10
            mean_hit = abs(delta.mean(1)) <= TYPE_TOLERANCE_HZ + 1e-10
            diagnostics[stage][name] = dict(graphs_matched=int(hit.all(axis=(2, 3)).sum()),
                                             case_means_matched=int(mean_hit.all(axis=(1, 2)).sum()),
                                             largest_absolute_type_residual_hz=float(abs(delta).max()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'final_audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: summary[key] for key in ('all_checks_passed', 'fits', 'raw_archives', 'physical_runs',
                       'representative_physics_graphs', 'full_private_rng_replays', 'promotion_count')}), flush=True)


if __name__ == '__main__':
    main()
