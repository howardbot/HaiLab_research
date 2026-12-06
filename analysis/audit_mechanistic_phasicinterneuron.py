"""Independently audit the charge-balanced observed-I phasic timing candidate."""

import json
from collections import ChainMap
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_coupledplateau import (
    BOUND, CONSTANTS, EDGES, FACILITATION_FLOOR, MARGINS, PLATEAU, PREFIXES, Parameters,
    balanced_weights, close, csv_check, events, exact, exact_activity_dynamics,
    journal_path, plateau_dynamics, rate, read_json, recording_profile,
    recruitment_dynamics, sha, stage_weights, verify_no_cross_edges,
)
from audit_mechanistic_interneuron import (
    BOUND_PA, TYPE_TOLERANCE_HZ, check_gate_rows, incumbent_paths,
    physical_profiles, physical_type_report, probe_trajectory, subtype_rates,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/mechanistic_phasicinterneuron_audit'
MODES = ('inherited_control', 'dualplateau_diagnostic', 'phasicinterneuron_candidate', 'effective_selected')
I_INITIAL_DC_PA = 0.
I_INITIAL_SLOPE_HZ_PER_PA = .12
PHASIC = dict(
    PHASIC_IN_TAU_S=.0045, PHASIC_OUT_TAU_S=.045, PHASIC_READY_TAU_S=.037,
    PHASIC_READY_THRESHOLD=.68, PHASIC_DRIVE_THRESHOLD=1.05, PHASIC_DRIVE_SCALE=.85,
    PHASIC_MIN_PA=950., PHASIC_MAX_PA=4200.,
)


def phasic_amplitude(drive, constants):
    lower, upper = constants['PHASIC_MIN_PA'], constants['PHASIC_MAX_PA']
    above = drive - constants['PHASIC_DRIVE_THRESHOLD']
    return lower + (upper - lower) * -np.expm1(-above / constants['PHASIC_DRIVE_SCALE'])


def replay_phasic_gates(get, result, p, constants, targets, logged):
    """Recreate every I gating decision with paired OU innovations and own spike histories."""
    step, trial, unit = result
    nstep = round((p.end_s - p.start_s) / p.dt_s)
    nobs, ntrials = len(get('network_observed_area')), int(get('n_trials'))
    observed_i = np.isin(unit, targets)
    bounds = np.searchsorted(step[observed_i], np.arange(nstep + 2))
    trial_i, unit_i = trial[observed_i], unit[observed_i]
    last = np.full((ntrials, nobs), -np.inf)
    accepted = set()
    rng = np.random.default_rng(int(get('simulation_seed')))
    private = rng.normal(size=(ntrials, nobs))
    rng.normal(size=(ntrials, 1))
    rho = np.exp(-p.dt_s / p.noise_tau_s)
    innovation = np.sqrt(1. - rho * rho)
    ready_tau = constants['PHASIC_READY_TAU_S']
    for k in range(nstep):
        private = rho * private + innovation * rng.normal(size=private.shape)
        rng.normal(size=(ntrials, 1))
        begin, end = bounds[k + 1:k + 3]
        t, u = trial_i[begin:end], unit_i[begin:end]
        d = private[t, u]
        ready = -np.expm1(-(k - last[t, u]) * p.dt_s / ready_tau)
        selected = (d >= constants['PHASIC_DRIVE_THRESHOLD']) & (ready >= constants['PHASIC_READY_THRESHOLD'])
        t, u, d = t[selected], u[selected], d[selected]
        last[t, u] = k + 1
        for ti, ui, amplitude in zip(t, u, phasic_amplitude(d, constants)):
            code = (k + 1, int(ti), int(ui))
            assert code in logged, f'missing phasic trigger {code}'
            close(logged[code], amplitude, 'private OU recreates observed-I phasic amplitude', atol=1e-11)
            accepted.add(code)
    assert accepted == set(logged), 'OU replay matches all logged I gates'


def inhibitory_dynamics(z, stem, result, p, constants, replay_noise=False):
    """Reconstruct both discrete charge components and verify passive somatic integration."""
    def get(key):
        return z[stem + key]

    nobs = len(get('network_observed_area'))
    targets = get('phasicinterneuron_units')
    exact(targets, np.flatnonzero(get('network_inhibitory')[:nobs]), 'observed I cell indices')
    step, trial, unit = result
    owned = np.isin(unit, targets)
    order = np.lexsort((step[owned], unit[owned], trial[owned]))
    s, t, u = (a[owned][order] for a in result)
    same = (t[:-1] == t[1:]) & (u[:-1] == u[1:])
    minimum = int(np.ceil(p.refractory_s / p.dt_s - 1e-12)) + 1
    assert np.all(np.diff(s)[same] >= minimum)
    assert np.all(get('spike_pre_reset_mv')[owned] >= p.threshold_mv)

    def phasic(key):
        return get('phasicinterneuron_' + key)

    ts, tt, tu = (phasic(key) for key in ('step', 'trial', 'unit'))
    amplitude = phasic('amplitude_pa')
    assert np.isfinite(amplitude).all() and np.all((amplitude >= constants['PHASIC_MIN_PA'])
                                                    & (amplitude <= constants['PHASIC_MAX_PA']))
    logged = dict(zip(zip(ts.tolist(), tt.tolist(), tu.tolist()), amplitude))
    spike_ids = set(zip(step[owned].tolist(), trial[owned].tolist(), unit[owned].tolist()))
    assert len(logged) == len(amplitude) and set(logged) <= spike_ids
    nstep = round((p.end_s - p.start_s) / p.dt_s)
    ntrials, ncols = int(get('n_trials')), len(targets)
    clock = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    assert clock[0] == 0 and clock[-1] == nstep
    pos = np.searchsorted(targets, tu)
    first = tt == 0
    add = np.zeros((nstep + 1, ncols))
    add[ts[first], pos[first]] = amplitude[first]
    in_tau, out_tau = constants['PHASIC_IN_TAU_S'], constants['PHASIC_OUT_TAU_S']
    assert in_tau < out_tau
    in_loss, out_loss = -np.expm1(-p.dt_s / np.array([in_tau, out_tau]))
    ratio = float(phasic('outward_jump_ratio'))
    assert 0. < ratio < 1.
    close(ratio, out_loss / in_loss, 'equal-and-opposite discrete isolated charge')
    close(p.dt_s * amplitude / in_loss, p.dt_s * ratio * amplitude / out_loss,
          'infinite discrete charge cancellation', atol=1e-11)
    for key, tau, gain in (('in', in_tau, 1.), ('out', out_tau, ratio)):
        trace = lfilter([gain], [1., -np.exp(-p.dt_s / tau)], add, axis=0)
        close(phasic(key + '_trace_pa'), trace[clock], f'own-END {key} current recurrence', atol=2e-10)
        terminal = np.zeros((ntrials, ncols))
        np.add.at(terminal, (tt, pos), gain * amplitude * np.exp(-(nstep - ts) * p.dt_s / tau))
        close(phasic(key + '_final_pa'), terminal, f'all-trial {key} current endpoint', atol=2e-10)

    # A trigger resets readiness at END. Only its own preceding event can reset it.
    last = np.full((nstep + 1, ncols), -np.inf)
    last[ts[first], pos[first]] = ts[first]
    last = np.maximum.accumulate(last, axis=0)
    tau = constants['PHASIC_READY_TAU_S']
    readiness = -np.expm1(-(clock[:, None] - last[clock]) * p.dt_s / tau)
    close(phasic('ready_trace'), readiness, 'first-trial readiness recurrence from logged own ENDs', atol=2e-12)
    last_by_trial = np.full((ntrials, ncols), -np.inf)
    np.maximum.at(last_by_trial, (tt, pos), ts)
    close(phasic('ready_final'), -np.expm1(-(nstep - last_by_trial) * p.dt_s / tau),
          'all-trial readiness endpoints', atol=2e-12)
    order = np.lexsort((ts, tu, tt))
    same = (tt[order][:-1] == tt[order][1:]) & (tu[order][:-1] == tu[order][1:])
    gap = np.diff(ts[order])[same] - 1
    assert np.all(-np.expm1(-gap * p.dt_s / tau) >= constants['PHASIC_READY_THRESHOLD'])
    sampled = first & np.isin(ts - 1, clock[:-1])
    sample = np.searchsorted(clock, ts[sampled] - 1)
    drive = get('private_noise_trace')[sample, tu[sampled]]
    assert np.all(drive >= constants['PHASIC_DRIVE_THRESHOLD'])
    assert np.all(readiness[sample, pos[sampled]] >= constants['PHASIC_READY_THRESHOLD'])
    close(amplitude[sampled], phasic_amplitude(drive, constants), 'observed START private driver amplitude')

    # Current traces store the START values used by integration; the trailing sample
    # is an endpoint and has no subsequent voltage step.
    baseline = get('network_baseline_current_pa')
    expected = (baseline + get('visual_current_trace_pa')[:-1].astype(float)
                + p.noise_sd_pa * get('noise_trace')[:-1] - get('adaptation_trace_pa')[:-1].astype(float))
    expected[:, targets] += phasic('in_trace_pa')[:-1] - phasic('out_trace_pa')[:-1]
    passive = ~np.isin(np.arange(len(baseline)), get('dendritic_target_units'))
    close(get('current_trace_pa')[:-1, passive], expected[:, passive],
          'observed I-only phasic current plus ordinary passive-cell inputs', atol=3e-4)
    if replay_noise:
        replay_phasic_gates(get, result, p, constants, targets, logged)
    if not np.all(np.diff(clock) == 1):
        return int(owned.sum())

    spent = p.dt_s * np.sum(phasic('in_trace_pa')[:-1] - phasic('out_trace_pa')[:-1], axis=0)
    remaining = p.dt_s * (phasic('in_final_pa')[0] / in_loss - phasic('out_final_pa')[0] / out_loss)
    close(spent + remaining, np.zeros(ncols), 'finite trial charge and unspent tail cancel', atol=2e-10)

    voltage = get('voltage_trace_mv')[:, targets].astype(float)
    ge = get('g_exc_trace_ns')[:-1, targets].astype(float)
    gi = get('g_inh_trace_ns')[:-1, targets].astype(float)
    conductance = p.leak_ns + ge + gi
    hold = (p.leak_ns * p.rest_mv + ge * p.exc_reversal_mv + gi * p.inh_reversal_mv
            + expected[:, targets]) / conductance
    candidate = hold + (voltage[:-1] - hold) * np.exp(-conductance * p.dt_s * 1000. / p.capacitance_pf)
    first_spike = owned & (trial == 0)
    fired = np.zeros_like(candidate, dtype=bool)
    fired[step[first_spike] - 1, np.searchsorted(targets, unit[first_spike])] = True
    blocked = np.zeros_like(fired)
    for k, cell in zip(step[first_spike], unit[first_spike]):
        blocked[k:k + minimum - 1, np.searchsorted(targets, cell)] = True
    exact(fired, (candidate >= p.threshold_mv) & ~blocked, 'ordinary passive threshold spike decisions')
    close(get('spike_pre_reset_mv')[first_spike], candidate[fired], 'observed-I threshold values', atol=2e-5)
    candidate[fired | blocked] = p.reset_mv
    close(voltage[1:], candidate, 'ordinary passive observed-I voltage with reset', atol=2e-5)
    return int(owned.sum())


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
            assert str(z[stem + 'dendritic_mode']) == 'phasicinterneuron'
            exact(z[stem + 'network_readout_indices'], np.arange(len(area)), 'physical readout indices')
            exact(z[stem + 'phasicinterneuron_units'], np.flatnonzero(inhibitory[:len(area)]), 'observed I-only state support')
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
                observed_i_gates += len(z[stem + 'phasicinterneuron_step'])
                fast = dict(CONSTANTS, RECRUITMENT_MIN=CONSTANTS['RECRUITMENT_MIN'] * FACILITATION_FLOOR)
                # The frozen E checker assumes I current has only passive terms.
                # Remove the already-verified I aftercurrent from this in-memory view.
                current_key = stem + 'current_trace_pa'
                legacy_current = z[current_key].astype(float)
                legacy_current[:, z[stem + 'phasicinterneuron_units']] -= (
                    z[stem + 'phasicinterneuron_in_trace_pa'] - z[stem + 'phasicinterneuron_out_trace_pa'])
                recruitment_dynamics(ChainMap({current_key: legacy_current}, z), stem, result, p, fast, False)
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
        former_path = Path(str(fit['parent_interneuron_fit_path']))
        assert sha(former_path) == ancestors['output_fit_sha256'][former_path.name] == str(fit['parent_interneuron_fit_sha256'])
        with np.load(former_path, allow_pickle=False) as old:
            former = {stage: incumbent_paths(old, stage) for stage in ('inner', 'train', 'outer')}
            seed_slope = old['matching_initial_control_slope_hz_per_pa'][:, 0]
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
        exact(fit['phasicinterneuron_dc_offsets_pa'], selected, 'selected INNER offset')
        with np.load(probes[choice]['archive'], allow_pickle=False) as z:
            inner_coarse = json.loads(str(z['direct_reference_json']))
            for key, actual in (('coverage', 'joint_probability'), ('density', 'joint_unit_density')):
                close(z['real_pre_joint_' + key], real['inner'][actual], 'MAT-independent raw INNER joint ' + key)
        inner = [*comp['inner'], probes[choice]['reports']]
        inner_ok = check_gate_rows(json.loads(str(fit['inner_statistics_json'])), inner, real['inner'], inner_coarse)
        promoted = bool(fit['promotion_pass'])
        observed_i_spikes = observed_i_gates = 0
        rate_residuals = {}
        outer_joint_errors = {}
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
                    outer_joint_errors[MODES[i]] = error.tolist()
                    for graph, row in enumerate(journal['result']['outer'][i*2:i*2+2]):
                        assert row['model'] == MODES[i]
                        close(row['pre_joint_mae'], error[graph], 'public held-out PRE joint error')
                        close(row['observed_pre_rates_hz_by_type'], subtype_rates(arm)[graph], 'public held-out E/I rates')
        assert promoted == (inner_ok and train_ok)
        assert inner_ok == bool(fit['inner_phasicinterneuron_eligible'])
        assert train_ok == bool(fit['train_phasicinterneuron_eligible'])
        assert set(raw_paths) == set(journal['archive_sha256'])
        for name, hashed in journal['archive_sha256'].items():
            assert inventory[name] == hashed
        return dict(pair=str(fit['pair']), fold=int(fit['fold']), promotion=promoted, inner_eligible=inner_ok,
                    train_eligible=train_ok, number_of_probes=len(probes),
                    observed_i_spikes_audited=observed_i_spikes,
                    observed_i_gates_audited=observed_i_gates,
                    outer_joint_errors=outer_joint_errors,
                    type_rate_residuals_hz=rate_residuals), raw_paths, journal['result']


def main():
    import audit_mechanistic_coupledplateau
    import audit_mechanistic_interneuron
    import mechanistic_phasicinterneuron_experiment as experiment

    model_source = Path(experiment.engine.__file__)
    folder = experiment.OUT
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    assert manifest['status'] == 'complete' and manifest['script_sha256'] == sha(experiment.__file__)
    assert manifest['input_sha256'][str(model_source)] == sha(model_source)
    for name, value in PHASIC.items():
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
            case, archives, result = audit_case(folder / name, fits[name], inventory, ancestors, model_source, PHASIC,
                                                 inspect_states=fold == 0,
                                                 replay_noise=pair == experiment.fit.coarse.PAIRS[-1] and fold == 0)
            cases.append(case)
            audited.update(archives)
            tables['selection'].append(result['choice'])
            for key in ('inner_candidates', 'matching_probes', 'final_training'):
                tables[key].extend(result[key])
            tables['outer_metrics'].extend(result['outer'])
            print(json.dumps(dict(status='phasicinterneuron_case_pass',
                                  pair=case['pair'], fold=fold, promotion=case['promotion'],
                                  number_of_probes=case['number_of_probes'])), flush=True)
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
                   source_sha256={str(path): sha(path) for path in (
                       __file__, model_source, experiment.__file__,
                       audit_mechanistic_interneuron.__file__, audit_mechanistic_coupledplateau.__file__)},
                   input_sha256=inputs,
                   scope='Independent original 30-kHz recording and simulated PRE same-unit joint coverage and densities. '
                         'Verified both E/I rates, typed observed-unit DC, fixed physical graph and exact timing/source selection. '
                         'Eight representative OUTER graphs checked observed-I gates, END current states, discrete charge balance, '
                         'ordinary passive current support, emitted spikes and refractory. One sparse-pair graph replayed every gate decision. '
                         'Other collateral gate metrics use persisted values.')
    summary['type_rate_match_diagnostics'] = diagnostics = {}
    outer_joint = {mode: np.array([case['outer_joint_errors'][mode] for case in cases]) for mode in MODES}
    summary['outer_joint_mae_by_model'] = {mode: float(mae.mean()) for mode, mae in outer_joint.items()}
    jointly_matched = np.ones_like(next(iter(outer_joint.values())), dtype=bool)
    for stage in ('train', 'outer'):
        diagnostics[stage] = {}
        for name in ('incumbent', 'dualplateau'):
            delta = np.asarray([r['type_rate_residuals_hz'][stage][name] for r in cases])
            hit = abs(delta) <= TYPE_TOLERANCE_HZ + 1e-10
            mean_hit = abs(delta.mean(1)) <= TYPE_TOLERANCE_HZ + 1e-10
            diagnostics[stage][name] = dict(graphs_matched=int(hit.all(axis=(2, 3)).sum()),
                                             case_means_matched=int(mean_hit.all(axis=(1, 2)).sum()),
                                             largest_absolute_type_residual_hz=float(abs(delta).max()))
            if stage == 'outer':
                jointly_matched &= hit.all(axis=(2, 3))
    summary['outer_joint_mae_on_common_type_matched_graphs'] = dict(
        graphs=int(jointly_matched.sum()),
        by_model={mode: float(mae[jointly_matched].mean()) for mode, mae in outer_joint.items()}
        if jointly_matched.any() else {})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'final_audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: summary[key] for key in ('all_checks_passed', 'fits', 'raw_archives', 'physical_runs',
                       'representative_physics_graphs', 'full_private_rng_replays', 'promotion_count')}), flush=True)


if __name__ == '__main__':
    main()
