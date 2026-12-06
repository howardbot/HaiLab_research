"""Independently audit synaptic-input-gated post-spike voltage recovery."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_clockrefine import (
    FEATURES, FROZEN_HEADERS, PHASES, ROOT, assert_equal_arrays, burst,
    check_current, check_network, edges, finalize_values, read_json,
    real_phase_density, sha, verify_path,
)
from audit_mechanistic_recoveryvoltage import (
    CLOCK, RECOVERY_DECAY_S, RECOVERY_JUMP_NS, RECOVERY_RESET_S,
    RECOVERY_REVERSAL_MV, SHARED_DRIVES, check_graph, classified_metrics, spike_arrays,
)
from audit_mechanistic_historyrecovery import history_graph, trial0_mask
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_inputrecovery'
PARENT = ROOT / 'results/simulation_network/mechanistic_historyrecovery'
OUTPUT = ROOT / 'results/mechanistic_inputrecovery_audit/final_audit.json'
MODES = ('fine_short', 'recovery_observed_e', 'history_recovery_e', 'synaptic_recovery_e')
GATE_REFERENCE_MV = -60.
GATE_TAUS_S = (.004, .040)
GATE_THRESHOLD_PA = 10.


def impulse_trace(steps, trials, time_constants_s, dt_s):
    """Evaluate a single source's exponential trace at its own spike END times."""
    trail_starts = np.r_[0, 1 + np.flatnonzero(np.diff(trials)), len(trials)]
    train_length = np.diff(trail_starts)
    trace = np.ones((len(steps), len(time_constants_s)))
    for lag in range(1, train_length.max(initial=0)):
        rows = trail_starts[:-1][train_length > lag] + lag
        elapsed = (steps[rows] - steps[rows - 1]) * dt_s
        trace[rows] += np.exp(-elapsed[:, None] / time_constants_s) * trace[rows - 1]
    return trace


def drive_at_spikes(raw, prefix, params, steps, trials, units, target_spikes, reference, gate_taus):
    """Evaluate two filtered synaptic-current components analytically at spike END."""
    stride = round((params.end_s - params.start_s) / params.dt_s) + 1
    delay_ticks = np.rint(raw[prefix + 'network_channel_delays_s'] / params.dt_s).astype(int)
    source_rows = [np.flatnonzero(units == source) for source in range(len(raw[prefix + 'network_area']))]
    query_steps = steps[target_spikes] - 1
    query_trials = trials[target_spikes]
    query_units = units[target_spikes]
    target_rows = [np.flatnonzero(query_units == target) for target in range(len(source_rows))]
    filtered = np.zeros((len(query_steps), len(gate_taus)))
    for polarity, tau, reversal in (('exc', params.exc_tau_s, params.exc_reversal_mv),
                                    ('inh', params.inh_tau_s, params.inh_reversal_mv)):
        weights = raw[prefix + f'network_active_weights_{polarity}_ns']
        taus = np.asarray((tau, *gate_taus))
        decay = np.exp(-params.dt_s / taus)
        scale = (1. - decay[1:]) / (decay[0] - decay[1:])
        for source in np.flatnonzero(weights.any(axis=(0, 1))):
            rows = source_rows[source]
            if len(rows) == 0:
                continue
            order = rows[np.lexsort((steps[rows], trials[rows]))]
            t, s = trials[order], steps[order]
            support = stride * t + s
            trace = impulse_trace(s, t, taus, params.dt_s)
            for channel, target in zip(*np.nonzero(weights[:, :, source]), strict=True):
                q = target_rows[target]
                if len(q) == 0:
                    continue
                time_since_delay = query_steps[q] - delay_ticks[channel]
                previous = np.searchsorted(support, stride * query_trials[q] + time_since_delay,
                                           side='right') - 1
                found = (previous >= 0) & (t[previous] == query_trials[q])
                elapsed = (time_since_delay[found] - s[previous[found]]) * params.dt_s
                assert np.all(elapsed >= 0)
                tail = trace[previous[found]] * np.exp(-(elapsed[:, None] + params.dt_s) / taus)
                # For an impulse at START m the contribution to filter END k+1
                # is (1-b)*(a^(k-m+1) - b^(k-m+1))/(a-b), a=Syn, b=filter.
                filtered[q[found]] += (weights[channel, target, source] * (reversal - reference)
                                        * scale * (tail[:, :1] - tail[:, 1:]))
    return filtered


def synaptic_graph(raw, baseline, prefix, params, weights, dense=False):
    """Reconstruct delayed, filtered inputs and the refractory decision at every E spike."""
    def get(name):
        return raw[prefix + name]

    check_network(raw, baseline, prefix, params)
    assert_equal_arrays(raw, baseline, [prefix + key for key in SHARED_DRIVES])
    steps, trials, units, gaps, hold, n_steps = spike_arrays(raw, prefix, params, weights)
    inhibitory, readout = (get('network_' + key) for key in ('inhibitory', 'readout_indices'))
    targets = readout[~inhibitory[readout]]
    np.testing.assert_array_equal(get('recovery_voltage_units'), targets)
    assert str(get('recovery_voltage_scope')) == 'e'
    assert bool(get('recovery_input_enabled')) and not bool(get('recovery_history_enabled'))
    reset = int(edges(params.dt_s, RECOVERY_RESET_S))
    assert int(get('recovery_voltage_reset_steps')) == reset
    np.testing.assert_array_equal([float(get('recovery_voltage_' + key)) for key in ('decay_s', 'jump_ns', 'reversal_mv')],
                                  [RECOVERY_DECAY_S, RECOVERY_JUMP_NS, RECOVERY_REVERSAL_MV])
    reference = float(get('recovery_input_reference_mv'))
    tau = tuple(float(get('recovery_input_' + key)) for key in ('fast_tau_s', 'background_tau_s'))
    threshold = float(get('recovery_input_threshold_pa'))
    assert (reference, tau, threshold) == (GATE_REFERENCE_MV, GATE_TAUS_S, GATE_THRESHOLD_PA)
    local = np.full(len(inhibitory), -1, dtype=int)
    local[targets] = np.arange(len(targets))
    selected = local[units] >= 0
    own_steps, own_trials, own_units = steps[selected], trials[selected], units[selected]
    own_serial = own_trials * len(targets) + local[own_units]
    filters = drive_at_spikes(raw, prefix, params, steps, trials, units, selected, reference, tau)
    drive = filters[:, 0] - filters[:, 1]
    enabled = drive >= threshold
    ended = own_steps + hold <= n_steps
    end_step, end_trial, end_unit = own_steps[ended] + hold, own_trials[ended], own_units[ended]
    for name, expected in (('step', end_step), ('trial', end_trial), ('unit', end_unit)):
        np.testing.assert_array_equal(get('recovery_voltage_release_' + name), expected)
    log_drive = get('recovery_input_release_drive_pa')
    np.testing.assert_allclose(log_drive, drive[ended], rtol=0., atol=3e-10)
    np.testing.assert_array_equal(get('recovery_input_release_active'), enabled[ended])
    release = get('recovery_voltage_release_mv')
    assert np.isfinite(release).all() and len(release) == len(end_step)
    np.testing.assert_array_equal(release[~enabled[ended]], np.full((~enabled[ended]).sum(), params.reset_mv))

    sample_steps = np.rint((get('trace_times_s') - params.start_s) / params.dt_s).astype(int)
    np.testing.assert_array_equal(sample_steps, np.r_[np.arange(0, n_steps, params.record_every_n), n_steps])
    voltage = get('voltage_trace_mv')
    assert np.isfinite(voltage).all()
    sample_index = np.searchsorted(sample_steps, end_step)
    visible = (end_trial == 0) & (sample_steps[sample_index] == end_step)
    np.testing.assert_allclose(release[visible], voltage[sample_index[visible], end_unit[visible]], rtol=0., atol=5e-6)
    all_active = np.zeros(len(steps), dtype=bool)
    all_active[selected] = enabled
    clamp_durations = np.where(all_active, reset, hold)
    trial0 = trials == 0
    clamped = trial0_mask(steps[trial0], units[trial0], clamp_durations[trial0], (n_steps + 1, voltage.shape[1]))
    np.testing.assert_allclose(voltage[clamped[sample_steps]], params.reset_mv, rtol=0., atol=1e-7)

    jumps = enabled & (own_trials == 0)
    impulses = np.zeros((n_steps + 1, len(targets)))
    impulses[own_steps[jumps], local[own_units[jumps]]] = RECOVERY_JUMP_NS
    decay = np.exp(-params.dt_s / RECOVERY_DECAY_S)
    trace = lfilter([1.], [1., -decay], impulses, axis=0)
    np.testing.assert_allclose(get('recovery_voltage_g_trace_ns'), trace[sample_steps], rtol=0., atol=6e-13)
    final = get('recovery_voltage_g_final_ns')
    expected_final = np.bincount(own_serial[enabled],
                                 weights=RECOVERY_JUMP_NS * np.exp(-(n_steps - own_steps[enabled]) * params.dt_s / RECOVERY_DECAY_S),
                                 minlength=final.size).reshape(final.shape)
    np.testing.assert_allclose(final, expected_final, rtol=0., atol=6e-13)

    regional, classes = classified_metrics(raw, prefix, params, weights, steps, trials, units)
    result = dict(regional_density=regional, class_metrics=classes, spikes=len(steps),
                  input_gates_checked=len(enabled), enabled_recovery_events=int(enabled.sum()),
                  maximum_drive_error_pa=float(np.max(abs(log_drive - drive[ended]), initial=0.)),
                  sampled_hard_clamp_voltages=int(clamped[sample_steps].sum()), releases=len(release),
                  current_samples=check_current(raw, prefix, params),
                  shortest_observed_isi_ms=float(gaps.min() * params.dt_s * 1000.) if len(gaps) else None)
    if dense:
        result['dense_voltage_replay'] = dense_voltage_replay(raw, prefix, params, clamp_durations)
    return result


def dense_voltage_replay(raw, prefix, params, spike_clamp_durations):
    """Use dense recording to test an independent membrane update at every trial-0 step."""
    import mechanistic_inputrecovery_model as engine

    def get(name):
        return raw[prefix + name]

    network_prefix = prefix + 'network_'
    network = {key.removeprefix(network_prefix): raw[key] for key in raw.files if key.startswith(network_prefix)}
    network['n_observed'] = len(network['observed_area'])
    pulses = json.loads(str(raw['pulses_by_area_json']))
    mechanism = engine.combined.Mechanism(**json.loads(str(raw['mechanism_json'])))
    p = replace(params, record_every_n=1)
    dense = engine.simulate(network, p, pulses, int(get('n_trials')), int(get('simulation_seed')),
                            mechanism=mechanism, tau_by_area=raw['rise_tau_s'],
                            condition_gain_by_trial_area=get('condition_gains'),
                            state_fraction=float(get('state_fraction')),
                            state_cross_fraction=float(get('state_cross_fraction')),
                            state_tau_s=float(get('state_tau_s')), feedback_jump_pa=float(get('feedback_jump_pa')),
                            dendritic_mode=str(raw['dendritic_mode']), aftercurrent_peak_pa=float(get('marginalburst_peak_pa')),
                            recovery_scope='e', recovery_history=False, recovery_input=True)
    for key in ('spike_step', 'spike_trial', 'spike_unit', 'spike_pre_reset_mv', 'recovery_voltage_release_step',
                'recovery_voltage_release_trial', 'recovery_voltage_release_unit', 'recovery_voltage_release_mv',
                'recovery_input_release_active', 'recovery_input_release_drive_pa'):
        np.testing.assert_array_equal(dense[key], get(key), err_msg=f'Dense replay changed {key}')
    sparse_idx = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    for key in ('trace_times_s', 'voltage_trace_mv', 'g_exc_trace_ns', 'g_inh_trace_ns',
                'current_trace_pa', 'recovery_voltage_g_trace_ns', 'recovery_input_trace_pa'):
        np.testing.assert_array_equal(dense[key][sparse_idx], get(key), err_msg=f'Dense replay changed {key}')

    trial0 = dense['spike_trial'] == 0
    fired_steps = dense['spike_step'][trial0]
    fired_units = dense['spike_unit'][trial0]
    starts = dense['voltage_trace_mv'].astype(float)
    n_steps, n_units = starts.shape[0] - 1, starts.shape[1]
    ge, gi, drive = (dense[field][:-1].astype(float) for field in ('g_exc_trace_ns', 'g_inh_trace_ns', 'current_trace_pa'))
    k_conductance = np.zeros((n_steps, n_units))
    k_conductance[:, get('recovery_voltage_units')] = dense['recovery_voltage_g_trace_ns'][:-1]
    conductance = p.leak_ns + ge + gi + k_conductance
    combined_drive = (p.leak_ns * p.rest_mv + ge * p.exc_reversal_mv + gi * p.inh_reversal_mv
                      + k_conductance * RECOVERY_REVERSAL_MV + drive)
    integrated = starts[:-1] + ((combined_drive - conductance * starts[:-1]) / conductance
                                * -np.expm1(-conductance * p.dt_s * 1000. / p.capacitance_pf))
    refractory = int(edges(p.dt_s, p.refractory_s))
    # For an integration interval starting at step k, [spike, spike+duration)
    # is clamped; the sample at spike+duration is the prior clamped endpoint.
    clamped = trial0_mask(fired_steps, fired_units, spike_clamp_durations[trial0] - 1, integrated.shape)
    held = trial0_mask(fired_steps, fired_units, np.full(len(fired_steps), refractory - 1), integrated.shape)
    real_spike = np.zeros_like(held)
    real_spike[fired_steps - 1, fired_units] = True
    result_voltage = np.where(clamped | real_spike, p.reset_mv, integrated)
    np.testing.assert_allclose(result_voltage, starts[1:], rtol=0., atol=1.5e-5)
    predicted_spike = (integrated >= p.threshold_mv) & ~held
    near = abs(integrated - p.threshold_mv) <= 1.5e-5
    np.testing.assert_array_equal(predicted_spike[~near], real_spike[~near])
    np.testing.assert_allclose(integrated[real_spike], dense['spike_pre_reset_mv'][trial0], rtol=0., atol=1.5e-5)
    release = dense['recovery_voltage_release_trial'] == 0
    release_row = dense['recovery_voltage_release_step'][release] - 1
    release_column = dense['recovery_voltage_release_unit'][release]
    np.testing.assert_allclose(dense['recovery_voltage_release_mv'][release],
                               result_voltage[release_row, release_column], rtol=0., atol=1.5e-5)
    targets = get('recovery_voltage_units')
    synaptic_p_a = ge[:, targets] * (p.exc_reversal_mv - GATE_REFERENCE_MV) + gi[:, targets] * (p.inh_reversal_mv - GATE_REFERENCE_MV)
    filtered = []
    for tau in GATE_TAUS_S:
        alpha = -np.expm1(-p.dt_s / tau)
        trajectory = lfilter([alpha], [1., alpha - 1.], synaptic_p_a, axis=0)
        filtered.append(np.vstack((np.zeros(len(targets)), trajectory)))
    gate_error = np.abs(dense['recovery_input_trace_pa'] - np.stack(filtered, axis=1))
    assert gate_error.max() < 5e-5
    return dict(independent_voltage_steps=integrated.size, recovering_held_steps=int((held & ~clamped).sum()),
                first_trial_release_count=int(release.sum()), max_next_voltage_error_mv=float(abs(result_voltage - starts[1:]).max()),
                near_float32_threshold_states=int(near.sum()), maximum_gate_trace_error_pa=float(gate_error.max()))


def summary(cases):
    real = np.stack([case['real_regional_density'] for case in cases])
    models = np.array([[[graph['regional_density'] for graph in arm['graphs']]
                        for arm in case['models']] for case in cases])
    rates = np.array([[[graph['class_metrics'][..., -1] for graph in arm['graphs']]
                       for arm in case['models']] for case in cases])
    error = abs(models - real[:, None, None])
    order_excess = abs((models[..., 7] - models[..., 8]) - (real[..., 7] - real[..., 8])[:, None, None])
    comparisons = {}
    for arm, name in enumerate(MODES[:-1]):
        shift = abs(rates[:, -1] - rates[:, arm])
        matched = (shift <= 1. + 1e-10).all(axis=(3, 4))
        comparisons[name] = []
        for phase in range(len(PHASES)):
            included = matched[..., phase]
            comparisons[name].append(dict(matched_graphs=int(included.sum()), maximum_abs_shift_hz=float(shift[..., phase, :, :].max()),
                reference_mae=error[:, arm, :, phase][included].mean(axis=(0, 1)) if included.any() else None,
                candidate_mae=error[:, -1, :, phase][included].mean(axis=(0, 1)) if included.any() else None))
    return dict(real_mean=real.mean(0), model_mean=dict(zip(MODES, models.mean(axis=(0, 2)), strict=True)),
                mae=dict(zip(MODES, error.mean(axis=(0, 2, 4)), strict=True)),
                order_excess_mae=dict(zip(MODES, order_excess.mean(axis=(0, 2, 4)), strict=True)),
                rate_matching=comparisons)


def audit_case(case, parent_manifest, manifest):
    pair, fold = case['pair'], int(case['fold'])
    fit = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    parent_case = verify_path(case['parent_history_case_path'], case['parent_history_case_sha256'])
    assert parent_case.parent == PARENT and parent_manifest['case_files_sha256'][parent_case.name] == case['parent_history_case_sha256']
    inherited = read_json(parent_case)
    assert (pair, fold) == (inherited['pair'], int(inherited['fold']))
    assert (str(fit), case['parent_fit_sha256']) == (inherited['parent_fit_path'], inherited['parent_fit_sha256'])
    previous_arms = {arm['name']: arm for arm in inherited['variants']}
    previous_paths = [(case['source_path'], case['source_sha256']), (case['always_path'], case['always_sha256']),
                      (case['history_path'], case['history_sha256'])]
    assert tuple(arm['name'] for arm in case['variants']) == MODES
    for index, (arm, location) in enumerate(zip(case['variants'][:-1], previous_paths, strict=True)):
        earlier = previous_arms[arm['name']]
        assert location == (earlier['raw_path'], earlier['raw_sha256']) == (arm['raw_path'], arm['raw_sha256'])
        assert arm['reused'] and arm['network_runs'] == 0 and arm['recovery_history'] == (index == 2)
        assert not arm['recovery_input']

    with np.load(fit, allow_pickle=False) as fit_raw, np.load(previous_paths[0][0], allow_pickle=False) as baseline:
        assert str(fit_raw['pair']) == pair and int(fit_raw['fold']) == fold
        recorded = real_phase_density(fit_raw)
        np.testing.assert_allclose(recorded[0, :, 5:7], fit_raw['real_outer_pre_sequence_area_band_density'], rtol=0., atol=1e-10)
        weights = burst.first.weights(*(fit_raw['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        params = Parameters(**json.loads(str(baseline['parameters_json'])))
        assert (params.dt_s, params.refractory_s) == CLOCK
        assert params.start_s <= PHASES[0][0] and params.end_s >= PHASES[-1][-1]
        profiles = tuple(key for key in baseline.files if key.startswith('input_profile_'))
        models = []
        for index, arm in enumerate(case['variants']):
            path = verify_path(arm['raw_path'], arm['raw_sha256'])
            assert (arm['dt_s'], arm['refractory_s']) == CLOCK and arm['recovery_scope'] == ('off' if index == 0 else 'e')
            with np.load(path, allow_pickle=False) as raw:
                assert str(raw['pair']) == pair and int(raw['fold']) == fold and str(raw['stage']) == 'outer'
                assert json.loads(str(raw['parameters_json'])) == json.loads(arm['treatment_parameters_json']) == vars(params)
                assert_equal_arrays(raw, baseline, (*FROZEN_HEADERS, *profiles))
                if index == len(MODES) - 1:
                    assert path.parent == RUN / 'raw' and not arm['reused'] and arm['network_runs'] == 2
                    assert manifest['raw_output_sha256'][str(path.relative_to(RUN))] == arm['raw_sha256']
                    assert arm['recovery_input'] and bool(raw['recovery_input']) and not arm['recovery_history']
                    assert not bool(raw['recovery_history'])
                    assert str(raw['variant_name']) == arm['name'] and str(raw['recovery_scope']) == 'e'
                    assert str(raw['source_sha256']) == manifest['script_sha256'] and str(raw['engine_sha256']) == manifest['engine_sha256']
                    assert (str(raw['parent_fit_path']), str(raw['parent_fit_sha256'])) == (str(fit), case['parent_fit_sha256'])
                    assert (str(raw['parent_history_case_path']), str(raw['parent_history_case_sha256'])) == (str(parent_case), case['parent_history_case_sha256'])
                    assert (str(raw['parent_raw_archive_path']), str(raw['parent_raw_archive_sha256'])) == previous_paths[0]
                    assert (str(raw['parent_always_archive_path']), str(raw['parent_always_archive_sha256'])) == previous_paths[1]
                    assert (str(raw['parent_history_archive_path']), str(raw['parent_history_archive_sha256'])) == previous_paths[2]
                graphs = []
                for graph in range(2):
                    prefix = f'outer_graph{graph}_'
                    assert int(raw[prefix + 'simulation_seed']) == int(fit_raw['test_seeds'][graph])
                    assert int(raw[prefix + 'network_graph_seed']) == int(fit_raw['test_graph_seeds'][graph])
                    if index < 2:
                        record = check_graph(raw, baseline, prefix, params, weights, arm['recovery_scope'])
                    elif index == 2:
                        record = history_graph(raw, baseline, prefix, params, weights)
                    else:
                        dense = pair == 'CIP_3/V3A_1' and fold == 0 and graph == 0
                        record = synaptic_graph(raw, baseline, prefix, params, weights, dense)
                    graphs.append(record)
                models.append(dict(name=arm['name'], graphs=graphs))
    return dict(pair=pair, fold=fold, models=models, real_regional_density=recorded)


def main():
    driver = ROOT / 'analysis/mechanistic_inputrecovery_experiment.py'
    engine = ROOT / 'analysis/mechanistic_inputrecovery_model.py'
    manifest_path = RUN / 'manifest.json'
    provenance = RUN / 'execution_provenance.json'
    manifest = read_json(manifest_path)
    parent = read_json(PARENT / 'manifest.json')
    assert manifest['status'] == parent['status'] == 'complete'
    assert tuple(manifest['variant_names']) == MODES
    assert all(value == manifest[key] for key, value in read_json(provenance).items())
    assert sha(driver) == manifest['script_sha256'] and sha(engine) == manifest['engine_sha256']
    for path, checksum in manifest['input_sha256'].items():
        verify_path(path, checksum)
    cases, replay, files, raw_inventory = [], [], {}, {}
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(RUN / name, checksum)
        files[str(path)] = checksum
        case = read_json(path)
        cases.append(audit_case(case, parent, manifest))
        if case['history_replay'] is not None:
            replay.append(case['history_replay'])
        for arm in case['variants']:
            path = Path(arm['raw_path'])
            files[str(path)] = arm['raw_sha256']
            if not arm['reused']:
                raw_inventory[str(path.relative_to(RUN))] = arm['raw_sha256']
        print(json.dumps(dict(status='inputrecovery_case_pass', pair=case['pair'], fold=case['fold'])), flush=True)
    assert raw_inventory == manifest['raw_output_sha256'] and len(raw_inventory) == 16
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert manifest['network_runs'] == 32 and manifest['reused_network_runs'] == 96
    assert replay == [manifest['exact_history_replay']] and manifest['verification_runs'] == 1
    assert replay[0]['identical_fields'] >= 100
    graphs = [graph for case in cases for graph in case['models'][-1]['graphs']]
    dense, = [graph['dense_voltage_replay'] for graph in graphs if 'dense_voltage_replay' in graph]
    results = dict(all_checks_passed=True, fits=16, new_archives=16, physical_runs=32, verification_runs=1,
                   cases=cases, feature_names=FEATURES, phase_windows_s=PHASES, summary=summary(cases),
                   input_gates_checked=sum(graph['input_gates_checked'] for graph in graphs),
                   enabled_recovery_events=sum(graph['enabled_recovery_events'] for graph in graphs),
                   maximum_drive_error_pa=max(graph['maximum_drive_error_pa'] for graph in graphs),
                   hard_clamp_samples=sum(graph['sampled_hard_clamp_voltages'] for graph in graphs),
                   releases_checked=sum(graph['releases'] for graph in graphs), dense_voltage_replay=dense,
                   source_sha256={str(path): sha(path) for path in (Path(__file__), driver, engine)},
                   input_sha256={**manifest['input_sha256'], **files, str(manifest_path): sha(manifest_path),
                                 str(provenance): sha(provenance)},
                   scope=('Raw native-clock intervals, ordered sequence and E/I rates, archived connection and exogenous '
                          'drive invariance, analytical synaptic gate replay on every candidate graph, K conductance '
                          'recurrence and release timing, and dense voltage math on trial zero of one graph. '
                          'Previously explored folds; no calibration or promotion.'))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(OUTPUT)
    print(json.dumps({key: results[key] for key in ('all_checks_passed', 'fits', 'physical_runs', 'verification_runs',
                                                     'input_gates_checked', 'enabled_recovery_events',
                                                     'maximum_drive_error_pa')}), flush=True)


if __name__ == '__main__':
    main()
