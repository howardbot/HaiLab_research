"""Replay the resource-gated excitatory aftercurrent and audit its frozen controls."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_clockrefine import (
    FEATURES, FROZEN_HEADERS, PHASES, ROOT, assert_equal_arrays, burst,
    edges, finalize_values, read_json, real_phase_density, sha, verify_path,
)
from audit_mechanistic_historyrecovery import history_graph, trial0_mask
from audit_mechanistic_inputrecovery import MODES as PRIOR_MODES, synaptic_graph
from audit_mechanistic_recoveryvoltage import (
    CLOCK, RECOVERY_JUMP_NS, RECOVERY_RESET_S, RECOVERY_REVERSAL_MV, SHARED_DRIVES, check_graph,
)
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_resourcerecovery'
PARENT = ROOT / 'results/simulation_network/mechanistic_inputrecovery'
OUTPUT = ROOT / 'results/mechanistic_resourcerecovery_audit/final_audit.json'
MODES = (*PRIOR_MODES, 'resource_recovery_e')


def private_drive_replay(raw, prefix, p, step, trial, unit):
    """Read own OU states at queried fine-step ends without simulator innovation code."""
    def get(field):
        return raw[prefix + field]

    assert p.dt_s == .0001 and np.all(np.diff(step) >= 0)
    n_trials = int(get('n_trials'))
    n_observed = len(get('network_readout_indices'))
    n_units = len(get('network_area'))
    total_ticks = round((p.end_s - p.start_s) / p.dt_s)
    assert total_ticks % 2 == 0
    a = np.exp(-p.dt_s / p.noise_tau_s)
    a2 = np.exp(-2. * p.dt_s / p.noise_tau_s)
    coarse_sd = np.sqrt(1. - a2**2)
    midpoint_weight = a / (1. + a * a)
    midpoint_sd = np.sqrt((1. - a * a) / (1. + a * a))
    seed = int(get('simulation_seed'))
    rng = np.random.default_rng(seed)
    bridge_rng = np.random.default_rng(seed + 86000001)
    initial = rng.standard_normal((n_trials, n_observed))
    rng.standard_normal(n_trials)
    private_columns = n_trials * n_observed
    result = np.empty(len(step))
    query_interval = (step - 1) // 2
    for begin in range(0, total_ticks // 2, 128):
        end = min(begin + 128, total_ticks // 2)
        size = end - begin
        z = rng.standard_normal((size, private_columns + n_trials))[:, :private_columns]
        w = bridge_rng.standard_normal((size, n_trials * (n_units + 5)))[:, :private_columns]
        z = z.reshape(size, n_trials, n_observed)
        w = w.reshape(size, n_trials, n_observed)
        endpoint, _ = lfilter([coarse_sd], [1., -a2], z, axis=0, zi=(a2 * initial)[None])
        first, last = np.searchsorted(query_interval, [begin, end])
        row = query_interval[first:last] - begin
        tr, un = trial[first:last], unit[first:last]
        at_end = endpoint[row, tr, un]
        at_start = np.vstack((initial[None], endpoint))[row, tr, un]
        result[first:last] = np.where(step[first:last] % 2,
            midpoint_weight * (at_start + at_end) + midpoint_sd * w[row, tr, un], at_end)
        initial = endpoint[-1].copy()
    np.testing.assert_allclose(initial, get('final_observed_private'), rtol=0., atol=2e-12)
    first_trial = trial == 0
    sample_ends = get('clockrefine_noise_end_step')
    available = np.searchsorted(sample_ends, step[first_trial]).clip(max=len(sample_ends) - 1)
    visible = sample_ends[available] == step[first_trial]
    np.testing.assert_allclose(result[first_trial][visible],
        get('clockrefine_noise_end_private')[available[visible], unit[first_trial][visible]], rtol=0., atol=2e-12)
    return result


def resource_graph(raw, baseline, prefix, p, weights, dense=False):
    """Check the resource recurrence, old passive waveform, and inherited recovery."""
    def get(field):
        return raw[prefix + field]

    result = synaptic_graph(raw, baseline, prefix, p, weights)
    assert bool(get('aftercurrent_resource_enabled'))
    tau = float(get('aftercurrent_resource_tau_s'))
    retention = float(get('aftercurrent_resource_retained'))
    assert (tau, retention) == (.020, .30)
    targets = get('marginalburst_units')
    types, readout = (get('network_' + key) for key in ('inhibitory', 'readout_indices'))
    np.testing.assert_array_equal(targets, readout[~types[readout]])
    n_trials, n_targets = int(get('n_trials')), len(targets)
    tick_stop = round((p.end_s - p.start_s) / p.dt_s)
    lookup = np.full(len(types), -1, dtype=int)
    lookup[targets] = np.arange(n_targets)
    own_steps, own_trials, own_units = (get('spike_' + field) for field in ('step', 'trial', 'unit'))
    take = lookup[own_units] >= 0
    own_steps, own_trials, own_units = (x[take].astype(np.int64) for x in (own_steps, own_trials, own_units))
    own_id = own_trials * n_targets + lookup[own_units]
    own_order = np.lexsort((own_steps, own_id))
    sorted_id = own_id[own_order]
    flags = np.r_[True, np.diff(sorted_id) != 0][:len(sorted_id)]
    first, = np.nonzero(flags)
    end = np.r_[first[1:], len(own_order)]
    last_own = np.full(n_trials * n_targets, -int(edges(p.dt_s, .012)), dtype=np.int64)
    gap = np.empty(len(own_steps), dtype=np.int64)
    gap[own_order] = np.where(flags, own_steps[own_order] + int(edges(p.dt_s, .012)),
                              np.diff(own_steps[own_order], prepend=0))
    last_own[sorted_id[first]] = own_steps[own_order[end - 1]]

    private = private_drive_replay(raw, prefix, p, own_steps, own_trials, own_units)
    selected = private >= .9
    steps, trials, units, ids = (x[selected] for x in (own_steps, own_trials, own_units, own_id))
    for key, expected in (('step', steps), ('trial', trials), ('unit', units), ('gap_steps', gap[selected])):
        np.testing.assert_array_equal(get('marginalburst_' + key), expected)
    np.testing.assert_allclose(get('marginalburst_drive'), private[selected], rtol=0., atol=2e-12)

    order = np.lexsort((steps, ids))
    same = ids[order]
    groups = np.r_[np.flatnonzero(np.r_[True, np.diff(same) != 0][:len(same)]), len(order)]
    n_in_train = np.diff(groups)
    stock = np.ones(len(order))
    # Only jumps consume stock. Ineligible spikes introduce no discontinuity.
    for j in range(1, n_in_train.max(initial=0)):
        index = groups[:-1][n_in_train > j] + j
        elapsed = (steps[order[index]] - steps[order[index - 1]]) * p.dt_s
        stock[order[index]] = 1. - (1. - retention * stock[order[index - 1]]) * np.exp(-elapsed / tau)
    np.testing.assert_allclose(get('aftercurrent_resource_before'), stock, rtol=0., atol=2e-13)
    peak = float(get('marginalburst_peak_pa'))
    np.testing.assert_equal(get('marginalburst_peak_pa'), baseline[prefix + 'marginalburst_peak_pa'])
    tau_r, tau_f, tau_s = .0018, .0038, .020
    peak_time = np.log(tau_f / tau_r) / (1. / tau_r - 1. / tau_f)
    peak_factor = np.exp(-peak_time / tau_f) - np.exp(-peak_time / tau_r)
    expected_jump = stock * (peak / peak_factor) * (1. - .35 * np.exp(-(private[selected] - .9) / .7))
    np.testing.assert_allclose(get('marginalburst_jump_pa'), expected_jump, rtol=0., atol=3e-10)
    most_recent = order[groups[1:] - 1]
    waited = (last_own[ids[most_recent]] - steps[most_recent]) * p.dt_s
    assert np.all(waited >= 0.)
    expected_latest = np.ones(n_trials * n_targets)
    expected_latest[ids[most_recent]] = 1. - (1. - retention * stock[most_recent]) * np.exp(-waited / tau)
    np.testing.assert_allclose(get('aftercurrent_resource_latest_state').ravel(), expected_latest, rtol=0., atol=2e-13)

    clock = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    state = get('marginalburst_state_trace')
    final = get('marginalburst_state_final')
    impulses = np.zeros((tick_stop + 1, n_targets))
    in_first_trial = trials == 0
    impulses[steps[in_first_trial], lookup[units[in_first_trial]]] = expected_jump[in_first_trial]
    for i, t in enumerate((tau_r, tau_f, tau_s)):
        trace = lfilter([1.], [1., -np.exp(-p.dt_s / t)], impulses, axis=0)
        np.testing.assert_allclose(state[:, i], trace[clock], rtol=0., atol=1e-9)
        ends = np.bincount(ids, weights=expected_jump * np.exp(-(tick_stop - steps) * p.dt_s / t),
                           minlength=n_trials * n_targets)
        np.testing.assert_allclose(final[i].ravel(), ends, rtol=0., atol=1e-9)
    sampled_last = np.full_like(impulses, -int(edges(p.dt_s, .012)))
    in_first_trial = own_trials == 0
    sampled_last[own_steps[in_first_trial], lookup[own_units[in_first_trial]]] = own_steps[in_first_trial]
    np.testing.assert_array_equal(state[:, 3], np.maximum.accumulate(sampled_last, axis=0)[clock])
    np.testing.assert_array_equal(final[3].ravel(), last_own)
    result.update(private_own_spikes_checked=len(own_steps), resource_releases_checked=len(stock),
                  resource_sub12ms_releases=int((gap[selected] < int(edges(p.dt_s, .012))).sum()),
                  maximum_resource_error=float(np.max(abs(stock - get('aftercurrent_resource_before')), initial=0.)),
                  maximum_resource_jump_error_pa=float(np.max(abs(expected_jump - get('marginalburst_jump_pa')), initial=0.)))
    if dense:
        result['dense_voltage_replay'] = representative_voltage(raw, prefix, p)
    return result


def representative_voltage(raw, prefix, params):
    import mechanistic_resourcerecovery_model as engine

    def get(field):
        return raw[prefix + field]

    network_prefix = prefix + 'network_'
    network = {key.removeprefix(network_prefix): raw[key] for key in raw.files if key.startswith(network_prefix)}
    network['n_observed'] = len(network['observed_area'])
    p = replace(params, record_every_n=1)
    mechanism = engine.combined.Mechanism(**json.loads(str(raw['mechanism_json'])))
    dense = engine.simulate(network, p, json.loads(str(raw['pulses_by_area_json'])),
                            int(get('n_trials')), int(get('simulation_seed')), mechanism=mechanism,
                            tau_by_area=raw['rise_tau_s'], condition_gain_by_trial_area=get('condition_gains'),
                            state_fraction=float(get('state_fraction')), state_cross_fraction=float(get('state_cross_fraction')),
                            state_tau_s=float(get('state_tau_s')), feedback_jump_pa=float(get('feedback_jump_pa')),
                            dendritic_mode=str(raw['dendritic_mode']), aftercurrent_peak_pa=float(get('marginalburst_peak_pa')),
                            recovery_scope='e', recovery_input=True, resource_aftercurrent=True)
    for key in ('spike_step', 'spike_trial', 'spike_unit', 'spike_pre_reset_mv', 'marginalburst_jump_pa',
                'aftercurrent_resource_before', 'recovery_voltage_release_mv', 'recovery_input_release_active'):
        np.testing.assert_array_equal(dense[key], get(key), err_msg=f'Dense replay changed {key}')
    sparse = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    for key in ('trace_times_s', 'voltage_trace_mv', 'g_exc_trace_ns', 'g_inh_trace_ns',
                'current_trace_pa', 'recovery_voltage_g_trace_ns', 'recovery_input_trace_pa'):
        np.testing.assert_array_equal(dense[key][sparse], get(key), err_msg=f'Dense replay changed {key}')

    trial0 = dense['spike_trial'] == 0
    fired_step, fired_unit = dense['spike_step'][trial0], dense['spike_unit'][trial0]
    release0 = (dense['recovery_voltage_release_trial'] == 0) & dense['recovery_input_release_active']
    hold = int(edges(p.dt_s, p.refractory_s))
    reset = int(edges(p.dt_s, RECOVERY_RESET_S))
    targets = get('recovery_voltage_units')
    # A last-step spike with no completed release still receives a shorter clamp
    # if its dense synaptic state crosses the known gate threshold.
    local = np.full(len(network['area']), -1, dtype=int)
    local[targets] = np.arange(len(targets))
    scope = local[fired_unit] >= 0
    fast, slow = dense['recovery_input_trace_pa'][fired_step[scope], :, local[fired_unit[scope]]].T
    enabled = np.zeros(len(fired_step), dtype=bool)
    enabled[scope] = fast - slow >= float(get('recovery_input_threshold_pa'))
    released = fired_step + hold < len(dense['trace_times_s'])
    np.testing.assert_array_equal(fired_step[released & enabled] + hold, dense['recovery_voltage_release_step'][release0])
    np.testing.assert_array_equal(fired_unit[released & enabled], dense['recovery_voltage_release_unit'][release0])

    voltage = dense['voltage_trace_mv'].astype(float)
    ge, gi, drive = (dense[field][:-1].astype(float) for field in ('g_exc_trace_ns', 'g_inh_trace_ns', 'current_trace_pa'))
    gk = np.zeros_like(ge)
    gk[:, targets] = dense['recovery_voltage_g_trace_ns'][:-1]
    conductance = p.leak_ns + ge + gi + gk
    membrane_input = (p.leak_ns * p.rest_mv + ge * p.exc_reversal_mv + gi * p.inh_reversal_mv
                      + RECOVERY_REVERSAL_MV * gk + drive)
    integrated = voltage[:-1] + (membrane_input / conductance - voltage[:-1]) * -np.expm1(
        -conductance * p.dt_s * 1000. / p.capacitance_pf)
    clamped = trial0_mask(fired_step, fired_unit, np.where(enabled, reset, hold) - 1, integrated.shape)
    held = trial0_mask(fired_step, fired_unit, np.full(len(fired_step), hold - 1), integrated.shape)
    fired = np.zeros_like(held)
    fired[fired_step - 1, fired_unit] = True
    expected = np.where(clamped | fired, p.reset_mv, integrated)
    np.testing.assert_allclose(expected, voltage[1:], rtol=0., atol=1.5e-5)
    near = abs(integrated - p.threshold_mv) <= 1.5e-5
    computed_spike = (integrated >= p.threshold_mv) & ~held
    np.testing.assert_array_equal(computed_spike[~near], fired[~near])
    np.testing.assert_allclose(integrated[fired], dense['spike_pre_reset_mv'][trial0], rtol=0., atol=1.5e-5)
    return dict(independent_voltage_steps=integrated.size, recovering_held_steps=int((held & ~clamped).sum()),
                max_next_voltage_error_mv=float(abs(expected - voltage[1:]).max()))


def audit_case(case, parent, manifest):
    pair, fold = case['pair'], int(case['fold'])
    fit = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    parent_path = verify_path(case['parent_input_case_path'], case['parent_input_case_sha256'])
    assert parent_path.parent == PARENT
    assert parent['case_files_sha256'][parent_path.name] == case['parent_input_case_sha256']
    inherited = read_json(parent_path)
    assert (pair, fold) == (inherited['pair'], int(inherited['fold']))
    assert str(fit) == inherited['parent_fit_path'] and case['parent_fit_sha256'] == inherited['parent_fit_sha256']
    assert tuple(arm['name'] for arm in case['variants']) == MODES
    for arm, earlier in zip(case['variants'][:-1], inherited['variants'], strict=True):
        assert arm['name'] == earlier['name']
        assert (arm['raw_path'], arm['raw_sha256']) == (earlier['raw_path'], earlier['raw_sha256'])
        assert arm['reused'] and arm['network_runs'] == 0 and not arm['resource_aftercurrent']
        assert arm['treatment_parameters_json'] == earlier['treatment_parameters_json']
    exact = case['variants'][-2]
    assert (case['synaptic_path'], case['synaptic_sha256']) == (exact['raw_path'], exact['raw_sha256'])
    hard = case['variants'][0]
    assert (case['source_path'], case['source_sha256']) == (hard['raw_path'], hard['raw_sha256'])
    with np.load(fit, allow_pickle=False) as fit_raw, np.load(exact['raw_path'], allow_pickle=False) as baseline:
        assert str(fit_raw['pair']) == pair and int(fit_raw['fold']) == fold
        recorded = real_phase_density(fit_raw)
        np.testing.assert_allclose(recorded[0, :, 5:7], fit_raw['real_outer_pre_sequence_area_band_density'], rtol=0., atol=1e-10)
        weights = burst.first.weights(*(fit_raw['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        params = Parameters(**json.loads(str(baseline['parameters_json'])))
        assert (params.dt_s, params.refractory_s) == CLOCK
        assert params.start_s <= PHASES[0][0] and params.end_s >= PHASES[-1][-1]
        profiles = tuple(key for key in baseline.files if key.startswith('input_profile_'))
        models = []
        for i, arm in enumerate(case['variants']):
            path = verify_path(arm['raw_path'], arm['raw_sha256'])
            assert (arm['dt_s'], arm['refractory_s']) == CLOCK
            assert arm['recovery_scope'] == ('off' if i == 0 else 'e')
            assert arm['recovery_history'] == (i == 2) and arm['recovery_input'] == (i >= 3)
            with np.load(path, allow_pickle=False) as raw:
                assert str(raw['pair']) == pair and int(raw['fold']) == fold and str(raw['stage']) == 'outer'
                assert json.loads(str(raw['parameters_json'])) == json.loads(arm['treatment_parameters_json']) == vars(params)
                assert_equal_arrays(raw, baseline, (*FROZEN_HEADERS, *profiles))
                if i == len(MODES) - 1:
                    assert path.parent == RUN / 'raw' and not arm['reused'] and arm['network_runs'] == 2
                    assert manifest['raw_output_sha256'][str(path.relative_to(RUN))] == arm['raw_sha256']
                    assert arm['resource_aftercurrent'] and bool(raw['resource_aftercurrent'])
                    assert bool(raw['recovery_input']) and not bool(raw['recovery_history'])
                    assert str(raw['variant_name']) == arm['name'] and str(raw['recovery_scope']) == 'e'
                    assert str(raw['source_sha256']) == manifest['script_sha256'] and str(raw['engine_sha256']) == manifest['engine_sha256']
                    for key, expected_path, expected_hash in (
                        ('fit', str(fit), case['parent_fit_sha256']),
                        ('input_case', str(parent_path), case['parent_input_case_sha256']),
                        ('synaptic_archive', exact['raw_path'], exact['raw_sha256']),
                    ):
                        assert (str(raw[f'parent_{key}_path']), str(raw[f'parent_{key}_sha256'])) == (expected_path, expected_hash)
                graph_results = []
                for graph in range(2):
                    prefix = f'outer_graph{graph}_'
                    assert int(raw[prefix + 'simulation_seed']) == int(fit_raw['test_seeds'][graph])
                    assert int(raw[prefix + 'network_graph_seed']) == int(fit_raw['test_graph_seeds'][graph])
                    if i < 2:
                        record = check_graph(raw, baseline, prefix, params, weights, arm['recovery_scope'])
                    elif i == 2:
                        record = history_graph(raw, baseline, prefix, params, weights)
                    elif i == 3:
                        record = synaptic_graph(raw, baseline, prefix, params, weights)
                    else:
                        dense = pair == 'CIP_3/V3A_1' and fold == 0 and graph == 0
                        record = resource_graph(raw, baseline, prefix, params, weights, dense)
                    graph_results.append(record)
                models.append(dict(name=arm['name'], graphs=graph_results))
    return dict(pair=pair, fold=fold, models=models, real_regional_density=recorded)


def summarize(cases):
    real = np.stack([case['real_regional_density'] for case in cases])
    models = np.array([[[graph['regional_density'] for graph in arm['graphs']]
                        for arm in case['models']] for case in cases])
    rates = np.array([[[graph['class_metrics'][..., -1] for graph in arm['graphs']]
                       for arm in case['models']] for case in cases])
    error = abs(models - real[:, None, None])
    finite = abs((models[..., 7] - models[..., 8]) - (real[..., 7] - real[..., 8])[:, None, None])
    comparisons = {}
    for arm, name in enumerate(MODES[:-1]):
        shift = abs(rates[:, -1] - rates[:, arm])
        matched = (shift <= 1. + 1e-10).all(axis=(3, 4))
        comparisons[name] = []
        for phase in range(len(PHASES)):
            included = matched[..., phase]
            comparisons[name].append(dict(matched_graphs=int(included.sum()),
                maximum_abs_shift_hz=float(shift[..., phase, :, :].max()),
                reference_mae=error[:, arm, :, phase][included].mean(axis=(0, 1)) if included.any() else None,
                candidate_mae=error[:, -1, :, phase][included].mean(axis=(0, 1)) if included.any() else None))
    return dict(real_mean=real.mean(0), model_mean=dict(zip(MODES, models.mean(axis=(0, 2)), strict=True)),
                mae=dict(zip(MODES, error.mean(axis=(0, 2, 4)), strict=True)),
                order_excess_mae=dict(zip(MODES, finite.mean(axis=(0, 2, 4)), strict=True)), rate_matching=comparisons)


def main():
    driver = ROOT / 'analysis/mechanistic_resourcerecovery_experiment.py'
    engine = ROOT / 'analysis/mechanistic_resourcerecovery_model.py'
    manifest_path = RUN / 'manifest.json'
    provenance = RUN / 'execution_provenance.json'
    manifest = read_json(manifest_path)
    parent = read_json(PARENT / 'manifest.json')
    assert manifest['status'] == parent['status'] == 'complete' and tuple(manifest['variant_names']) == MODES
    assert all(value == manifest[key] for key, value in read_json(provenance).items())
    assert sha(driver) == manifest['script_sha256'] and sha(engine) == manifest['engine_sha256']
    for path, checksum in manifest['input_sha256'].items():
        verify_path(path, checksum)
    cases, replay, files, raw_inventory = [], [], {}, {}
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(RUN / name, checksum)
        files[str(path)] = checksum
        meta = read_json(path)
        cases.append(audit_case(meta, parent, manifest))
        if meta['synaptic_replay'] is not None:
            replay.append(meta['synaptic_replay'])
        for arm in meta['variants']:
            path = Path(arm['raw_path'])
            files[str(path)] = arm['raw_sha256']
            if not arm['reused']:
                raw_inventory[str(path.relative_to(RUN))] = arm['raw_sha256']
        print(json.dumps(dict(status='resourcerecovery_case_pass', pair=meta['pair'], fold=meta['fold'])), flush=True)
    assert raw_inventory == manifest['raw_output_sha256'] and len(raw_inventory) == 16
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert manifest['network_runs'] == 32 and manifest['reused_network_runs'] == 128
    assert replay == [manifest['exact_synaptic_replay']] and manifest['verification_runs'] == 1
    assert replay[0]['identical_fields'] >= 130
    graphs = [graph for case in cases for graph in case['models'][-1]['graphs']]
    dense, = [graph['dense_voltage_replay'] for graph in graphs if 'dense_voltage_replay' in graph]
    counters = ('input_gates_checked', 'private_own_spikes_checked', 'resource_releases_checked', 'resource_sub12ms_releases')
    maxima = ('maximum_drive_error_pa', 'maximum_resource_error', 'maximum_resource_jump_error_pa')
    results = dict(all_checks_passed=True, fits=16, new_archives=16, physical_runs=32, verification_runs=1,
                   cases=cases, feature_names=FEATURES, phase_windows_s=PHASES, summary=summarize(cases),
                   **{name: sum(graph[name] for graph in graphs) for name in counters},
                   **{name: max(graph[name] for graph in graphs) for name in maxima}, dense_voltage_replay=dense,
                   source_sha256={str(path): sha(path) for path in (Path(__file__), driver, engine)},
                   input_sha256={**manifest['input_sha256'], **files, str(manifest_path): sha(manifest_path),
                                 str(provenance): sha(provenance)},
                   scope=('Independent raw native-clock interval and E/I rates, frozen input and topology, every new '
                          'resource release from replayed private OU drive and spike history, waveform and synaptic '
                          'gate reconstruction on each candidate graph, dense voltage recurrence on one trial.'))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(OUTPUT)
    print(json.dumps({key: results[key] for key in ('all_checks_passed', 'fits', 'physical_runs', *counters, *maxima)}), flush=True)


if __name__ == '__main__':
    main()
