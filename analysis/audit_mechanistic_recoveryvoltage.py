"""Independently verify the refractory voltage-recovery experiment."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_clockrefine import (
    FEATURES, FROZEN_HEADERS, MATCHED_INPUTS, PHASES, ROOT, assert_equal_arrays,
    burst, check_current, check_network, edges, finalize_values, phase_counts, read_json,
    real_phase_density, sha, verify_path,
)
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_recoveryvoltage'
PARENT = ROOT / 'results/simulation_network/mechanistic_clockrefine'
OLDER = ROOT / 'results/simulation_network/mechanistic_marginalburst'
OUTPUT = ROOT / 'results/mechanistic_recoveryvoltage_audit/final_audit.json'
MODES = ('fine_short', 'recovery_observed_e', 'recovery_observed_ei')
SCOPES = ('off', 'e', 'ei')
CLOCK = (.0001, .0018)
SHARED_DRIVES = (*MATCHED_INPUTS, 'clockrefine_noise_end_step', 'clockrefine_noise_end_private',
                 'clockrefine_noise_end_global', 'clockrefine_noise_end_regional', 'private_noise_trace',
                 'state_global_trace', 'state_regional_trace', 'noise_trace', 'visual_current_trace_pa')
RECOVERY_RESET_S = .0014
RECOVERY_DECAY_S = .0006
RECOVERY_JUMP_NS = 30.
RECOVERY_REVERSAL_MV = -85.


def spike_arrays(raw, prefix, p, weights):
    """Verify the global spike gate and return integer events ordered by cell and trial."""
    def get(name):
        return raw[prefix + name]

    all_units = len(get('network_area'))
    steps, trials, units = [get('spike_' + field).astype(np.int64) for field in ('step', 'trial', 'unit')]
    n_steps = round((p.end_s - p.start_s) / p.dt_s)
    assert np.all(np.diff(steps) >= 0) and np.all((0 < steps) & (steps <= n_steps))
    assert len(weights) == int(get('n_trials')) and np.all((0 <= trials) & (trials < len(weights)))
    assert np.all((0 <= units) & (units < all_units))
    voltage = get('spike_pre_reset_mv')
    assert voltage.shape == steps.shape and np.isfinite(voltage).all() and np.all(voltage >= p.threshold_mv)
    serial = trials * all_units + units
    order = np.lexsort((steps, serial))
    sorted_units = serial[order]
    gaps = np.diff(steps[order])[sorted_units[:-1] == sorted_units[1:]]
    hold = int(edges(p.dt_s, p.refractory_s))
    assert np.all(gaps >= hold + 1), 'Absolute no-spike gate was violated'
    return steps, trials, units, gaps, hold, n_steps


def sample_voltage(raw, prefix, p, steps, trials, units, hold, n_steps, enabled, reset):
    """Check spike reset, hard-clamped cells and the observed sample clock."""
    start = np.rint((raw[prefix + 'trace_times_s'] - p.start_s) / p.dt_s).astype(np.int64)
    np.testing.assert_array_equal(start, np.r_[np.arange(0, n_steps, p.record_every_n), n_steps])
    voltage = raw[prefix + 'voltage_trace_mv']
    assert np.isfinite(voltage).all()
    fired_steps, fired_units = steps[trials == 0], units[trials == 0]
    held = np.zeros((n_steps + 1, voltage.shape[1]), dtype=bool)
    for lag in range(hold + 1):
        keep = (fired_steps + lag <= n_steps) & ((lag <= reset) | ~enabled[fired_units])
        held[fired_steps[keep] + lag, fired_units[keep]] = True
    np.testing.assert_allclose(voltage[held[start]], p.reset_mv, rtol=0., atol=1e-7)
    return start, int(held[start].sum())


def classified_metrics(raw, prefix, p, weights, steps, trials, units):
    """Count real-clock same-unit events at the native short-interval boundaries."""
    observed = raw[prefix + 'network_readout_indices']
    lookup = np.full(len(raw[prefix + 'network_area']), -1, dtype=np.int64)
    lookup[observed] = np.arange(len(observed))
    keep = lookup[units] >= 0
    counts = phase_counts(steps[keep], trials[keep], lookup[units[keep]], len(weights), len(observed),
                          weights, p.dt_s, p.start_s)
    area = raw[prefix + 'network_area'][observed]
    inhibitory = raw[prefix + 'network_inhibitory'][observed]
    regional = np.stack([counts[:, area == region].mean(1) for region in range(2)], axis=1)
    class_metrics = np.stack([np.stack([counts[:, (area == region) & (inhibitory == inh)].mean(1)
                                          for inh in (False, True)], axis=1)
                              for region in range(2)], axis=1)
    return regional, class_metrics


def check_method(raw, prefix, p, scope, steps, trials, units, hold, n_steps):
    """Verify that only the declared observed units can change recovery dynamics."""
    inhibitory = raw[prefix + 'network_inhibitory']
    readout = raw[prefix + 'network_readout_indices']
    targets = readout if scope == 'ei' else readout[~inhibitory[readout]] if scope == 'e' else readout[:0]
    enabled = np.isin(np.arange(len(inhibitory)), targets)
    reset = int(edges(p.dt_s, RECOVERY_RESET_S)) if scope != 'off' else hold
    start, fixed = sample_voltage(raw, prefix, p, steps, trials, units, hold, n_steps, enabled, reset)
    result = dict(enabled_count=len(targets), sampled_hard_clamp_voltages=fixed)
    if scope == 'off':
        return result

    def get(name):
        return raw[prefix + 'recovery_voltage_' + name]

    assert str(get('scope')) == scope and int(get('reset_steps')) == reset
    np.testing.assert_array_equal(get('units'), targets)
    np.testing.assert_array_equal([float(get(key)) for key in ('decay_s', 'jump_ns', 'reversal_mv')],
                                  [RECOVERY_DECAY_S, RECOVERY_JUMP_NS, RECOVERY_REVERSAL_MV])
    take = enabled[units]
    local = np.full(len(inhibitory), -1, dtype=int)
    local[targets] = np.arange(len(targets))
    own_steps, own_trials, own_units = steps[take], trials[take], units[take]
    first_trial = own_trials == 0
    impulses = np.zeros((n_steps + 1, len(targets)))
    impulses[own_steps[first_trial], local[own_units[first_trial]]] = RECOVERY_JUMP_NS
    decay = np.exp(-p.dt_s / RECOVERY_DECAY_S)
    trace = lfilter([1.], [1., -decay], impulses, axis=0)
    np.testing.assert_allclose(get('g_trace_ns'), trace[start], rtol=0., atol=6e-13)
    final = get('g_final_ns')
    expected_final = np.bincount(own_trials * len(targets) + local[own_units],
                                 weights=RECOVERY_JUMP_NS * np.exp(-(n_steps - own_steps) * p.dt_s / RECOVERY_DECAY_S),
                                 minlength=final.size).reshape(final.shape)
    np.testing.assert_allclose(final, expected_final, rtol=0., atol=6e-13)

    ended = own_steps + hold <= n_steps
    end_step = own_steps[ended] + hold
    end_trial, end_unit = own_trials[ended], own_units[ended]
    np.testing.assert_array_equal(get('release_step'), end_step)
    np.testing.assert_array_equal(get('release_trial'), end_trial)
    np.testing.assert_array_equal(get('release_unit'), end_unit)
    release = get('release_mv')
    assert np.isfinite(release).all() and len(release) == len(end_step)
    sample_index = np.searchsorted(start, end_step)
    visible = (end_trial == 0) & (start[sample_index] == end_step)
    np.testing.assert_allclose(release[visible], raw[prefix + 'voltage_trace_mv'][sample_index[visible], end_unit[visible]],
                               rtol=0., atol=5e-6)
    result.update(conductance_trace_samples=trace[start].size, final_conductance_states=final.size,
                  releases=len(release), saved_release_voltage_checks=int(visible.sum()),
                  above_threshold_releases=int((release >= p.threshold_mv).sum()))
    return result


def check_graph(raw, inherited, prefix, params, weights, scope):
    """Verify shared physical input and summarize independently counted intervals."""
    check_network(raw, inherited, prefix, params)
    assert_equal_arrays(raw, inherited, [prefix + key for key in SHARED_DRIVES])
    steps, trials, units, gaps, hold, n_steps = spike_arrays(raw, prefix, params, weights)
    result = check_method(raw, prefix, params, scope, steps, trials, units, hold, n_steps)
    result['current_samples'] = check_current(raw, prefix, params)
    regional, classes = classified_metrics(raw, prefix, params, weights, steps, trials, units)
    result.update(regional_density=regional, class_metrics=classes, spikes=len(steps),
                  shortest_observed_isi_ms=float(gaps.min() * params.dt_s * 1000) if len(gaps) else None)
    return result


def dense_voltage_replay(raw, prefix, params, scope):
    """Re-run one archived draw at every-solver-tick trace cadence and check independent voltage math."""
    import mechanistic_recoveryvoltage_model as engine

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
                            state_fraction=float(get('state_fraction')), state_cross_fraction=float(get('state_cross_fraction')),
                            state_tau_s=float(get('state_tau_s')), feedback_jump_pa=float(get('feedback_jump_pa')),
                            dendritic_mode=str(raw['dendritic_mode']), aftercurrent_peak_pa=float(get('marginalburst_peak_pa')),
                            recovery_scope=scope)
    for field in ('spike_step', 'spike_trial', 'spike_unit', 'spike_pre_reset_mv', 'recovery_voltage_release_step',
                  'recovery_voltage_release_trial', 'recovery_voltage_release_unit', 'recovery_voltage_release_mv'):
        np.testing.assert_array_equal(dense[field], get(field), err_msg=f'Dense replay changed {field}')
    sparse_idx = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    for field in ('trace_times_s', 'voltage_trace_mv', 'g_exc_trace_ns', 'g_inh_trace_ns',
                  'current_trace_pa', 'recovery_voltage_g_trace_ns'):
        np.testing.assert_array_equal(dense[field][sparse_idx], get(field), err_msg=f'Dense replay changed {field}')

    spike_mask = dense['spike_trial'] == 0
    fired = dense['spike_step'][spike_mask]
    units = dense['spike_unit'][spike_mask]
    starts = dense['voltage_trace_mv'].astype(float)
    n_steps, n_units = starts.shape[0] - 1, starts.shape[1]
    ge, gi, drive = (dense[field][:-1].astype(float) for field in ('g_exc_trace_ns', 'g_inh_trace_ns', 'current_trace_pa'))
    target = get('recovery_voltage_units')
    k_conductance = np.zeros((n_steps, n_units))
    k_conductance[:, target] = dense['recovery_voltage_g_trace_ns'][:-1]
    conductance = p.leak_ns + ge + gi + k_conductance
    combined_drive = (p.leak_ns * p.rest_mv + ge * p.exc_reversal_mv + gi * p.inh_reversal_mv
                      + k_conductance * RECOVERY_REVERSAL_MV + drive)
    integrated = starts[:-1] + ((combined_drive - conductance * starts[:-1]) / conductance
                                * -np.expm1(-conductance * p.dt_s * 1000. / p.capacitance_pf))
    refractory = int(edges(p.dt_s, p.refractory_s))
    reset_durations = np.full(n_units, refractory)
    reset_durations[target] = int(edges(p.dt_s, RECOVERY_RESET_S))
    last_spike = np.full(starts.shape, -refractory)
    last_spike[fired, units] = fired
    elapsed = np.arange(n_steps)[:, None] - np.maximum.accumulate(last_spike, axis=0)[:-1]
    clamped, held = elapsed < reset_durations, elapsed < refractory
    real_spike = np.zeros_like(held)
    real_spike[fired - 1, units] = True
    result_voltage = np.where(clamped | real_spike, p.reset_mv, integrated)
    np.testing.assert_allclose(result_voltage, starts[1:], rtol=0., atol=1.5e-5)
    predicted_spike = (integrated >= p.threshold_mv) & ~held
    # Saved voltages, current and incoming conductances are stored as float32.
    near = abs(integrated - p.threshold_mv) <= 1.5e-5
    np.testing.assert_array_equal(predicted_spike[~near], real_spike[~near])
    np.testing.assert_allclose(integrated[real_spike], dense['spike_pre_reset_mv'][spike_mask], rtol=0., atol=1.5e-5)
    release_mask = dense['recovery_voltage_release_trial'] == 0
    np.testing.assert_allclose(dense['recovery_voltage_release_mv'][release_mask],
                               integrated[dense['recovery_voltage_release_step'][release_mask] - 1,
                                          dense['recovery_voltage_release_unit'][release_mask]], rtol=0., atol=1.5e-5)
    return dict(independent_voltage_steps=integrated.size, recovering_held_steps=int((held & ~clamped).sum()),
                first_trial_release_count=int(release_mask.sum()), max_next_voltage_error_mv=float(abs(result_voltage - starts[1:]).max()),
                near_float32_threshold_states=int(near.sum()))


def audit_case(case, old_manifest, clock_manifest, manifest):
    pair, fold = case['pair'], int(case['fold'])
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    assert fit_path.parent == OLDER and clock_manifest['input_sha256'][str(fit_path)] == case['parent_fit_sha256']
    assert old_manifest['output_fit_sha256'][fit_path.name] == case['parent_fit_sha256']
    clock_case = verify_path(case['parent_clock_case_path'], case['parent_clock_case_sha256'])
    assert clock_case.parent == PARENT and clock_manifest['case_files_sha256'][clock_case.name] == case['parent_clock_case_sha256']
    previous = read_json(clock_case)
    assert (pair, fold) == (previous['pair'], int(previous['fold']))
    assert (case['parent_fit_path'], case['parent_fit_sha256']) == (previous['parent_fit_path'], previous['parent_fit_sha256'])
    baseline = next(variant for variant in previous['variants'] if variant['name'] == 'fine_short')
    source = verify_path(case['source_path'], case['source_sha256'])
    assert source.parent == PARENT / 'raw' and clock_manifest['raw_output_sha256'][str(source.relative_to(PARENT))] == case['source_sha256']
    assert (str(source), case['source_sha256']) == (baseline['raw_path'], baseline['raw_sha256'])
    assert tuple(arm['name'] for arm in case['variants']) == MODES
    models = []
    with np.load(fit_path, allow_pickle=False) as fit, np.load(source, allow_pickle=False) as inherited:
        assert str(fit['pair']) == pair and int(fit['fold']) == fold
        recorded = real_phase_density(fit)
        np.testing.assert_allclose(recorded[0, :, 5:7], fit['real_outer_pre_sequence_area_band_density'],
                                   rtol=0., atol=1e-10)
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        params = Parameters(**json.loads(str(inherited['parameters_json'])))
        assert (params.dt_s, params.refractory_s) == CLOCK
        assert params.start_s <= PHASES[0][0] and params.end_s >= PHASES[-1][-1]
        profiles = tuple(key for key in inherited.files if key.startswith('input_profile_'))
        assert profiles
        for arm, scope in zip(case['variants'], SCOPES, strict=True):
            path = verify_path(arm['raw_path'], arm['raw_sha256'])
            assert arm['recovery_scope'] == scope and (arm['dt_s'], arm['refractory_s']) == CLOCK
            if scope == 'off':
                assert str(path) == str(source) and arm['reused'] and arm['network_runs'] == 0
            else:
                assert path.parent == RUN / 'raw' and not arm['reused'] and arm['network_runs'] == 2
                assert manifest['raw_output_sha256'][str(path.relative_to(RUN))] == arm['raw_sha256']
            with np.load(path, allow_pickle=False) as raw:
                assert str(raw['pair']) == pair and int(raw['fold']) == fold and str(raw['stage']) == 'outer'
                assert json.loads(str(raw['parameters_json'])) == json.loads(arm['treatment_parameters_json']) == vars(params)
                assert_equal_arrays(raw, inherited, (*FROZEN_HEADERS, *profiles))
                if scope != 'off':
                    assert str(raw['variant_name']) == arm['name'] and str(raw['recovery_scope']) == scope
                    assert str(raw['source_sha256']) == manifest['script_sha256'] and str(raw['engine_sha256']) == manifest['engine_sha256']
                    assert (str(raw['parent_fit_path']), str(raw['parent_fit_sha256'])) == (str(fit_path), case['parent_fit_sha256'])
                    assert (str(raw['parent_clock_case_path']), str(raw['parent_clock_case_sha256'])) == (str(clock_case), case['parent_clock_case_sha256'])
                    assert (str(raw['parent_raw_archive_path']), str(raw['parent_raw_archive_sha256'])) == (str(source), case['source_sha256'])
                graphs = []
                for graph in range(2):
                    prefix = f'outer_graph{graph}_'
                    assert int(raw[prefix + 'simulation_seed']) == int(fit['test_seeds'][graph])
                    assert int(raw[prefix + 'network_graph_seed']) == int(fit['test_graph_seeds'][graph])
                    item = check_graph(raw, inherited, prefix, params, weights, scope)
                    if pair == 'CIP_3/V3A_1' and fold == 0 and graph == 0 and scope != 'off':
                        item['dense_voltage_replay'] = dense_voltage_replay(raw, prefix, params, scope)
                    graphs.append(item)
                models.append(dict(name=arm['name'], graphs=graphs))
    return dict(pair=pair, fold=fold, models=models, real_regional_density=recorded)


def summary(cases):
    real = np.stack([case['real_regional_density'] for case in cases])
    models = np.array([[[graph['regional_density'] for graph in arm['graphs']]
                        for arm in case['models']] for case in cases])
    rates = np.array([[[graph['class_metrics'][..., -1] for graph in arm['graphs']]
                       for arm in case['models']] for case in cases])
    differences = np.abs(rates - rates[:, :1])
    rate_matched = (differences <= 1. + 1e-10).all(axis=(4, 5))
    error = abs(models - real[:, None, None])
    order_real = real[..., 7] - real[..., 8]
    order_models = models[..., 7] - models[..., 8]
    common_pre = rate_matched[..., 0].all(1)
    comparisons = {}
    for i, mode in enumerate(MODES):
        pre = rate_matched[:, i, :, 0]
        comparisons[mode] = dict(graph_count_by_phase=rate_matched[:, i].sum(axis=(0, 1)),
                                 maximum_abs_hz_by_phase=differences[:, i].max(axis=(0, 1, 3, 4)),
                                 pre_matched_mae=error[:, i][pre].mean(axis=(0, 2)) if pre.any() else None,
                                 baseline_mae_on_same_pre_matched_graphs=error[:, 0][pre].mean(axis=(0, 2)) if pre.any() else None)
    return dict(real_mean=real.mean(0), model_mean=dict(zip(MODES, models.mean(axis=(0, 2)), strict=True)),
                mae=dict(zip(MODES, error.mean(axis=(0, 2, 4)), strict=True)),
                order_excess_mae=dict(zip(MODES, abs(order_models - order_real[:, None, None]).mean(axis=(0, 2, 4)), strict=True)),
                rate_matching=comparisons, common_pre_rate_matches=int(common_pre.sum()),
                common_pre_rate_matched_mae={mode: error[:, i][common_pre].mean(axis=(0, 2)) if common_pre.any() else None
                                             for i, mode in enumerate(MODES)})


def main():
    driver = ROOT / 'analysis/mechanistic_recoveryvoltage_experiment.py'
    engine = ROOT / 'analysis/mechanistic_recoveryvoltage_model.py'
    manifest_path = RUN / 'manifest.json'
    provenance = RUN / 'execution_provenance.json'
    manifest = read_json(manifest_path)
    prior = read_json(PARENT / 'manifest.json')
    older = read_json(OLDER / 'manifest.json')
    assert manifest['status'] == prior['status'] == older['status'] == 'complete'
    assert tuple(manifest['variant_names']) == MODES
    assert all(value == manifest[key] for key, value in read_json(provenance).items())
    assert sha(driver) == manifest['script_sha256'] and sha(engine) == manifest['engine_sha256']
    for path, digest in manifest['input_sha256'].items():
        verify_path(path, digest)
    cases, replay, files, raw_inventory = [], [], {}, {}
    for name, digest in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(RUN / name, digest)
        files[str(path)] = digest
        case = read_json(path)
        cases.append(audit_case(case, older, prior, manifest))
        if case['off_replay'] is not None:
            replay.append(case['off_replay'])
        for arm in case['variants']:
            path = Path(arm['raw_path'])
            files[str(path)] = arm['raw_sha256']
            if not arm['reused']:
                raw_inventory[str(path.relative_to(RUN))] = arm['raw_sha256']
        print(json.dumps(dict(status='recoveryvoltage_case_pass', pair=case['pair'], fold=case['fold'])), flush=True)
    assert raw_inventory == manifest['raw_output_sha256'] and len(raw_inventory) == 32
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert manifest['network_runs'] == 64 and manifest['reused_network_runs'] == 32
    assert replay == [manifest['exact_off_replay']] and manifest['verification_runs'] == 1
    assert replay[0]['identical_fields'] >= 90
    graphs = [graph for case in cases for arm in case['models'] for graph in arm['graphs']]
    dense = [graph['dense_voltage_replay'] for graph in graphs if 'dense_voltage_replay' in graph]
    assert len(dense) == 2
    results = dict(all_checks_passed=True, fits=16, new_archives=32, physical_runs=64, verification_runs=1,
                   cases=cases, feature_names=FEATURES, phase_windows_s=PHASES, summary=summary(cases),
                   hard_clamp_samples=sum(graph['sampled_hard_clamp_voltages'] for graph in graphs),
                   releases_checked=sum(graph.get('releases', 0) for graph in graphs),
                   sampled_releases_checked=sum(graph.get('saved_release_voltage_checks', 0) for graph in graphs),
                   dense_replay_graphs=len(dense), independent_voltage_steps=sum(result['independent_voltage_steps'] for result in dense),
                   source_sha256={str(path): sha(path) for path in (Path(__file__), driver, engine)},
                   input_sha256={**manifest['input_sha256'], **files, str(manifest_path): sha(manifest_path),
                                 str(provenance): sha(provenance)},
                   scope=('Native-clock real and modeled interval, class rate, and triplet recount. Fixed physical '
                          'network, exact shared input and archived nuisance parameters, absolute spike gate, '
                          'all conductance traces and each release event; independent held-coefficient voltage '
                          'and threshold/reset evolution validated against each step of trial 0 on both recovery scopes '
                          'in a representative graph. Previously explored folds.'))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(results, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(OUTPUT)
    print(json.dumps({key: results[key] for key in ('all_checks_passed', 'fits', 'physical_runs', 'verification_runs')}))


if __name__ == '__main__':
    main()
