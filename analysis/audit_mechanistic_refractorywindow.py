"""Audit spike-latched, visually gated refractory clocks from native archives."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

import audit_mechanistic_refractoryphenotype as phenotype
from audit_mechanistic_aftercurrentheterogeneity import event_and_timing, parent_record, recorded_focal
from audit_mechanistic_aftercurrentstategate import (
    ARCHIVED_BANK, EARLIER_BANK, compare_banks, current_observation, selector,
)
from audit_mechanistic_aftercurrenttiming import BASE, EARLIER, verify_recruitment, verify_waveform
from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, assert_equal_arrays, burst, finalize_values, read_json,
    real_phase_density, sha, verify_path,
)
from audit_mechanistic_inputrecovery import drive_at_spikes
from audit_mechanistic_relayablation import GRAPH_FIXED, HEADER_FIXED, raw_id
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_refractorywindow'
PARENT = phenotype.RUN
OUTPUT = ROOT / 'results/mechanistic_refractorywindow_audit/final_audit.json'
WINDOW = 'refractory_visual_window_fast_e'
VISUAL, TONIC = phenotype.VISUAL, phenotype.DISTRIBUTED
ARMS = (VISUAL, TONIC, WINDOW)
EXC_THRESHOLD = .50


def clocks(raw, baseline, tonic, prefix, p, weights):
    def get(key):
        return raw[prefix + key]

    nominal, reset, targets, plan = phenotype.map_budget(raw, prefix, TONIC)
    np.testing.assert_array_equal(nominal, tonic[prefix + 'phenotype_refractory_steps_by_unit'])
    np.testing.assert_array_equal(reset, tonic[prefix + 'phenotype_reset_steps_by_unit'])
    events, checks = phenotype.verify_spikes(raw, prefix, p, nominal, weights)
    step, trial, unit, stop = events
    region = get('network_area')
    profile = baseline[prefix + 'aftercurrent_state_exc_drive']
    np.testing.assert_array_equal(get('aftercurrent_state_exc_drive'), profile)
    assert float(get('phenotype_window_threshold')) == EXC_THRESHOLD
    short_eligible = nominal[unit] < phenotype.HOLD
    open_gate = np.zeros(len(step), dtype=bool)
    at_region = region[unit[short_eligible]]
    stamps = step[short_eligible]
    open_gate[short_eligible] = profile[stamps - 1, at_region] >= EXC_THRESHOLD
    duration = np.full(len(step), phenotype.HOLD)
    duration[short_eligible & open_gate] = nominal[unit[short_eligible & open_gate]]
    saved = get('spike_refractory_steps')
    assert np.issubdtype(saved.dtype, np.integer)
    np.testing.assert_array_equal(saved, duration)
    serial = trial * len(nominal) + unit
    order = np.lexsort((step, serial))
    adjacent = np.diff(serial[order]) == 0
    gap = np.diff(step[order])[adjacent]
    assert np.all(gap >= duration[order][:-1][adjacent] + 1)

    areas = np.unique(region[nominal < phenotype.HOLD])
    support = np.flatnonzero(np.any(profile[:-1, areas] >= EXC_THRESHOLD, axis=1))
    assert len(support) and support[0] > 0
    cutoff = int(support[0]) + 1  # Assignment changes after the first eligible END spike is emitted.
    before = step <= cutoff
    archived = baseline[prefix + 'spike_step'] <= cutoff
    for key in ('step', 'trial', 'unit', 'pre_reset_mv'):
        np.testing.assert_array_equal(get('spike_' + key)[before], baseline[prefix + 'spike_' + key][archived])
    positions = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    for key in ('voltage_trace_mv', 'g_exc_trace_ns', 'g_inh_trace_ns', 'current_trace_pa'):
        at = positions <= support[0]
        np.testing.assert_array_equal(get(key)[at], baseline[prefix + key][at])

    fast = duration < phenotype.HOLD
    target_mask = np.isin(unit, targets)
    windows = (*PHASES, (.05, .10))
    exposure = np.zeros((len(windows), 2, 2), dtype=np.int64)
    for index, (lower, upper) in enumerate(windows):
        lo, hi = np.rint((np.array([lower, upper]) - p.start_s) / p.dt_s).astype(int)
        in_phase = target_mask & (step >= lo) & (step < hi)
        exposure[index, 0] = np.bincount(region[unit[in_phase]], minlength=2)
        exposure[index, 1] = np.bincount(region[unit[in_phase & fast]], minlength=2)
    return events, duration, targets, dict(**checks, clocks_checked=len(duration), fast_clock_spikes=int(fast.sum()),
                                            pre_gate_spikes_checked=int(before.sum()), gate_first_start_tick=int(support[0]),
                                            start_end_boundary_disagreement=int(np.count_nonzero(
                                                open_gate[short_eligible] != (profile[stamps, at_region] >= EXC_THRESHOLD))),
                                            clock_exposure=exposure, clock_budget=plan)


def releases(raw, prefix, p, events, duration, targets):
    def get(key):
        return raw[prefix + key]

    step, trial, unit, stop = events
    n_units = len(get('network_area'))
    by_unit = np.full(n_units, -1)
    by_unit[targets] = np.arange(len(targets))
    on_target = by_unit[unit] >= 0
    np.testing.assert_array_equal(get('recovery_voltage_units'), targets)
    assert bool(get('recovery_input_enabled')) and str(get('recovery_voltage_scope')) == 'e'
    ref_v = float(get('recovery_input_reference_mv'))
    taus = tuple(float(get('recovery_input_' + name + '_tau_s')) for name in ('fast', 'background'))
    components = drive_at_spikes(raw, prefix, p, step, trial, unit, on_target, ref_v, taus)
    drive = components[:, 0] - components[:, 1]
    source_step, source_trial, source_unit = (arr[on_target] for arr in (step, trial, unit))
    end = source_step + duration[on_target]
    order = np.lexsort((by_unit[source_unit], source_trial, end))
    visible = order[end[order] <= stop]
    for key, coordinate in (('step', end), ('trial', source_trial), ('unit', source_unit)):
        np.testing.assert_array_equal(get('recovery_voltage_release_' + key), coordinate[visible])
    assert float(get('recovery_input_threshold_pa')) == 10.
    active = drive >= 10.
    np.testing.assert_array_equal(get('recovery_input_release_active'), active[visible])
    measured_drive = get('recovery_input_release_drive_pa')
    np.testing.assert_allclose(measured_drive, drive[visible], atol=3e-10, rtol=0.)
    release_voltage = get('recovery_voltage_release_mv')
    assert np.isfinite(release_voltage).all()
    np.testing.assert_array_equal(release_voltage[~active[visible]], p.reset_mv)

    trace = get('voltage_trace_mv')
    positions = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    sample = np.searchsorted(positions, end[visible])
    has_sample = (source_trial[visible] == 0) & (positions[sample] == end[visible])
    np.testing.assert_allclose(release_voltage[has_sample], trace[sample[has_sample], source_unit[visible][has_sample]],
                               rtol=0., atol=5e-6)
    clamp = duration.copy()
    clamp[np.flatnonzero(on_target)[active]] -= phenotype.RECOVERY_STEPS
    history = np.zeros((stop + 1, n_units), dtype=bool)
    for lag in range(phenotype.HOLD + 1):
        seen = (trial == 0) & (lag <= clamp) & (step + lag <= stop)
        history[step[seen] + lag, unit[seen]] = True
    sampled_clamp = history[positions]
    np.testing.assert_allclose(trace[sampled_clamp], p.reset_mv, atol=1e-7, rtol=0.)
    impulse = np.zeros((stop + 1, len(targets)))
    keep = active & (source_trial == 0)
    jump = float(get('recovery_voltage_jump_ns'))
    tau = float(get('recovery_voltage_decay_s'))
    assert jump == 30. and tau == .0006
    impulse[source_step[keep], by_unit[source_unit[keep]]] = jump
    trace_g = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], impulse, axis=0)[positions]
    np.testing.assert_allclose(get('recovery_voltage_g_trace_ns'), trace_g, rtol=0., atol=6e-13)
    final = get('recovery_voltage_g_final_ns')
    expected_final = np.bincount(source_trial[active] * len(targets) + by_unit[source_unit[active]],
                                 weights=jump * np.exp(-(stop - source_step[active]) * p.dt_s / tau),
                                 minlength=final.size).reshape(final.shape)
    np.testing.assert_allclose(final, expected_final, rtol=0., atol=6e-13)
    return dict(releases_checked=len(visible), sampled_release_voltages=int(has_sample.sum()),
                sampled_clamp_voltages=int(sampled_clamp.sum()), synaptic_inputs_checked=len(drive),
                max_synaptic_drive_residual_pa=float(np.max(abs(measured_drive - drive[visible]), initial=0.)))


def candidate(raw, baseline, tonic, earlier, prefix, p, weights, area, representative):
    network = sorted(key for key in baseline.files if key.startswith(prefix + 'network_'))
    assert set(network) == {key for key in raw.files if key.startswith(prefix + 'network_')}
    fixed = [prefix + name for name in GRAPH_FIXED if name != 'recovery_voltage_reset_steps']
    assert_equal_arrays(raw, baseline, network + fixed)
    events, duration, targets, clock = clocks(raw, baseline, tonic, prefix, p, weights)
    release = releases(raw, prefix, p, events, duration, targets)
    recruitment = verify_recruitment(raw, baseline, prefix, p, events, representative)
    fast, selection = selector(raw, baseline, prefix, p, recruitment)
    low = verify_waveform(baseline, baseline, prefix, p, BASE)
    high = verify_waveform(earlier, baseline, prefix, p, EARLIER)
    for suffix, key in (('taus_s', 'tau_s'), ('jump_scale', 'jump_scale'), ('outward_ratio', 'outward_ratio')):
        np.testing.assert_allclose(raw[f'{prefix}aftercurrent_state_earlier_{suffix}'], high[key], rtol=0., atol=2e-13)
    bank = compare_banks(raw, prefix, p, recruitment, fast, recruitment['baseline_launch_pa'], low, high,
                         ARCHIVED_BANK, EARLIER_BANK, 'aftercurrent_state_uses_earlier')
    current = current_observation(raw, prefix, p, bank.pop('trace_current_pa'))
    metrics = event_and_timing(raw, prefix, p, events, weights, area)
    return dict(**metrics, checks=dict(**clock, **release, **selection, **bank, **current))


def audit_case(case, manifest, parent, timing, run):
    parent_case = parent_record(case, 'parent_phenotype_case', PARENT, parent)
    timing_case = parent_record(case, 'parent_timing_case', phenotype.TIMING, timing)
    assert tuple(entry['name'] for entry in case['variants']) == ARMS
    entries = {entry['name']: entry for entry in case['variants']}
    archived = {entry['name']: entry for entry in parent_case['variants']}
    for mode in (VISUAL, TONIC):
        assert entries[mode]['reused'] and entries[mode]['network_runs'] == 0
        assert raw_id(entries[mode]) == raw_id(archived[mode])
    assert case['provenance'] == dict(driver_sha256=manifest['script_sha256'], engine_sha256=manifest['engine_sha256'],
                                      parent_phenotype_case_sha256=case['parent_phenotype_case_sha256'],
                                      distributed_sha256=entries[TONIC]['raw_sha256'])
    assert not entries[WINDOW]['reused'] and entries[WINDOW]['network_runs'] == 2
    paths = {mode: verify_path(*raw_id(entry)) for mode, entry in entries.items()}
    target = str(paths[WINDOW].relative_to(run))
    assert manifest['raw_output_sha256'][target] == entries[WINDOW]['raw_sha256']
    earlier_path = verify_path(*raw_id(next(entry for entry in timing_case['variants'] if entry['name'] == EARLIER)))
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    models = {mode: [] for mode in ARMS}
    with (np.load(fit_path, allow_pickle=False) as fit, np.load(paths[VISUAL], allow_pickle=False) as baseline,
          np.load(paths[TONIC], allow_pickle=False) as tonic, np.load(paths[WINDOW], allow_pickle=False) as window,
          np.load(earlier_path, allow_pickle=False) as earlier):
        p = Parameters(**json.loads(str(baseline['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == (phenotype.TICK_S, phenotype.HOLD_S)
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        area = fit['area']
        profiles = tuple(key for key in baseline.files if key.startswith('input_profile_'))
        for mode, raw in zip(ARMS, (baseline, tonic, window), strict=True):
            assert str(raw['variant_name']) == mode
            assert_equal_arrays(raw, baseline, (*HEADER_FIXED, *profiles))
            if mode == WINDOW:
                assert float(raw['refractory_window_threshold']) == EXC_THRESHOLD
                assert (str(raw['parent_distributed_archive_path']), str(raw['parent_distributed_archive_sha256'])) == raw_id(entries[TONIC])
                assert str(raw['source_sha256']) == manifest['script_sha256']
                assert str(raw['engine_sha256']) == manifest['engine_sha256']
            for graph in (0, 1):
                prefix = f'outer_graph{graph}_'
                if mode == WINDOW:
                    metrics = candidate(raw, baseline, tonic, earlier, prefix, p, weights, area,
                                        representative=case['fold'] == 0 and graph == 0)
                else:
                    n = len(raw[prefix + 'network_area'])
                    ref = np.full(n, phenotype.HOLD) if mode == VISUAL else raw[prefix + 'phenotype_refractory_steps_by_unit']
                    events, _ = phenotype.verify_spikes(raw, prefix, p, ref, weights)
                    metrics = event_and_timing(raw, prefix, p, events, weights, area)
                models[mode].append(metrics)
        real_focal = recorded_focal(fit)
        real_phase = real_phase_density(fit)
    return dict(pair=case['pair'], fold=case['fold'], observed_area=area, real_focal_density=real_focal,
                real_timing=real_phase, models=models), (target, entries[WINDOW]['raw_sha256'])


def summarize(cases):
    real = np.asarray([[case['real_focal_density'][case['observed_area'] == area].mean() for area in (0, 1)]
                       for case in cases])
    phase_real = np.asarray([case['real_timing'] for case in cases])
    summary = {}
    for mode in ARMS:
        per_case = [case['models'][mode] for case in cases]
        generated = np.asarray([[[g['focal_per_unit'][case['observed_area'] == area].mean() for area in (0, 1)]
                                 for g in rows] for case, rows in zip(cases, per_case, strict=True)])
        phase = np.asarray([[g['regional_density'] for g in rows] for rows in per_case])
        summary[mode] = dict(focal_real=real.mean(0), focal_sim=generated.mean(axis=(0, 1)),
                             focal_mae=float(abs(generated - real[:, None]).mean()),
                             phase_mae=abs(phase - phase_real[:, None]).mean(axis=(0, 1, 3)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    paths = (run / 'manifest.json', run / 'execution_provenance.json', PARENT / 'manifest.json', phenotype.TIMING / 'manifest.json')
    manifest, provenance, parent, timing = map(read_json, paths)
    assert manifest['status'] == parent['status'] == timing['status'] == 'complete'
    assert tuple(manifest['variant_names']) == ARMS
    assert manifest['refractory_window_threshold'] == EXC_THRESHOLD
    assert all(manifest[key] == value for key, value in provenance.items())
    inputs = {str(path): sha(path) for path in paths}
    inputs.update(manifest['input_sha256'])
    for path, checksum in inputs.items():
        verify_path(path, checksum)
    cases, inventory, replays = [], {}, []
    for filename, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / filename, checksum)
        case = read_json(path)
        if case['resource_replay'] is not None:
            replays.append(case['resource_replay'])
        checked, (product, digest) = audit_case(case, manifest, parent, timing, run)
        assert product not in inventory
        inventory[product] = digest
        cases.append(checked)
        inputs.update({str(path): checksum, **{entry['raw_path']: entry['raw_sha256'] for entry in case['variants']}})
        print(json.dumps(dict(status='refractorywindow_case_pass', pair=case['pair'], fold=case['fold'])), flush=True)
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert inventory == manifest['raw_output_sha256']
    assert replays == [manifest['exact_resource_replay']]
    assert (replays[0]['disabled']['identical_fields'], replays[0]['always_enabled']['identical_fields']) == (147, 150)
    assert manifest['verification_runs'] == 2
    graphs = [g['checks'] for case in cases for g in case['models'][WINDOW]]
    assert len(graphs) == manifest['network_runs'] == 32 and manifest['reused_network_runs'] == 64
    keys = ('clocks_checked', 'fast_clock_spikes', 'pre_gate_spikes_checked', 'intervals', 'releases_checked',
            'synaptic_inputs_checked', 'sampled_release_voltages', 'sampled_clamp_voltages', 'trigger_count',
            'earlier_count', 'waveform_states_checked', 'delivered_current_samples', 'start_end_boundary_disagreement')
    totals = {key: sum(g[key] for g in graphs) for key in keys}
    err = {key: max(g[key] for g in graphs) for key in ('max_synaptic_drive_residual_pa', 'maximum_waveform_error_pa',
                                                       'maximum_total_current_error_pa')}
    exposure = np.sum([g['clock_exposure'] for g in graphs], axis=0)
    source = Path(__file__).resolve()
    audit = dict(all_checks_passed=True, physical_runs=len(graphs), folds=len(cases), paired_graphs=len(graphs),
                 reused_graphs=64, **totals, **err, exact_resource_replay=replays[0],
                 clock_exposure=exposure, timing=summarize(cases), cases=cases,
                 feature_names=FEATURES, phase_windows_s=PHASES, clock_exposure_windows_s=(*PHASES, (.05, .10)),
                 input_sha256=inputs, source_sha256={str(path): sha(path) for path in (source, Path(phenotype.__file__))})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(audit, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(args.output)
    print(json.dumps(dict(all_checks_passed=True, physical_runs=len(graphs), **totals)), flush=True)


if __name__ == '__main__':
    main()
