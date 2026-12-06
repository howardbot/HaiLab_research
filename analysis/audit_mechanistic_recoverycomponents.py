"""Independently audit the two clocks in the paired recovery factorial."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

import audit_mechanistic_refractoryphenotype as phenotype
import audit_mechanistic_refractorywindow as window
from audit_mechanistic_aftercurrentheterogeneity import event_and_timing, parent_record, recorded_focal
from audit_mechanistic_aftercurrentstategate import ARCHIVED_BANK, EARLIER_BANK, compare_banks, current_observation, selector
from audit_mechanistic_aftercurrenttiming import BASE, EARLIER, verify_recruitment, verify_waveform
from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, assert_equal_arrays, burst, finalize_values, read_json,
    real_phase_density, sha, verify_path,
)
from audit_mechanistic_inputrecovery import drive_at_spikes
from audit_mechanistic_relayablation import GRAPH_FIXED, HEADER_FIXED, raw_id
from mechanistic_lif import Parameters


RUN = window.RUN.with_name('mechanistic_recoverycomponents')
OUTPUT = ROOT / 'results/mechanistic_recoverycomponents_audit/final_audit.json'
VISUAL, BOTH = window.VISUAL, window.WINDOW
CLAMP, RELEASE = 'recovery_visual_window_clamp_only_e', 'recovery_visual_window_release_only_e'
ARMS = (VISUAL, BOTH, CLAMP, RELEASE)
TREATMENTS = (CLAMP, RELEASE)
FLAGS = ('phenotype_shorten_clamp', 'phenotype_shorten_refractory')
SETTINGS = {CLAMP: (True, False), RELEASE: (False, True)}
HOLD = phenotype.HOLD
RESET = HOLD - phenotype.RECOVERY_STEPS
EXC_THRESHOLD = window.EXC_THRESHOLD
EXPOSURE_WINDOWS = (*PHASES, (.05, .10))


def verify_clocks(raw, baseline, combined, prefix, p, weights, mode):
    """Derive both event clocks from START input and a fixed, paired unit map."""
    def get(key):
        return raw[prefix + key]

    nominal, reset_by_unit, targets, budget = phenotype.map_budget(raw, prefix, phenotype.DISTRIBUTED)
    for key in ('phenotype_refractory_steps_by_unit', 'phenotype_reset_steps_by_unit',
                'aftercurrent_state_exc_drive', 'phenotype_window_threshold'):
        np.testing.assert_array_equal(get(key), combined[prefix + key], err_msg=key)
    assert int(get('phenotype_permissive_recovery_steps')) == phenotype.RECOVERY_STEPS
    assert tuple(bool(get(flag)) for flag in FLAGS) == SETTINGS[mode]
    assert float(get('phenotype_window_threshold')) == EXC_THRESHOLD
    events, checks = phenotype.verify_spikes(raw, prefix, p, nominal, weights)
    step, trial, unit, stop = events
    area = get('network_area')
    profile = baseline['input_profile_exc_drive']
    np.testing.assert_array_equal(get('aftercurrent_state_exc_drive'), profile)

    eligible = nominal[unit] < HOLD
    eligible_indices = np.flatnonzero(eligible)
    launch_step = step[eligible]
    launch_area = area[unit[eligible]]
    open_at_start = profile[launch_step - 1, launch_area] >= EXC_THRESHOLD
    changed = eligible_indices[open_at_start]
    clamp = np.where(np.isin(unit, targets), RESET, HOLD)
    hard = np.full(len(step), HOLD, dtype=np.int64)
    if mode == CLAMP:
        clamp[changed] = reset_by_unit[unit[changed]]
    else:
        hard[changed] = nominal[unit[changed]]
    for key, expected in (('spike_refractory_steps', hard), ('spike_reset_clamp_steps', clamp)):
        observed = get(key)
        assert np.issubdtype(observed.dtype, np.integer)
        np.testing.assert_array_equal(observed, expected, err_msg=key)
    assert np.all((clamp > 0) & (clamp <= hard))
    assert np.all(clamp[np.isin(unit, targets)] < hard[np.isin(unit, targets)])

    serial = trial * len(nominal) + unit
    order = np.lexsort((step, serial))
    same = np.diff(serial[order]) == 0
    gap = np.diff(step[order])[same]
    prior_hard = hard[order][:-1][same]
    assert np.all(gap >= prior_hard + 1)
    at_floor = np.bincount(prior_hard[gap == prior_hard + 1], minlength=HOLD + 1)
    del checks['gap_histogram_by_hold']  # The phenotype fallback counts nominal clocks, not event clocks.

    mapped_areas = np.unique(area[nominal < HOLD])
    support = np.flatnonzero(np.any(profile[:-1, mapped_areas] >= EXC_THRESHOLD, axis=1))
    assert len(support) and support[0] > 0
    first_start = int(support[0])
    before = step <= first_start + 1
    before_base = baseline[prefix + 'spike_step'] <= first_start + 1
    for field in ('spike_step', 'spike_trial', 'spike_unit', 'spike_pre_reset_mv'):
        np.testing.assert_array_equal(get(field)[before], baseline[prefix + field][before_base], err_msg=field)
    positions = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    trace_before = positions <= first_start
    for field in ('voltage_trace_mv', 'g_exc_trace_ns', 'g_inh_trace_ns', 'current_trace_pa'):
        np.testing.assert_array_equal(get(field)[trace_before], baseline[prefix + field][trace_before], err_msg=field)

    target = np.isin(unit, targets)
    early_clamp = target & (clamp < RESET)
    early_hard = hard < HOLD
    exposure = np.zeros((len(EXPOSURE_WINDOWS), 3, 2), dtype=np.int64)
    for index, (lower, upper) in enumerate(EXPOSURE_WINDOWS):
        lo, hi = np.rint((np.array([lower, upper]) - p.start_s) / p.dt_s).astype(int)
        phase = (step >= lo) & (step < hi)
        for column, mask in enumerate((target, early_clamp, early_hard)):
            exposure[index, column] = np.bincount(area[unit[phase & mask]], minlength=2)
    return events, hard, clamp, targets, dict(
        **checks, clocks_checked=len(step), fast_clamp_spikes=int(early_clamp.sum()),
        fast_hard_release_spikes=int(early_hard.sum()), pre_gate_spikes_checked=int(before.sum()),
        gate_first_start_tick=first_start, clock_exposure=exposure, clock_budget=budget,
        first_legal_interval_counts_by_previous_hard_step=at_floor,
        start_end_boundary_disagreement=int(np.count_nonzero(
            open_at_start != (profile[launch_step, launch_area] >= EXC_THRESHOLD))),
    )


def verify_releases(raw, prefix, p, events, hard, clamp, targets):
    """Recompute hard release order, voltage clamping and synaptic gate conductance."""
    def get(key):
        return raw[prefix + key]

    step, trial, unit, stop = events
    n_units = len(get('network_area'))
    lookup = np.full(n_units, -1)
    lookup[targets] = np.arange(len(targets))
    on_target = lookup[unit] >= 0
    np.testing.assert_array_equal(get('recovery_voltage_units'), targets)
    assert bool(get('recovery_input_enabled')) and str(get('recovery_voltage_scope')) == 'e'
    threshold = float(get('recovery_input_threshold_pa'))
    assert threshold == 10.
    ref_v = float(get('recovery_input_reference_mv'))
    taus = tuple(float(get('recovery_input_' + field + '_tau_s')) for field in ('fast', 'background'))
    components = drive_at_spikes(raw, prefix, p, step, trial, unit, on_target, ref_v, taus)
    drive = components[:, 0] - components[:, 1]
    active = drive >= threshold
    source_step, source_trial, source_unit = (x[on_target] for x in (step, trial, unit))
    release_step = source_step + hard[on_target]
    order = np.lexsort((lookup[source_unit], source_trial, release_step))
    visible = order[release_step[order] <= stop]
    for field, coordinate in (('step', release_step), ('trial', source_trial), ('unit', source_unit)):
        np.testing.assert_array_equal(get('recovery_voltage_release_' + field), coordinate[visible])
    np.testing.assert_array_equal(get('recovery_input_release_active'), active[visible])
    measured = get('recovery_input_release_drive_pa')
    np.testing.assert_allclose(measured, drive[visible], rtol=0., atol=3e-10)
    release_voltage = get('recovery_voltage_release_mv')
    assert np.isfinite(release_voltage).all()
    np.testing.assert_array_equal(release_voltage[~active[visible]], p.reset_mv)

    # Active gates allow the clamp to end independently of the absolute spike guard.
    effective_clamp = hard.copy()
    open_sources = np.flatnonzero(on_target)[active]
    effective_clamp[open_sources] = clamp[open_sources]
    positions = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    np.testing.assert_array_equal(positions, np.r_[np.arange(0, stop, p.record_every_n), stop])
    trace = get('voltage_trace_mv')
    sample = np.searchsorted(positions, release_step[visible])
    observed_sample = (source_trial[visible] == 0) & (positions[sample] == release_step[visible])
    np.testing.assert_allclose(release_voltage[observed_sample],
                               trace[sample[observed_sample], source_unit[visible][observed_sample]],
                               rtol=0., atol=5e-6)
    trial0 = trial == 0
    clamp_history = np.zeros((stop + 1, n_units), dtype=bool)
    for lag in range(HOLD + 1):
        seen = trial0 & (lag <= effective_clamp) & (step + lag <= stop)
        clamp_history[step[seen] + lag, unit[seen]] = True
    sampled_clamps = clamp_history[positions]
    np.testing.assert_allclose(trace[sampled_clamps], p.reset_mv, rtol=0., atol=1e-7)

    jump = float(get('recovery_voltage_jump_ns'))
    tau = float(get('recovery_voltage_decay_s'))
    assert jump == 30. and tau == .0006
    impulse = np.zeros((stop + 1, len(targets)))
    trial0_active = active & (source_trial == 0)
    impulse[source_step[trial0_active], lookup[source_unit[trial0_active]]] = jump
    rebuilt = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], impulse, axis=0)[positions]
    np.testing.assert_allclose(get('recovery_voltage_g_trace_ns'), rebuilt, rtol=0., atol=6e-13)
    final_shape = get('recovery_voltage_g_final_ns').shape
    final = np.bincount(source_trial[active] * len(targets) + lookup[source_unit[active]],
                        weights=jump * np.exp(-(stop - source_step[active]) * p.dt_s / tau),
                        minlength=int(np.prod(final_shape))).reshape(final_shape)
    np.testing.assert_allclose(get('recovery_voltage_g_final_ns'), final, rtol=0., atol=6e-13)
    return dict(
        releases_checked=len(visible), synaptic_inputs_checked=len(drive),
        max_synaptic_drive_residual_pa=float(np.max(abs(measured - drive[visible]), initial=0.)),
        sampled_release_voltages=int(observed_sample.sum()), sampled_clamp_voltages=int(sampled_clamps.sum()),
        gate_active_source_spikes=int(active.sum()),
        shortened_clamp_with_active_input=int(np.count_nonzero(active & (clamp[on_target] < RESET))),
        shortened_hard_release_with_inactive_input=int(np.count_nonzero(~active & (hard[on_target] < HOLD))),
    )


def candidate(raw, baseline, combined, earlier, prefix, p, weights, area, mode, representative):
    network = sorted(key for key in baseline.files if key.startswith(prefix + 'network_'))
    assert set(network) == {key for key in raw.files if key.startswith(prefix + 'network_')}
    assert_equal_arrays(raw, baseline, (*network, *(prefix + name for name in GRAPH_FIXED)))
    events, hard, clamp, targets, clock_checks = verify_clocks(raw, baseline, combined, prefix, p, weights, mode)
    release_checks = verify_releases(raw, prefix, p, events, hard, clamp, targets)
    recruitment = verify_recruitment(raw, baseline, prefix, p, events, representative)
    fast, selection = selector(raw, baseline, prefix, p, recruitment)
    low = verify_waveform(baseline, baseline, prefix, p, BASE)
    high = verify_waveform(earlier, baseline, prefix, p, EARLIER)
    for suffix, key in (('taus_s', 'tau_s'), ('jump_scale', 'jump_scale'), ('outward_ratio', 'outward_ratio')):
        np.testing.assert_allclose(raw[f'{prefix}aftercurrent_state_earlier_{suffix}'], high[key], rtol=0., atol=2e-13)
    bank = compare_banks(raw, prefix, p, recruitment, fast, recruitment['baseline_launch_pa'], low, high,
                         ARCHIVED_BANK, EARLIER_BANK, 'aftercurrent_state_uses_earlier')
    current = current_observation(raw, prefix, p, bank.pop('trace_current_pa'))
    timing = event_and_timing(raw, prefix, p, events, weights, area)
    return dict(**timing, checks=dict(**clock_checks, **release_checks, **selection, **bank, **current))


def audit_case(case, manifest, inherited_manifest, timing_manifest, run):
    ancestor = parent_record(case, 'parent_refractory_window_case', window.RUN, inherited_manifest)
    timing_case = parent_record(case, 'parent_timing_case', phenotype.TIMING, timing_manifest)
    for field in ('resource_path', 'resource_sha256'):
        assert case[field] == ancestor[field]
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    entries = {arm['name']: arm for arm in case['variants']}
    parent_arms = {arm['name']: arm for arm in ancestor['variants']}
    for mode in (VISUAL, BOTH):
        assert entries[mode]['reused'] and entries[mode]['network_runs'] == 0
        assert raw_id(entries[mode]) == raw_id(parent_arms[mode])
    assert case['provenance']['driver_sha256'] == manifest['script_sha256']
    assert case['provenance']['engine_sha256'] == manifest['engine_sha256']
    assert case['provenance']['parent_refractory_window_case_sha256'] == case['parent_refractory_window_case_sha256']
    assert case['provenance']['window_control_sha256'] == entries[BOTH]['raw_sha256']
    paths = {mode: verify_path(*raw_id(arm)) for mode, arm in entries.items()}
    inventory = {}
    for mode in TREATMENTS:
        assert not entries[mode]['reused'] and entries[mode]['network_runs'] == 2
        assert tuple(entries[mode][flag] for flag in FLAGS) == SETTINGS[mode]
        relative = str(paths[mode].relative_to(run))
        inventory[relative] = entries[mode]['raw_sha256']
        assert manifest['raw_output_sha256'][relative] == inventory[relative]
    earlier_arm = next(arm for arm in timing_case['variants'] if arm['name'] == EARLIER)
    earlier_path = verify_path(*raw_id(earlier_arm))
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    models = {mode: [] for mode in ARMS}
    with ExitStack() as stack:
        raws = {mode: stack.enter_context(np.load(path, allow_pickle=False)) for mode, path in paths.items()}
        earlier = stack.enter_context(np.load(earlier_path, allow_pickle=False))
        fit = stack.enter_context(np.load(fit_path, allow_pickle=False))
        baseline, combined = raws[VISUAL], raws[BOTH]
        p = Parameters(**json.loads(str(baseline['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == (phenotype.TICK_S, phenotype.HOLD_S)
        area = fit['area']
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        profiles = tuple(key for key in baseline.files if key.startswith('input_profile_'))
        real_focal = recorded_focal(fit)
        real_phase = real_phase_density(fit)
        for mode, raw in raws.items():
            assert str(raw['variant_name']) == mode
            assert_equal_arrays(raw, baseline, (*HEADER_FIXED, *profiles))
            if mode in TREATMENTS:
                assert tuple(bool(raw[field]) for field in FLAGS) == SETTINGS[mode]
                assert (str(raw['parent_window_archive_path']), str(raw['parent_window_archive_sha256'])) == raw_id(entries[BOTH])
                assert str(raw['source_sha256']) == manifest['script_sha256']
                assert str(raw['engine_sha256']) == manifest['engine_sha256']
            for graph in (0, 1):
                prefix = f'outer_graph{graph}_'
                if mode in TREATMENTS:
                    metrics = candidate(raw, baseline, combined, earlier, prefix, p, weights, area, mode,
                                        representative=case['fold'] == 0 and graph == 0)
                else:
                    ref = (np.full(len(raw[prefix + 'network_area']), HOLD) if mode == VISUAL
                           else raw[prefix + 'phenotype_refractory_steps_by_unit'])
                    events, _ = phenotype.verify_spikes(raw, prefix, p, ref, weights)
                    metrics = event_and_timing(raw, prefix, p, events, weights, area)
                models[mode].append(metrics)
    return dict(pair=case['pair'], fold=case['fold'], observed_area=area, real_focal_density=real_focal,
                real_timing=real_phase, models=models), inventory


def summarize(cases):
    phase_real = np.asarray([case['real_timing'] for case in cases])
    focal_real = np.asarray([[case['real_focal_density'][case['observed_area'] == area].mean()
                              for area in (0, 1)] for case in cases])
    timing, focals, phases = {}, {}, {}
    for mode in ARMS:
        per_case = [case['models'][mode] for case in cases]
        focal = np.asarray([[[g['focal_per_unit'][case['observed_area'] == area].mean() for area in (0, 1)]
                             for g in rows] for case, rows in zip(cases, per_case, strict=True)])
        phase = np.asarray([[g['regional_density'] for g in rows] for rows in per_case])
        focals[mode], phases[mode] = focal, phase
        timing[mode] = dict(focal_real=focal_real.mean(0), focal_sim=focal.mean(axis=(0, 1)),
                            focal_mae=float(abs(focal - focal_real[:, None]).mean()),
                            phase_mae=abs(phase - phase_real[:, None]).mean(axis=(0, 1, 3)))
    interaction = {}
    for label, values in (('focal', focals), ('phase_density', phases)):
        residual = values[BOTH] - values[CLAMP] - values[RELEASE] + values[VISUAL]
        interaction[label] = residual.mean(axis=(0, 1))
    return timing, interaction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    paths = (run / 'manifest.json', run / 'execution_provenance.json', window.RUN / 'manifest.json',
             phenotype.TIMING / 'manifest.json')
    manifest, provenance, parent, timing = map(read_json, paths)
    assert manifest['status'] == parent['status'] == timing['status'] == 'complete'
    assert tuple(manifest['variant_names']) == ARMS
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
        checked, products = audit_case(case, manifest, parent, timing, run)
        assert not (inventory.keys() & products.keys())
        inventory.update(products)
        cases.append(checked)
        inputs.update({str(path): checksum, **{arm['raw_path']: arm['raw_sha256'] for arm in case['variants']}})
        print(json.dumps(dict(status='recoverycomponents_case_pass', pair=case['pair'], fold=case['fold'])), flush=True)
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert inventory == manifest['raw_output_sha256'] and len(inventory) == 32
    assert replays == [manifest['exact_resource_replay']]
    assert {name: entry['identical_fields'] for name, entry in replays[0].items()} == {'neither': 147, 'both': 152}
    assert manifest['verification_runs'] == 2
    by_arm = {mode: [g['checks'] for case in cases for g in case['models'][mode]] for mode in TREATMENTS}
    graphs = [g for mode in TREATMENTS for g in by_arm[mode]]
    assert len(graphs) == manifest['network_runs'] == 64 and manifest['reused_network_runs'] == 64
    keys = ('clocks_checked', 'fast_clamp_spikes', 'fast_hard_release_spikes', 'pre_gate_spikes_checked',
            'intervals', 'releases_checked', 'synaptic_inputs_checked', 'sampled_release_voltages',
            'sampled_clamp_voltages', 'trigger_count', 'earlier_count', 'waveform_states_checked',
            'delivered_current_samples', 'start_end_boundary_disagreement', 'shortened_clamp_with_active_input',
            'shortened_hard_release_with_inactive_input')
    totals = {key: sum(g[key] for g in graphs) for key in keys}
    err = {key: max(g[key] for g in graphs)
           for key in ('max_synaptic_drive_residual_pa', 'maximum_waveform_error_pa', 'maximum_total_current_error_pa')}
    exposure = {mode: np.sum([g['clock_exposure'] for g in checks], axis=0) for mode, checks in by_arm.items()}
    assert totals['fast_clamp_spikes'] and totals['fast_hard_release_spikes']
    source = Path(__file__).resolve()
    timing, interaction = summarize(cases)
    audit = dict(all_checks_passed=True, physical_runs=len(graphs), folds=len(cases),
                 paired_graphs=len(graphs) // len(TREATMENTS), reused_graphs=64,
                 **totals, **err, exact_resource_replay=replays[0], clock_exposure=exposure, timing=timing,
                 interaction=interaction, cases=cases, feature_names=FEATURES, phase_windows_s=PHASES,
                 clock_exposure_windows_s=EXPOSURE_WINDOWS,
                 clock_exposure_counts=('observed_e_spikes', 'shortened_clamp', 'shortened_hard_release'),
                 input_sha256=inputs, source_sha256={str(path): sha(path) for path in
                     (source, Path(phenotype.__file__).resolve(), Path(window.__file__).resolve())})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(audit, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(args.output)
    print(json.dumps(dict(all_checks_passed=True, physical_runs=len(graphs), **totals)), flush=True)


if __name__ == '__main__':
    main()
