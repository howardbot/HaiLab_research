"""Recompute the refractory assignments, clamp timing and endogenous spikes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_aftercurrentheterogeneity import event_and_timing, parent_record, recorded_focal
from audit_mechanistic_aftercurrentstategate import (
    ARCHIVED_BANK, EARLIER_BANK, GATED as VISUAL, compare_banks, current_observation, selector,
)
from audit_mechanistic_aftercurrenttiming import BASE, EARLIER, verify_recruitment, verify_waveform
from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, assert_equal_arrays, burst, finalize_values, read_json,
    real_phase_density, sha, verify_path,
)
from audit_mechanistic_inputrecovery import drive_at_spikes
from audit_mechanistic_relayablation import GRAPH_FIXED, HEADER_FIXED, raw_id
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_refractoryphenotype'
PARENT = RUN.with_name('mechanistic_aftercurrentmatchedgate')
TIMING = RUN.with_name('mechanistic_aftercurrenttiming')
OUTPUT = ROOT / 'results/mechanistic_refractoryphenotype_audit/final_audit.json'
SPARSE, DISTRIBUTED = 'refractory_sparse_fast_e', 'refractory_distributed_fast_e'
ARMS = (VISUAL, SPARSE, DISTRIBUTED)
HOLD = 18
HOLD_S = .0018
RECOVERY_STEPS = 4
TICK_S = .0001
MINIMUM_HOLD = 15
ASSIGNMENT_SALT = 0x524546


def map_budget(raw, prefix, mode):
    def get(key):
        return raw[prefix + key]

    ref = get('phenotype_refractory_steps_by_unit')
    reset = get('phenotype_reset_steps_by_unit')
    area = get('network_area')
    observed = get('network_readout_indices')
    inhibitory = get('network_inhibitory')
    targets = observed[~inhibitory[observed]]
    assert ref.shape == reset.shape == area.shape
    assert all(np.issubdtype(x.dtype, np.integer) for x in (ref, reset))
    is_target = np.isin(np.arange(len(area)), targets)
    np.testing.assert_array_equal(ref[~is_target], HOLD)
    np.testing.assert_array_equal(reset[~is_target], HOLD)
    np.testing.assert_array_equal(reset[is_target], ref[is_target] - RECOVERY_STEPS)
    assert np.all((ref >= MINIMUM_HOLD) & (ref <= HOLD))
    budgets = []
    expected = np.full(len(area), HOLD)
    for region in range(2):
        cells = targets[area[targets] == region]
        n = len(cells)
        fast = max(1, n // 3)
        lost = HOLD - ref[cells]
        assert lost.sum() == 3 * fast
        seed = np.random.SeedSequence([int(get('network_graph_seed')), region, ASSIGNMENT_SALT])
        ranked = np.random.default_rng(seed).permutation(cells)
        if mode == SPARSE:
            np.testing.assert_array_equal(np.sort(lost), np.r_[np.zeros(n - fast, int), np.full(fast, 3)])
            expected[ranked[:fast]] -= 3
        else:
            ticks, remainder = divmod(3 * fast, n)
            np.testing.assert_array_equal(np.sort(lost), np.repeat([ticks, ticks + 1], [n - remainder, remainder]))
            expected[cells] -= ticks
            expected[ranked[:remainder]] -= 1
        budgets.append(dict(region=region, observed_e=n, targeted_e=cells, lost_ticks=int(lost.sum()),
                            refractory_count_by_ticks=np.bincount(ref[cells], minlength=HOLD + 1)[MINIMUM_HOLD:]))
    np.testing.assert_array_equal(ref, expected)
    return ref, reset, targets, budgets


def verify_spikes(raw, prefix, p, ref, weights):
    step, trial, unit = (raw[prefix + 'spike_' + key].astype(np.int64) for key in ('step', 'trial', 'unit'))
    stop = int(round((p.end_s - p.start_s) / p.dt_s))
    assert step.shape == trial.shape == unit.shape
    assert np.all((step > 0) & (step <= stop)) and np.all(np.diff(step) >= 0)
    assert len(weights) == int(raw[prefix + 'n_trials'])
    assert np.all((trial >= 0) & (trial < len(weights))) and np.all((unit >= 0) & (unit < len(ref)))
    voltage = raw[prefix + 'spike_pre_reset_mv']
    assert voltage.shape == step.shape and np.isfinite(voltage).all() and np.all(voltage >= p.threshold_mv)
    serial = trial * len(ref) + unit
    order = np.lexsort((step, serial))
    adjacent = np.diff(serial[order]) == 0
    gap = np.diff(step[order])[adjacent]
    gap_unit = unit[order][1:][adjacent]
    assert np.all(gap >= ref[gap_unit] + 1), 'A spike violated its unit\'s absolute refractory period'
    last_bin = 22
    by_hold = np.zeros((HOLD - MINIMUM_HOLD + 1, last_bin + 1), dtype=np.int64)
    np.add.at(by_hold, (ref[gap_unit] - MINIMUM_HOLD, np.minimum(gap, last_bin)), 1)
    return (step, trial, unit, stop), dict(spikes=len(step), intervals=len(gap),
                                            gap_histogram_by_hold=by_hold[:, MINIMUM_HOLD + 1:])


def verify_release(raw, prefix, p, events, targets, ref, reset):
    """Recover START-filter values on spikes, then time-order the individual releases."""
    def get(key):
        return raw[prefix + key]

    step, trial, unit, stop = events
    on_target = np.isin(unit, targets)
    np.testing.assert_array_equal(get('recovery_voltage_units'), targets)
    assert bool(get('recovery_input_enabled')) and str(get('recovery_voltage_scope')) == 'e'
    assert float(get('recovery_input_threshold_pa')) == 10.
    reference_voltage = float(get('recovery_input_reference_mv'))
    taus = tuple(float(get('recovery_input_' + key + '_tau_s')) for key in ('fast', 'background'))
    components = drive_at_spikes(raw, prefix, p, step, trial, unit, on_target, reference_voltage, taus)
    drive = components[:, 0] - components[:, 1]
    source_step, source_trial, source_unit = (arr[on_target] for arr in (step, trial, unit))
    lookup = np.full(len(ref), -1)
    lookup[targets] = np.arange(len(targets))
    release_step = source_step + ref[source_unit]
    ordered = np.lexsort((lookup[source_unit], source_trial, release_step))
    visible = ordered[release_step[ordered] <= stop]
    for key, expected in (('step', release_step), ('trial', source_trial), ('unit', source_unit)):
        np.testing.assert_array_equal(get('recovery_voltage_release_' + key), expected[visible])
    original = get('recovery_input_release_drive_pa')
    np.testing.assert_allclose(original, drive[visible], rtol=0., atol=3e-10)
    active = drive >= float(get('recovery_input_threshold_pa'))
    np.testing.assert_array_equal(get('recovery_input_release_active'), active[visible])
    release_voltage = get('recovery_voltage_release_mv')
    assert np.isfinite(release_voltage).all()
    np.testing.assert_array_equal(release_voltage[~active[visible]], p.reset_mv)

    # Map every recorded START sample to the preceding spike and either clamp duration.
    positions = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    np.testing.assert_array_equal(positions, np.r_[np.arange(0, stop, p.record_every_n), stop])
    trace = get('voltage_trace_mv')
    sample_index = np.searchsorted(positions, release_step[visible])
    sampled_release = (source_trial[visible] == 0) & (positions[sample_index] == release_step[visible])
    np.testing.assert_allclose(release_voltage[sampled_release], trace[sample_index[sampled_release],
                               source_unit[visible][sampled_release]], rtol=0., atol=5e-6)
    actual_reset = ref[unit].copy()
    actual_reset[np.flatnonzero(on_target)[active]] = reset[source_unit[active]]
    trial0 = trial == 0
    clamped = np.zeros((stop + 1, trace.shape[1]), dtype=bool)
    for offset in range(HOLD + 1):
        take = trial0 & (offset <= actual_reset) & (step + offset <= stop)
        clamped[step[take] + offset, unit[take]] = True
    clamped = clamped[positions]
    np.testing.assert_allclose(trace[clamped], p.reset_mv, rtol=0., atol=1e-7)

    # Rebuild the observed-E recovery conductance directly from active endogenous triggers.
    jump = float(get('recovery_voltage_jump_ns'))
    tau = float(get('recovery_voltage_decay_s'))
    assert jump == 30. and tau == .0006
    impulse = np.zeros((stop + 1, len(targets)))
    keep = active & (source_trial == 0)
    impulse[source_step[keep], lookup[source_unit[keep]]] = jump
    recovery_g = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], impulse, axis=0)
    np.testing.assert_allclose(get('recovery_voltage_g_trace_ns'), recovery_g[positions], rtol=0., atol=6e-13)
    shape = get('recovery_voltage_g_final_ns').shape
    expected_final = np.bincount(source_trial[active] * len(targets) + lookup[source_unit[active]],
                                 weights=jump * np.exp(-(stop - source_step[active]) * p.dt_s / tau),
                                 minlength=np.prod(shape)).reshape(shape)
    np.testing.assert_allclose(get('recovery_voltage_g_final_ns'), expected_final, rtol=0., atol=6e-13)
    return dict(releases_checked=len(visible), synaptic_input_spikes_checked=len(drive),
                max_synaptic_drive_residual_pa=float(np.max(abs(drive[visible] - original), initial=0.)),
                sampled_clamp_voltages=int(clamped.sum()), sampled_release_voltages=int(sampled_release.sum()),
                above_threshold_held_releases=int((release_voltage >= p.threshold_mv).sum()))


def check_candidate(raw, baseline, earlier, prefix, p, weights, observed_area, mode, representative):
    network = sorted(key for key in baseline.files if key.startswith(prefix + 'network_'))
    assert set(network) == {key for key in raw.files if key.startswith(prefix + 'network_')}
    fixed = [prefix + name for name in GRAPH_FIXED if name != 'recovery_voltage_reset_steps']
    assert_equal_arrays(raw, baseline, network + fixed)
    ref, reset, targets, budgets = map_budget(raw, prefix, mode)
    events, spike_checks = verify_spikes(raw, prefix, p, ref, weights)
    release = verify_release(raw, prefix, p, events, targets, ref, reset)
    recruitment = verify_recruitment(raw, baseline, prefix, p, events, representative)
    active, selected = selector(raw, baseline, prefix, p, recruitment)
    low = verify_waveform(baseline, baseline, prefix, p, BASE)
    high = verify_waveform(earlier, baseline, prefix, p, EARLIER)
    for field, key in (('taus_s', 'tau_s'), ('jump_scale', 'jump_scale'), ('outward_ratio', 'outward_ratio')):
        np.testing.assert_allclose(raw[f'{prefix}aftercurrent_state_earlier_{field}'], high[key], rtol=0., atol=2e-13)
    bank = compare_banks(raw, prefix, p, recruitment, active, recruitment['baseline_launch_pa'], low, high,
                         ARCHIVED_BANK, EARLIER_BANK, 'aftercurrent_state_uses_earlier')
    current = current_observation(raw, prefix, p, bank.pop('trace_current_pa'))
    return dict(refractory_steps_by_unit=ref, reset_steps_by_unit=reset, refractory_budget=budgets,
                checks=dict(**spike_checks, **release, **selected, **bank, **current),
                **event_and_timing(raw, prefix, p, events, weights, observed_area))


def audit_case(case, manifest, parent, timing, run):
    ancestor = parent_record(case, 'parent_matched_gate_case', PARENT, parent)
    inherited = parent_record(case, 'parent_timing_case', TIMING, timing)
    assert (case['pair'], case['fold']) == (ancestor['pair'], ancestor['fold'])
    assert tuple(entry['name'] for entry in case['variants']) == ARMS
    variants = {entry['name']: entry for entry in case['variants']}
    visual = variants[VISUAL]
    assert visual['reused'] and visual['network_runs'] == 0
    assert raw_id(visual) == raw_id(next(v for v in ancestor['variants'] if v['name'] == VISUAL))
    assert case['provenance'] == dict(driver_sha256=manifest['script_sha256'], engine_sha256=manifest['engine_sha256'],
                                      parent_matched_gate_case_sha256=case['parent_matched_gate_case_sha256'],
                                      visual_sha256=visual['raw_sha256'])
    for field in ('resource_path', 'resource_sha256', 'parent_fit_path', 'parent_fit_sha256'):
        assert case[field] == ancestor[field]
    earlier = next(v for v in inherited['variants'] if v['name'] == EARLIER)
    earlier_path = verify_path(*raw_id(earlier))
    paths = {mode: verify_path(*raw_id(entry)) for mode, entry in variants.items()}
    inventory = {}
    for mode in ARMS[1:]:
        entry = variants[mode]
        assert not entry['reused'] and entry['network_runs'] == 2
        relative = str(paths[mode].relative_to(run))
        assert manifest['raw_output_sha256'][relative] == entry['raw_sha256']
        inventory[relative] = entry['raw_sha256']
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    models = {}
    with (np.load(fit_path, allow_pickle=False) as fit, np.load(paths[VISUAL], allow_pickle=False) as baseline,
          np.load(earlier_path, allow_pickle=False) as early):
        p = Parameters(**json.loads(str(baseline['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == (TICK_S, HOLD_S)
        observed_area = fit['area']
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        profiles = tuple(key for key in baseline.files if key.startswith('input_profile_'))
        real_regional = real_phase_density(fit)
        real_focal = recorded_focal(fit)
        for mode in ARMS:
            graphs = []
            with np.load(paths[mode], allow_pickle=False) as raw:
                assert str(raw['variant_name']) == mode
                assert_equal_arrays(raw, baseline, (*HEADER_FIXED, *profiles))
                if mode != VISUAL:
                    assert (str(raw['parent_visual_archive_path']), str(raw['parent_visual_archive_sha256'])) == raw_id(visual)
                    assert str(raw['source_sha256']) == manifest['script_sha256']
                    assert str(raw['engine_sha256']) == manifest['engine_sha256']
                for graph in (0, 1):
                    prefix = f'outer_graph{graph}_'
                    if mode == VISUAL:
                        n_units = len(baseline[prefix + 'network_area'])
                        events, _ = verify_spikes(raw, prefix, p, np.full(n_units, HOLD), weights)
                        summary = event_and_timing(raw, prefix, p, events, weights, observed_area)
                    else:
                        summary = check_candidate(raw, baseline, early, prefix, p, weights, observed_area, mode,
                                                  representative=case['fold'] == 0 and graph == 0)
                    graphs.append(summary)
            models[mode] = graphs
    for sparse, distributed in zip(models[SPARSE], models[DISTRIBUTED], strict=True):
        for a, b in zip(sparse['refractory_budget'], distributed['refractory_budget'], strict=True):
            assert (a['region'], a['lost_ticks']) == (b['region'], b['lost_ticks'])
            np.testing.assert_array_equal(a['targeted_e'], b['targeted_e'])
    result = dict(pair=case['pair'], fold=case['fold'], observed_area=observed_area, real_timing=real_regional,
                  real_focal_density=real_focal, models=models)
    return result, inventory


def metrics(cases):
    measured = np.asarray([c['real_timing'] for c in cases])
    focal_truth = np.asarray([[c['real_focal_density'][c['observed_area'] == a].mean() for a in range(2)] for c in cases])
    output = {}
    for mode in ARMS:
        models = [case['models'][mode] for case in cases]
        focal = np.asarray([[[g['focal_per_unit'][c['observed_area'] == a].mean() for a in range(2)]
                             for g in run] for c, run in zip(cases, models, strict=True)])
        regional = np.asarray([[g['regional_density'] for g in run] for run in models])
        output[mode] = dict(focal_real=focal_truth.mean(0), focal_sim=focal.mean(axis=(0, 1)),
                            focal_mae=float(abs(focal - focal_truth[:, None]).mean()),
                            phase_mae=abs(regional - measured[:, None]).mean(axis=(0, 1, 3)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path, provenance_path = (run / key for key in ('manifest.json', 'execution_provenance.json'))
    parent_path, timing_path = (folder / 'manifest.json' for folder in (PARENT, TIMING))
    manifest, provenance, parent, timing = map(read_json, (manifest_path, provenance_path, parent_path, timing_path))
    assert manifest['status'] == parent['status'] == timing['status'] == 'complete'
    assert tuple(manifest['variant_names']) == ARMS and all(manifest[key] == value for key, value in provenance.items())
    assert (manifest['standard_ref_steps'], manifest['fast_reduction_steps'], manifest['allocation_seed_domain']) == (
        HOLD, HOLD - MINIMUM_HOLD, ASSIGNMENT_SALT)
    inputs = {str(path): sha(path) for path in (manifest_path, provenance_path, parent_path, timing_path)}
    inputs.update(manifest['input_sha256'])
    for path, checksum in inputs.items():
        verify_path(path, checksum)
    cases, inventory, replays = [], {}, []
    for filename, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / filename, checksum)
        case = read_json(path)
        if case['resource_replay'] is not None:
            replays.append(case['resource_replay'])
        result, products = audit_case(case, manifest, parent, timing, run)
        assert not inventory.keys() & products.keys()
        inventory.update(products)
        inputs.update({str(path): checksum, **{entry['raw_path']: entry['raw_sha256'] for entry in case['variants']}})
        cases.append(result)
        print(json.dumps(dict(status='refractoryphenotype_case_pass', pair=case['pair'], fold=case['fold'])), flush=True)
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert inventory == manifest['raw_output_sha256']
    assert replays == [manifest['exact_resource_replay']]
    assert replays[0]['identical_fields'] == 147 and manifest['verification_runs'] == 1
    audited = [graph['checks'] for case in cases for mode in ARMS[1:] for graph in case['models'][mode]]
    assert len(audited) == manifest['network_runs'] == 64 and manifest['reused_network_runs'] == 32
    count_keys = ('spikes', 'intervals', 'releases_checked', 'synaptic_input_spikes_checked', 'sampled_clamp_voltages',
                  'sampled_release_voltages', 'trigger_count', 'earlier_count', 'waveform_states_checked',
                  'delivered_current_samples')
    totals = {key: sum(g[key] for g in audited) for key in count_keys}
    error_keys = ('max_synaptic_drive_residual_pa', 'maximum_waveform_error_pa', 'maximum_total_current_error_pa')
    residual = {key: max(g[key] for g in audited) for key in error_keys}
    source = Path(__file__).resolve()
    code = [source, ROOT / 'analysis/audit_mechanistic_aftercurrentstategate.py',
            ROOT / 'analysis/audit_mechanistic_aftercurrenttiming.py', ROOT / 'analysis/audit_mechanistic_inputrecovery.py']
    output = dict(all_checks_passed=True, folds=16, paired_graphs=32, physical_runs=len(audited),
                  reused_graphs=32, exact_resource_replay=replays[0], **totals, **residual, cases=cases, timing=metrics(cases),
                  phase_windows_s=PHASES, feature_names=FEATURES,
                  gap_histogram_refractory_ticks=[15, 16, 17, 18], gap_histogram_gap_ticks=[16, 17, 18, 19, 20, 21, '22+'],
                  source_sha256={str(path): sha(path) for path in code}, input_sha256=inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(args.output)
    print(json.dumps(dict(all_checks_passed=True, physical_runs=len(audited), **totals)), flush=True)


if __name__ == '__main__':
    main()
