"""Independent temporal waveform, resource and spike audit for charge-matched aftercurrents."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_aftercurrentheterogeneity import (
    DRIVE_FRACTION, DRIVE_MIN, DRIVE_SCALE, FILTER_TAUS_S, RETENTION, STOCK_TAU_S,
    event_and_timing, history_stock, matched_triggers, own_spike_history, parent_record,
    recorded_focal, waveform_peak_factor,
)
from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, assert_equal_arrays, burst, edges, finalize_values,
    read_json, real_phase_density, sha, verify_path,
)
from audit_mechanistic_inputrecovery import drive_at_spikes
from audit_mechanistic_recoveryvoltage import CLOCK, RECOVERY_JUMP_NS
from audit_mechanistic_relayablation import GRAPH_FIXED, HEADER_FIXED, raw_id, real_antecedent_density
from audit_mechanistic_terminaldepression import event_data
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_aftercurrenttiming'
PARENT = RUN.with_name('mechanistic_resourcerecovery')
HETEROGENEITY = RUN.with_name('mechanistic_aftercurrentheterogeneity')
OUTPUT = ROOT / 'results/mechanistic_aftercurrenttiming_audit/final_audit.json'
BASE, EARLIER, LATER = ARMS = ('resource_recovery_e', 'aftercurrent_earlier_charge_matched',
                              'aftercurrent_later_charge_matched')
TIME_SCALE = {BASE: 1., EARLIER: .75, LATER: 1.25}


def finite_charge(waveform, dt_s, start):
    """Discrete charge at solver START samples, separately by current sign."""
    allowed = waveform[start:]
    return np.array([allowed[allowed > 0].sum(), -allowed[allowed < 0].sum()]) * dt_s


def kernel(steps, dt_s, tau_s, outward_ratio):
    """Three exponential waveform, unit launch amplitude."""
    basis = np.exp(-(steps[:, None] * dt_s) / tau_s)
    return basis[:, 1] - basis[:, 0] - outward_ratio * (basis[:, 2] - basis[:, 0])


def analytic_charge(steps, dt_s, start, tau_s, outward_ratio):
    """Use geometric sums at the actual 0.1 ms clock and bound the residual tail."""
    values = kernel(steps, dt_s, tau_s, outward_ratio)
    switch = int(np.flatnonzero(values[start:] < 0.)[0] + start)
    assert (values[start:switch] > 0.).all() and (values[switch:] < 0.).all()
    coeff = np.array([outward_ratio - 1., 1., -outward_ratio])

    def tails(tick):
        decay = dt_s / tau_s
        return np.dot(coeff, np.exp(-tick * decay) / -np.expm1(-decay)) * dt_s

    charge = np.array([tails(start) - tails(switch), -tails(switch)])
    numerical_charge = finite_charge(values, dt_s, start)
    np.testing.assert_allclose(charge, numerical_charge, rtol=0., atol=1e-14)
    return charge


def verify_waveform(raw, reference, prefix, p, mode):
    """Compare actual sign-separated charge to the old waveform at solver resolution."""
    n = int(round(.8 / p.dt_s))
    steps = np.arange(n, dtype=int)
    hold = int(edges(p.dt_s, p.refractory_s))
    assert hold == 18
    old_ratio = float(reference[prefix + 'marginalburst_outward_jump_ratio'])
    ratio = float(raw[prefix + 'marginalburst_outward_jump_ratio'])
    assert 0 < ratio < 1
    # Archived balance was calculated on the then-used 2 ms/.2 ms grid.
    archived_tau_steps = .0002 / FILTER_TAUS_S
    old_lobes = np.exp(-10 * archived_tau_steps) / -np.expm1(-archived_tau_steps)
    expected_old_ratio = (old_lobes[1] - old_lobes[0]) / (old_lobes[2] - old_lobes[0])
    np.testing.assert_allclose(old_ratio, expected_old_ratio, rtol=0., atol=2e-15)
    taus = FILTER_TAUS_S * [TIME_SCALE[mode], TIME_SCALE[mode], 1.]
    nominal_launch = float(raw[prefix + 'marginalburst_peak_pa']) / waveform_peak_factor()
    baseline_charge = analytic_charge(steps, p.dt_s, hold, FILTER_TAUS_S, old_ratio) * nominal_launch
    unscaled_charge = analytic_charge(steps, p.dt_s, hold, taus, ratio) * nominal_launch
    scale = baseline_charge[0] / unscaled_charge[0]
    matched_charge = unscaled_charge * scale
    np.testing.assert_allclose(matched_charge, baseline_charge, rtol=0., atol=2e-11)
    if mode == BASE:
        assert scale == 1. and ratio == old_ratio
    else:
        np.testing.assert_array_equal(raw[prefix + 'aftercurrent_waveform_taus_s'], taus)
        np.testing.assert_allclose(raw[prefix + 'aftercurrent_waveform_jump_scale'], scale, rtol=0., atol=2e-13)
        np.testing.assert_allclose(raw[prefix + 'aftercurrent_waveform_post_ref_charge_pa_s'], matched_charge,
                                   rtol=0., atol=2e-11)
    values = scale * nominal_launch * kernel(steps, p.dt_s, taus, ratio)
    positive = np.maximum(values, 0.)
    allowed = steps >= hold
    centers_ms = [float(np.average(1000 * p.dt_s * steps[allowed], weights=x[allowed]))
                  for x in (positive, np.maximum(-values, 0.))]
    return dict(tau_s=taus, jump_scale=scale, outward_ratio=ratio, lobe_charge_pa_s=matched_charge,
                net_charge_pa_s=matched_charge[0] - matched_charge[1], lobe_center_ms=centers_ms,
                post_hold_peak_pa=float(positive[allowed].max()),
                current_at_release_pa=float(values[hold]),
                positive_charge_before_held_end_pa_s=float(positive[:hold].sum() * p.dt_s))


def verify_recruitment(raw, reference, prefix, p, events, check_noise):
    """Fix eligibility and resource depletion the same way as the intact aftercurrent."""
    def get(field):
        return raw[prefix + field]

    _, _, _, n_steps = events
    area, inh, readout = (get('network_' + key) for key in ('area', 'inhibitory', 'readout_indices'))
    targeted = get('marginalburst_units')
    np.testing.assert_array_equal(targeted, readout[~inh[readout]])
    n_trials = int(get('n_trials'))
    assert bool(get('aftercurrent_resource_enabled'))
    assert (float(get('aftercurrent_resource_tau_s')), float(get('aftercurrent_resource_retained'))) == (STOCK_TAU_S, RETENTION)
    own = own_spike_history(events, targeted, len(area), n_trials, p.dt_s)
    trigger = matched_triggers(raw, prefix, p, own, n_steps, check_noise)
    stock, latest = history_stock(trigger['step'], trigger['serial'], n_trials * len(targeted), own['last'], p.dt_s)
    np.testing.assert_allclose(get('aftercurrent_resource_before'), stock, rtol=0., atol=2e-13)
    np.testing.assert_allclose(get('aftercurrent_resource_latest_state').ravel(), latest, rtol=0., atol=2e-13)
    base_peak = float(reference[prefix + 'marginalburst_peak_pa'])
    assert float(get('marginalburst_peak_pa')) == base_peak
    launch = (stock * base_peak / waveform_peak_factor()
              * (1. - (1. - DRIVE_FRACTION) * np.exp(-(trigger['drive'] - DRIVE_MIN) / DRIVE_SCALE)))
    return dict(targets=targeted, n_trials=n_trials, lookup=own['lookup'], step_stop=n_steps,
                trigger=trigger, baseline_launch_pa=launch, own=own,
                private_eligibility_checked=len(own['step']) if check_noise else 0)


def state_replay(raw, prefix, p, state, tau_s, launch_pa):
    """Reconstruct all three exponential traces from the candidate's endogenous triggers."""
    def get(field):
        return raw[prefix + field]

    targets, ns, trigger = (state[k] for k in ('targets', 'step_stop', 'trigger'))
    trials, units, steps = (trigger[k] for k in ('trial', 'unit', 'step'))
    clock = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    np.testing.assert_array_equal(clock, np.r_[np.arange(0, ns, p.record_every_n), ns])
    sample, final = get('marginalburst_state_trace'), get('marginalburst_state_final')
    initial_step = -int(edges(p.dt_s, .012))
    impulses = np.zeros((ns + 1, len(targets)))
    trial0 = trials == 0
    impulses[steps[trial0], state['lookup'][units[trial0]]] = launch_pa[trial0]
    errors = []
    for i, tau in enumerate(tau_s):
        pred = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], impulses, axis=0)[clock]
        np.testing.assert_allclose(sample[:, i], pred, rtol=0., atol=2e-9)
        errors.append(float(np.max(abs(sample[:, i] - pred))))
        end = launch_pa * np.exp(-(ns - steps) * p.dt_s / tau)
        by_cell = np.bincount(trigger['serial'], weights=end, minlength=state['n_trials'] * len(targets))
        np.testing.assert_allclose(final[i].ravel(), by_cell, rtol=0., atol=2e-9)
    all_own = state['own']
    own0 = all_own['trial'] == 0
    last = np.full_like(impulses, initial_step, dtype=int)
    last[all_own['step'][own0], state['lookup'][all_own['unit'][own0]]] = all_own['step'][own0]
    np.testing.assert_array_equal(sample[:, 3], np.maximum.accumulate(last, axis=0)[clock])
    np.testing.assert_array_equal(final[3].ravel(), all_own['last'])
    return dict(waveform_states_checked=int(sample.size + final.size), maximum_waveform_trace_error_pa=max(errors))


def recovery_gate_replay(raw, prefix, p, events, targets):
    """Check calibrated delayed conductance and release from candidate spike-derived state."""
    def get(field):
        return raw[prefix + field]

    step, trial, unit, stop = events
    mask = np.isin(unit, targets)
    reference_potential = float(get('recovery_input_reference_mv'))
    taus = tuple(float(get('recovery_input_' + field)) for field in ('fast_tau_s', 'background_tau_s'))
    threshold = float(get('recovery_input_threshold_pa'))
    response = drive_at_spikes(raw, prefix, p, step, trial, unit, mask, reference_potential, taus)
    net = response[:, 0] - response[:, 1]
    enabled = net >= threshold
    hold = int(edges(p.dt_s, p.refractory_s))
    own_step, own_trial, own_unit = step[mask], trial[mask], unit[mask]
    can_finish = own_step + hold <= stop
    np.testing.assert_array_equal(get('recovery_voltage_release_step'), own_step[can_finish] + hold)
    np.testing.assert_array_equal(get('recovery_voltage_release_trial'), own_trial[can_finish])
    np.testing.assert_array_equal(get('recovery_voltage_release_unit'), own_unit[can_finish])
    np.testing.assert_allclose(get('recovery_input_release_drive_pa'), net[can_finish], rtol=0., atol=3e-10)
    np.testing.assert_array_equal(get('recovery_input_release_active'), enabled[can_finish])
    first_trial = enabled & (own_trial == 0)
    columns = np.searchsorted(targets, own_unit[first_trial])
    impulse = np.zeros((stop + 1, len(targets)))
    impulse[own_step[first_trial], columns] = RECOVERY_JUMP_NS
    tau = float(get('recovery_voltage_decay_s'))
    positions = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    filtered = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], impulse, axis=0)[positions]
    np.testing.assert_allclose(get('recovery_voltage_g_trace_ns'), filtered, rtol=0., atol=6e-13)
    return len(net)


def provenance_parent(case, manifest, resource_manifest, ancestry):
    parent = parent_record(case, 'parent_heterogeneity_case', HETEROGENEITY, ancestry)
    resource = parent_record(case, 'parent_resource_case', PARENT, resource_manifest)
    for field in ('resource_path', 'resource_sha256', 'parent_resource_case_path', 'parent_resource_case_sha256'):
        assert case[field] == parent[field]
    archived = verify_path(case['resource_path'], case['resource_sha256'])
    assert resource_manifest['raw_output_sha256'][str(archived.relative_to(PARENT))] == case['resource_sha256']
    assert tuple(row['name'] for row in case['variants']) == ARMS
    terminal_keys = case['provenance']
    assert terminal_keys['parent_heterogeneity_case_sha256'] == case['parent_heterogeneity_case_sha256']
    assert terminal_keys['driver_sha256'] == manifest['script_sha256']
    assert terminal_keys['engine_sha256'] == manifest['engine_sha256']
    assert terminal_keys['resource_sha256'] == case['resource_sha256']
    baseline = case['variants'][0]
    assert baseline['reused'] and baseline['network_runs'] == 0
    assert raw_id(baseline) == (case['resource_path'], case['resource_sha256'])
    for ancestor in (parent, resource):
        assert raw_id(next(arm for arm in ancestor['variants'] if arm['name'] == BASE)) == raw_id(baseline)
    return archived


def audit_case(case, manifest, resource_manifest, ancestry, run, representative):
    archived = provenance_parent(case, manifest, resource_manifest, ancestry)
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    models, archives = {}, {}
    prefixes = ('outer_graph0_', 'outer_graph1_')
    with np.load(archived, allow_pickle=False) as reference, np.load(fit_path, allow_pickle=False) as fit:
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        assert_equal_arrays(reference, fit, ('area', 'readout_indices', 'sim_conditions', 'sim_groups', 'sim_weights'))
        p = Parameters(**json.loads(str(reference['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == CLOCK
        weights = burst.first.weights(*(fit['sim_' + key] for key in ('conditions', 'groups', 'weights')))
        profiles = [key for key in reference.files if key.startswith('input_profile_')]
        area = fit['area']
        focal = recorded_focal(fit)
        real_timing, real_antecedent = real_phase_density(fit), real_antecedent_density(fit)
        for arm in case['variants']:
            name = arm['name']
            path = verify_path(*raw_id(arm))
            if name != BASE:
                local = str(path.relative_to(run))
                assert local not in archives and manifest['raw_output_sha256'][local] == arm['raw_sha256']
                assert not arm['reused'] and arm['network_runs'] == len(prefixes)
                assert arm['aftercurrent_kinetics_multiplier'] == TIME_SCALE[name]
                archives[local] = arm['raw_sha256']
            graphs = []
            with np.load(path, allow_pickle=False) as raw:
                assert str(raw['variant_name']) == name
                assert_equal_arrays(raw, reference, (*HEADER_FIXED, *profiles))
                if name != BASE:
                    assert str(raw['source_sha256']) == manifest['script_sha256']
                    assert str(raw['engine_sha256']) == manifest['engine_sha256']
                    assert str(raw['parent_resource_archive_path']) == case['resource_path']
                    assert str(raw['parent_resource_archive_sha256']) == case['resource_sha256']
                    assert float(raw['aftercurrent_kinetics_multiplier']) == TIME_SCALE[name]
                for index, prefix in enumerate(prefixes):
                    network = {key for key in reference.files if key.startswith(prefix + 'network_')}
                    assert network == {key for key in raw.files if key.startswith(prefix + 'network_')}
                    frozen = [prefix + key for key in GRAPH_FIXED if key != 'marginalburst_outward_jump_ratio']
                    assert_equal_arrays(raw, reference, sorted(network) + frozen)
                    assert int(raw[prefix + 'simulation_seed']) == int(fit['test_seeds'][index])
                    assert int(raw[prefix + 'network_graph_seed']) == int(fit['test_graph_seeds'][index])
                    waveform = verify_waveform(raw, reference, prefix, p, name)
                    events = event_data(raw, prefix, p, weights)
                    replay_noise = representative and index == 0
                    recruitment = verify_recruitment(raw, reference, prefix, p, events, replay_noise)
                    launch = recruitment['baseline_launch_pa'] * waveform['jump_scale']
                    actual_launch = raw[prefix + 'marginalburst_jump_pa']
                    np.testing.assert_allclose(actual_launch, launch, rtol=0., atol=8e-10)
                    states = state_replay(raw, prefix, p, recruitment, waveform['tau_s'], launch)
                    row = event_and_timing(raw, prefix, p, events, weights, area)
                    row.update(waveform=waveform, **states,
                               maximum_launch_error_pa=float(np.max(abs(actual_launch - launch), initial=0.)),
                               triggers_checked=len(launch), private_spikes_checked=recruitment['private_eligibility_checked'])
                    if replay_noise and name != BASE:
                        row['synaptic_gate_decisions_replayed'] = recovery_gate_replay(
                            raw, prefix, p, events, recruitment['targets'])
                    graphs.append(row)
            models[name] = graphs
    return dict(pair=case['pair'], fold=case['fold'], observed_area=area, real_focal_density=focal,
                real_timing=real_timing, real_antecedent=real_antecedent, model=models), archives


def timing_summary(cases):
    real = np.asarray([case['real_timing'] for case in cases])
    real_context = np.asarray([case['real_antecedent'] for case in cases])
    focus = np.asarray([[np.mean(c['real_focal_density'][c['observed_area'] == r]) for r in range(2)] for c in cases])
    simulated = np.asarray([[[g['regional_density'] for g in case['model'][name]] for name in ARMS] for case in cases])
    contexts = np.asarray([[[g['antecedent_density'] for g in case['model'][name]] for name in ARMS] for case in cases])
    rates = np.asarray([[[g['class_rates_hz'] for g in case['model'][name]] for name in ARMS] for case in cases])
    focal = np.asarray([[[[np.mean(g['focal_per_unit'][case['observed_area'] == r]) for r in range(2)]
                           for g in case['model'][name]] for name in ARMS] for case in cases])
    rate_delta = abs(rates - rates[:, :1]).max(axis=(-2, -1))
    model_mae = abs(simulated - real[:, None, None])
    context_mae = abs(contexts - real_context[:, None, None])
    focal_mae = abs(focal - focus[:, None, None])
    out = {}
    for i, name in enumerate(ARMS):
        out[name] = dict(phase_mae=model_mae[:, i].mean(axis=(0, 1, 3)),
                         context_mae_by_phase=context_mae[:, i].mean(axis=(0, 1, 3)),
                         context_density_by_phase_and_area=contexts[:, i].mean(axis=(0, 1)),
                         recorded_focal_density=focus.mean(axis=0), simulated_focal_density=focal[:, i].mean(axis=(0, 1)),
                         focal_mae_by_area=focal_mae[:, i].mean(axis=(0, 1)),
                         matched_graph_count_by_phase=(rate_delta[:, i] <= 1. + 1e-10).sum(axis=(0, 1)),
                         maximum_abs_rate_shift_hz=rate_delta[:, i].max(axis=(0, 1)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path, provenance_path = run / 'manifest.json', run / 'execution_provenance.json'
    previous_path, resource_path = HETEROGENEITY / 'manifest.json', PARENT / 'manifest.json'
    manifest, provenance, previous, resource = map(read_json, (manifest_path, provenance_path, previous_path, resource_path))
    assert manifest['status'] == previous['status'] == resource['status'] == 'complete'
    assert tuple(manifest['variant_names']) == ARMS
    assert manifest['kinetics_multipliers'] == {k: TIME_SCALE[k] for k in ARMS[1:]}
    assert all(manifest[key] == value for key, value in provenance.items())
    source = Path(__file__).resolve()
    driver, model, waveform = [ROOT / 'analysis' / f'mechanistic_aftercurrenttiming_{suffix}.py'
                               for suffix in ('experiment', 'model', 'waveform')]
    assert sha(driver) == manifest['script_sha256'] and sha(model) == manifest['engine_sha256']
    assert sha(waveform) == manifest['waveform_sha256']
    inputs = {str(path): sha(path) for path in (manifest_path, provenance_path, previous_path, resource_path)}
    inputs.update(manifest['input_sha256'])
    for path, digest in inputs.items():
        verify_path(path, digest)

    cases, raw_inventory, replays = [], {}, []
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / name, checksum)
        case = read_json(path)
        if case['resource_replay'] is not None:
            replays.append(case['resource_replay'])
        result, inventory = audit_case(case, manifest, resource, previous, run, case['fold'] == 0)
        assert not raw_inventory.keys() & inventory.keys()
        raw_inventory.update(inventory)
        inputs.update({str(path): checksum, **{arm['raw_path']: arm['raw_sha256'] for arm in case['variants']}})
        cases.append(result)
        print(json.dumps(dict(status='aftercurrenttiming_case_pass', pair=result['pair'], fold=result['fold'])), flush=True)
    assert raw_inventory == manifest['raw_output_sha256']
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert len(replays) == manifest['verification_runs'] == 1 and replays[0]['identical_fields'] >= 130
    assert replays == [manifest['exact_resource_replay']]
    all_graphs = [g for case in cases for mode in ARMS for g in case['model'][mode]]
    new_graphs = [g for case in cases for mode in ARMS[1:] for g in case['model'][mode]]
    assert len(new_graphs) == manifest['network_runs'] == 64 and manifest['reused_network_runs'] == 32
    assert sum('synaptic_gate_decisions_replayed' in g for g in new_graphs) == 8
    output = dict(all_checks_passed=True, cases=cases, fits=16, paired_graphs=32, physical_runs=len(new_graphs),
                  reused_graph_arms=manifest['reused_network_runs'], exact_unit_waveform_replay=replays[0],
                  triggers_checked=sum(g['triggers_checked'] for g in new_graphs),
                  private_spikes_checked=sum(g['private_spikes_checked'] for g in all_graphs),
                  waveform_states_checked=sum(g['waveform_states_checked'] for g in new_graphs),
                  maximum_launch_error_pa=max(g['maximum_launch_error_pa'] for g in new_graphs),
                  maximum_waveform_trace_error_pa=max(g['maximum_waveform_trace_error_pa'] for g in new_graphs),
                  synaptic_gate_decisions_replayed=sum(g.get('synaptic_gate_decisions_replayed', 0) for g in new_graphs),
                  feature_names=FEATURES, phase_windows_s=PHASES,
                  representative_waveform={mode: cases[0]['model'][mode][0]['waveform'] for mode in ARMS},
                  timing=timing_summary(cases),
                  scope=('Independent exact discrete infinite-tail calculation and finite waveform cross-check. '
                         'Lobes match from 1.8 ms after an isolated trigger. Actual burst summation and any '
                         'subthreshold integration before 1.8 ms are allowed to differ.'),
                  input_sha256=inputs, source_sha256={str(p): sha(p) for p in (source, driver, model, waveform)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, default=finalize_values, indent=2, allow_nan=False) + '\n')
    temporary.replace(args.output)
    print(json.dumps({field: output[field] for field in ('all_checks_passed', 'physical_runs', 'triggers_checked',
                                                        'private_spikes_checked', 'waveform_states_checked',
                                                        'synaptic_gate_decisions_replayed')}), flush=True)


if __name__ == '__main__':
    main()
