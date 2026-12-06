"""Independent spike-derived synaptic filter and aftercurrent-bank replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_aftercurrentheterogeneity import event_and_timing, parent_record, recorded_focal
from audit_mechanistic_aftercurrentstategate import (
    ARCHIVED_BANK, EARLIER_BANK, GATED, compare_banks, current_observation, observed_selection_bins,
)
from audit_mechanistic_aftercurrenttiming import BASE, EARLIER, verify_recruitment, verify_waveform
from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, assert_equal_arrays, burst, edges, finalize_values, read_json, real_phase_density,
    sha, verify_path,
)
from audit_mechanistic_inputrecovery import drive_at_spikes
from audit_mechanistic_recoveryvoltage import CLOCK, RECOVERY_JUMP_NS
from audit_mechanistic_relayablation import GRAPH_FIXED, HEADER_FIXED, raw_id, real_antecedent_density
from audit_mechanistic_terminaldepression import event_data
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_aftercurrentlocalgate'
PARENT = RUN.with_name('mechanistic_aftercurrentstategate')
TIMING = RUN.with_name('mechanistic_aftercurrenttiming')
RESOURCE = RUN.with_name('mechanistic_resourcerecovery')
OUTPUT = ROOT / 'results/mechanistic_aftercurrentlocalgate_audit/final_audit.json'
LOCAL = 'aftercurrent_local_synaptic_gated'
ARMS = (BASE, GATED, LOCAL)
THRESHOLD_PA = 30.
SELECTION_WINDOWS = (*PHASES, (.05, .10))


def compare_recovery_events(raw, prefix, p, own, stop, targets, synaptic):
    """Cross-check the inherited voltage release gate against independently delayed spikes."""
    def get(field):
        return raw[prefix + field]

    hold = int(edges(p.dt_s, p.refractory_s))
    ends = own['step'] + hold
    released = ends <= stop
    threshold = float(get('recovery_input_threshold_pa'))
    active = synaptic >= threshold
    np.testing.assert_array_equal(ends[released], get('recovery_voltage_release_step'))
    np.testing.assert_array_equal(own['trial'][released], get('recovery_voltage_release_trial'))
    np.testing.assert_array_equal(own['unit'][released], get('recovery_voltage_release_unit'))
    np.testing.assert_array_equal(active[released], get('recovery_input_release_active'))
    np.testing.assert_allclose(synaptic[released], get('recovery_input_release_drive_pa'), rtol=0., atol=3e-10)
    trial0 = active & (own['trial'] == 0)
    impulse = np.zeros((stop + 1, len(targets)))
    impulse[own['step'][trial0], own['lookup'][own['unit'][trial0]]] = RECOVERY_JUMP_NS
    tau = float(get('recovery_voltage_decay_s'))
    positions = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    trajectory = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], impulse, axis=0)[positions]
    np.testing.assert_allclose(get('recovery_voltage_g_trace_ns'), trajectory, rtol=0., atol=6e-13)


def event_components(raw, prefix, p, events, own, targets):
    """Get F–B at observed E spike END separately from any logged selector or recovery report."""
    step, trial, unit, stop = events
    def get(field):
        return raw[prefix + field]

    reference_mv = float(get('recovery_input_reference_mv'))
    taus = tuple(float(get('recovery_input_' + f)) for f in ('fast_tau_s', 'background_tau_s'))
    mask = np.isin(unit, targets)
    components = drive_at_spikes(raw, prefix, p, step, trial, unit, mask, reference_mv, taus)
    assert len(components) == len(own['step'])
    net = components[:, 0] - components[:, 1]
    compare_recovery_events(raw, prefix, p, own, stop, targets, net)
    return net


def matched_event_index(own, trigger, stop):
    stride = stop + 1
    emitted = own['serial'] * stride + own['step']
    launched = trigger['serial'] * stride + trigger['step']
    order = np.argsort(emitted)
    index = np.searchsorted(emitted[order], launched)
    assert np.all(index < len(order))
    np.testing.assert_array_equal(emitted[order[index]], launched)
    return order[index]


def phase_split(triggers, area, p, selections):
    """Check numerators and denominators across disjoint phase/event windows."""
    bins = {label: observed_selection_bins(triggers, take, area, p) for label, take in selections.items()}
    populations = np.stack([value[:, 0] for value in bins.values()])
    assert np.all(populations == populations[0])
    return dict(triggers_by_area=populations[0], **{label: value[:, 1] for label, value in bins.items()})


def synthetic_trace(raw, prefix, p, events, targets):
    """The sampled candidate selector's reference is neither visual command nor instantaneous g."""
    step, trial, unit, stop = events
    choose = trial == 0
    weights_e, weights_i = (raw[prefix + 'network_active_weights_' + kind + '_ns']
                            for kind in ('exc', 'inh'))
    delay = np.rint(raw[prefix + 'network_channel_delays_s'] / p.dt_s).astype(int)
    sources = np.column_stack((step[choose], unit[choose])).astype(int)
    n = stop + 1
    drive = np.zeros((n, len(targets)), dtype=float)
    reference_mv = float(raw[prefix + 'recovery_input_reference_mv'])
    for tensor, syn_tau, mv in ((weights_e, p.exc_tau_s, p.exc_reversal_mv),
                               (weights_i, p.inh_tau_s, p.inh_reversal_mv)):
        impulse = np.zeros_like(drive)
        for channel, lag in enumerate(delay):
            support = (sources[:, 0] + lag < stop)
            at, source = sources[support].T
            np.add.at(impulse, at + lag, tensor[channel, targets][:, source].T)
        g_trace = lfilter([1.], [1., -np.exp(-p.dt_s / syn_tau)], impulse, axis=0)
        drive += g_trace * (mv - reference_mv)
    states = []
    for label in ('fast_tau_s', 'background_tau_s'):
        tau = float(raw[prefix + 'recovery_input_' + label])
        alpha = -np.expm1(-p.dt_s / tau)
        updated = lfilter([alpha], [1., alpha - 1.], drive[:-1], axis=0)
        states.append(np.vstack((np.zeros(len(targets)), updated)))
    return np.stack(states, axis=1)


def verify_sampled_recovery_state(raw, prefix, p, events, targets):
    """Check the physical states on both sides of the spike-producing step."""
    steps = np.rint((raw[prefix + 'trace_times_s'] - p.start_s) / p.dt_s).astype(int)
    trajectory = synthetic_trace(raw, prefix, p, events, targets)
    field = raw[prefix + 'recovery_input_trace_pa']
    np.testing.assert_allclose(trajectory[steps], field, rtol=0., atol=4e-9)
    return dict(sampled_synaptic_states_checked=int(field.size), sampled_synaptic_max_error_pa=float(
        np.max(abs(trajectory[steps] - field), initial=0.)))


def verify_local_selector(raw, reference, earlier, prefix, p, events, representative):
    def get(field):
        return raw[prefix + field]

    state = verify_recruitment(raw, reference, prefix, p, events, representative)
    triggering = state['trigger']
    own = state['own']
    drive = event_components(raw, prefix, p, events, own, state['targets'])
    index = matched_event_index(own, triggering, state['step_stop'])
    drive_at_trigger = drive[index]
    observed = get('aftercurrent_local_trigger_drive_pa')
    assert float(get('aftercurrent_local_threshold_pa')) == THRESHOLD_PA
    np.testing.assert_allclose(observed, drive_at_trigger, rtol=0., atol=3e-10)
    launch_earlier = drive_at_trigger >= THRESHOLD_PA
    selector = get('aftercurrent_state_uses_earlier')
    np.testing.assert_array_equal(selector, launch_earlier)
    # The prior visual state is a comparator on the same newly generated spikes, not the control's own path.
    area = get('network_area')
    visual = reference['input_profile_exc_drive'][triggering['step'] - 1, area[triggering['unit']]] >= .50
    bins = phase_split(triggering, area, p, dict(local_fast=launch_earlier, visual_on_same_events=visual,
                                                 both_same_events=launch_earlier & visual,
                                                 selector_disagreement=launch_earlier ^ visual))
    low, high = (verify_waveform(raw, reference, prefix, p, mode)
                 for raw, mode in ((reference, BASE), (earlier, EARLIER)))
    for field, key in (('taus_s', 'tau_s'), ('jump_scale', 'jump_scale'), ('outward_ratio', 'outward_ratio')):
        np.testing.assert_allclose(get(f'aftercurrent_state_earlier_{field}'), high[key], rtol=0., atol=2e-13)
    replay = compare_banks(raw, prefix, p, state, launch_earlier, state['baseline_launch_pa'], low, high,
                           ARCHIVED_BANK, EARLIER_BANK, 'aftercurrent_state_uses_earlier')
    membrane = current_observation(raw, prefix, p, replay.pop('trace_current_pa'))
    check_counts = dict(triggers_checked=len(launch_earlier), selected_earlier=int(launch_earlier.sum()),
                       private_spikes_checked=state['private_eligibility_checked'],
                       recovery_synaptic_input_values_checked=len(drive),
                       max_selector_error_pa=float(np.max(abs(observed - drive_at_trigger), initial=0.)))
    if representative:
        check_counts.update(verify_sampled_recovery_state(raw, prefix, p, events, state['targets']))
    return dict(bins=bins, **replay, **membrane, **check_counts)


def archive_oracles(case, manifest, parent, resource_manifest, timing_manifest, run):
    previous = parent_record(case, 'parent_visual_case', PARENT, parent)
    timing = parent_record(case, 'parent_timing_case', TIMING, timing_manifest)
    resource = parent_record(case, 'parent_resource_case', RESOURCE, resource_manifest)
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    baseline, visual, candidate = case['variants']
    assert (case['resource_path'], case['resource_sha256']) == raw_id(baseline)
    assert raw_id(baseline) == raw_id(next(arm for arm in resource['variants'] if arm['name'] == BASE))
    for branch in (baseline, visual):
        assert raw_id(branch) == raw_id(next(arm for arm in previous['variants'] if arm['name'] == branch['name']))
        assert branch['reused'] and branch['network_runs'] == 0
    earlier = next(branch for branch in timing['variants'] if branch['name'] == EARLIER)
    paths = {row['name']: verify_path(*raw_id(row)) for row in (*case['variants'], earlier)}
    assert resource_manifest['raw_output_sha256'][str(paths[BASE].relative_to(RESOURCE))] == baseline['raw_sha256']
    assert parent['raw_output_sha256'][str(paths[GATED].relative_to(PARENT))] == visual['raw_sha256']
    assert timing_manifest['raw_output_sha256'][str(paths[EARLIER].relative_to(TIMING))] == earlier['raw_sha256']
    output = str(paths[LOCAL].relative_to(run))
    assert not candidate['reused'] and candidate['network_runs'] == 2
    assert candidate['aftercurrent_local_threshold_pa'] == THRESHOLD_PA
    assert manifest['raw_output_sha256'][output] == candidate['raw_sha256']
    return paths, {output: candidate['raw_sha256']}


def audit_case(case, manifest, parent, resource_manifest, timing_manifest, run):
    paths, inventory = archive_oracles(case, manifest, parent, resource_manifest, timing_manifest, run)
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    for source, key in (('script', 'driver'), ('engine', 'engine'), ('resource', 'resource')):
        report = manifest[f'{source}_sha256'] if source != 'resource' else case['resource_sha256']
        assert case['provenance'][f'{key}_sha256'] == report
    assert case['provenance']['parent_visual_case_sha256'] == case['parent_visual_case_sha256']
    with (np.load(paths[BASE], allow_pickle=False) as base,
          np.load(paths[EARLIER], allow_pickle=False) as early,
          np.load(paths[GATED], allow_pickle=False) as visual,
          np.load(paths[LOCAL], allow_pickle=False) as candidate,
          np.load(fit_path, allow_pickle=False) as fit):
        assert str(candidate['source_sha256']) == manifest['script_sha256']
        assert str(candidate['engine_sha256']) == manifest['engine_sha256']
        assert str(candidate['parent_resource_archive_path']) == case['resource_path']
        assert str(candidate['parent_resource_archive_sha256']) == case['resource_sha256']
        assert float(candidate['aftercurrent_local_threshold_pa']) == THRESHOLD_PA
        p = Parameters(**json.loads(str(base['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == CLOCK
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        assert_equal_arrays(base, fit, ('area', 'readout_indices', 'sim_conditions', 'sim_groups', 'sim_weights'))
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        profiles = [key for key in base.files if key.startswith('input_profile_')]
        result = dict(pair=case['pair'], fold=case['fold'], observed_area=fit['area'], real_timing=real_phase_density(fit),
                      real_antecedent=real_antecedent_density(fit), real_focal_density=recorded_focal(fit), models={})
        for arm, raw in ((BASE, base), (GATED, visual), (LOCAL, candidate)):
            assert str(raw['variant_name']) == arm
            assert_equal_arrays(raw, base, (*HEADER_FIXED, *profiles))
            graphs = []
            for index in (0, 1):
                prefix = f'outer_graph{index}_'
                network = {key for key in base.files if key.startswith(prefix + 'network_')}
                assert network == {key for key in raw.files if key.startswith(prefix + 'network_')}
                assert_equal_arrays(raw, base, sorted(network) + [prefix + k for k in GRAPH_FIXED])
                assert int(raw[prefix + 'simulation_seed']) == int(fit['test_seeds'][index])
                assert int(raw[prefix + 'network_graph_seed']) == int(fit['test_graph_seeds'][index])
                events = event_data(raw, prefix, p, weights)
                summary = event_and_timing(raw, prefix, p, events, weights, result['observed_area'])
                if arm == LOCAL:
                    summary['gate_replay'] = verify_local_selector(raw, base, early, prefix, p, events,
                                                                   case['fold'] == 0 and index == 0)
                graphs.append(summary)
            result['models'][arm] = graphs
    return result, inventory


def all_phase_summary(cases):
    truth = np.asarray([c['real_timing'] for c in cases])
    antecedent = np.asarray([c['real_antecedent'] for c in cases])
    focal = np.asarray([[case['real_focal_density'][case['observed_area'] == idx].mean()
                        for idx in (0, 1)] for case in cases])
    rates_by_arm = {arm: np.asarray([[g['class_rates_hz'] for g in case['models'][arm]] for case in cases])
                    for arm in ARMS}
    result = {}
    for arm in ARMS:
        graphs = [case['models'][arm] for case in cases]
        outputs = np.asarray([[g['regional_density'] for g in case] for case in graphs])
        context = np.asarray([[g['antecedent_density'] for g in case] for case in graphs])
        focus = np.asarray([[[g['focal_per_unit'][case['observed_area'] == idx].mean() for idx in (0, 1)]
                              for g in groups] for case, groups in zip(cases, graphs, strict=True)])
        variation = abs(rates_by_arm[arm] - rates_by_arm[BASE]).max(axis=(-2, -1))
        result[arm] = dict(narrow_and_broad_phase_mae=abs(outputs - truth[:, None]).mean(axis=(0, 1, 3)),
                           antecedent_mae_by_phase=abs(context - antecedent[:, None]).mean(axis=(0, 1, 3)),
                           focal_mae_by_area=abs(focus - focal[:, None]).mean(axis=(0, 1)),
                           simulated_focal_density=focus.mean(axis=(0, 1)), measured_focal_density=focal.mean(axis=0),
                           max_model_rate_shift_hz=variation.max(axis=(0, 1)),
                           rate_matched_count=(variation <= 1. + 1e-10).sum(axis=(0, 1)))
    graphs = [g['gate_replay']['bins'] for case in cases for g in case['models'][LOCAL]]
    counts = {field: np.sum([row[field] for row in graphs], axis=0) for field in graphs[0]}
    support = counts['triggers_by_area']
    result['local_comparisons'] = dict(counts=counts, fractions={
        key: np.divide(value, support, out=np.zeros_like(value, dtype=float), where=support > 0)
        for key, value in counts.items() if key != 'triggers_by_area'})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    run_path, provenance_path = run / 'manifest.json', run / 'execution_provenance.json'
    parent_path, resource_path, timing_path = [location / 'manifest.json' for location in (PARENT, RESOURCE, TIMING)]
    manifest, provenance, parent, resource, timing = map(read_json, (run_path, provenance_path, parent_path,
                                                                   resource_path, timing_path))
    assert all(item['status'] == 'complete' for item in (manifest, parent, resource, timing))
    assert tuple(manifest['variant_names']) == ARMS and all(manifest[k] == v for k, v in provenance.items())
    assert manifest['local_threshold_pa'] == THRESHOLD_PA
    source = Path(__file__).resolve()
    driver = ROOT / 'analysis/mechanistic_aftercurrentlocalgate_experiment.py'
    engine = ROOT / 'analysis/mechanistic_aftercurrentlocalgate_model.py'
    state_source = ROOT / 'analysis/mechanistic_aftercurrentlocalgate_state.py'
    waveform = ROOT / 'analysis/mechanistic_aftercurrenttiming_waveform.py'
    assert sha(driver) == manifest['script_sha256'] and sha(engine) == manifest['engine_sha256']
    assert sha(state_source) == manifest['state_sha256'] and sha(waveform) == manifest['waveform_sha256']
    inputs = {str(p): sha(p) for p in (run_path, provenance_path, parent_path, resource_path, timing_path)}
    inputs.update(manifest['input_sha256'])
    for path, digest in inputs.items():
        verify_path(path, digest)
    cases, inventory, replays = [], {}, []
    for name, digest in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / name, digest)
        case = read_json(path)
        if case['resource_replay'] is not None:
            replays.append(case['resource_replay'])
        row, products = audit_case(case, manifest, parent, resource, timing, run)
        assert not inventory.keys() & products.keys()
        inventory.update(products)
        inputs.update({str(path): digest, **{arm['raw_path']: arm['raw_sha256'] for arm in case['variants']}})
        cases.append(row)
        print(json.dumps(dict(status='aftercurrentlocalgate_case_pass', pair=row['pair'], fold=row['fold'])), flush=True)
    assert len(cases) == len({(case['pair'], case['fold']) for case in cases}) == 16
    assert inventory == manifest['raw_output_sha256']
    assert len(replays) == 1 and replays == [manifest['exact_resource_replay']]
    assert manifest['verification_runs'] == 2 and (replays[0]['disabled']['identical_fields'],
                                                   replays[0]['always_earlier']['identical_fields']) == (138, 141)
    graphs = [g['gate_replay'] for row in cases for g in row['models'][LOCAL]]
    assert len(graphs) == manifest['network_runs'] == 32 and manifest['reused_network_runs'] == 64
    bin_stats = all_phase_summary(cases)
    assert sum('sampled_synaptic_states_checked' in g for g in graphs) == 4
    totals = {key: sum(g.get(key, 0) for g in graphs) for key in ('triggers_checked', 'selected_earlier',
        'private_spikes_checked', 'recovery_synaptic_input_values_checked', 'waveform_states_checked',
        'delivered_current_samples', 'sampled_synaptic_states_checked')}
    errors = {key: max(g.get(key, 0.) for g in graphs) for key in ('max_selector_error_pa',
        'maximum_waveform_error_pa', 'maximum_total_current_error_pa', 'sampled_synaptic_max_error_pa')}
    output = dict(all_checks_passed=True, fits=16, paired_graphs=len(graphs), physical_runs=len(graphs),
                  reused_graph_arms=manifest['reused_network_runs'], timing_and_selection=bin_stats, cases=cases,
                  verification_runs=manifest['verification_runs'], exact_resource_replay=replays[0],
                  phase_windows_s=PHASES, selector_windows_s=SELECTION_WINDOWS, feature_names=FEATURES,
                  **totals, **errors, input_sha256=inputs,
                  source_sha256={str(path): sha(path) for path in (source, driver, engine, state_source, waveform)},
                  scope=('Exact unchanged topology/input/controls. Delayed conductance filters reconstructed from '
                         'every observed E spike, including terminal triggers, and tested on conditional gate, '
                         'shared stock, both aftercurrent banks and injected current. Visual overlap is evaluated '
                         'on the same candidate spike history rather than compared across differently generated trials.'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, default=finalize_values, allow_nan=False, indent=2) + '\n')
    temporary.replace(args.output)
    print(json.dumps(dict(all_checks_passed=True, physical_runs=len(graphs), **totals)), flush=True)


if __name__ == '__main__':
    main()
