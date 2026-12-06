"""Audit native spike clocks, omission pairs and visual-state aftercurrent selection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_aftercurrentstategate import ARCHIVED_BANK, EARLIER_BANK, GATED, THRESHOLD, compare_banks
from audit_mechanistic_aftercurrenttiming import BASE, EARLIER, verify_recruitment, verify_waveform
from audit_mechanistic_clockrefine import ROOT, finalize_values, read_json, sha, verify_path
from audit_mechanistic_terminalpulse import (
    COMPARISONS, FINAL_S, NOISE_FIELDS, SCHEDULES, WIDTH_S, exact_spike_prefix, expected_selection, graph_arrays,
    native_response, paired_scores, reconstitute_delivery, spike_data, ticks, verify_declared_input,
    verify_prefixes,
)
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_aftercurrentstatepulse'
PARENT = RUN.with_name('mechanistic_terminalpulse')
SINGLE = RUN.with_name('mechanistic_aftercurrentstategate')
OUTPUT = ROOT / 'results/mechanistic_aftercurrentstatepulse_audit/final_audit.json'
ARMS = (BASE, EARLIER, GATED)


class CandidateArchive:
    """Provide the ordinary graph-field API while retaining a compact pulse payload."""

    def __init__(self, raw, resource, prefix):
        self.raw = raw
        self.reference = resource
        self.prefix = prefix

    def __getitem__(self, name):
        if name in self.raw:
            return self.raw[name]
        if name in ('n_trials', 'delivered_conductance_ns') or name.startswith(('spike_', 'aftercurrent_state_')):
            raise KeyError(name)
        return self.reference[self.prefix + name]


def independent_drive(timing, reference, p):
    """Integrate source rise and excitation resource; no simulation-implementation selector calls."""
    mechanism = json.loads(str(reference['mechanism_json']))
    steps = int(ticks(p.end_s, p))
    command = np.zeros((steps + 1, 2))
    for area, pulses in enumerate(timing):
        for on, duration in pulses:
            first, stop = ticks((on, on + duration), p)
            command[first:stop, area] = 1.
    motion = np.zeros_like(command)
    midpoint = np.zeros_like(command)
    for area, tau in enumerate(reference['rise_tau_s']):
        visual = command[:, area]
        if tau == 0.:
            motion[:, area] = visual
            midpoint[:, area] = visual
            continue
        endpoint = lfilter([-np.expm1(-p.dt_s / tau)], [1., -np.exp(-p.dt_s / tau)], visual[:-1])
        motion[1:, area] = endpoint
        midpoint[:, area] = visual + (motion[:, area] - visual) * np.exp(-.5 * p.dt_s / tau)
    resource = np.ones_like(command)
    multiplier = 1. + float(mechanism['exc_u']) * midpoint
    equilibrium = 1. / multiplier
    decay = np.exp(-p.dt_s * multiplier / float(mechanism['exc_tau_s']))
    for row in range(steps):
        resource[row + 1] = equilibrium[row] + (resource[row] - equilibrium[row]) * decay[row]
    return resource * motion


def selector_intervals(drive, p):
    active = drive[:-1] >= THRESHOLD
    gate = []
    for area in range(2):
        transitions = np.diff(active[:, area].astype(int), prepend=0, append=0)
        start, stop = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
        gate.append(1000. * (p.start_s + np.column_stack((start, stop)) * p.dt_s))
    return gate


def final_input_available(drive, arrivals, p):
    counts, values = [], []
    for region, arrival in enumerate(arrivals):
        start, stop = ticks((FINAL_S + arrival, FINAL_S + arrival + .12), p)
        window = drive[start:stop, region]
        counts.append(int((window >= THRESHOLD).sum()))
        values.append(float(window.max()))
    return dict(high_steps=counts, maximum_state=values)


def base_parameters(archive, early, prefix, p):
    original = verify_waveform(archive, archive, prefix, p, BASE)
    earlier = verify_waveform(early, archive, prefix, p, EARLIER)
    return original, earlier


def pulse_private_noise(payload, spike, p):
    """Replay the OU generator under the new selected 96-trial shape rather than a slice."""
    n_trials = int(payload['n_trials'])
    n_observed = len(payload['network_readout_indices'])
    n_units = len(payload['network_area'])
    n_steps = int(ticks(p.end_s, p))
    seed = int(payload['simulation_seed'])
    a = np.exp(-p.dt_s / p.noise_tau_s)
    coarse = np.exp(-2. * p.dt_s / p.noise_tau_s)
    innovation = np.sqrt(1. - coarse**2)
    middle = a / (1. + a**2)
    middle_sd = np.sqrt((1. - a**2) / (1. + a**2))
    generator = np.random.default_rng(seed)
    bridge = np.random.default_rng(seed + 86000001)
    endpoint0 = generator.standard_normal((n_trials, n_observed))
    generator.standard_normal(n_trials)
    step = spike['step']
    stage = (step - 1) // 2
    noise = np.empty(len(step))
    coarse_samples = payload['clockrefine_noise_end_step']
    observed_trace = payload['clockrefine_noise_end_private'][:, :n_observed]
    for start in range(0, n_steps // 2, 128):
        stop = min(start + 128, n_steps // 2)
        draws = stop - start
        raw = generator.standard_normal((draws, n_trials * (n_observed + 1)))[:, :n_trials * n_observed]
        innovation_coarse = raw.reshape(draws, n_trials, n_observed)
        raw_bridge = bridge.standard_normal((draws, n_trials * (n_units + 5)))[:, :n_trials * n_observed]
        innovation_middle = raw_bridge.reshape(draws, n_trials, n_observed)
        endpoint, _ = lfilter([innovation], [1., -coarse], innovation_coarse, axis=0, zi=(coarse * endpoint0)[None])
        occupied = slice(*np.searchsorted(stage, (start, stop)))
        local = stage[occupied] - start
        tr, un = spike['trial'][occupied], spike['unit'][occupied]
        previous = np.concatenate((endpoint0[None], endpoint[:-1]))[local, tr, un]
        following = endpoint[local, tr, un]
        noise[occupied] = np.where(step[occupied] % 2, middle * (previous + following)
                                   + middle_sd * innovation_middle[local, tr, un], following)
        samples = (start < coarse_samples // 2) & (coarse_samples // 2 <= stop)
        np.testing.assert_allclose(endpoint[coarse_samples[samples] // 2 - start - 1, 0],
                                   observed_trace[samples], rtol=0., atol=2e-12)
        endpoint0 = endpoint[-1].copy()
    complete = noise >= .9
    for field in ('step', 'trial', 'unit'):
        np.testing.assert_array_equal(spike[field][complete], payload[f'marginalburst_{field}'])
    np.testing.assert_allclose(noise[complete], payload['marginalburst_drive'], rtol=0., atol=2e-12)
    return len(noise)


def check_trigger_choices(payload, original, drive, waveforms, area, p, events, mode, physics, noise):
    """At START of each emitted spike, independently recompute both logical and physical gates."""
    reference, earlier = waveforms
    recruitment = verify_recruitment(payload, original, '', p, events, False)
    trigger = recruitment['trigger']
    start = trigger['step'] - 1
    region = area[trigger['unit']]
    signal = drive[start, region]
    threshold = THRESHOLD if mode == GATED else -np.inf
    choose_earlier = signal >= threshold
    assert float(payload['aftercurrent_state_threshold']) == threshold
    np.testing.assert_allclose(payload['aftercurrent_state_exc_drive'], drive, atol=2e-12, rtol=0.)
    np.testing.assert_allclose(payload['aftercurrent_state_trigger_exc_drive'], signal, atol=2e-12, rtol=0.)
    np.testing.assert_array_equal(payload['aftercurrent_state_uses_earlier'], choose_earlier)
    for packed, key in (('taus_s', 'tau_s'), ('jump_scale', 'jump_scale'), ('outward_ratio', 'outward_ratio')):
        np.testing.assert_allclose(payload[f'aftercurrent_state_earlier_{packed}'], earlier[key], rtol=0., atol=2e-13)
    assert float(payload['marginalburst_outward_jump_ratio']) == reference['outward_ratio']
    launch = recruitment['baseline_launch_pa']
    expected = launch * np.where(choose_earlier, earlier['jump_scale'], reference['jump_scale'])
    measured = payload['marginalburst_jump_pa']
    np.testing.assert_allclose(measured, expected, atol=9e-10, rtol=0.)
    final = int(ticks(FINAL_S, p))
    stop = int(ticks(FINAL_S + .12, p))
    final_window = (final <= trigger['step']) & (trigger['step'] < stop)
    by_area = np.bincount(region[final_window], minlength=2)
    selected = np.bincount(region[final_window & choose_earlier], minlength=2)
    result = dict(triggers_checked=len(measured), start_end_selector_mismatches=int(np.count_nonzero(
                       choose_earlier != (drive[trigger['step'], region] >= threshold))),
                  gated_trigger_count=int(choose_earlier.sum()), maximum_launch_error_pa=float(np.max(
                      abs(measured - expected), initial=0.)),
                  private_spikes_checked=pulse_private_noise(payload, recruitment['own'], p) if noise else 0,
                  selected_in_last_window_by_area=selected, total_triggers_in_last_window_by_area=by_area)
    if physics:
        bank = compare_banks(payload, '', p, recruitment, choose_earlier, launch, reference, earlier,
                             ARCHIVED_BANK, EARLIER_BANK, 'aftercurrent_state_uses_earlier')
        bank.pop('trace_current_pa')
        result.update(bank)
    return result


def score_spikes(spike, n_trials, area, arrivals, readout, p):
    values = native_response(spike, n_trials, area, arrivals, readout, p)
    command = native_response(spike, n_trials, area, (0., 0.), readout, p, whole_sequence=True)
    return dict(**values, command_response_per_unit=command['response_per_unit'],
                command_anchor_response_per_unit=focus_anchor_counts(spike, n_trials, area, readout, p))


def focus_anchor_counts(spike, n_trials, area, readout, p):
    step, tr, unit = (spike[f'spike_{field}'].astype(np.int64) for field in ('step', 'trial', 'unit'))
    keep = np.isin(unit, readout)
    step, tr, unit = step[keep], tr[keep], unit[keep]
    cells = tr * len(area) + unit
    order = np.lexsort((step, cells))
    step, unit, cells = step[order], unit[order], cells[order]
    gap = np.diff(step)
    same = np.diff(cells) == 0
    lo, hi, last = ticks((FINAL_S + .05, FINAL_S + .10, FINAL_S + .12), p)
    center = (lo <= step) & (step < hi)
    interval = same & center[:-1] & (step[1:] < last)
    broad = interval & (gap >= round(.002 / p.dt_s)) & (gap < round(.004 / p.dt_s))
    narrow = broad & (gap < round(.0022 / p.dt_s))
    chained = narrow[1:] & same[:-1] & (gap[:-1] < round(.012 / p.dt_s))
    counts = np.zeros((2, 4))
    for region in range(2):
        def n(mask, chosen_units):
            return np.count_nonzero(mask & (area[chosen_units] == region))

        counts[region] = (n(center, unit), n(narrow, unit[:-1]), n(broad, unit[:-1]), n(chained, unit[1:-1]))
        counts[region] /= n_trials * np.count_nonzero(area[readout] == region)
    return counts


def verify_task_ancestry(task, parent, single):
    source = verify_path(task['source_case_path'], task['source_case_sha256'])
    pulse = verify_path(task['parent_pulse_case_path'], task['parent_pulse_case_sha256'])
    assert source.parent == SINGLE and single['case_files_sha256'][source.name] == task['source_case_sha256']
    assert pulse.parent == PARENT and parent['case_files_sha256'][pulse.name] == task['parent_pulse_case_sha256']
    s, q = read_json(source), read_json(pulse)
    assert (s['pair'], s['fold']) == (task['pair'], task['fold'])
    assert (q['pair'], q['fold'], q['graph'], q['arm']) == (task['pair'], task['fold'], task['graph'], BASE)
    archive = next(arm for arm in s['variants'] if arm['name'] == task['arm'])
    assert task['parent_arm_path'] == archive['raw_path'] and task['parent_arm_sha256'] == archive['raw_sha256']
    for field in ('path', 'sha256'):
        assert task[f'parent_resource_{field}'] == s[f'resource_{field}'] == q[f'parent_resource_{field}']
    for field in ('original_simulation_seed', 'trial_rows', 'n_trials', 'arrivals_s'):
        assert task[field] == q[field]
    verify_path(task['parent_arm_path'], task['parent_arm_sha256'])
    return s, q


def audit_graph(tasks, manifests, run, inventory, inherited):
    assert {task['arm'] for task in tasks} == set(ARMS) and len(tasks) == len(ARMS)
    base = next(task for task in tasks if task['arm'] == BASE)
    pair, graph = base['pair'], base['graph']
    prefix = f'outer_graph{graph}_'
    single_case, parent_case = verify_task_ancestry(base, *manifests)
    reference_path = verify_path(base['parent_resource_path'], base['parent_resource_sha256'])
    earlier_arm = next(arm for arm in single_case['variants'] if arm['name'] == EARLIER)
    earlier_path = verify_path(earlier_arm['raw_path'], earlier_arm['raw_sha256'])
    runs = {row['name']: row for row in parent_case['runs']}
    all_events, all_scores, noise = {}, {}, {}
    with (np.load(reference_path, allow_pickle=False) as archive,
          np.load(earlier_path, allow_pickle=False) as archived_fast):
        p = Parameters(**json.loads(str(archive['parameters_json'])))
        assert (p.start_s, p.end_s, p.dt_s, p.refractory_s) == (-1.25, .5, .0001, .0018)
        network = graph_arrays(archive, prefix)
        area, readout = [network[key] for key in ('area', 'readout_indices')]
        source_gains = archive[prefix + 'condition_gains']
        selected = expected_selection(archive)
        n_trials = len(selected)
        assert n_trials == 96
        expected_gain = source_gains[selected]
        arrivals = archive['arrival_s']
        waveforms = base_parameters(archive, archived_fast, prefix, p)
        drive_by_schedule = {name: independent_drive(row['pulses_by_area'], archive, p) for name, row in runs.items()}
        for task in tasks:
            name = task['arm']
            assert task['pair'] == pair and task['graph'] == graph and task['fold'] == 0
            assert task['mode'] == {BASE: None, EARLIER: 'always', GATED: 'visual_state'}[name]
            assert json.loads(task['parameters_json']) == vars(p) and task['trial_rows'] == selected
            assert task['original_simulation_seed'] == int(archive[prefix + 'simulation_seed'])
            assert task['graph_seed'] == int(network['graph_seed'])
            np.testing.assert_array_equal(task['arrivals_s'], arrivals)
            check_single, check_pulse = verify_task_ancestry(task, *manifests)
            assert single_case == check_single and parent_case == check_pulse
            assert len(task['runs']) == len(runs) and {row['name'] for row in task['runs']} == set(runs)
            scores, events = {}, {}
            for row in task['runs']:
                schedule = row['name']
                original = runs[schedule]
                for key in ('commands_s', 'pulses_by_area', 'expected_anchor_steps'):
                    assert row[key] == original[key]
                intended = verify_declared_input(row['pulses_by_area'], schedule, arrivals, p)
                np.testing.assert_array_equal(row['expected_anchor_steps'], intended[..., 0])
                raw = verify_path(row['raw_path'], row['raw_sha256'])
                assert row['reused'] == (name == BASE)
                if name == BASE:
                    assert (row['raw_path'], row['raw_sha256']) == (original['raw_path'], original['raw_sha256'])
                    assert str(raw) not in inherited
                    inherited[str(raw)] = row['raw_sha256']
                else:
                    identity = str(raw.relative_to(run))
                    assert identity not in inventory
                    inventory[identity] = row['raw_sha256']
                with np.load(raw, allow_pickle=False) as data:
                    assert int(data['n_trials']) == n_trials
                    assert int(data['simulation_seed']) == task['original_simulation_seed']
                    np.testing.assert_array_equal(data['condition_gains'], expected_gain)
                    for field in NOISE_FIELDS:
                        digest = sha256(data[field].tobytes()).hexdigest()
                        assert digest == noise.setdefault(field, digest)
                    spike = spike_data(data, p, n_trials, len(area))
                    events[schedule] = spike
                    score = score_spikes(spike, n_trials, area, arrivals, readout, p)
                    delivery = reconstitute_delivery(data, spike, network, p, n_trials, BASE, None, arrivals,
                                                     dense=schedule == 'short_two_prior_final')
                    score.update(ordinary_delivery=delivery)
                    if name != BASE:
                        packed = CandidateArchive(data, archive, prefix)
                        tuples = tuple(spike['spike_' + field].astype(np.int64) for field in ('step', 'trial', 'unit'))
                        tuples += (int(ticks(p.end_s, p)),)
                        original_payload = CandidateArchive({}, archive, prefix)
                        score['selector'] = check_trigger_choices(packed, original_payload, drive_by_schedule[schedule], waveforms,
                            area, p, tuples, name, physics=schedule in ('final', 'short_two_prior_final'),
                            noise=graph == 0 and schedule == 'short_two_prior_final')
                    scores[schedule] = score
            all_events[name], all_scores[name] = events, scores
    verified = verify_prefixes(all_events, arrivals, p)
    assert verified['final_addition_comparisons_with_spike_changes'] == len(COMPARISONS) * len(ARMS)
    for schedule in runs:
        # Same-arm physics before the first opportunity to choose an earlier event.
        support = np.flatnonzero((drive_by_schedule[schedule][:-1] >= THRESHOLD).any(axis=1))
        first = int(support[0] + 1) if support.size else int(ticks(p.end_s, p))
        exact_spike_prefix(all_events[GATED][schedule], all_events[BASE][schedule], first)
    effects = paired_scores(all_scores)
    for name in ARMS:
        for target, omission in COMPARISONS.items():
            effect = all_scores[name][target]['command_anchor_response_per_unit']
            missed = all_scores[name][omission]['command_anchor_response_per_unit']
            effects[name][target]['command_anchor_effect'] = effect - missed
    return dict(pair=pair, fold=0, graph=graph, schedules=all_scores, effects=effects,
                gate_times_ms={key: selector_intervals(drive, p) for key, drive in drive_by_schedule.items()},
                final_arrival_state={key: final_input_available(drive, arrivals, p)
                                     for key, drive in drive_by_schedule.items()},
                noise_trace_sha256=noise, **verified)


def population_summary(graphs):
    effects, windows = {}, {}
    for arm in ARMS:
        effects[arm] = {}
        for target in COMPARISONS:
            fields = graphs[0]['effects'][arm][target]
            effects[arm][target] = {key: np.mean([row['effects'][arm][target][key] for row in graphs], axis=0)
                                    for key in fields}
    for schedule in SCHEDULES:
        records = [g['schedules'][GATED][schedule]['selector'] for g in graphs]
        selected = np.sum([v['selected_in_last_window_by_area'] for v in records], axis=0)
        total = np.sum([v['total_triggers_in_last_window_by_area'] for v in records], axis=0)
        windows[schedule] = dict(earlier_count=selected, total_triggers=total, earlier_fraction=selected / total)
    return dict(pulse_omission_contrasts=effects, final_command_window_trigger_selection=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path, provenance_path = run / 'manifest.json', run / 'execution_provenance.json'
    parent_path, single_path = PARENT / 'manifest.json', SINGLE / 'manifest.json'
    manifest, provenance, parent, single = map(read_json, (manifest_path, provenance_path, parent_path, single_path))
    assert manifest['status'] == parent['status'] == single['status'] == 'complete'
    assert tuple(manifest['variant_names']) == ARMS and all(manifest[k] == v for k, v in provenance.items())
    assert (manifest['width_s'], manifest['final_s']) == (WIDTH_S, FINAL_S)
    assert set(manifest['schedules_s']) == set(SCHEDULES)
    for name, schedule in SCHEDULES.items():
        np.testing.assert_allclose(manifest['schedules_s'][name], schedule, rtol=0., atol=1e-13)
    assert manifest['windows_relative_final_s'] == [[0., .12], [0., .06], [.06, .12]]
    source = Path(__file__).resolve()
    driver = ROOT / 'analysis/mechanistic_aftercurrentstatepulse_experiment.py'
    assert sha(driver) == manifest['driver_sha256']
    inputs = {str(path): sha(path) for path in (manifest_path, provenance_path, parent_path, single_path)}
    inputs.update(manifest['input_sha256'])
    for path, checksum in inputs.items():
        verify_path(path, checksum)
    task_groups = {}
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / name, checksum)
        task = read_json(path)
        assert task['driver_sha256'] == manifest['driver_sha256']
        task_groups.setdefault((task['pair'], task['graph']), []).append(task)
        inputs[str(path)] = checksum
    assert len(task_groups) == manifest['paired_graphs'] == 8
    pairs = sorted({pair for pair, _ in task_groups})
    assert set(task_groups) == {(pair, graph) for pair in pairs for graph in (0, 1)}
    reports, inventory, inherited = [], {}, {}
    for key, tasks in sorted(task_groups.items()):
        reports.append(audit_graph(tasks, (parent, single), run, inventory, inherited))
        print(json.dumps(dict(status='aftercurrentstatepulse_graph_pass', pair=key[0], graph=key[1])), flush=True)
    assert inventory == manifest['raw_output_sha256'] and inherited == manifest['inherited_raw_sha256']
    assert len(inventory) == manifest['network_runs'] == 160 and len(inherited) == manifest['reused_network_runs'] == 80
    assert len(inventory) + len(inherited) == manifest['exposed_profiles'] == 240
    assert manifest['paired_trials'] == 96 and manifest['verification_runs'] == 1
    assert manifest['state_threshold'] == THRESHOLD
    replay = manifest['exact_resource_replay']
    first_base = next(task for task in task_groups[replay['pair'], replay['graph']] if task['arm'] == BASE)
    assert first_base['resource_replay'] == replay and replay['schedule'] == 'short_two_prior_final'
    reference_raw = next(row['raw_path'] for row in first_base['runs'] if row['name'] == replay['schedule'])
    with np.load(reference_raw, allow_pickle=False) as reference:
        assert replay['identical_fields'] == len(reference.files)
    assert sum(task['resource_replay'] is not None for tasks in task_groups.values() for task in tasks) == 1
    for path, digest in inherited.items():
        assert parent['raw_output_sha256'][str(Path(path).relative_to(PARENT))] == digest
    checked = [v['selector'] for row in reports for arm in ARMS[1:] for v in row['schedules'][arm].values()]
    max_launch = max(v['maximum_launch_error_pa'] for v in checked)
    output = dict(all_checks_passed=True, graph_count=8, pair_count=len(pairs),
                  network_runs=len(inventory), reused_network_runs=len(inherited), evaluated_profiles=240,
                  paired_trials=manifest['paired_trials'], prefix_spikes_checked=sum(r['prefix_spikes_checked'] for r in reports),
                  final_comparisons_checked=len(reports) * len(ARMS) * len(COMPARISONS),
                  waveform_triggers_checked=sum(x['triggers_checked'] for x in checked),
                  private_spikes_checked=sum(x['private_spikes_checked'] for x in checked),
                  waveform_states_checked=sum(x.get('waveform_states_checked', 0) for x in checked),
                  registered_start_end_selector_mismatches=sum(x['start_end_selector_mismatches'] for x in checked),
                  maximum_launch_error_pa=max_launch,
                  representative_gate_disabled_replay=manifest['exact_resource_replay'],
                  summary=population_summary(reports), by_pair={pair: population_summary([
                      graph for graph in reports if graph['pair'] == pair]) for pair in pairs},
                  graphs=reports, windows_relative_final_s=[*manifest['windows_relative_final_s'], [-FINAL_S, .12]],
                  score_names=['spike', 'gap_2_to_2_2_ms', 'gap_2_to_4_ms', 'gap_2_to_2_2_ms_after_sub12_ms'],
                  input_sha256=inputs | inherited | {str(run / name): checksum for name, checksum in inventory.items()},
                  source_sha256={str(path): sha(path) for path in (source, driver)},
                  scope=('No measured multi-pulse response. Paired source controls, causal spike prefixes, native raw scoring, '
                         'independent visual START-state, common post-spike resource and overlapping waveform banks.'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(args.output)
    print(json.dumps({field: output[field] for field in ('all_checks_passed', 'network_runs', 'waveform_triggers_checked',
                                                        'prefix_spikes_checked', 'waveform_states_checked')}), flush=True)


if __name__ == '__main__':
    main()
