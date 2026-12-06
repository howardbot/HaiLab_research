"""Test cell-local aftercurrent gating on the delivered matched pulse schedules."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_aftercurrentlocalgate_experiment as local
import mechanistic_aftercurrentstatepulse_experiment as parent
from mechanistic_aftercurrentlocalgate_state import THRESHOLD_PA
from mechanistic_clockrefine_experiment import ROOT, assert_hash, atomic_savez, digest, load_graph, save_json
from mechanistic_recoveryvoltage_experiment import load_and_validate
from mechanistic_relayablation_experiment import verified


OUT = parent.OUT.with_name('mechanistic_aftercurrentlocalpulse')
BASE, VISUAL, LOCAL = ARMS = local.ARMS
pulse = parent.pulse
SPIKE_FIELDS = ('spike_step', 'spike_trial', 'spike_unit', 'spike_pre_reset_mv')
TRIGGER_FIELDS = ('marginalburst_step', 'marginalburst_trial', 'marginalburst_unit', 'marginalburst_drive',
                  'marginalburst_gap_steps', 'marginalburst_jump_pa', 'aftercurrent_resource_before',
                  'aftercurrent_local_trigger_drive_pa', 'aftercurrent_state_uses_earlier')
LOCAL_FIELDS = ('aftercurrent_local_threshold_pa', 'aftercurrent_local_trigger_drive_pa',
                'recovery_input_release_drive_pa', 'recovery_input_release_active',
                'recovery_voltage_release_step', 'recovery_voltage_release_trial', 'recovery_voltage_release_unit',
                'recovery_input_trace_pa', 'recovery_input_reference_mv', 'recovery_input_fast_tau_s',
                'recovery_input_background_tau_s', 'recovery_input_threshold_pa', 'recovery_voltage_units',
                'clockrefine_noise_end_global', 'clockrefine_noise_end_regional')


def prepare():
    inputs = {}
    manifest = parent.validated_experiment(parent.OUT, inputs)
    schedules = {name: list(times) for name, times in pulse.schedules().items()}
    assert manifest['paired_graphs'] == 8 and manifest['paired_trials'] == 96
    assert manifest['schedules_s'] == schedules
    grouped = {}
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        if not any(name.endswith(f'_{arm}_case.json') for arm in (BASE, VISUAL)):
            continue
        path = verified(parent.OUT / name, checksum, inputs)
        case = json.loads(path.read_text())
        assert case['fold'] == 0 and case['n_trials'] == 96
        assert case['driver_sha256'] == manifest['driver_sha256']
        assert {row['name']: row['commands_s'] for row in case['runs']} == schedules
        for stem in ('source_case', 'parent_pulse_case', 'parent_arm', 'parent_resource'):
            verified(case[stem + '_path'], case[stem + '_sha256'], inputs)
        for row in case['runs']:
            raw = verified(row['raw_path'], row['raw_sha256'], inputs)
            if case['arm'] == BASE:
                assert row['reused'] and manifest['inherited_raw_sha256'][str(raw)] == row['raw_sha256']
            else:
                assert not row['reused']
                assert manifest['raw_output_sha256'][str(raw.relative_to(parent.OUT))] == row['raw_sha256']
        group = grouped.setdefault((case['pair'], case['graph']), {})
        assert case['arm'] not in group
        group[case['arm']] = (case, str(path), checksum)
    assert len(grouped) == 8 and len({pair for pair, _ in grouped}) == 4
    rows = []
    for references in grouped.values():
        assert set(references) == {BASE, VISUAL}
        base, visual = (references[arm][0] for arm in (BASE, VISUAL))
        common = set(base) - {'arm', 'mode', 'parent_arm_path', 'parent_arm_sha256', 'runs', 'resource_replay'}
        assert all(base[key] == visual[key] for key in common)
        for old, archived in zip(base['runs'], visual['runs'], strict=True):
            assert all(old[key] == archived[key] for key in ('name', 'commands_s', 'pulses_by_area', 'expected_anchor_steps'))
        case = json.loads(Path(base['source_case_path']).read_text())
        assert case['pair'] == base['pair'] and case['fold'] == base['fold']
        for stem in ('source', 'resource', 'parent_fit'):
            verified(case[stem + '_path'], case[stem + '_sha256'], inputs)
        assert case['resource_path'] == base['parent_resource_path']
        assert case['resource_sha256'] == base['parent_resource_sha256']
        rows.append((case, references))
    for name, expected in manifest['input_sha256'].items():
        if Path(name).suffix == '.py':
            verified(name, expected, inputs)
    for path in (__file__, local.__file__, local.engine.__file__, local.state.__file__, local.waveform.__file__,
                 parent.__file__, pulse.__file__):
        verified(path, None, inputs)
    return rows, inputs


def prefix_checks(runs, raw, fields):
    """All events stamped END k precede a changed input beginning at START k."""
    checks = []
    for index, target in enumerate(runs):
        for omission in runs[:index]:
            starts = [set(left) ^ set(right) for left, right in
                      zip(target['expected_anchor_steps'], omission['expected_anchor_steps'], strict=True)]
            cutoff = min(set.union(*starts))
            reference = raw[omission['name']]
            branch = raw[target['name']]
            counts = {}
            for step_key, compare in fields:
                chosen = branch[step_key] <= cutoff
                control = reference[step_key] <= cutoff
                for key in compare:
                    np.testing.assert_array_equal(branch[key][chosen], reference[key][control], err_msg=key)
                counts[step_key] = int(chosen.sum())
            checks.append(dict(left=target['name'], right=omission['name'], unchanged_through_step=cutoff, **counts))
    return checks


def replay_resource(result, path):
    untouched = {'terminal_arrival_count', 'terminal_arrival_scale_sum', 'terminal_scale_by_channel_source',
                 'terminal_depression_enabled'}
    with np.load(path, allow_pickle=False) as archived:
        assert not bool(archived.get('terminal_depression_enabled', False))
        fields = sorted(set(archived.files) - untouched)
        for field in fields:
            np.testing.assert_array_equal(result[field], archived[field], err_msg=field)
    assert not result['aftercurrent_state_uses_earlier'].any()
    return fields


def simulate_job(job):
    (case, references), output, fingerprint, replay = job
    base = references[BASE][0]
    pair, graph = base['pair'], base['graph']
    prefix = f'{pair.replace("/", "_")}_fold0_graph{graph}_'
    paths = {arm: output / f'{prefix}{arm}_case.json' for arm in ARMS}
    if all(path.exists() for path in paths.values()):
        records = [json.loads(paths[arm].read_text()) for arm in ARMS]
        for record in records:
            if record['driver_sha256'] != fingerprint:
                raise ValueError(f'Incompatible checkpoint: {paths[record["arm"]]}')
            for row in record['runs']:
                assert_hash(row['raw_path'], row['raw_sha256'])
        return records

    archives = {arm: {} for arm in ARMS}
    local_runs = []
    replay_report = None
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['resource_path'], allow_pickle=False) as resource):
        p, mechanism, original, rise = load_and_validate(source, case)
        assert all(len(region) == 1 for region in original)
        arrivals = [float(region[0][0]) for region in original]
        network, controls = load_graph(resource, graph)
        trial_rows = pulse.paired_indices(*(resource['sim_' + key] for key in ('conditions', 'groups', 'weights')))
        controls['condition_gain_by_trial_area'] = controls['condition_gain_by_trial_area'][trial_rows]
        controls['n_trials'] = len(trial_rows)
        anchor = dict(trial_rows=trial_rows, original_simulation_seed=controls['seed'], graph_seed=int(network['graph_seed']),
                      arrivals_s=arrivals, parameters_json=json.dumps(vars(p), sort_keys=True), dt_s=p.dt_s, start_s=p.start_s)
        assert all(base[key] == value for key, value in anchor.items())
        earlier = local.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], local.SPEED)

        def integrate(pulses, threshold):
            return local.engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise, **local.MODEL,
                                         **controls, earlier_waveform=earlier, local_threshold_pa=threshold)

        for index, (name, commands) in enumerate(pulse.schedules().items()):
            pulses, endpoints = pulse.pulse_grid(p, arrivals, commands)
            for arm in (BASE, VISUAL):
                control = references[arm][0]['runs'][index]
                assert control['name'] == name and control['commands_s'] == list(commands)
                assert control['expected_anchor_steps'] == endpoints
                assert control['pulses_by_area'] == json.loads(json.dumps(pulses))
                with np.load(control['raw_path'], allow_pickle=False) as archived:
                    for key, expected in (('condition_gains', controls['condition_gain_by_trial_area']),
                                          ('simulation_seed', controls['seed']), ('n_trials', len(trial_rows))):
                        np.testing.assert_array_equal(archived[key], expected, err_msg=key)
                    archives[arm][name] = {key: archived[key] for key in SPIKE_FIELDS}
            if replay and name == parent.REPLAY_SCHEDULE:
                result = integrate(pulses, np.inf)
                fields = replay_resource(result, base['runs'][index]['raw_path'])
                replay_report = dict(pair=pair, graph=graph, schedule=name, identical_fields=fields)
                print(json.dumps(dict(status='exact_pulse_control', **replay_report)), flush=True)

            result = integrate(pulses, THRESHOLD_PA)
            np.testing.assert_array_equal(result['aftercurrent_state_uses_earlier'],
                                          result['aftercurrent_local_trigger_drive_pa'] >= THRESHOLD_PA)
            for arm in (BASE, VISUAL):
                with np.load(references[arm][0]['runs'][index]['raw_path'], allow_pickle=False) as archived:
                    for field in ('clockrefine_noise_end_step', 'clockrefine_noise_end_private'):
                        np.testing.assert_array_equal(result[field], archived[field], err_msg=field)
            path = output / 'raw' / f'{prefix}{LOCAL}_{name}.npz'
            archive = {key: result[key] for key in parent.RAW_FIELDS if key in result}
            archive.update({key: result[key] for key in (*LOCAL_FIELDS, *SPIKE_FIELDS, *TRIGGER_FIELDS)})
            atomic_savez(path, archive)
            archives[LOCAL][name] = {key: result[key] for key in (*SPIKE_FIELDS, *TRIGGER_FIELDS)}
            local_runs.append(dict(base['runs'][index], raw_path=str(path), raw_sha256=digest(path), reused=False))
            print(json.dumps(dict(status='network_complete', pair=pair, graph=graph, arm=LOCAL, schedule=name)), flush=True)

    records = []
    for arm in ARMS:
        source_arm = BASE if arm == LOCAL else arm
        source, path, checksum = references[source_arm]
        runs = local_runs if arm == LOCAL else [dict(row, reused=True) for row in source['runs']]
        fields = [('spike_step', SPIKE_FIELDS)]
        if arm == LOCAL:
            fields.append(('marginalburst_step', TRIGGER_FIELDS))
        checks = prefix_checks(runs, archives[arm], fields)
        record = dict(source, arm=arm, mode='local_synaptic' if arm == LOCAL else source['mode'], runs=runs,
                      driver_sha256=fingerprint, parent_state_pulse_case_path=path, parent_state_pulse_case_sha256=checksum,
                      exact_prefixes=checks, resource_replay=replay_report if arm == LOCAL else None)
        save_json(paths[arm], record)
        records.append(record)
    return records


def run_jobs(jobs, workers):
    """Leave capacity for the concurrent single-pulse run until its manifest exists."""
    jobs = iter(jobs)
    records, pending = [], set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            limit = workers if (local.OUT / 'manifest.json').exists() else min(4, workers)
            while len(pending) < limit:
                job = next(jobs, None)
                if job is None:
                    break
                pending.add(pool.submit(simulate_job, job))
            if not pending:
                return records
            completed, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in completed:
                records.extend(future.result())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cases, inputs = prepare()
    if args.check_only:
        print(f'Verified {len(cases)} graph pairs, both delivered control arms and {len(pulse.schedules())} schedules.')
        return
    output = args.output_dir.resolve()
    (output / 'raw').mkdir(parents=True, exist_ok=True)
    fingerprint = inputs[str(Path(__file__).resolve())]
    inventory = dict(driver_sha256=fingerprint, input_sha256=inputs, variant_names=list(ARMS), local_threshold_pa=THRESHOLD_PA,
                     schedules_s={name: list(times) for name, times in pulse.schedules().items()}, final_s=pulse.FINAL_S,
                     width_s=pulse.WIDTH_S, gaps_s=pulse.GAPS_S, windows_relative_final_s=list(map(list, pulse.WINDOWS_S)))
    provenance = output / 'execution_provenance.json'
    if provenance.exists() and json.loads(provenance.read_text()) != inventory:
        raise ValueError('Existing results use different inputs or settings')
    save_json(provenance, inventory)
    jobs = [(case, output, fingerprint, index == 0) for index, case in enumerate(cases)]
    started = monotonic()
    records = run_jobs(jobs, args.workers)
    for name, expected in inputs.items():
        assert_hash(name, expected)
    branches = [row for record in records for row in record['runs']]
    fresh = {str(Path(row['raw_path']).relative_to(output)): row['raw_sha256'] for row in branches if not row['reused']}
    inherited = {row['raw_path']: row['raw_sha256'] for row in branches if row['reused']}
    assert (len(fresh), len(inherited), len(branches)) == (80, 160, 240)
    replay, = [row['resource_replay'] for row in records if row['resource_replay']]
    checked = [check for record in records for check in record['exact_prefixes']]
    assert len(checked) == 24 * 45
    manifest = dict(status='complete', **inventory, network_runs=80, reused_network_runs=160, exposed_profiles=240,
                    paired_graphs=8, paired_trials=96, verification_runs=1, exact_resource_replay=replay,
                    exact_prefix_comparisons=len(checked), exact_prefix_spikes=sum(row['spike_step'] for row in checked),
                    exact_prefix_local_triggers=sum(row.get('marginalburst_step', 0) for row in checked),
                    case_files_sha256={path.name: digest(path) for path in sorted(output.glob('*_case.json'))},
                    raw_output_sha256=fresh, inherited_raw_sha256=inherited, elapsed_seconds=monotonic() - started,
                    scope='Matched final-pulse omission predictions for the fixed 30 pA local synaptic aftercurrent gate.')
    save_json(output / 'manifest.json', manifest)
    print(json.dumps(dict(status='complete', network_runs=80, elapsed_seconds=manifest['elapsed_seconds'])), flush=True)


if __name__ == '__main__':
    main()
