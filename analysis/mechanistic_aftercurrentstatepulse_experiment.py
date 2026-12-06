"""Matched-pulse predictions for state-gated and always-earlier aftercurrents."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_aftercurrentstategate_experiment as parent
import mechanistic_terminalpulse_experiment as pulse
from mechanistic_aftercurrentstategate_state import THRESHOLD
from mechanistic_clockrefine_experiment import ROOT, assert_hash, atomic_savez, digest, load_graph, save_json
from mechanistic_recoveryvoltage_experiment import load_and_validate
from mechanistic_relayablation_experiment import verified


OUT = parent.OUT.with_name('mechanistic_aftercurrentstatepulse')
BASE, EARLIER, GATED = ARMS = parent.ARMS
RAW_FIELDS = (*pulse.RAW_FIELDS, 'aftercurrent_resource_before', 'aftercurrent_resource_latest_state',
              'marginalburst_step', 'marginalburst_trial', 'marginalburst_unit', 'marginalburst_drive',
              'marginalburst_gap_steps', 'marginalburst_jump_pa', 'marginalburst_units', 'marginalburst_peak_pa',
              'marginalburst_outward_jump_ratio', 'marginalburst_state_trace', 'marginalburst_state_final',
              'aftercurrent_state_uses_earlier', 'aftercurrent_state_trigger_exc_drive', 'aftercurrent_state_exc_drive',
              'aftercurrent_state_earlier_trace', 'aftercurrent_state_earlier_final', 'aftercurrent_state_earlier_taus_s',
              'aftercurrent_state_earlier_jump_scale', 'aftercurrent_state_earlier_outward_ratio', 'aftercurrent_state_threshold')
REPLAY_SCHEDULE = 'short_two_prior_final'


def validated_experiment(directory, inputs):
    run_path, delivery_path = (verified(directory / name, None, inputs)
                               for name in ('manifest.json', 'delivery_manifest.json'))
    run, delivery = (json.loads(path.read_text()) for path in (run_path, delivery_path))
    assert run['status'] == 'complete' and delivery['validation'] == 'PASS'
    for name, expected in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        verified(ROOT / name, expected, inputs)
    return run


def prepare():
    inputs = {}
    state_run = validated_experiment(parent.OUT, inputs)
    pulse_run = validated_experiment(pulse.OUT, inputs)
    assert tuple(state_run['variant_names']) == ARMS and state_run['state_threshold'] == THRESHOLD
    assert pulse_run['paired_graphs'] == 8 and pulse_run['paired_trials'] == 96
    assert pulse_run['schedules_s'] == {name: list(times) for name, times in pulse.schedules().items()}
    old_pulse = {}
    for name, checksum in pulse_run['case_files_sha256'].items():
        if not name.endswith(f'_{BASE}_case.json'):
            continue
        path = verified(pulse.OUT / name, checksum, inputs)
        details = json.loads(path.read_text())
        assert details['arm'] == BASE and details['fold'] == 0
        for row in details['runs']:
            raw = Path(row['raw_path'])
            assert pulse_run['raw_output_sha256'][str(raw.relative_to(pulse.OUT))] == row['raw_sha256']
            verified(raw, row['raw_sha256'], inputs)
        old_pulse[details['pair'], details['graph']] = (str(path), checksum, details)
    assert len(old_pulse) == 8
    rows = []
    for name, checksum in sorted(state_run['case_files_sha256'].items()):
        if not name.endswith('_fold0_case.json'):
            continue
        path = verified(parent.OUT / name, checksum, inputs)
        case = json.loads(path.read_text())
        for stem in ('source', 'resource', 'parent_fit'):
            verified(case[stem + '_path'], case[stem + '_sha256'], inputs)
        variants = {arm['name']: arm for arm in case['variants']}
        for arm in ARMS:
            a = variants[arm]
            if not a['reused']:
                assert state_run['raw_output_sha256'][str(Path(a['raw_path']).relative_to(parent.OUT))] == a['raw_sha256']
            verified(a['raw_path'], a['raw_sha256'], inputs)
        for graph in range(2):
            inherited = old_pulse[case['pair'], graph]
            for field in ('resource_path', 'resource_sha256'):
                assert inherited[2]['parent_' + field] == case[field]
            rows.append((case, str(path), checksum, variants, graph, inherited))
    assert len(rows) == 8 and len({row[0]['pair'] for row in rows}) == 4
    verified(__file__, None, inputs)
    return rows, inputs


def simulate_job(job):
    ((case, source_case_path, source_case_sha, variants, graph, inherited), arm, output, driver_hash, replay) = job
    pair = case['pair']
    tag = f'{pair.replace("/", "_")}_fold0_graph{graph}_{arm}'
    metadata_path = output / f'{tag}_case.json'
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text())
        if (existing['driver_sha256'], existing['source_case_sha256']) != (driver_hash, source_case_sha):
            raise ValueError(f'Incompatible checkpoint: {metadata_path}')
        for row in existing['runs']:
            assert_hash(row['raw_path'], row['raw_sha256'])
        return existing
    pulse_path, pulse_sha, old_pulse = inherited
    prefix = f'outer_graph{graph}_'
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['resource_path'], allow_pickle=False) as resource):
        p, mechanism, original, rise = load_and_validate(source, case)
        assert all(len(region) == 1 for region in original)
        arrivals = [float(region[0][0]) for region in original]
        network, controls = load_graph(resource, graph)
        trial_rows = pulse.paired_indices(*(resource['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        controls['condition_gain_by_trial_area'] = controls['condition_gain_by_trial_area'][trial_rows]
        controls['n_trials'] = len(trial_rows)
        anchor_fields = dict(trial_rows=trial_rows, original_simulation_seed=controls['seed'], graph_seed=int(network['graph_seed']),
                             arrivals_s=arrivals, parameters_json=json.dumps(vars(p), sort_keys=True), dt_s=p.dt_s, start_s=p.start_s)
        for key, value in anchor_fields.items():
            if old_pulse[key] != value:
                raise ValueError(f'Archived pulse control differs at {key}')
        earlier = parent.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], parent.SPEED)

        def integrate(pulses, threshold):
            return parent.engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise,
                                          **parent.MODEL, **controls, earlier_waveform=earlier, state_threshold=threshold)

        ancestor_runs = {row['name']: row for row in old_pulse['runs']}
        summaries = []
        replay_report = None
        for name, commands in pulse.schedules().items():
            pulses, endpoints = pulse.pulse_grid(p, arrivals, commands)
            old = ancestor_runs[name]
            assert old['commands_s'] == list(commands) and old['pulses_by_area'] == json.loads(json.dumps(pulses))
            assert old['expected_anchor_steps'] == endpoints
            if arm == BASE:
                summaries.append(dict(old, reused=True))
                if replay and name == REPLAY_SCHEDULE:
                    result = integrate(pulses, np.inf)
                    with np.load(old['raw_path'], allow_pickle=False) as expected:
                        for field in expected.files:
                            np.testing.assert_array_equal(result[field], expected[field], err_msg=field)
                        replay_report = dict(pair=pair, graph=graph, schedule=name, identical_fields=len(expected.files))
                    assert not result['aftercurrent_state_uses_earlier'].any()
                    print(json.dumps(dict(status='exact_pulse_control', **replay_report)), flush=True)
                continue
            result = integrate(pulses, -np.inf if arm == EARLIER else THRESHOLD)
            path = output / 'raw' / f'{tag}_{name}.npz'
            archive = {field: result[field] for field in RAW_FIELDS if field in result}
            atomic_savez(path, archive)
            summaries.append(dict(old, raw_path=str(path), raw_sha256=digest(path), reused=False))
            print(json.dumps(dict(status='network_complete', pair=pair, graph=graph, arm=arm, schedule=name)), flush=True)
    branch = variants[arm]
    record = dict(pair=pair, fold=0, graph=graph, arm=arm, mode={BASE: None, EARLIER: 'always', GATED: 'visual_state'}[arm],
                  n_trials=len(trial_rows), **anchor_fields, parent_resource_path=case['resource_path'],
                  parent_resource_sha256=case['resource_sha256'], source_case_path=source_case_path, source_case_sha256=source_case_sha,
                  parent_arm_path=branch['raw_path'], parent_arm_sha256=branch['raw_sha256'],
                  parent_pulse_case_path=pulse_path, parent_pulse_case_sha256=pulse_sha,
                  driver_sha256=driver_hash, runs=summaries, resource_replay=replay_report)
    save_json(metadata_path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cases, inputs = prepare()
    if args.check_only:
        print(f'Verified {len(cases)} graph pairs, two delivered archives and {len(pulse.schedules())} schedules.')
        return
    output = args.output_dir.resolve()
    (output / 'raw').mkdir(parents=True, exist_ok=True)
    fingerprint = inputs[str(Path(__file__).resolve())]
    inventory = dict(driver_sha256=fingerprint, input_sha256=inputs, variant_names=list(ARMS), state_threshold=THRESHOLD,
                     schedules_s={name: list(times) for name, times in pulse.schedules().items()}, final_s=pulse.FINAL_S,
                     width_s=pulse.WIDTH_S, gaps_s=pulse.GAPS_S, windows_relative_final_s=list(map(list, pulse.WINDOWS_S)))
    provenance = output / 'execution_provenance.json'
    if provenance.exists() and json.loads(provenance.read_text()) != inventory:
        raise ValueError('Existing results use different inputs or settings')
    save_json(provenance, inventory)
    tasks = [(case, arm, output, fingerprint, i == 0 and arm == BASE)
             for i, case in enumerate(cases) for arm in ARMS]
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(simulate_job, tasks))
    for name, expected in inputs.items():
        assert_hash(name, expected)
    branches = [row for record in records for row in record['runs']]
    fresh = {str(Path(row['raw_path']).relative_to(output)): row['raw_sha256'] for row in branches if not row['reused']}
    inherited = {row['raw_path']: row['raw_sha256'] for row in branches if row['reused']}
    assert (len(fresh), len(inherited), len(branches)) == (160, 80, 240)
    replay, = [row['resource_replay'] for row in records if row['resource_replay']]
    manifest = dict(status='complete', **inventory, network_runs=160, reused_network_runs=80, exposed_profiles=240,
                    paired_graphs=8, paired_trials=96, verification_runs=1, exact_resource_replay=replay,
                    case_files_sha256={path.name: digest(path) for path in sorted(output.glob('*_case.json'))},
                    raw_output_sha256=fresh, inherited_raw_sha256=inherited, elapsed_seconds=monotonic() - started,
                    scope='Synthetic matched final-pulse omission predictions, four recording pairs, originally frozen controls.')
    save_json(output / 'manifest.json', manifest)
    print(json.dumps(dict(status='complete', network_runs=160, elapsed_seconds=manifest['elapsed_seconds'])))


if __name__ == '__main__':
    main()
