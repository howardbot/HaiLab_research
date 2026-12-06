"""Test spike-history-gated recovery on the archived fine-clock paired circuits.

Full voltage clamping and unconditional excitatory recovery are reused from
the last round. Only the new history-dependent recovery branch is simulated.
All doses, graph draws, and visual or noise inputs stay fixed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_recoveryvoltage_experiment as previous
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph,
    pack_result, read_json, save_json,
)


OUT = ROOT / 'results/simulation_network/mechanistic_historyrecovery'
PARENT = previous.OUT
ARMS = (
    ('fine_short', 'off', False),
    ('recovery_observed_e', 'e', False),
    ('history_recovery_e', 'e', True),
)


def check_parent():
    """Pin the previous run and the archived physical inputs of each case."""
    clock_cases, inputs = previous.check_parent()
    by_identity = {(case['pair'], case['fold']): case for case in clock_cases}
    manifest_path = PARENT / 'manifest.json'
    delivery_path = PARENT / 'delivery_manifest.json'
    manifest = json.loads(read_json(manifest_path))
    delivery = json.loads(read_json(delivery_path))
    if not (manifest['status'] == delivery['status'] == 'complete' and delivery['validation'] == 'PASS'
            and delivery['folds'] == 16 and delivery['paired_graphs'] == 32):
        raise ValueError('Expected a complete and audited voltage-recovery parent')
    inputs[str(manifest_path)] = digest(manifest_path)
    inputs[str(delivery_path)] = digest(delivery_path)
    inputs.update({str(ROOT / key): expected for key, expected in
                   (delivery['source_sha256'] | delivery['artifact_sha256']).items()})
    assert_hash(previous.__file__, manifest['script_sha256'])
    cases = []
    for name, expected in sorted(manifest['case_files_sha256'].items()):
        path = PARENT / name
        assert_hash(path, expected)
        parent = json.loads(read_json(path))
        clock = by_identity[parent['pair'], parent['fold']]
        if any(parent[key] != value for key, value in clock.items()):
            raise ValueError(f'Parent voltage-recovery inputs changed from the matched clock case: {path}')
        variants = {arm['name']: arm for arm in parent['variants']}
        off, always = (variants[name] for name, _, _ in ARMS[:2])
        if not (off['reused'] is True and always['reused'] is False
                and (off['raw_path'], off['raw_sha256']) == (clock['source_path'], clock['source_sha256'])
                and off['treatment_parameters_json'] == always['treatment_parameters_json']
                and all((arm['dt_s'], arm['refractory_s']) == previous.CLOCK for arm in (off, always))):
            raise ValueError(f'Archived comparison variants disagree: {path}')
        always_path = Path(always['raw_path'])
        always_sha = always['raw_sha256']
        if manifest['raw_output_sha256'][str(always_path.relative_to(PARENT))] != always_sha:
            raise ValueError(f'Unconditional recovery fingerprint differs from the parent manifest: {path}')
        inputs.update({str(path): expected, str(always_path): always_sha})
        cases.append(dict(**clock, parent_recovery_case_path=str(path), parent_recovery_case_sha256=expected,
                          always_path=str(always_path), always_sha256=always_sha))
    if len(cases) != len(by_identity) or len({(case['pair'], case['fold']) for case in cases}) != 16:
        raise ValueError('Expected sixteen original paired reference folds')
    for path, expected in inputs.items():
        assert_hash(path, expected)
    return cases, inputs


def compare_archived_inputs(off, always, case):
    if not (str(always['pair']) == case['pair'] and int(always['fold']) == case['fold']
            and str(always['stage']) == 'outer' and str(always['variant_name']) == ARMS[1][0]
            and str(always['recovery_scope']) == ARMS[1][1]
            and str(always['parent_raw_archive_path']) == case['source_path']
            and str(always['parent_raw_archive_sha256']) == case['source_sha256']):
        raise ValueError('Unconditional recovery does not reference the frozen full-clamp archive')
    paired_keys = ('n_trials', 'simulation_seed', 'condition_gains', 'state_fraction',
                   'state_cross_fraction', 'state_tau_s', 'feedback_jump_pa', 'marginalburst_peak_pa',
                   'additional_dc_by_unit_pa', 'clockrefine_noise_end_step', 'clockrefine_noise_end_private',
                   'clockrefine_noise_end_global', 'clockrefine_noise_end_regional')
    keys = list(previous.PARENT_FIELDS)
    keys.extend(key for key in off.files if key.startswith('input_profile_') or '_network_' in key)
    keys.extend(f'outer_graph{graph}_{key}' for graph in range(GRAPH_COUNT) for key in paired_keys)
    for key in keys:
        np.testing.assert_array_equal(always[key], off[key], err_msg=key)


def replay_always(engine, archive, graph, parameters, setup, case):
    network, controls = graph
    mechanism, pulses, rise = setup
    replay = engine.simulate(network, parameters, pulses, mechanism=mechanism, tau_by_area=rise,
                             recovery_scope='e', recovery_history=False, **controls)
    prefix = 'outer_graph0_'
    expected = [key.removeprefix(prefix) for key in archive.files if key.startswith(prefix)
                and not key.startswith(prefix + 'network_') and key != prefix + 'additional_dc_by_unit_pa']
    if len(expected) < 110 or not set(expected) <= set(replay):
        raise ValueError(f'Incomplete unconditional recovery replay: {set(expected) - set(replay)}')
    for key in expected:
        np.testing.assert_array_equal(replay[key], archive[prefix + key], err_msg=key)
    result = dict(graph=0, identical_fields=len(expected), source_path=case['always_path'])
    print(json.dumps(dict(status='exact_always_replay', pair=case['pair'], fold=case['fold'], **result)), flush=True)
    return result


def run_case(job):
    import mechanistic_historyrecovery_model as engine

    case, out, driver_sha256, engine_sha256, replay = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    checkpoint = out / f'{tag}_case.json'
    provenance = dict(driver_sha256=driver_sha256, engine_sha256=engine_sha256,
                      parent_fit_sha256=case['parent_fit_sha256'], parent_raw_sha256=case['source_sha256'],
                      parent_clock_case_sha256=case['parent_clock_case_sha256'],
                      parent_recovery_case_sha256=case['parent_recovery_case_sha256'],
                      parent_always_archive_sha256=case['always_sha256'])
    if checkpoint.exists():
        record = json.loads(read_json(checkpoint))
        if record['provenance'] != provenance:
            raise ValueError(f'Stale case provenance: {checkpoint}')
        for variant in record['variants']:
            assert_hash(variant['raw_path'], variant['raw_sha256'])
        return record

    assert_hash(case['source_path'], case['source_sha256'])
    assert_hash(case['always_path'], case['always_sha256'])
    with (np.load(case['source_path'], allow_pickle=False) as off,
          np.load(case['always_path'], allow_pickle=False) as always):
        p, mechanism, pulses, rise = previous.load_and_validate(off, case)
        compare_archived_inputs(off, always, case)
        metadata = str(off['parameters_json'])
        common = dict(dt_s=p.dt_s, refractory_s=p.refractory_s, treatment_parameters_json=metadata)
        variants = [dict(name=name, recovery_scope=scope, recovery_history=history, raw_path=case[path],
                         raw_sha256=case[checksum], reused=True, network_runs=0, **common)
                    for (name, scope, history), path, checksum in zip(
                        ARMS[:2], ('source_path', 'always_path'), ('source_sha256', 'always_sha256'), strict=True)]
        inputs = [load_graph(off, graph) for graph in range(GRAPH_COUNT)]
        header = {key: off[key] for key in previous.PARENT_FIELDS}
        header.update({key: off[key] for key in off.files if key.startswith('input_profile_')})
        header.update(source_sha256=driver_sha256, engine_sha256=engine_sha256, parent_fit_path=case['parent_fit_path'],
                      parent_fit_sha256=case['parent_fit_sha256'], parent_raw_archive_path=case['source_path'],
                      parent_raw_archive_sha256=case['source_sha256'], parent_clock_case_path=case['parent_clock_case_path'],
                      parent_clock_case_sha256=case['parent_clock_case_sha256'],
                      parent_recovery_case_path=case['parent_recovery_case_path'],
                      parent_recovery_case_sha256=case['parent_recovery_case_sha256'],
                      parent_always_archive_path=case['always_path'], parent_always_archive_sha256=case['always_sha256'],
                      dt_s=p.dt_s, refractory_s=p.refractory_s)
        for graph, (network, controls) in enumerate(inputs):
            prefix = f'outer_graph{graph}_'
            header.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
            header[prefix + 'additional_dc_by_unit_pa'] = off[prefix + 'additional_dc_by_unit_pa']
            if controls['seed'] != int(off['simulation_seeds'][graph]) or controls['n_trials'] != len(off['sim_conditions']):
                raise ValueError('Network draws and archived trial exposure disagree')
        replay_check = replay_always(engine, always, inputs[0], p, (mechanism, pulses, rise), case) if replay else None

        name, scope, history = ARMS[-1]
        archive = dict(header, variant_name=name, recovery_scope=scope, recovery_history=history)
        for graph, (network, controls) in enumerate(inputs):
            result = engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise,
                                     recovery_scope=scope, recovery_history=history, **controls)
            pack_result(archive, f'outer_graph{graph}_', result)
        target = out / 'raw' / f'{tag}_{name}_outer_raw.npz'
        atomic_savez(target, archive)
        variants.append(dict(name=name, recovery_scope=scope, recovery_history=history, raw_path=str(target),
                             raw_sha256=digest(target), reused=False, network_runs=GRAPH_COUNT, **common))

    record = dict(**case, provenance=provenance, variants=variants, always_replay=replay_check)
    save_json(checkpoint, record)
    print(json.dumps(dict(status='case_complete', pair=case['pair'], fold=case['fold'])), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cases, inputs = check_parent()
    if args.check_only:
        for case in cases:
            with (np.load(case['source_path'], allow_pickle=False) as off,
                  np.load(case['always_path'], allow_pickle=False) as always):
                p, _, _, _ = previous.load_and_validate(off, case)
                previous.previous.engine.lif.validate(p)
                compare_archived_inputs(off, always, case)
        print('All sixteen comparator pairs passed provenance, clock, graph, noise, stimulus and dose checks.')
        return

    import mechanistic_historyrecovery_model as engine

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs.update({str(p): digest(p) for p in (Path(__file__).resolve(), Path(engine.__file__).resolve())})
    execution = dict(script_sha256=inputs[str(Path(__file__).resolve())], engine_sha256=inputs[str(Path(engine.__file__).resolve())],
                     input_sha256=inputs, variant_names=[name for name, _, _ in ARMS],
                     recovery_scopes=[scope for _, scope, _ in ARMS], recovery_history=[history for _, _, history in ARMS])
    preflight = out / 'execution_provenance.json'
    if preflight.exists():
        if json.loads(read_json(preflight)) != execution:
            raise ValueError('This directory belongs to a different fixed experiment')
    else:
        save_json(preflight, execution)

    started = time.monotonic()
    jobs = [(case, out, execution['script_sha256'], execution['engine_sha256'], index == 0)
            for index, case in enumerate(cases)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, jobs))
    for path, expected in inputs.items():
        assert_hash(path, expected)
    case_files = sorted(out.glob('*_case.json'))
    new = [arm for case in results for arm in case['variants'] if not arm['reused']]
    replay, = [case['always_replay'] for case in results if case['always_replay']]
    if len(case_files) != 16 or len(new) != 16:
        raise ValueError('Expected sixteen cases and sixteen new two-graph archives')
    manifest = dict(status='complete', **execution, case_files_sha256={p.name: digest(p) for p in case_files},
                    raw_output_sha256={str(Path(arm['raw_path']).relative_to(out)): arm['raw_sha256'] for arm in new},
                    network_runs=sum(arm['network_runs'] for arm in new), verification_runs=1,
                    reused_network_runs=GRAPH_COUNT * len(cases) * 2, exact_always_replay=replay,
                    analysis_scope='Paired fixed-dose history gate on sixteen previously explored held-out folds. '
                    'No recalibration or promotion based on these results.', elapsed_seconds=time.monotonic() - started)
    save_json(out / 'manifest.json', manifest)
    print(json.dumps({k: manifest[k] for k in ('status', 'network_runs', 'verification_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
