"""Compare a resource-dependent aftercurrent on frozen paired CIP–V3A circuits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_inputrecovery_experiment as previous
from mechanistic_historyrecovery_experiment import compare_archived_inputs
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph,
    pack_result, read_json, save_json,
)
from mechanistic_recoveryvoltage_experiment import PARENT_FIELDS, CLOCK, load_and_validate


OUT = ROOT / 'results/simulation_network/mechanistic_resourcerecovery'
PARENT = previous.OUT
ARMS = (
    ('fine_short', 'off', False, False, False),
    ('recovery_observed_e', 'e', False, False, False),
    ('history_recovery_e', 'e', True, False, False),
    ('synaptic_recovery_e', 'e', False, True, False),
    ('resource_recovery_e', 'e', False, True, True),
)


def check_parent():
    reference_cases, inputs = previous.check_parent()
    by_identity = {(case['pair'], case['fold']): case for case in reference_cases}
    manifest_path = PARENT / 'manifest.json'
    delivery_path = PARENT / 'delivery_manifest.json'
    manifest = json.loads(read_json(manifest_path))
    delivery = json.loads(read_json(delivery_path))
    if not (manifest['status'] == delivery['status'] == 'complete' and delivery['validation'] == 'PASS'
            and delivery['folds'] == 16 and delivery['paired_graphs'] == 32):
        raise ValueError('Expected a complete, audited synaptic-recovery parent')
    assert_hash(previous.__file__, manifest['script_sha256'])
    inputs.update({str(manifest_path): digest(manifest_path), str(delivery_path): digest(delivery_path)})
    inputs.update({str(ROOT / path): expected for path, expected in
                   (delivery['source_sha256'] | delivery['artifact_sha256']).items()})

    cases = []
    for name, expected in sorted(manifest['case_files_sha256'].items()):
        path = PARENT / name
        assert_hash(path, expected)
        archived = json.loads(read_json(path))
        parent = by_identity[archived['pair'], archived['fold']]
        if any(archived[key] != value for key, value in parent.items()):
            raise ValueError(f'Synaptic-recovery lineage changed: {path}')
        off, always, history, synaptic = archived['variants']
        for arm, (variant, scope, history_gate, input_gate, _) in zip(archived['variants'], ARMS[:4], strict=True):
            if (arm['name'], arm['recovery_scope'], arm['recovery_history'], arm['recovery_input']) != (
                    variant, scope, history_gate, input_gate):
                raise ValueError(f'Unexpected comparator mechanism: {path}')
            if (arm['dt_s'], arm['refractory_s']) != CLOCK:
                raise ValueError(f'Unexpected comparator clock: {path}')
        if not (off['reused'] and always['reused'] and history['reused'] and not synaptic['reused']
                and (off['raw_path'], off['raw_sha256']) == (parent['source_path'], parent['source_sha256'])
                and (always['raw_path'], always['raw_sha256']) == (parent['always_path'], parent['always_sha256'])
                and (history['raw_path'], history['raw_sha256']) == (parent['history_path'], parent['history_sha256'])
                and all(arm['treatment_parameters_json'] == off['treatment_parameters_json']
                        for arm in (always, history, synaptic))):
            raise ValueError(f'Archived mechanisms disagree on the frozen comparison: {path}')
        synaptic_path, synaptic_sha = Path(synaptic['raw_path']), synaptic['raw_sha256']
        if manifest['raw_output_sha256'][str(synaptic_path.relative_to(PARENT))] != synaptic_sha:
            raise ValueError(f'Synaptic archive fingerprint differs from its manifest: {synaptic_path}')
        inputs.update({str(path): expected, str(synaptic_path): synaptic_sha})
        cases.append(dict(**parent, parent_input_case_path=str(path), parent_input_case_sha256=expected,
                          synaptic_path=str(synaptic_path), synaptic_sha256=synaptic_sha))
    if len(cases) != len(by_identity) or len({(case['pair'], case['fold']) for case in cases}) != 16:
        raise ValueError('Expected the original sixteen paired reference folds')
    for path, expected in inputs.items():
        assert_hash(path, expected)
    return cases, inputs


def compare_synaptic_inputs(off, synaptic, case):
    if not (str(synaptic['pair']) == case['pair'] and int(synaptic['fold']) == case['fold']
            and str(synaptic['stage']) == 'outer' and str(synaptic['variant_name']) == ARMS[3][0]
            and str(synaptic['recovery_scope']) == 'e' and not bool(synaptic['recovery_history'])
            and bool(synaptic['recovery_input'])
            and str(synaptic['parent_raw_archive_path']) == case['source_path']
            and str(synaptic['parent_raw_archive_sha256']) == case['source_sha256']
            and str(synaptic['parent_history_archive_path']) == case['history_path']
            and str(synaptic['parent_history_archive_sha256']) == case['history_sha256']):
        raise ValueError('Synaptic comparator does not reference the paired archived inputs')
    keys = list(PARENT_FIELDS)
    keys.extend(key for key in off.files if key.startswith('input_profile_') or '_network_' in key)
    keys.extend(f'outer_graph{graph}_{key}' for graph in range(GRAPH_COUNT) for key in previous.NETWORK_INPUTS)
    for key in keys:
        np.testing.assert_array_equal(synaptic[key], off[key], err_msg=key)


def replay_synaptic(engine, archive, graph, parameters, setup, case):
    network, controls = graph
    mechanism, pulses, rise = setup
    replay = engine.simulate(network, parameters, pulses, mechanism=mechanism, tau_by_area=rise,
                             recovery_scope='e', recovery_history=False, recovery_input=True,
                             resource_aftercurrent=False, **controls)
    prefix = 'outer_graph0_'
    expected = [key.removeprefix(prefix) for key in archive.files if key.startswith(prefix)
                and not key.startswith(prefix + 'network_') and key != prefix + 'additional_dc_by_unit_pa']
    if len(expected) < 125 or not set(expected) <= set(replay):
        raise ValueError(f'Incomplete synaptic replay: {set(expected) - set(replay)}')
    for key in expected:
        np.testing.assert_array_equal(replay[key], archive[prefix + key], err_msg=key)
    result = dict(graph=0, identical_fields=len(expected), source_path=case['synaptic_path'])
    print(json.dumps(dict(status='exact_synaptic_replay', pair=case['pair'], fold=case['fold'], **result)), flush=True)
    return result


def run_case(job):
    import mechanistic_resourcerecovery_model as engine

    case, out, driver_sha256, engine_sha256, replay = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    checkpoint = out / f'{tag}_case.json'
    provenance = dict(driver_sha256=driver_sha256, engine_sha256=engine_sha256,
                      parent_fit_sha256=case['parent_fit_sha256'], parent_raw_sha256=case['source_sha256'],
                      parent_clock_case_sha256=case['parent_clock_case_sha256'],
                      parent_recovery_case_sha256=case['parent_recovery_case_sha256'],
                      parent_always_archive_sha256=case['always_sha256'],
                      parent_history_case_sha256=case['parent_history_case_sha256'],
                      parent_history_archive_sha256=case['history_sha256'],
                      parent_input_case_sha256=case['parent_input_case_sha256'],
                      parent_synaptic_archive_sha256=case['synaptic_sha256'])
    if checkpoint.exists():
        record = json.loads(read_json(checkpoint))
        if record['provenance'] != provenance:
            raise ValueError(f'Stale case provenance: {checkpoint}')
        for variant in record['variants']:
            assert_hash(variant['raw_path'], variant['raw_sha256'])
        return record

    paths = ('source_path', 'always_path', 'history_path', 'synaptic_path')
    digests = ('source_sha256', 'always_sha256', 'history_sha256', 'synaptic_sha256')
    for path, key in zip(paths, digests, strict=True):
        assert_hash(case[path], case[key])
    with (np.load(case['source_path'], allow_pickle=False) as off,
          np.load(case['always_path'], allow_pickle=False) as always,
          np.load(case['history_path'], allow_pickle=False) as history,
          np.load(case['synaptic_path'], allow_pickle=False) as synaptic):
        p, mechanism, pulses, rise = load_and_validate(off, case)
        compare_archived_inputs(off, always, case)
        previous.compare_history_inputs(off, history, case)
        compare_synaptic_inputs(off, synaptic, case)
        common = dict(dt_s=p.dt_s, refractory_s=p.refractory_s, treatment_parameters_json=str(off['parameters_json']))
        variants = [dict(name=name, recovery_scope=scope, recovery_history=history_gate, recovery_input=input_gate,
                         resource_aftercurrent=resource_gate,
                         raw_path=case[path], raw_sha256=case[key], reused=True, network_runs=0, **common)
                    for (name, scope, history_gate, input_gate, resource_gate), path, key in zip(
                        ARMS[:4], paths, digests, strict=True)]
        graphs = [load_graph(off, index) for index in range(GRAPH_COUNT)]
        header = {key: off[key] for key in PARENT_FIELDS}
        header.update({key: off[key] for key in off.files if key.startswith('input_profile_')})
        header.update(source_sha256=driver_sha256, engine_sha256=engine_sha256, parent_fit_path=case['parent_fit_path'],
                      parent_fit_sha256=case['parent_fit_sha256'], parent_raw_archive_path=case['source_path'],
                      parent_raw_archive_sha256=case['source_sha256'], parent_clock_case_path=case['parent_clock_case_path'],
                      parent_clock_case_sha256=case['parent_clock_case_sha256'],
                      parent_recovery_case_path=case['parent_recovery_case_path'],
                      parent_recovery_case_sha256=case['parent_recovery_case_sha256'],
                      parent_always_archive_path=case['always_path'], parent_always_archive_sha256=case['always_sha256'],
                      parent_history_case_path=case['parent_history_case_path'],
                      parent_history_case_sha256=case['parent_history_case_sha256'],
                      parent_history_archive_path=case['history_path'], parent_history_archive_sha256=case['history_sha256'],
                      parent_input_case_path=case['parent_input_case_path'],
                      parent_input_case_sha256=case['parent_input_case_sha256'],
                      parent_synaptic_archive_path=case['synaptic_path'], parent_synaptic_archive_sha256=case['synaptic_sha256'],
                      dt_s=p.dt_s, refractory_s=p.refractory_s)
        for graph, (network, controls) in enumerate(graphs):
            prefix = f'outer_graph{graph}_'
            header.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
            header[prefix + 'additional_dc_by_unit_pa'] = off[prefix + 'additional_dc_by_unit_pa']
            if controls['seed'] != int(off['simulation_seeds'][graph]) or controls['n_trials'] != len(off['sim_conditions']):
                raise ValueError('Network draws and archived trial exposure disagree')
        replay_check = replay_synaptic(engine, synaptic, graphs[0], p, (mechanism, pulses, rise), case) if replay else None

        name, scope, history_gate, input_gate, resource_gate = ARMS[-1]
        archive = dict(header, variant_name=name, recovery_scope=scope, recovery_history=history_gate,
                       recovery_input=input_gate, resource_aftercurrent=resource_gate)
        for graph, (network, controls) in enumerate(graphs):
            result = engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise, recovery_scope=scope,
                                     recovery_history=history_gate, recovery_input=input_gate,
                                     resource_aftercurrent=resource_gate, **controls)
            pack_result(archive, f'outer_graph{graph}_', result)
        target = out / 'raw' / f'{tag}_{name}_outer_raw.npz'
        atomic_savez(target, archive)
        variants.append(dict(name=name, recovery_scope=scope, recovery_history=history_gate, recovery_input=input_gate,
                             resource_aftercurrent=resource_gate,
                             raw_path=str(target), raw_sha256=digest(target), reused=False, network_runs=GRAPH_COUNT,
                             **common))

    record = dict(**case, provenance=provenance, variants=variants, synaptic_replay=replay_check)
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
                  np.load(case['always_path'], allow_pickle=False) as always,
                  np.load(case['history_path'], allow_pickle=False) as history,
                  np.load(case['synaptic_path'], allow_pickle=False) as synaptic):
                load_and_validate(off, case)
                compare_archived_inputs(off, always, case)
                previous.compare_history_inputs(off, history, case)
                compare_synaptic_inputs(off, synaptic, case)
        print('All sixteen comparator cases passed provenance and paired clock, graph, noise, stimulus and dose checks.')
        return

    import mechanistic_resourcerecovery_model as engine

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    driver_path, engine_path = Path(__file__).resolve(), Path(engine.__file__).resolve()
    inputs.update({str(path): digest(path) for path in (driver_path, engine_path)})
    execution = dict(script_sha256=inputs[str(driver_path)], engine_sha256=inputs[str(engine_path)], input_sha256=inputs,
                     variant_names=[name for name, _, _, _, _ in ARMS],
                     recovery_scopes=[scope for _, scope, _, _, _ in ARMS],
                     recovery_history=[history for _, _, history, _, _ in ARMS],
                     recovery_input=[gate for _, _, _, gate, _ in ARMS],
                     resource_aftercurrent=[gate for _, _, _, _, gate in ARMS])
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
    replay, = [case['synaptic_replay'] for case in results if case['synaptic_replay']]
    if len(case_files) != 16 or len(new) != 16:
        raise ValueError('Expected sixteen cases and sixteen new archives with two graphs each')
    manifest = dict(status='complete', **execution, case_files_sha256={path.name: digest(path) for path in case_files},
                    raw_output_sha256={str(Path(arm['raw_path']).relative_to(out)): arm['raw_sha256'] for arm in new},
                    network_runs=sum(arm['network_runs'] for arm in new), verification_runs=1,
                    reused_network_runs=GRAPH_COUNT * len(cases) * 4, exact_synaptic_replay=replay,
                    analysis_scope='Paired fixed-dose aftercurrent resource on sixteen previously explored held-out folds. '
                    'No recalibration or promotion based on these results.', elapsed_seconds=time.monotonic() - started)
    save_json(out / 'manifest.json', manifest)
    print(json.dumps({key: manifest[key] for key in ('status', 'network_runs', 'verification_runs', 'elapsed_seconds')}),
          flush=True)


if __name__ == '__main__':
    main()
