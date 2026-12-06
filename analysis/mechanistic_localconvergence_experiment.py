"""Compare locally convergent excitation with a matched delay-spread control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_localconvergence_model as engine
import mechanistic_terminaldepression_experiment as parent
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph, pack_result, read_json, save_json,
)
from mechanistic_recoveryvoltage_experiment import PARENT_FIELDS, load_and_validate


OUT = parent.OUT.with_name('mechanistic_localconvergence')
BASE = parent.BASE
TREATMENTS = (('local_arrival_spread', False), ('local_arrival_aligned', True))
ARMS = (BASE, *(name for name, _ in TREATMENTS))
MODEL = parent.MODEL


def prepare():
    inputs = {}
    verified = parent.parent.verified
    run_path, delivery_path = [verified(parent.OUT / name, None, inputs)
                               for name in ('manifest.json', 'delivery_manifest.json')]
    run, delivery = [json.loads(read_json(path)) for path in (run_path, delivery_path)]
    if run['status'] != 'complete' or delivery['validation'] != 'PASS' or delivery['paired_graphs'] != 32:
        raise ValueError('Expected the verified terminal experiment with all 32 graphs')
    for name, expected in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        verified(ROOT / name, expected, inputs)
    for path, expected in run['input_sha256'].items():
        if Path(path).suffix in ('.py', '.mat'):
            verified(path, expected, inputs)
    cases = []
    for name, expected in sorted(run['case_files_sha256'].items()):
        path = verified(parent.OUT / name, expected, inputs)
        inherited = json.loads(read_json(path))
        baseline, = [arm for arm in inherited.pop('variants') if arm['name'] == BASE]
        inherited.pop('provenance')
        inherited.pop('resource_replay')
        if (baseline['raw_path'], baseline['raw_sha256']) != (inherited['resource_path'], inherited['resource_sha256']):
            raise ValueError('The archived baseline is not the intact resource arm')
        for stem in ('resource', 'source', 'parent_fit', 'parent_resource_case', 'parent_relay_case'):
            verified(inherited[stem + '_path'], inherited[stem + '_sha256'], inputs)
        case = dict(inherited, parent_terminal_case_path=str(path), parent_terminal_case_sha256=expected)
        cases.append((case, baseline))
    if len(cases) != 16 or len({(case['pair'], case['fold']) for case, _ in cases}) != 16:
        raise ValueError('The frozen recording splits are incomplete')
    for path in (__file__, engine.__file__):
        verified(path, None, inputs)
    return cases, inputs


def check_equal_contact_maps(candidate_graphs):
    for (spread, left), (aligned, right) in zip(*candidate_graphs, strict=True):
        np.testing.assert_array_equal(left, right)
        original_channels = len(engine.CHANNEL_NAMES)
        spread_weights, aligned_weights = [graph['active_weights_exc_ns'][original_channels:]
                                           for graph in (spread, aligned)]
        np.testing.assert_array_equal(spread_weights.sum(0), aligned_weights.sum(0))
        delays = np.asarray(engine.LOCAL_DELAYS_S)
        np.testing.assert_allclose(delays @ spread_weights.sum(2), delays @ aligned_weights.sum(2), atol=1e-12, rtol=0.)


def run_case(job):
    (case, baseline), out, fingerprint, replay = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    checkpoint = out / f'{tag}_case.json'
    if checkpoint.exists():
        record = json.loads(read_json(checkpoint))
        if fingerprint != record['provenance']:
            raise ValueError(f'Incompatible checkpoint: {checkpoint}')
        for arm in record['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
        return record

    with (np.load(case['source_path'], allow_pickle=False) as original,
          np.load(case['resource_path'], allow_pickle=False) as resource):
        p, mechanism, pulses, rise = load_and_validate(original, case)
        profile_keys = [key for key in original.files if key.startswith('input_profile_')]
        for key in (*PARENT_FIELDS, *profile_keys, *(key for key in original.files if '_network_' in key)):
            np.testing.assert_array_equal(resource[key], original[key], err_msg=key)
        graphs = [load_graph(resource, graph) for graph in range(GRAPH_COUNT)]
        candidate_graphs = [[engine.add_local_return(network, aligned) for network, _ in graphs]
                            for _, aligned in TREATMENTS]
        check_equal_contact_maps(candidate_graphs)

        def integrate(network, controls):
            return engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise, **MODEL, **controls)

        replay_report = parent.parent.check_replay(resource, integrate(*graphs[0])) if replay else None
        if replay_report:
            print(json.dumps(dict(status='exact_resource_replay', **replay_report)), flush=True)
        settings = dict(local_convergence_edge_weight_ns=engine.EDGE_WEIGHT_NS,
                        local_convergence_delays_s=engine.LOCAL_DELAYS_S,
                        local_convergence_seed_salt=engine.TARGET_SEED_SALT)
        header = {key: resource[key] for key in (*PARENT_FIELDS, *profile_keys)}
        variants = [dict(baseline, reused=True, network_runs=0)]
        for (name, aligned), options in zip(TREATMENTS, candidate_graphs, strict=True):
            archive = dict(header, **MODEL, **settings, variant_name=name, local_arrival_aligned=aligned,
                           source_sha256=fingerprint['driver_sha256'], engine_sha256=fingerprint['engine_sha256'],
                           parent_resource_archive_path=case['resource_path'], parent_resource_archive_sha256=case['resource_sha256'],
                           dt_s=p.dt_s, refractory_s=p.refractory_s)
            graph_targets = []
            for graph, ((network, targets), (_, controls)) in enumerate(zip(options, graphs, strict=True)):
                prefix = f'outer_graph{graph}_'
                archive.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
                archive[prefix + 'additional_dc_by_unit_pa'] = resource[prefix + 'additional_dc_by_unit_pa']
                archive[prefix + 'local_convergence_targets'] = np.asarray(targets, dtype=int)
                pack_result(archive, prefix, integrate(network, controls))
                graph_targets.append(targets)
            output = out / 'raw' / f'{tag}_{name}_outer_raw.npz'
            atomic_savez(output, archive)
            variants.append(dict(name=name, raw_path=str(output), raw_sha256=digest(output), local_arrival_aligned=aligned,
                                 targets_by_graph=graph_targets, **settings, **MODEL,
                                 reused=False, network_runs=GRAPH_COUNT, simulated_arm=name,
                                 dt_s=p.dt_s, refractory_s=p.refractory_s,
                                 treatment_parameters_json=str(resource['parameters_json'])))
    record = dict(**case, provenance=fingerprint, variants=variants, resource_replay=replay_report)
    save_json(checkpoint, record)
    print(json.dumps(dict(status='case_complete', pair=case['pair'], fold=case['fold'], new_network_runs=4)), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cases, inputs = prepare()
    for case, _ in cases:
        with np.load(case['resource_path'], allow_pickle=False) as raw:
            graphs = [load_graph(raw, index)[0] for index in range(GRAPH_COUNT)]
            check_equal_contact_maps([[engine.add_local_return(network, aligned) for network in graphs]
                                      for _, aligned in TREATMENTS])
    if args.check_only:
        print('Verified all sixteen archived cases and both matched contact maps on all 32 graphs.')
        return
    out = args.output_dir.resolve()
    (out / 'raw').mkdir(parents=True, exist_ok=True)
    metadata = dict(script_sha256=inputs[str(Path(__file__).resolve())], engine_sha256=inputs[str(Path(engine.__file__).resolve())],
                    input_sha256=inputs, variant_names=list(ARMS), local_delays_s=list(engine.LOCAL_DELAYS_S),
                    local_channels=list(engine.LOCAL_CHANNELS), local_edge_weight_ns=engine.EDGE_WEIGHT_NS,
                    local_target_seed_salt=engine.TARGET_SEED_SALT)
    provenance = out / 'execution_provenance.json'
    if provenance.exists() and json.loads(read_json(provenance)) != metadata:
        raise ValueError('Existing results were produced with other sources or settings')
    save_json(provenance, metadata)
    jobs = [(job, out, dict(driver_sha256=metadata['script_sha256'], engine_sha256=metadata['engine_sha256'],
                            resource_sha256=job[0]['resource_sha256'], parent_terminal_case_sha256=job[0]['parent_terminal_case_sha256']),
             index == 0) for index, job in enumerate(cases)]
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, jobs))
    for path, expected in inputs.items():
        assert_hash(path, expected)
    physical = [arm for case in results for arm in case['variants'] if not arm['reused']]
    replay, = [row['resource_replay'] for row in results if row['resource_replay'] is not None]
    run = dict(status='complete', **metadata, network_runs=sum(arm['network_runs'] for arm in physical),
               verification_runs=1, reused_network_runs=32, exact_resource_replay=replay, elapsed_seconds=monotonic() - started,
               case_files_sha256={path.name: digest(path) for path in sorted(out.glob('*_case.json'))},
               raw_output_sha256={str(Path(a['raw_path']).relative_to(out)): a['raw_sha256'] for a in physical},
               scope='Fully paired frozen inputs, matched added same-area terminals, fixed alternative delays, no refitting.')
    if len(run['case_files_sha256']) != 16 or len(run['raw_output_sha256']) != 32 or run['network_runs'] != 64:
        raise ValueError('The run holdings do not match sixteen folds and two complete counterfactuals')
    save_json(out / 'manifest.json', run)
    print(json.dumps({key: run[key] for key in ('status', 'network_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
