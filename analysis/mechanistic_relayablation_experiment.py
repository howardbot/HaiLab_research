"""Remove directional hidden-to-observed terminals on fixed CIP–V3A networks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_resourcerecovery_experiment as previous
import mechanistic_resourcerecovery_model as engine
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph, pack_result, read_json, save_json,
)
from mechanistic_recoveryvoltage_experiment import PARENT_FIELDS, load_and_validate


PARENT = previous.OUT
OUT = PARENT.with_name('mechanistic_relayablation')
TO_CIP = ('direct_ff', 'ff_from_relay')
TO_V3A = ('direct_fb', 'fb_from_relay')
ARMS = (('resource_recovery_e', ()), ('without_v3a_to_cip', TO_CIP),
        ('without_cip_to_v3a', TO_V3A), ('without_crossarea', TO_CIP + TO_V3A))
WEIGHTS = ('active_weights_exc_ns', 'active_weights_inh_ns')
MODEL = dict(recovery_scope='e', recovery_history=False, recovery_input=True, resource_aftercurrent=True)


def verified(path, expected, hashes):
    path = Path(path).resolve()
    actual = hashes.get(str(path))
    if actual is None:
        actual = hashes[str(path)] = digest(path)
    if expected is not None and expected != actual:
        raise ValueError(f'Archive changed: {path}')
    return path


def check_parent():
    hashes = {}
    manifest_path, delivery_path = [verified(PARENT / name, None, hashes)
                                    for name in ('manifest.json', 'delivery_manifest.json')]
    manifest, delivery = [json.loads(read_json(path)) for path in (manifest_path, delivery_path)]
    if manifest['status'] != 'complete' or delivery['validation'] != 'PASS' or delivery['folds'] != 16:
        raise ValueError('The resource experiment is incomplete')
    for name, expected in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        verified(ROOT / name, expected, hashes)
    verified(previous.__file__, manifest['script_sha256'], hashes)
    verified(engine.__file__, manifest['engine_sha256'], hashes)
    for name, expected in manifest['input_sha256'].items():
        if Path(name).suffix == '.mat':
            verified(name, expected, hashes)
    cases = []
    for name, expected in sorted(manifest['case_files_sha256'].items()):
        path = verified(PARENT / name, expected, hashes)
        parent = json.loads(read_json(path))
        resource, = [arm for arm in parent.pop('variants') if arm['name'] == ARMS[0][0]]
        raw = Path(resource['raw_path'])
        if resource['reused'] or any(resource[k] != v for k, v in MODEL.items()):
            raise ValueError('Expected the new resource arm of the parent')
        expected_raw = manifest['raw_output_sha256'][str(raw.relative_to(PARENT))]
        if expected_raw != resource['raw_sha256']:
            raise ValueError('Resource archive digest differs from the parent inventory')
        verified(raw, expected_raw, hashes)
        for stem in ('source', 'parent_fit'):
            verified(parent[stem+'_path'], parent[stem+'_sha256'], hashes)
        parent.pop('provenance')
        parent.pop('synaptic_replay')
        cases.append(dict(**parent, parent_resource_case_path=str(path), parent_resource_case_sha256=expected,
                          resource_path=str(raw), resource_sha256=expected_raw))
    if len(cases) != 16 or len({(row['pair'], row['fold']) for row in cases}) != 16:
        raise ValueError('Expected sixteen unique paired archive cases')
    return cases, hashes


def remove_terminals(network, requested):
    names = list(map(str, network['channel_names']))
    counts = {channel: 0 for channel in requested}
    masked = dict(network)
    for field in WEIGHTS:
        weights = network[field].copy()
        for channel in requested:
            index = names.index(channel)
            counts[channel] += int(np.count_nonzero(weights[index]))
            weights[index] = 0
        masked[field] = weights
    return masked, counts


def check_replay(resource, result):
    prefix = 'outer_graph0_'
    fields = [key.removeprefix(prefix) for key in resource.files if key.startswith(prefix)
              and not key.startswith(prefix + 'network_') and key != prefix + 'additional_dc_by_unit_pa']
    if len(fields) < 130 or not set(fields) <= result.keys():
        raise ValueError('Missing archived physical replay fields')
    for key in fields:
        np.testing.assert_array_equal(result[key], resource[prefix + key], err_msg=key)
    return dict(graph=0, identical_fields=len(fields))


def run_case(job):
    case, out, provenance, replay = job
    tag = f"{case['pair'].replace('/', '_')}_fold{case['fold']}"
    checkpoint = out / f'{tag}_case.json'
    if checkpoint.exists():
        record = json.loads(read_json(checkpoint))
        if record['provenance'] != provenance:
            raise ValueError(f'Case provenance differs: {checkpoint}')
        for arm in record['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
        return record

    assert_hash(case['resource_path'], case['resource_sha256'])
    with (np.load(case['source_path'], allow_pickle=False) as hard,
          np.load(case['resource_path'], allow_pickle=False) as resource):
        p, mechanism, pulses, rise = load_and_validate(hard, case)
        if str(resource['variant_name']) != ARMS[0][0]:
            raise ValueError('Unexpected resource archive')
        physical = [key for key in hard.files if '_network_' in key or key.startswith('input_profile_')]
        for key in (*PARENT_FIELDS, *physical):
            np.testing.assert_array_equal(resource[key], hard[key], err_msg=key)
        graphs = [load_graph(resource, graph) for graph in range(GRAPH_COUNT)]

        def simulate(network, controls):
            return engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise, **MODEL, **controls)

        replay_report = check_replay(resource, simulate(*graphs[0])) if replay else None
        if replay_report:
            print(json.dumps(dict(status='exact_resource_replay', **replay_report)), flush=True)
        base = dict(raw_path=case['resource_path'], raw_sha256=case['resource_sha256'], simulated_arm=ARMS[0][0])
        runs = {(): base}
        variants = []
        common = dict(dt_s=p.dt_s, refractory_s=p.refractory_s, treatment_parameters_json=str(resource['parameters_json']))
        for name, requested in ARMS:
            masks = [remove_terminals(network, requested) for network, _ in graphs]
            per_graph = [counts for _, counts in masks]
            removed = tuple(c for c in requested if any(counts[c] > 0 for counts in per_graph))
            reused = removed in runs
            if not reused:
                header = {key:resource[key] for key in (*PARENT_FIELDS, *(k for k in physical if k.startswith('input_profile_')))}
                archive = dict(header, **MODEL, source_sha256=provenance['driver_sha256'],
                               engine_sha256=provenance['engine_sha256'], variant_name=name,
                               parent_resource_archive_path=case['resource_path'],
                               parent_resource_archive_sha256=case['resource_sha256'],
                               removed_terminal_channels=np.asarray(removed), dt_s=p.dt_s, refractory_s=p.refractory_s)
                for index, ((network, _), (_, controls)) in enumerate(zip(masks, graphs, strict=True)):
                    prefix = f'outer_graph{index}_'
                    archive.update({prefix+'network_'+key: value for key,value in network.items() if key != 'n_observed'})
                    archive[prefix+'additional_dc_by_unit_pa'] = resource[prefix+'additional_dc_by_unit_pa']
                    pack_result(archive,prefix,simulate(network,controls))
                output = out/'raw'/f'{tag}_{name}_outer_raw.npz'
                atomic_savez(output, archive)
                runs[removed] = dict(raw_path=str(output), raw_sha256=digest(output), simulated_arm=name)
            variants.append(dict(name=name, requested_terminal_channels=list(requested), removed_terminal_channels=list(removed),
                                 removed_edge_counts_by_graph=per_graph, network_runs=0 if reused else GRAPH_COUNT,
                                 reused=reused, **common, **MODEL, **runs[removed]))
    record = dict(**case, provenance=provenance, variants=variants, resource_replay=replay_report)
    save_json(checkpoint, record)
    print(json.dumps(dict(status='case_complete', pair=case['pair'], fold=case['fold'], fresh=sum(not a['reused'] for a in variants))), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cases, hashes = check_parent()
    driver_path = verified(__file__, None, hashes)
    if args.check_only:
        print('Verified all 16 resource and original archive cases.')
        return
    out = args.output_dir.resolve()
    (out/'raw').mkdir(parents=True, exist_ok=True)
    execution = dict(script_sha256=hashes[str(driver_path)], engine_sha256=hashes[str(Path(engine.__file__).resolve())],
                     input_sha256=hashes, variant_names=[name for name,_ in ARMS])
    preflight = out/'execution_provenance.json'
    if preflight.exists() and json.loads(read_json(preflight)) != execution:
        raise ValueError('Existing output was produced with different inputs')
    save_json(preflight, execution)
    started = time.monotonic()
    jobs = [(case, out, dict(driver_sha256=execution['script_sha256'], engine_sha256=execution['engine_sha256'],
                            parent_resource_case_sha256=case['parent_resource_case_sha256'],
                            resource_sha256=case['resource_sha256']), i == 0) for i,case in enumerate(cases)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, jobs))
    for name, expected in hashes.items():
        assert_hash(name, expected)
    fresh = [arm for row in results for arm in row['variants'] if not arm['reused']]
    replay, = [row['resource_replay'] for row in results if row['resource_replay']]
    manifest = dict(status='complete', **execution,
        case_files_sha256={p.name:digest(p) for p in sorted(out.glob('*_case.json'))},
        raw_output_sha256={str(Path(a['raw_path']).relative_to(out)):a['raw_sha256'] for a in fresh},
        network_runs=sum(a['network_runs'] for a in fresh), verification_runs=1, exact_resource_replay=replay,
        reused_network_runs=GRAPH_COUNT * (len(results)*len(ARMS)-len(fresh)),
        elapsed_seconds=time.monotonic()-started,
        scope='Fixed-dose terminal-only direction ablations in previously explored outer folds. No refitting.')
    if len(manifest['case_files_sha256']) != 16 or len(manifest['raw_output_sha256']) != len(fresh):
        raise ValueError('The case and simulated archive inventories disagree')
    save_json(out/'manifest.json',manifest)
    print(json.dumps({k:manifest[k] for k in ('status','network_runs','reused_network_runs','verification_runs','elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
