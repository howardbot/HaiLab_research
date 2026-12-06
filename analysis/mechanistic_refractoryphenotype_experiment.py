"""Match the shortening of spike recovery clocks across two observed-E allocations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_aftercurrentmatchedgate_experiment as parent
import mechanistic_aftercurrentstategate_experiment as visual
import mechanistic_refractoryphenotype_model as engine
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph, pack_result, read_json, save_json,
)
from mechanistic_recoveryvoltage_experiment import PARENT_FIELDS, load_and_validate
from mechanistic_relayablation_experiment import check_replay, verified


OUT = parent.OUT.with_name('mechanistic_refractoryphenotype')
BASE = parent.VISUAL
SPARSE = 'refractory_sparse_fast_e'
DISTRIBUTED = 'refractory_distributed_fast_e'
ARMS = (BASE, SPARSE, DISTRIBUTED)
STANDARD_STEPS = 18
FAST_REDUCTION_STEPS = 3
SEED_DOMAIN = 0x524546


def allocate(network):
    shape = network['area'].shape
    sparse = np.full(shape, STANDARD_STEPS, dtype=np.int64)
    distributed = sparse.copy()
    for area in range(2):
        limit = network['n_observed']
        e = np.flatnonzero((network['area'][:limit] == area) & ~network['inhibitory'][:limit])
        if len(e) < 2:
            raise ValueError('A comparison requires at least two observed E cells in each area')
        rng = np.random.default_rng(np.random.SeedSequence([int(network['graph_seed']), area, SEED_DOMAIN]))
        order = rng.permutation(e)
        number_fast = max(1, len(e) // 3)
        sparse[order[:number_fast]] -= FAST_REDUCTION_STEPS
        common, extra = divmod(FAST_REDUCTION_STEPS * number_fast, len(e))
        distributed[order] -= common
        distributed[order[:extra]] -= 1
        assert sparse[e].sum() == distributed[e].sum()
    return {SPARSE: sparse, DISTRIBUTED: distributed}


def prepare():
    inputs = {}
    manifest_path, delivery_path = (verified(parent.OUT / name, None, inputs)
                                    for name in ('manifest.json', 'delivery_manifest.json'))
    manifest, delivery = (json.loads(read_json(path)) for path in (manifest_path, delivery_path))
    assert manifest['status'] == 'complete' and delivery['validation'] == 'PASS' and delivery['paired_graphs'] == 32
    for path, expected in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        verified(ROOT / path, expected, inputs)
    for path, expected in manifest['input_sha256'].items():
        if Path(path).suffix in ('.py', '.mat'):
            verified(path, expected, inputs)
    cases = []
    for name, expected in sorted(manifest['case_files_sha256'].items()):
        path = verified(parent.OUT / name, expected, inputs)
        case = json.loads(read_json(path))
        baseline, = [arm for arm in case.pop('variants') if arm['name'] == BASE]
        verified(baseline['raw_path'], baseline['raw_sha256'], inputs)
        for stem in ('source', 'resource', 'parent_fit', 'parent_visual_case'):
            verified(case[stem + '_path'], case[stem + '_sha256'], inputs)
        case.pop('provenance')
        case.pop('resource_replay')
        case.update(parent_matched_gate_case_path=str(path), parent_matched_gate_case_sha256=expected)
        cases.append((case, baseline))
    assert len(cases) == len({(case['pair'], case['fold']) for case, _ in cases}) == 16
    for path in (__file__, engine.__file__, visual.__file__, visual.state.__file__, visual.waveform.__file__):
        verified(path, None, inputs)
    return cases, inputs


def run_case(job):
    (case, baseline), output, fingerprint, replay = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    checkpoint = output / f'{tag}_case.json'
    if checkpoint.exists():
        saved = json.loads(read_json(checkpoint))
        assert saved['provenance'] == fingerprint, f'Incompatible checkpoint: {checkpoint}'
        for arm in saved['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
        return saved
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(baseline['raw_path'], allow_pickle=False) as reference):
        p, mechanism, pulses, rise = load_and_validate(source, case)
        assert p.dt_s == .0001 and p.refractory_s == .0018
        profile_keys = [key for key in source.files if key.startswith('input_profile_')]
        common = (*PARENT_FIELDS, *profile_keys)
        for key in (*common, *(key for key in source.files if '_network_' in key)):
            np.testing.assert_array_equal(reference[key], source[key], err_msg=key)
        graphs = [load_graph(reference, index) for index in range(GRAPH_COUNT)]
        timing = [visual.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], visual.SPEED)
                  for _, controls in graphs]
        allocations = [allocate(graph) for graph, _ in graphs]

        def integrate(graph_index, ref_steps):
            graph, controls = graphs[graph_index]
            return engine.simulate(graph, p, pulses, mechanism=mechanism, tau_by_area=rise, **visual.MODEL, **controls,
                                   earlier_waveform=timing[graph_index], state_threshold=visual.state.THRESHOLD,
                                   refractory_steps_by_unit=ref_steps)

        replay_report = None
        if replay:
            standard = np.full(len(graphs[0][0]['area']), STANDARD_STEPS, dtype=np.int64)
            replay_report = check_replay(reference, integrate(0, standard))
            print(json.dumps(dict(status='exact_reference_replay', **replay_report)), flush=True)
        shared = dict({key: reference[key] for key in common}, **visual.MODEL,
                      source_sha256=fingerprint['driver_sha256'], engine_sha256=fingerprint['engine_sha256'],
                      dt_s=p.dt_s, refractory_s=p.refractory_s,
                      aftercurrent_state_threshold=visual.state.THRESHOLD,
                      parent_visual_archive_path=baseline['raw_path'], parent_visual_archive_sha256=baseline['raw_sha256'])
        for index, (network, _) in enumerate(graphs):
            prefix = f'outer_graph{index}_'
            shared.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
            shared[prefix + 'additional_dc_by_unit_pa'] = reference[prefix + 'additional_dc_by_unit_pa']
        variants = [dict(baseline, reused=True, network_runs=0)]
        for arm in ARMS[1:]:
            archive = dict(shared, variant_name=arm)
            for index, allocation in enumerate(allocations):
                prefix = f'outer_graph{index}_'
                result = integrate(index, allocation[arm])
                for key in ('aftercurrent_state_exc_drive', 'clockrefine_noise_end_private', 'clockrefine_noise_end_global',
                            'clockrefine_noise_end_regional'):
                    np.testing.assert_array_equal(result[key], reference[prefix + key], err_msg=key)
                pack_result(archive, prefix, result)
            raw = output / 'raw' / f'{tag}_{arm}_outer_raw.npz'
            atomic_savez(raw, archive)
            variants.append(dict(name=arm, raw_path=str(raw), raw_sha256=digest(raw), **visual.MODEL, reused=False,
                                 simulated_arm=arm, network_runs=GRAPH_COUNT, dt_s=p.dt_s, refractory_s=p.refractory_s,
                                 treatment_parameters_json=str(reference['parameters_json'])))
    row = dict(case, provenance=fingerprint, variants=variants, resource_replay=replay_report)
    save_json(checkpoint, row)
    print(json.dumps(dict(status='case_complete', pair=case['pair'], fold=case['fold'], new_network_runs=4)), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cases, inputs = prepare()
    if args.check_only:
        print(f'Verified {len(cases)} frozen paired cases')
        return
    out = args.output_dir.resolve()
    (out / 'raw').mkdir(parents=True, exist_ok=True)
    metadata = dict(script_sha256=inputs[str(Path(__file__).resolve())],
                    engine_sha256=inputs[str(Path(engine.__file__).resolve())], input_sha256=inputs,
                    variant_names=list(ARMS), standard_ref_steps=STANDARD_STEPS, fast_reduction_steps=FAST_REDUCTION_STEPS,
                    allocation_seed_domain=SEED_DOMAIN, support='observed E only')
    provenance = out / 'execution_provenance.json'
    if provenance.exists() and json.loads(read_json(provenance)) != metadata:
        raise ValueError('Existing results used different sources or settings')
    save_json(provenance, metadata)
    jobs = [(row, out, dict(driver_sha256=metadata['script_sha256'], engine_sha256=metadata['engine_sha256'],
                           parent_matched_gate_case_sha256=row[0]['parent_matched_gate_case_sha256'],
                           visual_sha256=row[1]['raw_sha256']), index == 0)
            for index, row in enumerate(cases)]
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    for path, expected in inputs.items():
        assert_hash(path, expected)
    new = [arm for record in records for arm in record['variants'] if not arm['reused']]
    replay, = [row['resource_replay'] for row in records if row['resource_replay'] is not None]
    manifest = dict(status='complete', **metadata, network_runs=sum(arm['network_runs'] for arm in new),
                    reused_network_runs=32, verification_runs=1, exact_resource_replay=replay,
                    case_files_sha256={path.name: digest(path) for path in sorted(out.glob('*_case.json'))},
                    raw_output_sha256={str(Path(arm['raw_path']).relative_to(out)): arm['raw_sha256'] for arm in new},
                    elapsed_seconds=monotonic() - started,
                    scope='Sparse versus distributed observed-E spike recovery clocks. Their per-area nominal '
                          'reduction budgets and permissive integration windows are matched.')
    assert (len(manifest['case_files_sha256']), len(manifest['raw_output_sha256']), manifest['network_runs']) == (16, 32, 64)
    save_json(out / 'manifest.json', manifest)
    print(json.dumps({key: manifest[key] for key in ('status', 'network_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
