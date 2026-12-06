"""Compare fixed aftercurrent heterogeneity with and without visual-response ordering."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_aftercurrentheterogeneity_model as engine
import mechanistic_localconvergence_experiment as parent
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph, pack_result, read_json, save_json,
)
from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_recoveryvoltage_experiment import PARENT_FIELDS, load_and_validate
from mechanistic_relayablation_experiment import check_replay, verified


OUT = parent.OUT.with_name('mechanistic_aftercurrentheterogeneity')
BASE = parent.BASE
SHUFFLED = 'aftercurrent_gain_shuffled'
RANKED = 'aftercurrent_gain_visual_rank'
ARMS = (BASE, SHUFFLED, RANKED)
MODEL = parent.MODEL
HIGH_GAIN = 1.30
SEED_SALT = 89101
RANK_WINDOWS_S = ((-.10, -.05), (.05, .10))


def prepare():
    inputs = {}
    run_path, delivery_path = [verified(parent.OUT / name, None, inputs)
                               for name in ('manifest.json', 'delivery_manifest.json')]
    run, delivery = [json.loads(read_json(path)) for path in (run_path, delivery_path)]
    if run['status'] != 'complete' or delivery['validation'] != 'PASS' or delivery['paired_graphs'] != 32:
        raise ValueError('Expected the verified local-convergence experiment with all 32 graphs')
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
        for stem in ('resource', 'source', 'parent_fit', 'parent_resource_case', 'parent_relay_case', 'parent_terminal_case'):
            verified(inherited[stem + '_path'], inherited[stem + '_sha256'], inputs)
        case = dict(inherited, parent_local_case_path=str(path), parent_local_case_sha256=expected)
        cases.append((case, baseline))
    if len(cases) != 16 or len({(case['pair'], case['fold']) for case, _ in cases}) != 16:
        raise ValueError('The frozen recording splits are incomplete')
    for path in (__file__, engine.__file__):
        verified(path, None, inputs)
    return cases, inputs


def assign(network, parameters, steps, trials, units, weights):
    """Assign identical populations of high and low gains using synthetic activity or a seeded draw."""
    n = len(network['area'])
    eligible = engine.feedback_units(network)
    rates = []
    for low, high in RANK_WINDOWS_S:
        first, end = np.rint((np.asarray([low, high]) - parameters.start_s) / parameters.dt_s).astype(int)
        include = (first <= steps) & (steps < end)
        votes = np.bincount(units[include], weights=weights[trials[include]], minlength=n)
        rates.append(votes / (high - low))
    contrast = np.zeros(n)
    contrast[eligible] = (rates[1] - rates[0])[eligible]
    values = {name: np.ones(n) for name in ARMS[1:]}
    selected = {name: [] for name in ARMS[1:]}
    rng = np.random.default_rng(np.random.SeedSequence([int(network['graph_seed']), SEED_SALT]))
    for area in range(2):
        cells = eligible[network['area'][eligible] == area]
        if cells.size < 2:
            continue
        high_count = (len(cells) + 2) // 3
        low_gain = 1. - (HIGH_GAIN - 1.) * high_count / (len(cells) - high_count)
        picks = {SHUFFLED: rng.choice(cells, high_count, replace=False),
                 RANKED: cells[np.lexsort((cells, -contrast[cells]))[:high_count]]}
        for name, targets in picks.items():
            gain = values[name]
            gain[cells] = low_gain
            gain[targets] = HIGH_GAIN
            selected[name].extend(np.sort(targets).tolist())
            np.testing.assert_allclose(gain[cells].mean(), 1., rtol=0., atol=1e-14)
        np.testing.assert_array_equal(np.sort(values[SHUFFLED][cells]), np.sort(values[RANKED][cells]))
    return values, contrast, selected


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
        weights = balanced_weights(*(resource['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        gains = []
        for graph, (network, _) in enumerate(graphs):
            prefix = f'outer_graph{graph}_'
            spike_fields = (resource[prefix + 'spike_' + name] for name in ('step', 'trial', 'unit'))
            gains.append(assign(network, p, *spike_fields, weights))

        def integrate(network, controls, **treatment):
            return engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise, **MODEL, **controls, **treatment)

        replay_report = check_replay(resource, integrate(*graphs[0], aftercurrent_gain_by_unit=np.ones(len(graphs[0][0]['area'])))) if replay else None
        if replay_report:
            print(json.dumps(dict(status='exact_unit_gain_replay', **replay_report)), flush=True)
        header = {key: resource[key] for key in (*PARENT_FIELDS, *profile_keys)}
        variants = [dict(baseline, reused=True, network_runs=0)]
        for name in ARMS[1:]:
            archive = dict(header, **MODEL, variant_name=name, aftercurrent_high_gain=HIGH_GAIN,
                           aftercurrent_gain_seed_salt=SEED_SALT, aftercurrent_rank_windows_s=RANK_WINDOWS_S,
                           source_sha256=fingerprint['driver_sha256'], engine_sha256=fingerprint['engine_sha256'],
                           parent_resource_archive_path=case['resource_path'], parent_resource_archive_sha256=case['resource_sha256'],
                           dt_s=p.dt_s, refractory_s=p.refractory_s)
            targets = []
            for graph, ((network, controls), (gain, contrast, selected)) in enumerate(zip(graphs, gains, strict=True)):
                prefix = f'outer_graph{graph}_'
                archive.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
                archive[prefix + 'additional_dc_by_unit_pa'] = resource[prefix + 'additional_dc_by_unit_pa']
                archive[prefix + 'aftercurrent_gain_by_unit'] = gain[name]
                archive[prefix + 'aftercurrent_gain_visual_contrast_hz'] = contrast
                archive[prefix + 'aftercurrent_gain_high_units'] = np.asarray(selected[name], dtype=int)
                pack_result(archive, prefix, integrate(network, controls, aftercurrent_gain_by_unit=gain[name]))
                targets.append(selected[name])
            output = out / 'raw' / f'{tag}_{name}_outer_raw.npz'
            atomic_savez(output, archive)
            variants.append(dict(name=name, raw_path=str(output), raw_sha256=digest(output), high_gain_units_by_graph=targets,
                                 aftercurrent_high_gain=HIGH_GAIN, **MODEL, reused=False, network_runs=GRAPH_COUNT,
                                 simulated_arm=name, dt_s=p.dt_s, refractory_s=p.refractory_s,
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
    if args.check_only:
        print(f'Verified {len(cases)} frozen paired cases')
        return
    out = args.output_dir.resolve()
    (out / 'raw').mkdir(parents=True, exist_ok=True)
    metadata = dict(script_sha256=inputs[str(Path(__file__).resolve())], engine_sha256=inputs[str(Path(engine.__file__).resolve())],
                    input_sha256=inputs, variant_names=list(ARMS), high_gain=HIGH_GAIN, shuffle_seed_salt=SEED_SALT,
                    rank_windows_s=list(map(list, RANK_WINDOWS_S)))
    provenance = out / 'execution_provenance.json'
    if provenance.exists() and json.loads(read_json(provenance)) != metadata:
        raise ValueError('Existing results were produced with other sources or settings')
    save_json(provenance, metadata)
    jobs = [(job, out, dict(driver_sha256=metadata['script_sha256'], engine_sha256=metadata['engine_sha256'],
                            resource_sha256=job[0]['resource_sha256'], parent_local_case_sha256=job[0]['parent_local_case_sha256']),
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
               scope='Fixed mean-preserving aftercurrent heterogeneity assigned from simulated response ranks or seeded draw.')
    if len(run['case_files_sha256']) != 16 or len(run['raw_output_sha256']) != 32 or run['network_runs'] != 64:
        raise ValueError('The run inventory does not match the two fully paired comparisons')
    save_json(out / 'manifest.json', run)
    print(json.dumps({key: run[key] for key in ('status', 'network_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
