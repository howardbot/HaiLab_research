"""Test presynaptic terminal depression against a fixed synthetic dose control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_relayablation_experiment as parent
import mechanistic_terminaldepression_model as engine
import mechanistic_terminaldepression_synapse as synapse
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph, pack_result, read_json, save_json,
)
from mechanistic_recoveryvoltage_experiment import PARENT_FIELDS, load_and_validate


OUT = parent.OUT.with_name('mechanistic_terminaldepression')
BASE = 'resource_recovery_e'
CUT = 'without_crossarea'
TREATMENTS = (('terminal_static_matched', 'static'), ('terminal_depression', 'depression'))
ARMS = (BASE, *(name for name, _ in TREATMENTS), CUT)
MODEL = parent.MODEL


def prepare():
    resources, hashes = parent.check_parent()
    manifest_path, delivery_path = [parent.verified(parent.OUT / name, None, hashes)
                                    for name in ('manifest.json', 'delivery_manifest.json')]
    run, delivery = (json.loads(read_json(path)) for path in (manifest_path, delivery_path))
    if run['status'] != 'complete' or delivery['validation'] != 'PASS' or delivery['paired_graphs'] != 32:
        raise ValueError('Cross-area ablations are incomplete')
    for name, expected in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        parent.verified(ROOT / name, expected, hashes)
    ablation_cases = {}
    for name, expected in run['case_files_sha256'].items():
        path = parent.verified(parent.OUT / name, expected, hashes)
        row = json.loads(read_json(path))
        arms = {arm['name']: arm for arm in row['variants']}
        for arm in (arms[BASE], arms[CUT]):
            parent.verified(arm['raw_path'], arm['raw_sha256'], hashes)
        ablation_cases[row['pair'], row['fold']] = (str(path), expected, arms[BASE], arms[CUT])

    jobs = []
    for case in resources:
        path, expected, base, cut = ablation_cases[case['pair'], case['fold']]
        if (base['raw_path'], base['raw_sha256']) != (case['resource_path'], case['resource_sha256']):
            raise ValueError('Ablation baseline differs from frozen resource reference')
        jobs.append((dict(case, parent_relay_case_path=path, parent_relay_case_sha256=expected), base, cut))
    for path in (__file__, engine.__file__, synapse.__file__):
        parent.verified(path, None, hashes)
    return jobs, hashes


def contacts(network):
    return {name: int(np.count_nonzero(network['active_weights_exc_ns'][channel]))
            for name, channel in zip(synapse.TERMINALS, synapse.terminal_indices(network), strict=True)}


def copy_inactive(resource, prefix, network, parameters, controls, mode, scale):
    steps = round((parameters.end_s - parameters.start_s) / parameters.dt_s)
    terminals = synapse.TerminalTransmission(network, parameters, steps, controls['n_trials'], mode, scale)
    result = {key.removeprefix(prefix): resource[key] for key in resource.files
              if key.startswith(prefix) and not key.startswith(prefix + 'network_')
              and key != prefix + 'additional_dc_by_unit_pa'}
    return dict(result, **terminals.packed())


def run_case(job):
    (case, base, cut), out, fingerprints, replay = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    checkpoint = out / f'{tag}_case.json'
    if checkpoint.exists():
        record = json.loads(read_json(checkpoint))
        if record['provenance'] != fingerprints:
            raise ValueError(f'Incompatible checkpoint {checkpoint}')
        for arm in record['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
        return record

    with (np.load(case['source_path'], allow_pickle=False) as hard,
          np.load(case['resource_path'], allow_pickle=False) as resource):
        p, mechanism, pulses, rise = load_and_validate(hard, case)
        profile_keys = [key for key in hard.files if key.startswith('input_profile_')]
        for key in (*PARENT_FIELDS, *profile_keys, *(key for key in hard.files if '_network_' in key)):
            np.testing.assert_array_equal(resource[key], hard[key], err_msg=key)
        graphs = [load_graph(resource, index) for index in range(GRAPH_COUNT)]
        counts = [contacts(network) for network, _ in graphs]
        active = [any(count.values()) for count in counts]

        def integrate(network, controls, **treatment):
            return engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise,
                                   **MODEL, **controls, **treatment)

        replay_result = parent.check_replay(resource, integrate(*graphs[0])) if replay else None
        if replay_result:
            print(json.dumps(dict(status='exact_resource_replay', **replay_result)), flush=True)
        summaries = [dict(base, network_runs=0, reused=True)]
        settings = dict(terminal_depression_use_fraction=synapse.USE_FRACTION,
                        terminal_depression_recovery_s=synapse.RECOVERY_S)
        for name, mode in TREATMENTS:
            raw_path, raw_sha256 = base['raw_path'], base['raw_sha256']
            if any(active):
                header = {key: resource[key] for key in (*PARENT_FIELDS, *profile_keys)}
                archive = dict(header, **MODEL, **settings, variant_name=name, terminal_mode=mode,
                               source_sha256=fingerprints['driver_sha256'], engine_sha256=fingerprints['engine_sha256'],
                               parent_resource_archive_path=case['resource_path'], parent_resource_archive_sha256=case['resource_sha256'],
                               dt_s=p.dt_s, refractory_s=p.refractory_s)
                for index, ((network, controls), routed) in enumerate(zip(graphs, active, strict=True)):
                    prefix = f'outer_graph{index}_'
                    scale = None
                    if mode == 'static':
                        spikes = [resource[prefix + key] for key in ('spike_step', 'spike_trial', 'spike_unit')]
                        scale = synapse.archived_mean_scale(network, p, *spikes)
                    result = (integrate(network, controls, terminal_mode=mode, terminal_static_scale=scale) if routed
                              else copy_inactive(resource, prefix, network, p, controls, mode, scale))
                    archive.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
                    archive[prefix + 'additional_dc_by_unit_pa'] = resource[prefix + 'additional_dc_by_unit_pa']
                    pack_result(archive, prefix, result)
                path = out / 'raw' / f'{tag}_{name}_outer_raw.npz'
                atomic_savez(path, archive)
                raw_path, raw_sha256 = str(path), digest(path)
            summaries.append(dict(name=name, terminal_mode=mode, treated_edge_counts_by_graph=counts, **settings,
                                  **MODEL, network_runs=sum(active), reused=not any(active), raw_path=raw_path,
                                  raw_sha256=raw_sha256, simulated_arm=name if any(active) else BASE,
                                  dt_s=p.dt_s, refractory_s=p.refractory_s,
                                  treatment_parameters_json=str(resource['parameters_json'])))
        summaries.append(dict(cut, network_runs=0, reused=True))
    record = dict(**case, provenance=fingerprints, variants=summaries, resource_replay=replay_result)
    save_json(checkpoint, record)
    print(json.dumps(dict(status='case_complete', pair=case['pair'], fold=case['fold'], fresh_runs=2 * sum(active))), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    jobs, inputs = prepare()
    if args.check_only:
        print(f'Verified {len(jobs)} baseline and cross-area ablation cases')
        return
    out = args.output_dir.resolve()
    (out / 'raw').mkdir(parents=True, exist_ok=True)
    metadata = dict(script_sha256=inputs[str(Path(__file__).resolve())], engine_sha256=inputs[str(Path(engine.__file__).resolve())],
                    synapse_sha256=inputs[str(Path(synapse.__file__).resolve())], input_sha256=inputs,
                    variant_names=list(ARMS), use_fraction=synapse.USE_FRACTION, recovery_s=synapse.RECOVERY_S,
                    treated_terminals=list(synapse.TERMINALS))
    provenance = out / 'execution_provenance.json'
    if provenance.exists() and json.loads(read_json(provenance)) != metadata:
        raise ValueError('Existing output was produced with other inputs')
    save_json(provenance, metadata)
    started = monotonic()
    tasks = [(job, out, dict(driver_sha256=metadata['script_sha256'], engine_sha256=metadata['engine_sha256'],
                             synapse_sha256=metadata['synapse_sha256'], resource_sha256=job[0]['resource_sha256'],
                             parent_relay_case_sha256=job[0]['parent_relay_case_sha256']), index == 0)
             for index, job in enumerate(jobs)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, tasks))
    for path, expected in inputs.items():
        assert_hash(path, expected)
    fresh = [arm for row in results for arm in row['variants'] if not arm['reused']]
    networks = sum(arm['network_runs'] for arm in fresh)
    replay, = [row['resource_replay'] for row in results if row['resource_replay']]
    manifest = dict(status='complete', **metadata, network_runs=networks, verification_runs=1,
                    reused_network_runs=GRAPH_COUNT * len(results) * len(ARMS) - networks,
                    exact_resource_replay=replay, elapsed_seconds=monotonic() - started,
                    case_files_sha256={path.name: digest(path) for path in sorted(out.glob('*_case.json'))},
                    raw_output_sha256={str(Path(a['raw_path']).relative_to(out)): a['raw_sha256'] for a in fresh},
                    scope='Fixed terminal depression versus a source-history-independent attained scale from an intact synthetic run. No real-data refitting.')
    if len(manifest['case_files_sha256']) != len(jobs) or networks != 52:
        raise ValueError('Unexpected matched intervention inventory')
    save_json(out / 'manifest.json', manifest)
    print(json.dumps({key: manifest[key] for key in ('status', 'network_runs', 'reused_network_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
