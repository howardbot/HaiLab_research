"""Compare local and uniform routing at matched synthetic phase recruitment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_aftercurrentlocalgate_experiment as parent
import mechanistic_aftercurrentmatchedgate_calibration as calibration
import mechanistic_aftercurrentmatchedgate_model as engine
import mechanistic_aftercurrentmatchedgate_state as state
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph, pack_result, read_json, save_json,
)
from mechanistic_recoveryvoltage_experiment import PARENT_FIELDS, load_and_validate
from mechanistic_relayablation_experiment import check_replay, verified


OUT = parent.OUT.with_name('mechanistic_aftercurrentmatchedgate')
BASE, VISUAL = parent.BASE, parent.VISUAL
LOCAL = 'aftercurrent_phase_matched_local'
UNIFORM = 'aftercurrent_phase_matched_uniform'
ARMS = (BASE, VISUAL, LOCAL, UNIFORM)
MODES = {LOCAL: 'local', UNIFORM: 'uniform'}
MODEL = parent.MODEL


def prepare():
    hashes = {}
    run_path, delivery_path = (verified(parent.OUT / name, None, hashes)
                               for name in ('manifest.json', 'delivery_manifest.json'))
    run, delivery = (json.loads(read_json(path)) for path in (run_path, delivery_path))
    assert run['status'] == 'complete' and delivery['validation'] == 'PASS' and delivery['paired_graphs'] == 32
    for path, expected in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        verified(ROOT / path, expected, hashes)
    for path, expected in run['input_sha256'].items():
        if Path(path).suffix in ('.py', '.mat'):
            verified(path, expected, hashes)
    cases = []
    for name, expected in sorted(run['case_files_sha256'].items()):
        path = verified(parent.OUT / name, expected, hashes)
        row = json.loads(read_json(path))
        arms = {entry['name']: entry for entry in row.pop('variants')}
        baseline, visual = (arms[arm] for arm in (BASE, VISUAL))
        assert (baseline['raw_path'], baseline['raw_sha256']) == (row['resource_path'], row['resource_sha256'])
        for arm in (baseline, visual):
            verified(arm['raw_path'], arm['raw_sha256'], hashes)
        for field in ('source', 'resource', 'parent_fit', 'parent_visual_case'):
            verified(row[field + '_path'], row[field + '_sha256'], hashes)
        row.pop('provenance')
        row.pop('resource_replay')
        row.update(parent_local_gate_case_path=str(path), parent_local_gate_case_sha256=expected)
        cases.append((row, baseline, visual))
    assert len(cases) == len({(row['pair'], row['fold']) for row, *_ in cases}) == 16
    for path in (__file__, engine.__file__, state.__file__, calibration.__file__, parent.waveform.__file__):
        verified(path, None, hashes)
    return cases, hashes


def disabled(plan):
    return dict(plan, share_by_bin_area=np.zeros_like(plan['share_by_bin_area']),
                threshold_pa_by_bin_area=np.full_like(plan['threshold_pa_by_bin_area'], np.inf),
                tie_enabled_by_bin_area=np.zeros_like(plan['tie_enabled_by_bin_area']))


def run_case(job):
    (case, baseline, visual), out, fingerprint, replay = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    checkpoint = out / f'{tag}_case.json'
    if checkpoint.exists():
        saved = json.loads(read_json(checkpoint))
        if fingerprint != saved['provenance']:
            raise ValueError(f'Incompatible checkpoint: {checkpoint}')
        for arm in saved['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
        return saved

    with (np.load(case['source_path'], allow_pickle=False) as original,
          np.load(baseline['raw_path'], allow_pickle=False) as resource,
          np.load(visual['raw_path'], allow_pickle=False) as regional):
        p, mechanism, pulses, rise = load_and_validate(original, case)
        profile_keys = [key for key in original.files if key.startswith('input_profile_')]
        common = (*PARENT_FIELDS, *profile_keys)
        for key in (*common, *(key for key in original.files if '_network_' in key)):
            np.testing.assert_array_equal(resource[key], original[key], err_msg=key)
        graphs = [load_graph(resource, graph) for graph in range(GRAPH_COUNT)]
        plans = [calibration.calibrate(resource, regional, graph) for graph in range(GRAPH_COUNT)]
        waveforms = [parent.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], parent.SPEED)
                     for _, controls in graphs]

        def integrate(graph, plan, mode):
            network, controls = graphs[graph]
            return engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise, **MODEL, **controls,
                                   earlier_waveform=waveforms[graph], gate_plan=plan, selection_mode=mode)

        replay_report = None
        if replay:
            replay_report = {}
            for mode in MODES.values():
                restored = integrate(0, disabled(plans[0]), mode)
                assert not restored['aftercurrent_state_uses_earlier'].any()
                replay_report[mode] = check_replay(resource, restored)
            print(json.dumps(dict(status='exact_disabled_replay', **replay_report)), flush=True)

        header = {key: resource[key] for key in common}
        variants = [dict(archived, reused=True, network_runs=0) for archived in (baseline, visual)]
        shared = dict(header, **MODEL, source_sha256=fingerprint['driver_sha256'], engine_sha256=fingerprint['engine_sha256'],
                      parent_resource_archive_path=case['resource_path'], parent_resource_archive_sha256=case['resource_sha256'],
                      dt_s=p.dt_s, refractory_s=p.refractory_s)
        for graph, ((network, _), plan) in enumerate(zip(graphs, plans, strict=True)):
            prefix = f'outer_graph{graph}_'
            shared.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
            shared.update({prefix + 'matched_gate_plan_' + key: value for key, value in plan.items()})
            shared[prefix + 'additional_dc_by_unit_pa'] = resource[prefix + 'additional_dc_by_unit_pa']
        for arm, mode in MODES.items():
            archive = dict(shared, variant_name=arm, matched_selection_mode=mode)
            for graph, plan in enumerate(plans):
                packed = integrate(graph, plan, mode)
                np.testing.assert_array_equal(packed['aftercurrent_state_exc_drive'],
                                              regional[f'outer_graph{graph}_aftercurrent_state_exc_drive'])
                for key in ('clockrefine_noise_end_private', 'clockrefine_noise_end_global', 'clockrefine_noise_end_regional'):
                    np.testing.assert_array_equal(packed[key], resource[f'outer_graph{graph}_{key}'], err_msg=key)
                pack_result(archive, f'outer_graph{graph}_', packed)
            output = out / 'raw' / f'{tag}_{arm}_outer_raw.npz'
            atomic_savez(output, archive)
            variants.append(dict(name=arm, raw_path=str(output), raw_sha256=digest(output),
                                 **MODEL, reused=False, network_runs=GRAPH_COUNT, simulated_arm=arm,
                                 matched_selection_mode=mode, dt_s=p.dt_s, refractory_s=p.refractory_s,
                                 treatment_parameters_json=str(resource['parameters_json'])))
    record = dict(case, provenance=fingerprint, variants=variants, resource_replay=replay_report)
    save_json(checkpoint, record)
    print(json.dumps(dict(status='case_complete', pair=case['pair'], fold=case['fold'], new_network_runs=4)), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    rows, inputs = prepare()
    if args.check_only:
        print(f'Verified {len(rows)} frozen paired cases')
        return
    out = args.output_dir.resolve()
    (out / 'raw').mkdir(parents=True, exist_ok=True)
    fingerprints = {name + '_sha256': inputs[str(Path(module.__file__).resolve())]
                    for name, module in dict(engine=engine, state=state, waveform=parent.waveform, calibration=calibration).items()}
    metadata = dict(script_sha256=inputs[str(Path(__file__).resolve())], **fingerprints, input_sha256=inputs,
                    variant_names=list(ARMS), phase_edges_s=calibration.PHASE_EDGES_S.tolist())
    provenance = out / 'execution_provenance.json'
    if provenance.exists() and json.loads(read_json(provenance)) != metadata:
        raise ValueError('Existing results were produced with other sources or settings')
    save_json(provenance, metadata)
    jobs = []
    for i, row in enumerate(rows):
        identity = dict(driver_sha256=metadata['script_sha256'], **fingerprints,
                        resource_sha256=row[0]['resource_sha256'],
                        parent_local_gate_case_sha256=row[0]['parent_local_gate_case_sha256'])
        jobs.append((row, out, identity, i == 0))
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    for path, expected in inputs.items():
        assert_hash(path, expected)
    new = [arm for case in records for arm in case['variants'] if not arm['reused']]
    replay, = [row['resource_replay'] for row in records if row['resource_replay'] is not None]
    manifest = dict(status='complete', **metadata, network_runs=sum(arm['network_runs'] for arm in new),
                    verification_runs=2, reused_network_runs=64, exact_resource_replay=replay,
                    case_files_sha256={path.name: digest(path) for path in sorted(out.glob('*_case.json'))},
                    raw_output_sha256={str(Path(arm['raw_path']).relative_to(out)): arm['raw_sha256'] for arm in new},
                    elapsed_seconds=monotonic() - started,
                    scope='Frozen graph-by-area-by-phase recruitment targets from intact synthetic spikes. '
                          'Select early aftercurrents by local net synaptic transient rank or an independent event hash.')
    assert (len(manifest['case_files_sha256']), len(manifest['raw_output_sha256']), manifest['network_runs']) == (16, 32, 64)
    save_json(out / 'manifest.json', manifest)
    print(json.dumps({key: manifest[key] for key in ('status', 'network_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
