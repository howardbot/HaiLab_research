"""Compare visual-state-gated earlier currents with two frozen controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_aftercurrenttiming_experiment as parent
import mechanistic_aftercurrentstategate_model as engine
import mechanistic_aftercurrentstategate_state as state
import mechanistic_aftercurrenttiming_waveform as waveform
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph, pack_result, read_json, save_json,
)
from mechanistic_recoveryvoltage_experiment import PARENT_FIELDS, load_and_validate
from mechanistic_relayablation_experiment import check_replay, verified


OUT = parent.OUT.with_name('mechanistic_aftercurrentstategate')
BASE = parent.BASE
EARLIER = parent.EARLIER
GATED = 'aftercurrent_visual_state_gated'
ARMS = (BASE, EARLIER, GATED)
MODEL = parent.MODEL
SPEED = parent.SPEEDS[EARLIER]


def prepare():
    inputs = {}
    run_path, delivery_path = [verified(parent.OUT / name, None, inputs)
                               for name in ('manifest.json', 'delivery_manifest.json')]
    run, delivery = [json.loads(read_json(path)) for path in (run_path, delivery_path)]
    if run['status'] != 'complete' or delivery['validation'] != 'PASS' or delivery['paired_graphs'] != 32:
        raise ValueError('Expected the verified aftercurrent timing experiment with all 32 graphs')
    for name, expected in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        verified(ROOT / name, expected, inputs)
    for path, expected in run['input_sha256'].items():
        if Path(path).suffix in ('.py', '.mat'):
            verified(path, expected, inputs)
    cases = []
    for name, expected in sorted(run['case_files_sha256'].items()):
        path = verified(parent.OUT / name, expected, inputs)
        inherited = json.loads(read_json(path))
        archived = {arm['name']: arm for arm in inherited.pop('variants')}
        baseline, earlier = (archived[arm] for arm in (BASE, EARLIER))
        verified(earlier['raw_path'], earlier['raw_sha256'], inputs)
        inherited.pop('provenance')
        inherited.pop('resource_replay')
        if (baseline['raw_path'], baseline['raw_sha256']) != (inherited['resource_path'], inherited['resource_sha256']):
            raise ValueError('The archived baseline is not the intact resource arm')
        for stem in ('resource', 'source', 'parent_fit', 'parent_resource_case', 'parent_relay_case', 'parent_terminal_case', 'parent_local_case', 'parent_heterogeneity_case'):
            verified(inherited[stem + '_path'], inherited[stem + '_sha256'], inputs)
        case = dict(inherited, parent_timing_case_path=str(path), parent_timing_case_sha256=expected)
        cases.append((case, baseline, earlier))
    if len(cases) != 16 or len({(case['pair'], case['fold']) for case, _, _ in cases}) != 16:
        raise ValueError('The frozen recording splits are incomplete')
    for path in (__file__, engine.__file__, state.__file__, waveform.__file__):
        verified(path, None, inputs)
    return cases, inputs


def always_earlier_result(result, timing):
    """Map the gated engine's fast bank to the always-earlier archive's observation fields."""
    mapped = dict(result,
                  marginalburst_state_trace=np.concatenate((result['aftercurrent_state_earlier_trace'],
                                                            result['marginalburst_state_trace'][:, 3:]), axis=1),
                  marginalburst_state_final=np.concatenate((result['aftercurrent_state_earlier_final'],
                                                            result['marginalburst_state_final'][3:]), axis=0),
                  marginalburst_outward_jump_ratio=np.asarray(timing.outward_ratio),
                  aftercurrent_waveform_taus_s=np.asarray(timing.taus_s),
                  aftercurrent_waveform_jump_scale=np.asarray(timing.jump_scale),
                  aftercurrent_waveform_post_ref_charge_pa_s=np.asarray(timing.post_ref_charge_pa_s))
    assert result['aftercurrent_state_uses_earlier'].all()
    return mapped


def run_case(job):
    (case, baseline, earlier), out, fingerprint, replay = job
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
        def integrate(network, controls, timing, threshold):
            return engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise, **MODEL, **controls,
                                   earlier_waveform=timing, state_threshold=threshold)

        waveforms = [waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], SPEED)
                     for _, controls in graphs]
        replay_report = None
        if replay:
            never = integrate(*graphs[0], waveforms[0], np.inf)
            assert not never['aftercurrent_state_uses_earlier'].any()
            baseline_replay = check_replay(resource, never)
            always = integrate(*graphs[0], waveforms[0], -np.inf)
            with np.load(earlier['raw_path'], allow_pickle=False) as earlier_archive:
                earlier_replay = check_replay(earlier_archive, always_earlier_result(always, waveforms[0]))
            replay_report = dict(disabled=baseline_replay, always_earlier=earlier_replay)
            print(json.dumps(dict(status='exact_gate_extremes_replay', **replay_report)), flush=True)
        header = {key: resource[key] for key in (*PARENT_FIELDS, *profile_keys)}
        variants = [dict(reference, reused=True, network_runs=0) for reference in (baseline, earlier)]
        archive = dict(header, **MODEL, variant_name=GATED, aftercurrent_state_threshold=state.THRESHOLD,
                       source_sha256=fingerprint['driver_sha256'], engine_sha256=fingerprint['engine_sha256'],
                       parent_resource_archive_path=case['resource_path'], parent_resource_archive_sha256=case['resource_sha256'],
                       dt_s=p.dt_s, refractory_s=p.refractory_s)
        for graph, ((network, controls), timing) in enumerate(zip(graphs, waveforms, strict=True)):
            prefix = f'outer_graph{graph}_'
            archive.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
            archive[prefix + 'additional_dc_by_unit_pa'] = resource[prefix + 'additional_dc_by_unit_pa']
            pack_result(archive, prefix, integrate(network, controls, timing, state.THRESHOLD))
        output = out / 'raw' / f'{tag}_{GATED}_outer_raw.npz'
        atomic_savez(output, archive)
        variants.append(dict(name=GATED, raw_path=str(output), raw_sha256=digest(output),
                             aftercurrent_state_threshold=state.THRESHOLD, **MODEL, reused=False, network_runs=GRAPH_COUNT,
                             simulated_arm=GATED, dt_s=p.dt_s, refractory_s=p.refractory_s,
                             treatment_parameters_json=str(resource['parameters_json'])))
    record = dict(**case, provenance=fingerprint, variants=variants, resource_replay=replay_report)
    save_json(checkpoint, record)
    print(json.dumps(dict(status='case_complete', pair=case['pair'], fold=case['fold'], new_network_runs=2)), flush=True)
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
                    waveform_sha256=inputs[str(Path(waveform.__file__).resolve())], input_sha256=inputs,
                    variant_names=list(ARMS), state_sha256=inputs[str(Path(state.__file__).resolve())], state_threshold=state.THRESHOLD)
    provenance = out / 'execution_provenance.json'
    if provenance.exists() and json.loads(read_json(provenance)) != metadata:
        raise ValueError('Existing results were produced with other sources or settings')
    save_json(provenance, metadata)
    jobs = [(job, out, dict(driver_sha256=metadata['script_sha256'], engine_sha256=metadata['engine_sha256'],
                            resource_sha256=job[0]['resource_sha256'], parent_timing_case_sha256=job[0]['parent_timing_case_sha256']),
             index == 0) for index, job in enumerate(cases)]
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, jobs))
    for path, expected in inputs.items():
        assert_hash(path, expected)
    physical = [arm for case in results for arm in case['variants'] if not arm['reused']]
    replay, = [row['resource_replay'] for row in results if row['resource_replay'] is not None]
    run = dict(status='complete', **metadata, network_runs=sum(arm['network_runs'] for arm in physical),
               verification_runs=2, reused_network_runs=64, exact_resource_replay=replay, elapsed_seconds=monotonic() - started,
               case_files_sha256={path.name: digest(path) for path in sorted(out.glob('*_case.json'))},
               raw_output_sha256={str(Path(a['raw_path']).relative_to(out)): a['raw_sha256'] for a in physical},
               scope='Select matched earlier aftercurrent at each trigger when absolute visual excitatory input state is at least .50.')
    if len(run['case_files_sha256']) != 16 or len(run['raw_output_sha256']) != 16 or run['network_runs'] != 32:
        raise ValueError('The run inventory does not match the fully paired intervention')
    save_json(out / 'manifest.json', run)
    print(json.dumps({key: run[key] for key in ('status', 'network_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
