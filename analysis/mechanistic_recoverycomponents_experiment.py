"""Isolate the reset-clamp and refractory-release components of the visual recovery window."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_refractorywindow_experiment as parent
import mechanistic_recoverycomponents_model as engine
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph, pack_result, read_json, save_json,
)
from mechanistic_recoveryvoltage_experiment import PARENT_FIELDS, load_and_validate
from mechanistic_relayablation_experiment import check_replay, verified


OUT = parent.OUT.with_name('mechanistic_recoverycomponents')
BASE, COMBINED = parent.BASE, parent.WINDOW
CLAMP = 'recovery_visual_window_clamp_only_e'
RELEASE = 'recovery_visual_window_release_only_e'
ARMS = (BASE, COMBINED, CLAMP, RELEASE)
SWITCHES = {CLAMP: (True, False), RELEASE: (False, True)}
THRESHOLD = parent.THRESHOLD
VISUAL = parent.parent.visual


def prepare():
    hashes = {}
    run_path, delivery_path = (verified(parent.OUT / name, None, hashes)
                               for name in ('manifest.json', 'delivery_manifest.json'))
    run, delivery = (json.loads(read_json(path)) for path in (run_path, delivery_path))
    assert run['status'] == 'complete' and delivery['validation'] == 'PASS' and delivery['network_runs'] == 32
    for path, expected in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        verified(ROOT / path, expected, hashes)
    for path, expected in run['input_sha256'].items():
        if Path(path).suffix in ('.py', '.mat'):
            verified(path, expected, hashes)
    cases = []
    for name, checksum in sorted(run['case_files_sha256'].items()):
        path = verified(parent.OUT / name, checksum, hashes)
        case = json.loads(read_json(path))
        variants = {arm['name']: arm for arm in case.pop('variants')}
        base, combined = (variants[arm] for arm in (BASE, COMBINED))
        for arm in (base, combined):
            verified(arm['raw_path'], arm['raw_sha256'], hashes)
        assert run['raw_output_sha256'][str(Path(combined['raw_path']).relative_to(parent.OUT))] == combined['raw_sha256']
        for stem in ('source', 'parent_fit', 'parent_phenotype_case'):
            verified(case[stem + '_path'], case[stem + '_sha256'], hashes)
        case.pop('provenance')
        case.pop('resource_replay')
        case.update(parent_refractory_window_case_path=str(path), parent_refractory_window_case_sha256=checksum)
        cases.append((case, base, combined))
    assert len(cases) == len({(case['pair'], case['fold']) for case, _, _ in cases}) == 16
    for path in (__file__, engine.__file__, VISUAL.state.__file__, VISUAL.waveform.__file__):
        verified(path, None, hashes)
    return cases, hashes


def run_case(job):
    (case, base, combined), out, fingerprint, replay = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    checkpoint = out / f'{tag}_case.json'
    if checkpoint.exists():
        saved = json.loads(read_json(checkpoint))
        assert saved['provenance'] == fingerprint, f'Incompatible checkpoint: {checkpoint}'
        for arm in saved['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
        return saved
    visual = VISUAL
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(base['raw_path'], allow_pickle=False) as reference,
          np.load(combined['raw_path'], allow_pickle=False) as coupled):
        p, mechanism, pulses, rise = load_and_validate(source, case)
        assert p.dt_s == .0001 and p.refractory_s == .0018
        header = (*PARENT_FIELDS, *(name for name in source.files if name.startswith('input_profile_')))
        for field in (*header, *(name for name in reference.files if '_network_' in name)):
            np.testing.assert_array_equal(reference[field], coupled[field], err_msg=field)
        graphs = [load_graph(coupled, graph) for graph in range(GRAPH_COUNT)]
        maps = [coupled[f'outer_graph{graph}_phenotype_refractory_steps_by_unit'] for graph in range(GRAPH_COUNT)]
        timing = [visual.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], visual.SPEED)
                  for _, controls in graphs]

        def integrate(index, shorten_clamp, shorten_refractory):
            network, controls = graphs[index]
            return engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise, **visual.MODEL, **controls,
                                   earlier_waveform=timing[index], state_threshold=visual.state.THRESHOLD,
                                   refractory_steps_by_unit=maps[index], refractory_window_threshold=THRESHOLD,
                                   shorten_clamp=shorten_clamp, shorten_refractory=shorten_refractory)

        replay_report = None
        if replay:
            replay_report = dict(neither=check_replay(reference, integrate(0, False, False)),
                                 both=check_replay(coupled, integrate(0, True, True)))
            print(json.dumps(dict(status='exact_factorial_endpoints', **replay_report)), flush=True)
        shared = dict({key: coupled[key] for key in header}, **visual.MODEL,
                      source_sha256=fingerprint['driver_sha256'], engine_sha256=fingerprint['engine_sha256'],
                      dt_s=p.dt_s, refractory_s=p.refractory_s, refractory_window_threshold=THRESHOLD,
                      aftercurrent_state_threshold=visual.state.THRESHOLD, parent_window_archive_path=combined['raw_path'],
                      parent_window_archive_sha256=combined['raw_sha256'])
        for index, (network, _) in enumerate(graphs):
            prefix = f'outer_graph{index}_'
            shared.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
            shared[prefix + 'additional_dc_by_unit_pa'] = coupled[prefix + 'additional_dc_by_unit_pa']
        variants = [dict(arm, reused=True, network_runs=0) for arm in (base, combined)]
        for arm, (shorten_clamp, shorten_refractory) in SWITCHES.items():
            switches = dict(phenotype_shorten_clamp=shorten_clamp, phenotype_shorten_refractory=shorten_refractory)
            archive = dict(shared, variant_name=arm, **switches)
            for index in range(GRAPH_COUNT):
                prefix = f'outer_graph{index}_'
                result = integrate(index, shorten_clamp, shorten_refractory)
                for key in ('aftercurrent_state_exc_drive', 'clockrefine_noise_end_private', 'clockrefine_noise_end_global',
                            'clockrefine_noise_end_regional'):
                    np.testing.assert_array_equal(result[key], coupled[prefix + key], err_msg=key)
                pack_result(archive, prefix, result)
            raw = out / 'raw' / f'{tag}_{arm}_outer_raw.npz'
            atomic_savez(raw, archive)
            variants.append(dict(name=arm, raw_path=str(raw), raw_sha256=digest(raw), **visual.MODEL, **switches,
                                 refractory_window_threshold=THRESHOLD, reused=False, simulated_arm=arm,
                                 network_runs=GRAPH_COUNT, dt_s=p.dt_s, refractory_s=p.refractory_s,
                                 treatment_parameters_json=str(coupled['parameters_json'])))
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
    rows, hashes = prepare()
    if args.check_only:
        print(f'Verified {len(rows)} frozen paired cases')
        return
    output = args.output_dir.resolve()
    (output / 'raw').mkdir(parents=True, exist_ok=True)
    metadata = dict(script_sha256=hashes[str(Path(__file__).resolve())],
                    engine_sha256=hashes[str(Path(engine.__file__).resolve())], input_sha256=hashes,
                    variant_names=list(ARMS), refractory_window_threshold=THRESHOLD)
    provenance = output / 'execution_provenance.json'
    if provenance.exists() and json.loads(read_json(provenance)) != metadata:
        raise ValueError('Existing results used different sources or settings')
    save_json(provenance, metadata)
    jobs = [(row, output, dict(driver_sha256=metadata['script_sha256'], engine_sha256=metadata['engine_sha256'],
                               parent_refractory_window_case_sha256=row[0]['parent_refractory_window_case_sha256'],
                               window_control_sha256=row[2]['raw_sha256']), index == 0)
            for index, row in enumerate(rows)]
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    for path, checksum in hashes.items():
        assert_hash(path, checksum)
    new = [arm for row in records for arm in row['variants'] if not arm['reused']]
    replay, = [row['resource_replay'] for row in records if row['resource_replay'] is not None]
    run = dict(status='complete', **metadata, network_runs=sum(arm['network_runs'] for arm in new),
               reused_network_runs=64, verification_runs=2, exact_resource_replay=replay,
               case_files_sha256={path.name: digest(path) for path in sorted(output.glob('*_case.json'))},
               raw_output_sha256={str(Path(arm['raw_path']).relative_to(output)): arm['raw_sha256'] for arm in new},
               elapsed_seconds=monotonic() - started,
               scope='Separate early reset-clamp recovery from early permission to fire, with both operating '
                     'only at endogenous observed E spikes in the delivered strong visual state.')
    assert (len(run['case_files_sha256']), len(run['raw_output_sha256']), run['network_runs']) == (16, 32, 64)
    save_json(output / 'manifest.json', run)
    print(json.dumps({key: run[key] for key in ('status', 'network_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
