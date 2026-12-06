"""Paired time-step × absolute-refractory intervention on frozen marginal circuits.

Only the two numerical/model intervention values and sampling stride vary.
The original network draws, private and shared OU anchors, condition gains,
and calibrated DC inputs are fixed. All previously used outer folds are scored
descriptively. The archived coarse/long spikes remain the exact control.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

import mechanistic_clockrefine_model as engine
import mechanistic_marginalburst_experiment as previous
from mechanistic_crossarea_experiment import pack_result
from mechanistic_factorial_experiment import atomic_savez


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simulation_network/mechanistic_clockrefine'
PARENT = previous.OUT
ARMS = (
    ('coarse_long', .0002, .002),
    ('coarse_short', .0002, .0018),
    ('fine_long', .0001, .002),
    ('fine_short', .0001, .0018),
)
GRAPH_COUNT = 2
PARENT_FIELDS = ('pair', 'fold', 'stage', 'mechanism_json', 'pulses_by_area_json', 'arrival_s', 'rise_tau_s',
                 'area', 'readout_indices', 'dc_offsets_pa', 'rate_type_names', 'inherited_dc_offsets_pa',
                 'sim_conditions', 'sim_groups', 'sim_weights', 'simulation_seeds', 'dendritic_mode',
                 'parent_dendritic_mode', 'feedback_jump_pa', 'feedback_fast_tau_s', 'feedback_slow_tau_s')


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read_json(path):
    return Path(path).read_text(encoding='utf-8')


def save_json(path, record):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as output:
        json.dump(record, output, sort_keys=True, indent=2, allow_nan=False)
        output.write('\n')
    Path(output.name).replace(path)


def assert_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f'Fingerprint changed: {path}')


def treatment(parameters, dt, refractory):
    stride = int(round(parameters.record_every_n * parameters.dt_s / dt))
    if not np.isclose(stride * dt, parameters.record_every_n * parameters.dt_s, atol=1e-12, rtol=0):
        raise ValueError('Cannot keep the trace sample interval constant')
    return replace(parameters, dt_s=dt, refractory_s=refractory, record_every_n=stride)


def check_parent():
    parent_manifest_path = PARENT / 'manifest.json'
    delivery_path = PARENT / 'delivery_manifest.json'
    manifest = json.loads(read_json(parent_manifest_path))
    delivery = json.loads(read_json(delivery_path))
    if manifest['status'] != 'complete' or delivery['validation'] != 'PASS' or delivery['fits'] != 16:
        raise ValueError('The marginal reference sweep must be complete and independently audited')
    assert_hash(Path(previous.__file__), manifest['script_sha256'])
    for name, checksum in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        assert_hash(ROOT / name, checksum)
    inputs = {str(parent_manifest_path): digest(parent_manifest_path), str(delivery_path): digest(delivery_path)}
    for name, checksum in manifest['mat_sha256'].items():
        path = ROOT / 'data' / f'{name}.mat'
        assert_hash(path, checksum)
        inputs[str(path)] = checksum

    cases = []
    for name, fingerprint in sorted(manifest['output_fit_sha256'].items()):
        fit_path = PARENT / name
        assert_hash(fit_path, fingerprint)
        with np.load(fit_path, allow_pickle=False) as fit:
            if tuple(fit['variant_names']) != tuple(previous.VARIANTS):
                raise ValueError(f'Unknown parent branch names: {fit_path}')
            branch = list(previous.VARIANTS).index('marginalburst_candidate')
            path = Path(str(fit['archive_paths'][branch]))
            key = str(path.relative_to(PARENT))
            checksum = str(fit['archive_sha256'][branch])
            if checksum != manifest['raw_output_sha256'][key]:
                raise ValueError(f'Parent archive does not agree with marginal study manifest: {path}')
            cases.append(dict(pair=str(fit['pair']), fold=int(fit['fold']), parent_fit_path=str(fit_path),
                              parent_fit_sha256=fingerprint, source_path=str(path), source_sha256=checksum))
        assert_hash(path, checksum)
        inputs[str(fit_path)] = fingerprint
        inputs[str(path)] = checksum
    if len(cases) != 16 or len({(row['pair'], row['fold']) for row in cases}) != 16:
        raise ValueError('Expected all sixteen paired reference folds')
    for path in (Path(__file__).resolve(), Path(engine.__file__).resolve(), Path(previous.__file__).resolve()):
        inputs[str(path)] = digest(path)
    return cases, inputs


def load_graph(raw, graph):
    prefix = f'outer_graph{graph}_'
    network_prefix = prefix + 'network_'
    network = {key.removeprefix(network_prefix): raw[key] for key in raw.files if key.startswith(network_prefix)}
    network['n_observed'] = len(network['observed_area'])
    controls = dict(
        n_trials=int(raw[prefix + 'n_trials']), seed=int(raw[prefix + 'simulation_seed']),
        condition_gain_by_trial_area=raw[prefix + 'condition_gains'],
        state_fraction=float(raw[prefix + 'state_fraction']),
        state_cross_fraction=float(raw[prefix + 'state_cross_fraction']),
        state_tau_s=float(raw[prefix + 'state_tau_s']),
        feedback_jump_pa=float(raw[prefix + 'feedback_jump_pa']),
        dendritic_mode='marginalburst',
        aftercurrent_peak_pa=float(raw[prefix + 'marginalburst_peak_pa']),
    )
    return network, controls


def reuse_reference(raw, case, parameters):
    if (parameters.dt_s, parameters.refractory_s) != ARMS[0][1:]:
        raise ValueError('The frozen reference archive does not use the coarse/long parameters')
    return dict(name=ARMS[0][0], dt_s=parameters.dt_s, refractory_s=parameters.refractory_s,
                treatment_parameters_json=str(raw['parameters_json']), raw_path=case['source_path'],
                raw_sha256=case['source_sha256'], reused=True, network_runs=0)


def load_and_validate(raw, case):
    if str(raw['pair']) != case['pair'] or int(raw['fold']) != case['fold'] or str(raw['stage']) != 'outer':
        raise ValueError('Candidate archive identity differs from parent fit')
    parameters = engine.lif.Parameters(**json.loads(str(raw['parameters_json'])))
    mechanism = engine.combined.Mechanism(**json.loads(str(raw['mechanism_json'])))
    pulses = json.loads(str(raw['pulses_by_area_json']))
    spacing = raw['rise_tau_s']
    field_names = ('parameters_json', 'mechanism_json', 'pulses_by_area_json', 'area', 'readout_indices',
                   'sim_conditions', 'sim_groups', 'sim_weights')
    with np.load(case['parent_fit_path'], allow_pickle=False) as fit:
        for key in field_names:
            np.testing.assert_array_equal(raw[key], fit[key], err_msg=key)
        np.testing.assert_array_equal(raw['simulation_seeds'], fit['test_seeds'])
        np.testing.assert_array_equal(raw['dc_offsets_pa'], fit['marginalburst_dc_offsets_pa'])
        for graph in range(GRAPH_COUNT):
            np.testing.assert_array_equal(raw[f'outer_graph{graph}_network_graph_seed'], fit['test_graph_seeds'][graph])
    return parameters, mechanism, pulses, spacing


def run_case(job):
    case, out, driver_sha256, engine_sha256, replay = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    checkpoint = out / f'{tag}_case.json'
    provenance = dict(driver_sha256=driver_sha256, engine_sha256=engine_sha256,
                      parent_fit_sha256=case['parent_fit_sha256'], parent_raw_sha256=case['source_sha256'])
    if checkpoint.exists():
        existing = json.loads(read_json(checkpoint))
        if existing['provenance'] != provenance:
            raise ValueError(f'Stale case provenance: {checkpoint}')
        for row in existing['variants']:
            assert_hash(row['raw_path'], row['raw_sha256'])
        return existing

    assert_hash(case['source_path'], case['source_sha256'])
    with np.load(case['source_path'], allow_pickle=False) as raw:
        p, mechanism, pulses, spacing = load_and_validate(raw, case)
        variants = [reuse_reference(raw, case, p)]
        inputs = [load_graph(raw, graph) for graph in range(GRAPH_COUNT)]
        header = {key: raw[key] for key in PARENT_FIELDS}
        header.update(source_sha256=driver_sha256, engine_sha256=engine_sha256, parent_fit_path=case['parent_fit_path'],
                      parent_fit_sha256=case['parent_fit_sha256'], parent_raw_archive_path=case['source_path'],
                      parent_raw_archive_sha256=case['source_sha256'])
        for graph, (network, controls) in enumerate(inputs):
            prefix = f'outer_graph{graph}_'
            header.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
            header[prefix + 'additional_dc_by_unit_pa'] = raw[prefix + 'additional_dc_by_unit_pa']
            assert controls['seed'] == int(raw['simulation_seeds'][graph])
            assert controls['n_trials'] == len(raw['sim_conditions'])
        replay_check = None
        if replay:
            network, controls = inputs[0]
            restored = engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=spacing, **controls)
            compared = [name for name in restored if f'outer_graph0_{name}' in raw.files]
            if len(compared) < 90:
                raise ValueError('Exact coarse/long replay has lost expected stored fields')
            for name in compared:
                np.testing.assert_array_equal(restored[name], raw['outer_graph0_' + name], err_msg=name)
            replay_check = dict(graph=0, identical_fields=len(compared), source_path=case['source_path'])
            print(json.dumps(dict(status='exact_coarse_replay', pair=case['pair'], fold=case['fold'], **replay_check)), flush=True)

        for name, dt, refractory in ARMS[1:]:
            modified = treatment(p, dt, refractory)
            metadata = json.dumps(asdict(modified), sort_keys=True)
            archive = dict(header, parameters_json=metadata, variant_name=name, dt_s=dt, refractory_s=refractory)
            profile = engine.regional.vector_profiles(modified, pulses, mechanism, spacing)
            archive.update({'input_profile_' + key: profile[key] for key in ('times', 'stimulus', 'rise', 'q_exc',
                            'q_inh', 'recruitment', 'exc_drive', 'inh_drive')})
            archive['input_profile_times_s'] = archive.pop('input_profile_times')
            for graph, (network, controls) in enumerate(inputs):
                result = engine.simulate(network, modified, pulses, mechanism=mechanism, tau_by_area=spacing, **controls)
                pack_result(archive, f'outer_graph{graph}_', result)
            output_path = out / 'raw' / f'{tag}_{name}_outer_raw.npz'
            atomic_savez(output_path, archive)
            item = dict(name=name, dt_s=dt, refractory_s=refractory, treatment_parameters_json=metadata,
                        raw_path=str(output_path), raw_sha256=digest(output_path), reused=False, network_runs=GRAPH_COUNT)
            variants.append(item)
            print(json.dumps(dict(status='variant_complete', pair=case['pair'], fold=case['fold'], variant=name)), flush=True)

    record = dict(**case, provenance=provenance, variants=variants, coarse_long_replay=replay_check)
    save_json(checkpoint, record)
    print(json.dumps(dict(status='case_complete', pair=case['pair'], fold=case['fold'])), flush=True)
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, default=OUT)
    ap.add_argument('--workers', type=int, choices=range(1, 7), default=6)
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args()
    cases, inputs = check_parent()
    if args.check_only:
        for case in cases:
            with np.load(case['source_path'], allow_pickle=False) as raw:
                p, mechanism, pulses, spacing = load_and_validate(raw, case)
                for _, dt, ref in ARMS:
                    modified = treatment(p, dt, ref)
                    engine.lif.validate(modified)
                    engine.regional.vector_profiles(modified, pulses, mechanism, spacing)
                    for graph in range(GRAPH_COUNT):
                        delay = raw[f'outer_graph{graph}_network_channel_delays_s']
                        np.testing.assert_allclose(delay / modified.dt_s, np.rint(delay / modified.dt_s), atol=1e-10)
        print('Frozen inputs, metadata, delay grids and waveform checks passed for all sixteen folds.')
        return

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    driver_hash = digest(__file__)
    engine_hash = digest(engine.__file__)
    execution = dict(script_sha256=driver_hash, engine_sha256=engine_hash, input_sha256=inputs,
                     variant_names=[arm[0] for arm in ARMS])
    preflight = out / 'execution_provenance.json'
    if preflight.exists() and json.loads(read_json(preflight)) != execution:
        raise ValueError('This output directory belongs to a different fixed execution')
    if not preflight.exists():
        save_json(preflight, execution)

    started = time.monotonic()
    jobs = [(case, out, driver_hash, engine_hash, index == 0) for index, case in enumerate(cases)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, jobs))
    for name, checksum in inputs.items():
        assert_hash(name, checksum)
    case_files = sorted(out.glob('*_case.json'))
    new = [arm for case in results for arm in case['variants'] if not arm['reused']]
    checks = [case['coarse_long_replay'] for case in results if case['coarse_long_replay']]
    if len(case_files) != 16 or len(new) != 48 or len(checks) != 1:
        raise ValueError('The fixed factorial requires all 16 cases, 48 fresh archives, and one exact replay')
    manifest = dict(status='complete', **execution, case_files_sha256={p.name: digest(p) for p in case_files},
                    raw_output_sha256={str(Path(arm['raw_path']).relative_to(out)): arm['raw_sha256'] for arm in new},
                    network_runs=sum(arm['network_runs'] for arm in new), verification_runs=len(checks),
                    reused_network_runs=GRAPH_COUNT * len(cases), exact_coarse_long_replay=checks[0],
                    analysis_scope='Paired descriptive 2×2 intervention on the 16 previously explored held-out folds; '
                    'all physical inputs unchanged, no rate re-fitting or model promotion.',
                    elapsed_seconds=time.monotonic() - started)
    save_json(out / 'manifest.json', manifest)
    print(json.dumps({k: manifest[k] for k in ('status', 'network_runs', 'verification_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
