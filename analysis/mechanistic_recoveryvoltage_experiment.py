"""Compare post-spike recovery on fixed fine-clock CIP–V3A networks.

Reuse the archived 0.1 ms / 1.8 ms control and run two recovery variants on
its paired graph draws. The anatomical graph, visual command, calibrated
drive, and exogenous stochastic trajectories are held fixed. All folds have
been explored before. This sensitivity experiment performs no selection.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_clockrefine_experiment as previous
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, ROOT, assert_hash, atomic_savez, digest, load_graph,
    pack_result, read_json, save_json, treatment,
)


OUT = ROOT / 'results/simulation_network/mechanistic_recoveryvoltage'
PARENT = previous.OUT
ARMS = (
    ('fine_short', 'off'),
    ('recovery_observed_e', 'e'),
    ('recovery_observed_ei', 'ei'),
)
CLOCK = (.0001, .0018)
PARENT_FIELDS = (*previous.PARENT_FIELDS, 'parameters_json')
PROFILE_FIELDS = ('times_s', 'stimulus', 'rise', 'q_exc', 'q_inh', 'recruitment', 'exc_drive', 'inh_drive')


def check_parent():
    manifest_path = PARENT / 'manifest.json'
    delivery_path = PARENT / 'delivery_manifest.json'
    manifest = json.loads(read_json(manifest_path))
    delivery = json.loads(read_json(delivery_path))
    if not (manifest['status'] == delivery['status'] == 'complete' and delivery['validation'] == 'PASS'
            and delivery['folds'] == 16 and delivery['paired_graphs'] == 32):
        raise ValueError('The matched clock/refraction parent must be complete and audited')
    assert_hash(previous.__file__, manifest['script_sha256'])
    assert_hash(previous.engine.__file__, manifest['engine_sha256'])
    inputs = {str(manifest_path): digest(manifest_path), str(delivery_path): digest(delivery_path)}
    inputs.update({str(ROOT / key): expected for key, expected in
                   (delivery['source_sha256'] | delivery['artifact_sha256']).items()})

    cases = []
    for name, expected in sorted(manifest['case_files_sha256'].items()):
        path = PARENT / name
        assert_hash(path, expected)
        parent = json.loads(read_json(path))
        baseline, = [arm for arm in parent['variants'] if arm['name'] == ARMS[0][0]]
        raw_path = Path(baseline['raw_path'])
        raw_sha = baseline['raw_sha256']
        if ((baseline['dt_s'], baseline['refractory_s']) != CLOCK or baseline['reused']
                or manifest['raw_output_sha256'][str(raw_path.relative_to(PARENT))] != raw_sha):
            raise ValueError(f'Clock reference archive is inconsistent: {path}')
        fit = Path(parent['parent_fit_path'])
        fit_sha = parent['parent_fit_sha256']
        if manifest['input_sha256'][str(fit)] != fit_sha:
            raise ValueError(f'Clock reference fit identity differs: {fit}')
        inputs.update({str(path): expected, str(raw_path): raw_sha, str(fit): fit_sha})
        cases.append(dict(pair=parent['pair'], fold=int(parent['fold']), parent_fit_path=str(fit),
                          parent_fit_sha256=fit_sha, source_path=str(raw_path), source_sha256=raw_sha,
                          parent_clock_case_path=str(path), parent_clock_case_sha256=expected))
    if len(cases) != 16 or len({(case['pair'], case['fold']) for case in cases}) != 16:
        raise ValueError('Expected sixteen paired reference folds')
    for path, expected in manifest['input_sha256'].items():
        if Path(path).parent == ROOT / 'data':
            inputs[path] = expected
    for path, expected in inputs.items():
        assert_hash(path, expected)
    return cases, inputs


def load_and_validate(raw, case):
    if not (str(raw['pair']) == case['pair'] and int(raw['fold']) == case['fold']
            and str(raw['stage']) == 'outer' and str(raw['variant_name']) == ARMS[0][0]):
        raise ValueError('Clock control identity differs from the reference case')
    p = previous.engine.lif.Parameters(**json.loads(str(raw['parameters_json'])))
    mechanism = previous.engine.combined.Mechanism(**json.loads(str(raw['mechanism_json'])))
    pulses = json.loads(str(raw['pulses_by_area_json']))
    rise = raw['rise_tau_s']
    with np.load(case['parent_fit_path'], allow_pickle=False) as fit:
        original = previous.engine.lif.Parameters(**json.loads(str(fit['parameters_json'])))
        if asdict(p) != asdict(treatment(original, *CLOCK)):
            raise ValueError('Reference clock parameters differ from the fine/short intervention')
        for key in ('mechanism_json', 'pulses_by_area_json', 'rise_tau_s', 'area', 'readout_indices',
                    'sim_conditions', 'sim_groups', 'sim_weights'):
            np.testing.assert_array_equal(raw[key], fit[key], err_msg=key)
        np.testing.assert_array_equal(raw['simulation_seeds'], fit['test_seeds'])
        np.testing.assert_array_equal(raw['dc_offsets_pa'], fit['marginalburst_dc_offsets_pa'])
        for graph in range(GRAPH_COUNT):
            stem = f'outer_graph{graph}_network_'
            np.testing.assert_array_equal(raw[stem + 'graph_seed'], fit['test_graph_seeds'][graph])
            delays = raw[stem + 'channel_delays_s'] / p.dt_s
            np.testing.assert_allclose(delays, np.rint(delays), rtol=0, atol=1e-10)
    profile = previous.engine.regional.vector_profiles(p, pulses, mechanism, rise)
    for key in PROFILE_FIELDS:
        actual = profile['times' if key == 'times_s' else key]
        np.testing.assert_array_equal(actual, raw['input_profile_' + key], err_msg=key)
    return p, mechanism, pulses, rise


def replay_off(engine, raw, inputs, parameters, setup, case, baseline):
    network, controls = inputs[0]
    mechanism, pulses, rise = setup
    replay = engine.simulate(network, parameters, pulses, mechanism=mechanism, tau_by_area=rise,
                             recovery_scope='off', **controls)
    prefix = 'outer_graph0_'
    expected = {key.removeprefix(prefix) for key in raw.files if key.startswith(prefix)
                and not key.startswith(prefix + 'network_') and key != prefix + 'additional_dc_by_unit_pa'}
    if len(expected) < 100 or not expected <= set(replay):
        raise ValueError(f'Incomplete OFF replay fields: {expected - set(replay)}')
    for key in sorted(expected):
        np.testing.assert_array_equal(replay[key], raw[prefix + key], err_msg=key)
    result = dict(graph=0, identical_fields=len(expected), source_path=baseline['raw_path'])
    print(json.dumps(dict(status='exact_off_replay', pair=case['pair'], fold=case['fold'], **result)), flush=True)
    return result


def run_case(job):
    # Import in the worker so the archived input preflight can also run by itself.
    import mechanistic_recoveryvoltage_model as engine

    case, out, driver_sha256, engine_sha256, replay = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    checkpoint = out / f'{tag}_case.json'
    provenance = dict(driver_sha256=driver_sha256, engine_sha256=engine_sha256,
                      parent_fit_sha256=case['parent_fit_sha256'], parent_raw_sha256=case['source_sha256'],
                      parent_clock_case_sha256=case['parent_clock_case_sha256'])
    if checkpoint.exists():
        record = json.loads(read_json(checkpoint))
        if record['provenance'] != provenance:
            raise ValueError(f'Stale case provenance: {checkpoint}')
        for variant in record['variants']:
            assert_hash(variant['raw_path'], variant['raw_sha256'])
        return record

    assert_hash(case['source_path'], case['source_sha256'])
    with np.load(case['source_path'], allow_pickle=False) as raw:
        p, mechanism, pulses, rise = load_and_validate(raw, case)
        metadata = str(raw['parameters_json'])
        baseline = dict(name=ARMS[0][0], recovery_scope=ARMS[0][1], dt_s=p.dt_s, refractory_s=p.refractory_s,
                        treatment_parameters_json=metadata, raw_path=case['source_path'],
                        raw_sha256=case['source_sha256'], reused=True, network_runs=0)
        variants = [baseline]
        inputs = [load_graph(raw, graph) for graph in range(GRAPH_COUNT)]
        header = {key: raw[key] for key in PARENT_FIELDS}
        header.update({key: raw[key] for key in raw.files if key.startswith('input_profile_')})
        header.update(source_sha256=driver_sha256, engine_sha256=engine_sha256, parent_fit_path=case['parent_fit_path'],
                      parent_fit_sha256=case['parent_fit_sha256'], parent_raw_archive_path=case['source_path'],
                      parent_raw_archive_sha256=case['source_sha256'], parent_clock_case_path=case['parent_clock_case_path'],
                      parent_clock_case_sha256=case['parent_clock_case_sha256'], dt_s=p.dt_s, refractory_s=p.refractory_s)
        for graph, (network, controls) in enumerate(inputs):
            prefix = f'outer_graph{graph}_'
            header.update({prefix + 'network_' + key: value for key, value in network.items() if key != 'n_observed'})
            header[prefix + 'additional_dc_by_unit_pa'] = raw[prefix + 'additional_dc_by_unit_pa']
            if controls['seed'] != int(raw['simulation_seeds'][graph]) or controls['n_trials'] != len(raw['sim_conditions']):
                raise ValueError('Network draws and archived trial exposure disagree')
        replay_check = replay_off(engine, raw, inputs, p, (mechanism, pulses, rise), case, baseline) if replay else None

        for name, scope in ARMS[1:]:
            archive = dict(header, variant_name=name, recovery_scope=scope)
            for graph, (network, controls) in enumerate(inputs):
                result = engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise,
                                         recovery_scope=scope, **controls)
                pack_result(archive, f'outer_graph{graph}_', result)
            target = out / 'raw' / f'{tag}_{name}_outer_raw.npz'
            atomic_savez(target, archive)
            variants.append(dict(name=name, recovery_scope=scope, dt_s=p.dt_s, refractory_s=p.refractory_s,
                                 treatment_parameters_json=metadata, raw_path=str(target), raw_sha256=digest(target),
                                 reused=False, network_runs=GRAPH_COUNT))
            print(json.dumps(dict(status='variant_complete', pair=case['pair'], fold=case['fold'], variant=name)), flush=True)

    record = dict(**case, provenance=provenance, variants=variants, off_replay=replay_check)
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
            with np.load(case['source_path'], allow_pickle=False) as raw:
                p, _, _, _ = load_and_validate(raw, case)
                previous.engine.lif.validate(p)
        print('All sixteen frozen controls passed provenance, parameters, delay and physical stimulus checks.')
        return

    import mechanistic_recoveryvoltage_model as engine

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs.update({str(p): digest(p) for p in (Path(__file__).resolve(), Path(engine.__file__).resolve())})
    execution = dict(script_sha256=inputs[str(Path(__file__).resolve())],
                     engine_sha256=inputs[str(Path(engine.__file__).resolve())], input_sha256=inputs,
                     variant_names=[name for name, _ in ARMS], recovery_scopes=[scope for _, scope in ARMS])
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
    replay, = [case['off_replay'] for case in results if case['off_replay']]
    if len(case_files) != 16 or len(new) != 32:
        raise ValueError('Expected sixteen cases and thirty-two new two-graph archives')
    manifest = dict(status='complete', **execution, case_files_sha256={p.name: digest(p) for p in case_files},
                    raw_output_sha256={str(Path(arm['raw_path']).relative_to(out)): arm['raw_sha256'] for arm in new},
                    network_runs=sum(arm['network_runs'] for arm in new), verification_runs=1,
                    reused_network_runs=GRAPH_COUNT * len(cases), exact_off_replay=replay,
                    analysis_scope='Paired fixed-dose intervention on sixteen previously explored held-out folds. '
                    'No recalibration or promotion based on these results.',
                    elapsed_seconds=time.monotonic() - started)
    save_json(out / 'manifest.json', manifest)
    print(json.dumps({k: manifest[k] for k in ('status', 'network_runs', 'verification_runs', 'elapsed_seconds')}), flush=True)


if __name__ == '__main__':
    main()
