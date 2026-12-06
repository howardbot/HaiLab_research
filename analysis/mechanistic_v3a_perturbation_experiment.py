"""Paired source perturbations on three frozen CIP/V3A circuit hypotheses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_recoverycomponents_experiment as parent
import mechanistic_v3a_perturbation_model as engine
import mechanistic_v3a_perturbation_routes as routes
from mechanistic_clockrefine_experiment import (
    GRAPH_COUNT, assert_hash, atomic_savez, digest, load_graph, read_json, save_json,
)
from mechanistic_recoveryvoltage_experiment import load_and_validate
from mechanistic_relayablation_experiment import check_replay
from paired_area_followup import PAIRS


OUT = parent.OUT.with_name('mechanistic_v3a_perturbation')
PERTURBATION = dict(onset_s=.060, duration_s=.020, amplitude_pa=-100.)
READOUT_WINDOW_S = .050
STRENGTH_NS = 2.4
ARMS = ('sham', 'suppress')
SPIKE_FIELDS = ('spike_step', 'spike_trial', 'spike_unit')
NOISE_FIELDS = ('clockrefine_noise_end_private', 'clockrefine_noise_end_global',
                'clockrefine_noise_end_regional', 'clockrefine_noise_end_step')


def prepare():
    manifest_path = parent.OUT / 'manifest.json'
    delivery_path = parent.OUT / 'delivery_manifest.json'
    manifest, delivery = (json.loads(read_json(path)) for path in (manifest_path, delivery_path))
    if manifest['status'] != 'complete' or delivery['validation'] != 'PASS':
        raise ValueError('Expected a complete and audited recovery-components archive')
    sources = {str(path): digest(path) for path in (manifest_path, delivery_path)}
    cases = []
    for cip, v3a in PAIRS:
        filename = f'{cip}_{v3a}_fold0_case.json'
        path = parent.OUT / filename
        expected = manifest['case_files_sha256'][filename]
        assert_hash(path, expected)
        sources[str(path)] = expected
        case = json.loads(read_json(path))
        clamp, = (arm for arm in case['variants'] if arm['name'] == parent.CLAMP)
        clamp_path = Path(clamp['raw_path'])
        clamp_sha = manifest['raw_output_sha256'][str(clamp_path.relative_to(parent.OUT))]
        if clamp_sha != clamp['raw_sha256'] or case['pair'] != f'{cip}/{v3a}' or case['fold'] != 0:
            raise ValueError(f'Unexpected case or archive identity: {path}')
        inputs = {str(clamp_path): clamp_sha,
                  case['source_path']: case['source_sha256'],
                  case['parent_fit_path']: case['parent_fit_sha256']}
        for input_path, sha in inputs.items():
            assert_hash(input_path, sha)
        sources.update(inputs)
        cases.append(dict(case, clamp_path=str(clamp_path), clamp_sha256=clamp_sha))
    return cases, sources


def spike_keys(result, units, n_trials, n_units, through=None):
    step, trial, unit = (result[field] for field in SPIKE_FIELDS)
    keep = np.isin(unit, units)
    if through is not None:
        keep &= step <= through
    return (step[keep].astype(np.int64) * n_trials + trial[keep]) * n_units + unit[keep]


def validate_pair(sham, suppress, network, graph, p, n_trials, onset_step, projector_units, route):
    n_units = len(network['area'])
    observed = network['readout_indices']
    cip = observed[network['observed_area'] == 0]
    v3a = observed[network['observed_area'] == 1]
    for key in NOISE_FIELDS:
        np.testing.assert_array_equal(sham[key], suppress[key], err_msg=f'{graph} {route} {key}')
    np.testing.assert_array_equal(
        spike_keys(sham, np.arange(n_units), n_trials, n_units, onset_step),
        spike_keys(suppress, np.arange(n_units), n_trials, n_units, onset_step),
        err_msg=f'{graph} {route} spikes changed before the pulse could act',
    )
    altered = {}
    for name, units in (('cip', cip), ('v3a_readout', v3a), ('v3a_projectors', projector_units)):
        changed = np.setxor1d(spike_keys(sham, units, n_trials, n_units),
                              spike_keys(suppress, units, n_trials, n_units), assume_unique=True)
        altered[name] = None if not len(changed) else int(changed[0] // (n_trials * n_units))
    if route == 'shared_only':
        if altered['cip'] is not None:
            raise AssertionError('CIP changed in the one-way-disconnected control')
    elif altered['cip'] is not None:
        names = list(network['channel_names'])
        path = ('direct_ff',) if route == 'direct_v3a_to_cip' else ('ff_to_relay', 'ff_from_relay')
        delay_steps = sum(round(network['channel_delays_s'][names.index(channel)] / p.dt_s) for channel in path)
        first_source = altered['v3a_projectors']
        if first_source is None or altered['cip'] < first_source + delay_steps + len(path):
            raise AssertionError(f'CIP change precedes causal delivery for {route}: {altered}')
    return altered


def run_graph(job):
    case, graph, output, config = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}_graph{graph}"
    output_file = output / 'raw' / f'{tag}.npz'
    checkpoint = output / f'{tag}_case.json'
    if checkpoint.exists():
        saved = json.loads(read_json(checkpoint))
        if saved['config'] != config:
            raise ValueError(f'Case configuration changed: {checkpoint}')
        assert_hash(output_file, saved['raw_sha256'])
        return saved

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['clamp_path'], allow_pickle=False) as clamp):
        p, mechanism, pulses, rise = load_and_validate(source, case)
        network, controls = load_graph(clamp, graph)
        n_trials = controls['n_trials']
        prefix = f'outer_graph{graph}_'
        projector_pool = network['hidden_pool_indices'][1]
        projector_units = projector_pool[~network['inhibitory'][projector_pool]]
        waveform = parent.VISUAL.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'],
                                              parent.VISUAL.SPEED)
        settings = dict(mechanism=mechanism, tau_by_area=rise, **parent.VISUAL.MODEL, **controls,
                        earlier_waveform=waveform, state_threshold=parent.VISUAL.state.THRESHOLD,
                        refractory_steps_by_unit=clamp[prefix + 'phenotype_refractory_steps_by_unit'],
                        refractory_window_threshold=parent.THRESHOLD, shorten_clamp=True,
                        shorten_refractory=False)
        replay = None
        if case['pair'] == 'CIP_2/V3A_2' and graph == 0:
            replay = check_replay(clamp, engine.simulate(network, p, pulses, **settings))
            print(json.dumps(dict(status='frozen_reference_replay', **replay)), flush=True)

        onset_step = round((PERTURBATION['onset_s'] - p.start_s) / p.dt_s)
        arrays = dict(pair=case['pair'], fold=case['fold'], graph=graph, dt_s=p.dt_s,
                      start_s=p.start_s, end_s=p.end_s, **PERTURBATION,
                      area=network['area'], readout_indices=network['readout_indices'],
                      inhibitory=network['inhibitory'], perturbation_units=engine.target_units(network),
                      source_projector_units=projector_units, graph_seed=network['graph_seed'],
                      simulation_seed=controls['seed'], n_trials=n_trials, routes=routes.ROUTES,
                      pulses_by_area_json=str(clamp['pulses_by_area_json']),
                      channel_names=network['channel_names'], channel_delays_s=network['channel_delays_s'],
                      condition_gains=controls['condition_gain_by_trial_area'],
                      **{f'sim_{key}': clamp[f'sim_{key}'] for key in ('conditions', 'groups', 'weights')})
        logs = {}
        source_events = {}
        source_units = np.r_[network['readout_indices'][network['observed_area'] == 1], projector_pool]
        for route in routes.ROUTES:
            candidate = routes.configure_route(network, route, strength_ns=STRENGTH_NS, common_strength_ns=STRENGTH_NS)
            results = {}
            for arm in ARMS:
                pulse = PERTURBATION if arm == 'suppress' else None
                result = engine.simulate(candidate, p, pulses, perturbation=pulse, **settings)
                event_keys = spike_keys(result, source_units, n_trials, len(network['area']))
                if arm in source_events:
                    np.testing.assert_array_equal(event_keys, source_events[arm],
                                                  err_msg=f'{tag}: {route} changed V3A source activity')
                else:
                    source_events[arm] = event_keys
                for field in SPIKE_FIELDS:
                    arrays[f'{route}_{arm}_{field}'] = result[field]
                results[arm] = {field: result[field] for field in (*SPIKE_FIELDS, *NOISE_FIELDS)}
                del result
                print(json.dumps(dict(status='arm_complete', case=tag, route=route, arm=arm)), flush=True)
            altered_steps = validate_pair(results['sham'], results['suppress'], candidate, tag,
                                          p, n_trials, onset_step, projector_units, route)
            edge_counts = np.count_nonzero(candidate['active_weights_exc_ns']
                                           + candidate['active_weights_inh_ns'], axis=(1, 2))
            arrays[f'{route}_active_edge_counts'] = edge_counts
            logs[route] = dict(first_changed_end_step=altered_steps,
                               active_edges=dict(zip(map(str, network['channel_names']),
                                                     map(int, edge_counts), strict=True)))

    atomic_savez(output_file, arrays)
    record = dict(pair=case['pair'], fold=case['fold'], graph=graph,
                  raw_path=str(output_file.relative_to(output)), raw_sha256=digest(output_file),
                  source_archive=case['clamp_path'], source_sha256=case['clamp_sha256'],
                  config=config, replay=replay, routes=logs, n_trials=n_trials)
    save_json(checkpoint, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    cases, sources = prepare()
    if args.check_only:
        print(f'Verified {len(cases)} recording pairs and {GRAPH_COUNT} graphs per pair')
        return
    output = args.output_dir.resolve()
    (output / 'raw').mkdir(parents=True, exist_ok=True)
    config = dict(perturbation=PERTURBATION, readout_window_s=READOUT_WINDOW_S, strength_ns=STRENGTH_NS,
                  routes=list(routes.ROUTES), arms=list(ARMS), calibration_updates=0,
                  source_sha256={str(Path(module).resolve()): digest(module)
                                 for module in (__file__, engine.__file__, routes.__file__)},
                  input_sha256=sources)
    provenance = output / 'execution_provenance.json'
    if provenance.exists() and json.loads(read_json(provenance)) != config:
        raise ValueError(f'Existing output has different provenance: {provenance}')
    save_json(provenance, config)
    jobs = [(case, graph, output, config) for case in cases for graph in range(GRAPH_COUNT)]
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_graph, jobs))
    manifest = dict(status='complete', config=config, cases=records,
                    raw_sha256={row['raw_path']: row['raw_sha256'] for row in records},
                    paired_graphs=len(records), simulated_arms=len(records) * len(routes.ROUTES) * len(ARMS),
                    elapsed_s=monotonic() - started)
    save_json(output / 'manifest.json', manifest)
    print(json.dumps(dict(status='complete', graphs=len(records), simulated_arms=manifest['simulated_arms'],
                          elapsed_s=manifest['elapsed_s'])), flush=True)


if __name__ == '__main__':
    main()
