"""Matched visual pulse histories for the current CIP–V3A terminal circuits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_terminaldepression_experiment as parent
from mechanistic_clockrefine_experiment import ROOT, assert_hash, atomic_savez, digest, load_graph, save_json
from mechanistic_recoveryvoltage_experiment import load_and_validate


OUT = parent.OUT.with_name('mechanistic_terminalpulse')
BASE = parent.BASE
ARMS = (BASE, *(name for name, _ in parent.TREATMENTS))
MODES = dict(parent.TREATMENTS)
WIDTH_S = .04
FINAL_S = .24
GAPS_S = dict(short=.08, long=.12)
WINDOWS_S = ((0., .12), (0., .06), (.06, .12))
RAW_FIELDS = ('spike_step', 'spike_trial', 'spike_unit', 'spike_pre_reset_mv', 'trace_times_s',
              'g_exc_trace_ns', 'g_inh_trace_ns', 'current_trace_pa', 'visual_current_trace_pa', 'voltage_trace_mv',
              'delivered_conductance_ns', 'n_trials', 'condition_gains', 'simulation_seed', 'terminal_arrival_count',
              'terminal_arrival_scale_sum', 'terminal_scale_by_channel_source', 'terminal_depression_enabled',
              'clockrefine_noise_end_step', 'clockrefine_noise_end_private')


def schedules():
    values = dict(blank=(), final=(FINAL_S,))
    for label, gap in GAPS_S.items():
        latest = round(FINAL_S - gap, 6)
        for count, history in (('one', (latest,)), ('two', (round(FINAL_S - 2 * gap, 6), latest))):
            name = f'{label}_{count}_prior'
            values[name] = history
            values[name + '_final'] = (*history, FINAL_S)
    return values


def pulse_grid(parameters, arrived, commands):
    nsteps = round((parameters.end_s - parameters.start_s) / parameters.dt_s)
    times = parameters.start_s + np.arange(nsteps + 1) * parameters.dt_s
    width = round(WIDTH_S / parameters.dt_s)
    result, endpoints = [], []
    for latency in arrived:
        desired = np.asarray(commands, dtype=float) + latency
        starts = np.rint((desired - parameters.start_s) / parameters.dt_s).astype(int)
        np.testing.assert_allclose(times[starts], desired, atol=1e-12, rtol=0.)
        intended = np.zeros_like(times)
        pulses = []
        for start in starts:
            stop = start + width
            on, off = times[start], times[stop]
            pulses.append((float(on), float(off - on)))
            intended[start:stop] += 1.
        np.testing.assert_array_equal(parent.engine.lif.pulse_envelope(times, pulses), intended)
        endpoints.append(starts.tolist())
        result.append(pulses)
    return result, endpoints


def paired_indices(conditions, groups, weights):
    labels = np.unique(conditions)
    group_values = np.unique(groups)
    if len(labels) != 96 or len(group_values) != 2 or np.any(weights != 1.):
        raise ValueError('Expected two complete matched synthetic condition grids')
    chosen = []
    for i, condition in enumerate(labels):
        index, = np.flatnonzero((conditions == condition) & (groups == group_values[i % 2]))
        chosen.append(int(index))
    return chosen


def prepare():
    inputs = {}
    verify = parent.parent.verified
    run_path, delivery_path = [verify(parent.OUT / name, None, inputs) for name in ('manifest.json', 'delivery_manifest.json')]
    run, delivery = (json.loads(path.read_text()) for path in (run_path, delivery_path))
    if run['status'] != 'complete' or delivery['validation'] != 'PASS':
        raise ValueError('Missing validated terminal-depression experiment')
    for name, fingerprint in (delivery['source_sha256'] | delivery['artifact_sha256']).items():
        verify(ROOT / name, fingerprint, inputs)
    rows = []
    for name, checksum in sorted(run['case_files_sha256'].items()):
        if not name.endswith('_fold0_case.json'):
            continue
        path = verify(parent.OUT / name, checksum, inputs)
        case = json.loads(path.read_text())
        for stem in ('source', 'resource', 'parent_fit'):
            verify(case[stem + '_path'], case[stem + '_sha256'], inputs)
        variants = {arm['name']: arm for arm in case['variants']}
        for arm in ARMS:
            verify(variants[arm]['raw_path'], variants[arm]['raw_sha256'], inputs)
        rows.append((case, str(path), checksum, variants))
    if len(rows) != 4 or len({row[0]['pair'] for row in rows}) != 4:
        raise ValueError('Expected the first outer fold of all four recording pairs')
    verify(__file__, None, inputs)
    return rows, inputs


def simulate_job(job):
    (case, source_case_path, source_case_sha, variants), graph, arm, output, driver_hash = job
    pair = case['pair']
    tag = f'{pair.replace("/", "_")}_fold0_graph{graph}_{arm}'
    metadata_path = output / f'{tag}_case.json'
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text())
        if (existing['driver_sha256'], existing['source_case_sha256']) != (driver_hash, source_case_sha):
            raise ValueError(f'Incompatible checkpoint: {metadata_path}')
        for row in existing['runs']:
            assert_hash(row['raw_path'], row['raw_sha256'])
        return existing
    prefix = f'outer_graph{graph}_'
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['resource_path'], allow_pickle=False) as resource):
        p, mechanism, pulse, rise = load_and_validate(source, case)
        if any(len(region) != 1 for region in pulse):
            raise ValueError('The source needs one visual onset per region')
        arrivals = [float(region[0][0]) for region in pulse]
        original_dt, original_start = p.dt_s, p.start_s
        network, controls = load_graph(resource, graph)
        trial_rows = paired_indices(*(resource['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        controls['condition_gain_by_trial_area'] = controls['condition_gain_by_trial_area'][trial_rows]
        controls['n_trials'] = len(trial_rows)
        mode, scale = MODES.get(arm), None
        arm_archive = variants[arm]
        if mode == 'static':
            with np.load(arm_archive['raw_path'], allow_pickle=False) as s:
                scale = s[prefix + 'terminal_scale_by_channel_source']
        summaries = []
        for name, commands in schedules().items():
            pulses, endpoints = pulse_grid(p, arrivals, commands)
            result = parent.engine.simulate(network, p, pulses, mechanism=mechanism, tau_by_area=rise,
                                           **parent.MODEL, **controls, terminal_mode=mode, terminal_static_scale=scale)
            path = output / 'raw' / f'{tag}_{name}.npz'
            archive = {field: result[field] for field in RAW_FIELDS if field in result}
            atomic_savez(path, archive)
            summaries.append(dict(name=name, raw_path=str(path), raw_sha256=digest(path), commands_s=commands,
                                  pulses_by_area=pulses, expected_anchor_steps=endpoints))
            print(json.dumps(dict(status='network_complete', pair=pair, graph=graph, arm=arm, schedule=name)), flush=True)
    record = dict(pair=pair, fold=0, graph=graph, arm=arm, mode=mode, trial_rows=trial_rows, n_trials=len(trial_rows),
                  parent_resource_path=case['resource_path'], parent_resource_sha256=case['resource_sha256'],
                  source_case_path=source_case_path, source_case_sha256=source_case_sha,
                  parent_arm_path=arm_archive['raw_path'], parent_arm_sha256=arm_archive['raw_sha256'],
                  original_simulation_seed=controls['seed'], graph_seed=int(network['graph_seed']),
                  driver_sha256=driver_hash, arrivals_s=arrivals, parameters_json=json.dumps(vars(p), sort_keys=True),
                  dt_s=original_dt, start_s=original_start, runs=summaries)
    save_json(metadata_path, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cases, inputs = prepare()
    if args.check_only:
        print(f'{len(cases)} archived recording pairs and {len(schedules())} schedules checked')
        return
    output = args.output_dir.resolve()
    (output / 'raw').mkdir(parents=True, exist_ok=True)
    fingerprint = inputs[str(Path(__file__).resolve())]
    inventory = dict(driver_sha256=fingerprint, input_sha256=inputs, variant_names=list(ARMS),
                     schedules_s={name: list(times) for name, times in schedules().items()},
                     final_s=FINAL_S, width_s=WIDTH_S, gaps_s=GAPS_S, windows_relative_final_s=list(map(list, WINDOWS_S)))
    provenance = output / 'execution_provenance.json'
    if provenance.exists() and json.loads(provenance.read_text()) != inventory:
        raise ValueError('Existing results use different inputs or settings')
    save_json(provenance, inventory)
    tasks = [(case, graph, arm, output, fingerprint) for case in cases for graph in range(2) for arm in ARMS]
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(simulate_job, tasks))
    for name, expected in inputs.items():
        assert_hash(name, expected)
    raw = {str(Path(run['raw_path']).relative_to(output)): run['raw_sha256'] for case in records for run in case['runs']}
    expected_runs = len(tasks) * len(schedules())
    if len(raw) != expected_runs:
        raise ValueError('Unexpected number of pulse simulations')
    manifest = dict(status='complete', **inventory, network_runs=expected_runs, paired_graphs=8, paired_trials=96,
                    case_files_sha256={path.name: digest(path) for path in sorted(output.glob('*_case.json'))},
                    raw_output_sha256=raw, elapsed_seconds=monotonic() - started,
                    scope='Frozen autonomous synthetic pulse predictions using the first outer fold of four records.')
    save_json(output / 'manifest.json', manifest)
    print(json.dumps(dict(status='complete', network_runs=expected_runs, elapsed_seconds=manifest['elapsed_seconds'])))


if __name__ == '__main__':
    main()
