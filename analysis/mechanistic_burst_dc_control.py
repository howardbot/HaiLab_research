"""Evaluate the tonic compensation of the every-spike burst arm in isolation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_burst_control_experiment as burst
import mechanistic_phase_background_experiment as phase
import mechanistic_transfer_background_experiment as transfer
import mechanistic_transfer_timing_audit as timing
from mechanistic_regional_background_experiment import design


CONTROL = 'dc_only'
COMPARATORS = ('partitioned', 'every_spike')


def run_case(job):
    case, transfer_record, matched, output = job
    fold = case['fold']
    baseline_path = case['baseline']['raw_path']
    for name in ('source', 'parent_fit'):
        phase.assert_hash(case[name + '_path'], case[name + '_sha256'])
    phase.assert_hash(baseline_path, case['baseline']['raw_sha256'])
    dc = matched['choices']['every_spike']['dc_pa']
    background = (transfer_record['rms_pa'], transfer_record['post_scale'], transfer_record['calibration']['selected'])
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(baseline_path, allow_pickle=False) as frozen):
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        recordings = [timing.load(name) for name in burst.PAIR.split('/')]
        for recording in recordings:
            if recording['sha256'] != matched['config']['mat_sha256'][recording['name'] + '.mat']:
                raise ValueError('Real recording hash mismatch')
        real_events = timing.trial_events([timing.native_trial_spikes(recording) for recording in recordings], fit['test_rows'])
        real = phase.prior.profile(fit['real_counts5ms'], *design(fit, 'real_'), area)
        real_timing = timing.timing_profile(real_events, fit['real_weights'], area, timing.TICK_HZ)
        real_short = [profile['isi_cdf'][2] for profile in real_timing]
        layout = design(fit, 'sim_')
        graph_records, outer = [], []
        for info in matched['graphs']:
            graph = info['graph']
            network, controls = phase.load_graph(frozen, graph)
            if network['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += transfer.TEST_SEED_OFFSET
            upstream_info, = (row for row in transfer_record['graphs'] if row['graph'] == graph)
            phase.assert_hash(transfer.OUT / upstream_info['raw_path'], upstream_info['raw_sha256'])
            source_raw = output / info['raw_path']
            phase.assert_hash(source_raw, info['raw_sha256'])
            with np.load(source_raw, allow_pickle=False) as archived:
                if (int(archived['seed']) != controls['seed'] or controls['seed'] != upstream_info['seed']
                        or int(archived['fold']) != fold or int(archived['graph']) != graph):
                    raise ValueError('Held-out random seed or archived identity differs')
                np.testing.assert_array_equal(archived['area'], area)
                for key, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(archived[key], expected)
                baseline = phase.snapshot(archived, f'partitioned_graph{graph}_')
                treated = phase.snapshot(archived, f'every_spike_graph{graph}_')
            generated = burst.run(network, controls, setup, background, jump=0., trigger='every_spike', dc=dc)
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area, start_s=p.start_s,
                          dt_s=p.dt_s, conditions=layout[0], groups=layout[1], weights=layout[2], dc_pa=dc)
            metrics = phase.save_comparison(arrays, CONTROL, graph, generated, p, area, layout, real, real_short)
            hz = round(1. / p.dt_s)
            events = burst.simulated_events(generated, p, len(area))
            sim_timing = timing.timing_profile(events, layout[2], area, hz)
            outer.extend(row for row in matched['outer'] if row['arm'] in COMPARATORS and row['graph'] == graph)
            outer.append(dict(**metrics, timing=timing.errors(real_timing, sim_timing),
                              windows=burst.interval_windows(events, layout[2], area, hz)))
            if not np.any(dc):
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(arrays[f'{CONTROL}_graph{graph}_{key}'], baseline[key])
                    np.testing.assert_array_equal(baseline[key], treated[key])
            filename = Path('dc_raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(output / filename, arrays)
            graph_records.append(dict(graph=graph, seed=controls['seed'], source_raw=str(source_raw),
                                      source_raw_sha256=info['raw_sha256'], raw_path=str(filename),
                                      raw_sha256=phase.digest(output / filename)))
    print(json.dumps(dict(stage=CONTROL, fold=fold, dc_pa=dc)), flush=True)
    return dict(fold=fold, graphs=graph_records, dc_pa=dc, outer=outer)


def summarize(records):
    overall = {}
    for arm in (*COMPARATORS, CONTROL):
        rows = [row for case in records for row in case['outer'] if row['arm'] == arm]
        if len(rows) != 8:
            raise ValueError('Expected eight held-out graph scores per arm')
        overall[arm] = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in phase.SCORE_KEYS}
        overall[arm]['timing'] = [{key: np.mean([row['timing'][region][key] for row in rows], axis=0).tolist()
                                  for key in rows[0]['timing'][region]} for region in range(2)]
        overall[arm]['windows'] = [{key: np.mean([row['windows'][window][key] for row in rows], axis=0).tolist()
                                   for key in rows[0]['windows'][window]} for window in range(len(burst.WINDOWS_MS))]
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, default=burst.OUT)
    args = parser.parse_args()
    burst_path = args.output_dir / 'summary.json'
    transfer_path = transfer.OUT / 'summary.json'
    matched, old = (json.loads(path.read_text()) for path in (burst_path, transfer_path))
    cases, recovery_sha = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    earlier = {row['fold']: row for row in old['records'] if row['pair'] == burst.PAIR}
    matched_by_fold = {row['fold']: row for row in matched['records']}
    if (matched['status'] != 'complete' or matched['pair'] != burst.PAIR or len(cases) != 4
            or matched['config']['recovery_manifest'] != recovery_sha
            or matched['config']['transfer_sha256'] != phase.digest(transfer_path)
            or set(matched_by_fold) != set(earlier) or set(earlier) != {case['fold'] for case in cases}):
        raise ValueError('Incompatible burst and transfer inputs')
    for path, sha in {**old['config']['source_sha256'], **matched['config']['source_sha256']}.items():
        phase.assert_hash(path, sha)
    (args.output_dir / 'dc_raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, earlier[case['fold']], matched_by_fold[case['fold']], args.output_dir) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_case, jobs))
    overall = summarize(results)
    for arm in COMPARATORS:
        if overall[arm] != matched['overall'][arm]:
            raise ValueError('Inherited comparator summary differs')
    summary = dict(status='complete', pair=burst.PAIR, records=results, overall=overall, windows_ms=burst.WINDOWS_MS,
                   inputs_sha256={str(path): phase.digest(path) for path in (burst_path, transfer_path)},
                   source_sha256=phase.digest(__file__),
                   scope='Tonic control uses each fold\'s previously selected every-spike DC offset, zero new conductance, '
                         'and identical background, network, visual design and random seed. No new calibration. '
                         'A matched input offset does not imply equal output rates.')
    phase.save_json(args.output_dir / 'dc_control.json', summary)
    print(json.dumps({arm: v['short_isi_abs_error'] for arm, v in overall.items()}), flush=True)


if __name__ == '__main__':
    main()
