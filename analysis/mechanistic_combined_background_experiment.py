"""Combine independently TRAIN-selected fast and slow inputs on pair 2."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_phase_background_experiment as phase
import mechanistic_regional_background_experiment as regional


OUT = phase.OUT.with_name('mechanistic_combined_background')
PAIR = regional.PAIR
ARMS = ('frozen', 'visual_gate', 'slow_regional', 'combined')


def check_identity(checkpoint, archive, pair, fold):
    if (checkpoint['pair'], checkpoint['fold'], str(archive['pair']), int(archive['fold'])) != (pair, fold, pair, fold):
        raise ValueError(f'Source case does not match {pair} fold {fold}')


def run_case(job):
    case, output, recovery_sha = job
    fold = case['fold']
    tag = PAIR.replace('/', '_') + f'_fold{fold}'
    phase_path = phase.OUT / f'{tag}.json'
    regional_path = regional.OUT / f'fold{fold}.json'
    gated_record = json.loads(phase_path.read_text())
    slow_record = json.loads(regional_path.read_text())
    gated_raw = phase.OUT / 'raw' / f'{tag}.npz'
    slow_raw = regional.OUT / 'raw' / f'fold{fold}.npz'
    baseline = case['baseline']
    sources = {
        str(gated_raw): gated_record['archive_sha256'],
        str(slow_raw): slow_record['raw_sha256'],
        case['source_path']: case['source_sha256'],
        case['parent_fit_path']: case['parent_fit_sha256'],
        baseline['raw_path']: baseline['raw_sha256'],
    }
    for path, sha in sources.items():
        phase.assert_hash(path, sha)
    for path in (phase_path, regional_path):
        sources[str(path)] = phase.digest(path)
    if gated_record['config']['recovery_manifest'] != recovery_sha or slow_record['provenance']['parent_sha256'] != recovery_sha:
        raise ValueError('Phase and regional must come from the same recovery archive')
    for path in (phase.__file__, phase.engine.__file__):
        phase.assert_hash(path, gated_record['config']['source_sha256'][str(Path(path).resolve())])
    phase.assert_hash(phase.engine.__file__, slow_record['provenance']['engine_sha256'])
    for path in (case['source_path'], case['parent_fit_path'], baseline['raw_path']):
        if slow_record['sources'][path] != sources[path]:
            raise ValueError('Regional archive baseline does not match')
    fast = gated_record['rms_pa']
    scale = gated_record['post_scale']
    slow = slow_record['rms_pa']

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(baseline['raw_path'], allow_pickle=False) as frozen,
          np.load(gated_raw, allow_pickle=False) as gated,
          np.load(slow_raw, allow_pickle=False) as regional_raw):
        check_identity(gated_record, gated, PAIR, fold)
        check_identity(slow_record, regional_raw, PAIR, fold)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        design = regional.design(fit, 'sim_')
        real = phase.prior.profile(fit['real_counts5ms'], *regional.design(fit, 'real_'), area)
        for archive in (gated, regional_raw):
            for key, value in dict(area=area, dt_s=p.dt_s, start_s=p.start_s,
                                   real_curve=real[0], real_lag=real[1], real_variance=real[2],
                                   conditions=design[0], groups=design[1], weights=design[2]).items():
                np.testing.assert_array_equal(archive[key], value, err_msg=key)
        for key, value in dict(rms_pa=fast, post_scale=scale).items():
            np.testing.assert_array_equal(gated[key], value)
        np.testing.assert_array_equal(regional_raw['rms_pa'], slow)
        data = phase.prior.fit.real_data(tuple(PAIR.split('/')))
        for name, checksum in data['sources'].items():
            if checksum != slow_record['provenance']['mat_sha256'][name]:
                raise ValueError(f'Recording provenance does not match: {name}')
        test = np.isin(data['source_rows'], fit['test_rows'])
        np.testing.assert_array_equal(data['source_rows'][test], fit['test_rows'])
        np.testing.assert_array_equal(data['fine_counts5ms'][test], fit['real_counts5ms'])
        num, den = phase.prior.fit.real_isi(data, test)
        real_isi = num[:, 2] / den

        arrays = dict(pair=PAIR, fold=fold, area=area, dt_s=p.dt_s, start_s=p.start_s,
                      real_curve=real[0], real_lag=real[1], real_variance=real[2],
                      conditions=design[0], groups=design[1], weights=design[2],
                      fast_rms_pa=fast, post_scale=scale, regional_rms_pa=slow)
        rows = []
        for graph in range(2):
            network, controls = phase.load_graph(frozen, graph)
            if network['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
                raise ValueError('Wrong held-out graph or simulation seed')
            baseline_events = phase.snapshot(gated, f'frozen_graph{graph}_')
            checks = [phase.snapshot(regional_raw, f'frozen_graph{graph}_'),
                      phase.prior.readout(phase.snapshot(frozen, f'outer_graph{graph}_'), p, area)[1]]
            for other in checks:
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(baseline_events[key], other[key], err_msg=key)
            fast_events = phase.snapshot(gated, f'visual_gate_graph{graph}_')
            slow_events = phase.snapshot(regional_raw, f'slow_regional_graph{graph}_')
            if fast == 0 or slow == 0:
                combined = slow_events if fast == 0 else fast_events
            else:
                combined = phase.run(network, controls, setup, fast, True, post_scale=scale, regional_rms_pa=slow)
            for arm, events in zip(ARMS, (baseline_events, fast_events, slow_events, combined), strict=True):
                rows.append(phase.save_comparison(arrays, arm, graph, events, p, area, design, real, real_isi))
            print(json.dumps(dict(stage='graph_complete', fold=fold, graph=graph)), flush=True)

    raw_path = output / 'raw' / f'fold{fold}.npz'
    phase.atomic_savez(raw_path, arrays)
    return dict(pair=PAIR, fold=fold, sources=sources, outer=rows, archive_sha256=phase.digest(raw_path),
                fast_rms_pa=fast, post_scale=scale, regional_rms_pa=slow,
                real_zero_lag=real[1][:, phase.prior.ZERO].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    cases, recovery_sha = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == PAIR]
    if len(cases) != 4 or {case['fold'] for case in cases} != set(range(4)):
        raise ValueError(f'Expected all four folds for {PAIR}')
    (args.output_dir / 'raw').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, [(case, args.output_dir, recovery_sha) for case in cases]))
    overall = {}
    for arm in ARMS:
        rows = [row for record in records for row in record['outer'] if row['arm'] == arm]
        overall[arm] = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in phase.SCORE_KEYS}
    result = dict(status='complete', pair=PAIR, cases=len(records), records=records, overall=overall,
                  source_sha256=phase.digest(__file__), recovery_manifest=recovery_sha,
                  real_zero_lag=np.mean([record['real_zero_lag'] for record in records], axis=0).tolist(),
                  scope='Composition of previously TRAIN-selected fast and slow inputs. No joint fitting. Two held-out graphs per fold.')
    phase.save_json(args.output_dir / 'summary.json', result)
    print(json.dumps(overall), flush=True)


if __name__ == '__main__':
    main()
