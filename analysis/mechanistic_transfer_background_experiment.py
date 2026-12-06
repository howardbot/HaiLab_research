"""Test TRAIN-calibrated slow input sharing in the three other recordings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_joint_background_experiment as joint
import mechanistic_phase_background_experiment as phase
import mechanistic_transfer_background_model as engine
from mechanistic_regional_background_experiment import design


OUT = phase.OUT.with_name('mechanistic_transfer_background')
ARMS = ('frozen', 'fast_only', 'partitioned')
TRAIN_SEED_OFFSET = 380000001
TEST_SEED_OFFSET = 490000001
REGIONAL_INCREASE = .125


def estimate(real, train_design, graphs, setup, area, rms, scale):
    base, cross = engine.inherited(graphs[0][1])
    if engine.inherited(graphs[1][1]) != (base, cross):
        raise ValueError('Paired training graphs have different inherited variance allocations')
    grid = tuple(dict.fromkeys([base, 0., min(1. - cross, base + REGIONAL_INCREASE)]))
    profiles = {}

    def simulate_setting(allocation):
        if allocation not in profiles:
            results = []
            for network, controls in graphs:
                generated = engine.simulate(network, controls, setup, rms, scale, allocation)
                counts, _ = phase.prior.readout(generated, setup[0], area)
                results.append(phase.prior.score(real, phase.prior.profile(counts, *train_design, area)))
            profiles[allocation] = results
        return profiles[allocation]

    for fraction in grid:
        simulate_setting((fraction, fraction))
    chosen = tuple(min(grid, key=lambda f: np.mean([abs(np.log(row['variance_ratio'][a]))
                                                  for row in profiles[f, f]])) for a in range(2))
    candidate = simulate_setting(chosen)
    original = profiles[base, base]
    gain = np.mean([row['variance_log_error'] for row in original]) - np.mean([row['variance_log_error'] for row in candidate])
    errors = {key: np.mean([row[key] for row in candidate], axis=0) - np.mean([row[key] for row in original], axis=0)
              for key in ('rate_mae_hz', 'psth_rmse_hz', 'zero_lag_abs_error')}
    passes = bool(gain >= .03 and errors['rate_mae_hz'] <= .35 and errors['psth_rmse_hz'] <= .35
                  and np.all(errors['zero_lag_abs_error'] <= .01))
    return dict(inherited=[base, base], global_fraction=cross, proposed=list(chosen),
                selected=list(chosen) if passes else [base, base], eligible=passes,
                training_log_variance_gain=float(gain), guard_changes={key: val.tolist() for key, val in errors.items()},
                settings=[dict(regional=list(setting), graphs=rows) for setting, rows in profiles.items()])


def source_fit(case, archived, config):
    for source in ('source', 'parent_fit'):
        phase.assert_hash(case[source + '_path'], case[source + '_sha256'])
    phase.assert_hash(case['baseline']['raw_path'], case['baseline']['raw_sha256'])
    names = tuple(case['pair'].split('/'))
    data = phase.prior.fit.real_data(names)
    for name, digest in data['sources'].items():
        if config['mat_sha256'][name + '.mat'] != digest:
            raise ValueError(f'Unexpected recording file for {name}')
    train = np.isin(data['source_rows'], archived['train_rows'])
    test = np.isin(data['source_rows'], archived['test_rows'])
    if np.any(train & test):
        raise ValueError('Train and holdout overlap')
    np.testing.assert_array_equal(data['source_rows'][train], archived['train_rows'])
    np.testing.assert_array_equal(data['source_rows'][test], archived['test_rows'])
    np.testing.assert_array_equal(data['fine_counts5ms'][test], archived['real_counts5ms'])
    np.testing.assert_array_equal(data['area'], archived['area'])
    return data, train, test


def run_case(job):
    case, previous, config, out = job
    pair, fold = case['pair'], case['fold']
    name = pair.replace('/', '_') + f'_fold{fold}'
    checkpoint = out / f'{name}.json'
    if checkpoint.exists():
        record = json.loads(checkpoint.read_text())
        if record['config'] != config:
            raise ValueError(f'Incompatible checkpoint: {checkpoint}')
        for graph in record['graphs']:
            phase.assert_hash(out / graph['raw_path'], graph['raw_sha256'])
        return record

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, test = source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        train_real = phase.prior.profile(data['fine_counts5ms'][train], *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        branch, = np.flatnonzero(fit['variant_names'] == 'marginalburst_candidate')
        train_path = str(fit['train_archive_paths'][branch])
        train_sha = str(fit['train_archive_sha256'][branch])
        phase.assert_hash(train_path, train_sha)
        with np.load(train_path, allow_pickle=False) as archive:
            if str(archive['stage']) != 'train':
                raise ValueError('Expected training graph archive')
            for source_rows, expected in zip(design(archive, 'sim_'), design(fit, 'sim_train_'), strict=True):
                np.testing.assert_array_equal(source_rows, expected)
            groups = archive['sim_groups']
            take = np.isin(groups, np.unique(groups)[:2])
            train_design = design(archive, 'sim_', take)
            graphs = [joint.read_train_graph(archive, graph, take) for graph in range(2)]
        for network, controls in graphs:
            if network['graph_seed'] in fit['test_graph_seeds'] or controls['seed'] in fit['test_seeds']:
                raise ValueError('Training and held-out graph or seed overlap')
            controls['seed'] += TRAIN_SEED_OFFSET
        rms, scale = previous['rms_pa'], previous['post_scale']
        calibration = estimate(train_real, train_design, graphs, setup, area, rms, scale)
        print(json.dumps(dict(stage='calibrated', pair=pair, fold=fold, selected=calibration['selected'],
                              preexisting=calibration['inherited'], gain=calibration['training_log_variance_gain'])), flush=True)
        recorded = phase.prior.profile(fit['real_counts5ms'], *design(fit, 'real_'), area)
        simulated_layout = design(fit, 'sim_')
        numbers, denominators = phase.prior.fit.real_isi(data, test)
        real_isi = numbers[:, 2] / denominators
        graph_rows = []
        outer = []
        for graph in range(2):
            network, controls = phase.load_graph(frozen, graph)
            if network['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
                raise ValueError('Unexpected held-out graph and seed')
            base, cross = engine.inherited(controls)
            if [base, base] != calibration['inherited'] or cross != calibration['global_fraction']:
                raise ValueError('Training and held-out archives use different slow fractions')
            controls['seed'] += TEST_SEED_OFFSET
            arrays = dict(pair=pair, fold=fold, graph=graph, area=area, dt_s=p.dt_s, start_s=p.start_s,
                          fresh_seed=controls['seed'], real_curve=recorded[0], real_lag=recorded[1], real_variance=recorded[2],
                          conditions=simulated_layout[0], groups=simulated_layout[1], weights=simulated_layout[2])
            models = {'frozen': (0., 1., [base, base]), 'fast_only': (rms, scale, [base, base]),
                      'partitioned': (rms, scale, calibration['selected'])}
            cache = {}
            for arm, (fast, gate, allocation) in models.items():
                key = (fast, gate if fast else 1., *allocation)
                if key not in cache:
                    cache[key] = engine.simulate(network, controls, setup, fast, gate, allocation)
                score = phase.save_comparison(arrays, arm, 0, cache[key], p, area, simulated_layout, recorded, real_isi)
                outer.append(dict(score, graph=graph))
            raw_path = Path('raw') / f'{name}_graph{graph}.npz'
            phase.atomic_savez(out / raw_path, arrays)
            graph_rows.append(dict(graph=graph, seed=controls['seed'], raw_path=str(raw_path), raw_sha256=phase.digest(out / raw_path)))
    result = dict(pair=pair, fold=fold, config=config, rms_pa=rms, post_scale=scale, calibration=calibration,
                  graphs=graph_rows, outer=outer, parent_fit=case['parent_fit_path'], parent_fit_sha256=case['parent_fit_sha256'],
                  real_zero_lag=recorded[1][:, phase.prior.ZERO].tolist())
    phase.save_json(checkpoint, result)
    print(json.dumps(dict(stage='complete', pair=pair, fold=fold)), flush=True)
    return result


def summarize(records):
    return {arm: {key: np.mean([row[key] for case in records for row in case['outer'] if row['arm'] == arm], axis=0).tolist()
                  for key in phase.SCORE_KEYS} for arm in ARMS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    cases, manifest_sha = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] != joint.previous.PAIR]
    previous_file = phase.OUT / 'summary.json'
    previous = json.loads(previous_file.read_text())
    if previous['config']['recovery_manifest'] != manifest_sha or len(cases) != 12:
        raise ValueError('Expected three pairs with four held-out folds')
    for filename, checksum in previous['config']['source_sha256'].items():
        phase.assert_hash(filename, checksum)
    old = {(row['pair'], row['fold']): row for row in previous['records']}
    config = dict(recovery_manifest=manifest_sha, phase_summary=phase.digest(previous_file),
                  mat_sha256=previous['config']['mat_sha256'], train_seed_offset=TRAIN_SEED_OFFSET,
                  test_seed_offset=TEST_SEED_OFFSET, regional_increase=REGIONAL_INCREASE,
                  source_sha256={str(Path(f).resolve()): phase.digest(f) for f in (__file__, engine.__file__, joint.__file__)})
    (args.output_dir / 'raw').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, [(case, old[case['pair'], case['fold']], config, args.output_dir) for case in cases]))
    pairs = sorted({row['pair'] for row in records})
    by_pair = {}
    for pair in pairs:
        rows = [row for row in records if row['pair'] == pair]
        if len({graph['seed'] for row in rows for graph in row['graphs']}) != 8:
            raise ValueError(f'Held-out seed duplication within {pair}')
        by_pair[pair] = summarize(rows)
    summary = dict(status='complete', config=config, cases=len(records), records=records, by_pair=by_pair,
                   overall=summarize(records), real_zero_lag=np.mean([row['real_zero_lag'] for row in records], axis=0).tolist(),
                   scope='Three recording pairs beyond the earlier low-variance pair. Same physical network and fast settings '
                   'as previous phase fit. Added two per-region shares of fixed slow input variance, selected using train groups only. '
                   'Two reseeded simulation graphs per held-out recording fold. Some seed labels recur across pairs '
                   'as in the archived design; no independent-replicate inference across pairs. PRE then POST, CIP then V3A.')
    phase.save_json(args.output_dir / 'summary.json', summary)
    print(json.dumps(summary['overall']), flush=True)


if __name__ == '__main__':
    main()
