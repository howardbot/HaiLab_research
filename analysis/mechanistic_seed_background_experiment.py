"""Recalibrate the fast component and replicate fitted networks with fresh spike draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np

import mechanistic_joint_background_experiment as joint
import mechanistic_phase_background_experiment as phase
from mechanistic_regional_background_experiment import design


OUT = joint.OUT.with_name('mechanistic_seed_background')
ARMS = ('frozen', 'previous_combined', 'jointly_regional', 'robust_regional')
TRAIN_GROUPS = 4
N_REPLICATES = 2
CALIBRATION_OFFSET = 180000001
EVALUATION_OFFSET = 290000001
SCALES = (.5, 0., 1.)


@contextmanager
def context(case, previous):
    sources = dict(previous['sources'])
    for key in ('source', 'parent_fit'):
        if sources[case[key + '_path']] != case[key + '_sha256']:
            raise ValueError('Calibration input differs from the earlier fit')
    if sources[case['baseline']['raw_path']] != case['baseline']['raw_sha256']:
        raise ValueError('Calibration input differs from the recovery baseline')
    for path, sha in sources.items():
        phase.assert_hash(path, sha)
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit):
        setup = phase.load_and_validate(source, case)
        yield setup, fit


def training(job):
    case, previous, graph, amplitude = job
    with context(case, previous) as (setup, fit):
        index, = np.flatnonzero(fit['variant_names'] == 'marginalburst_candidate')
        train_path = str(fit['train_archive_paths'][index])
        phase.assert_hash(train_path, str(fit['train_archive_sha256'][index]))
        if np.intersect1d(fit['train_rows'], fit['test_rows']).size:
            raise ValueError('Training and holdout rows overlap')
        train_data = phase.prior.fit.real_data(tuple(case['pair'].split('/')))
        take_real = np.isin(train_data['source_rows'], fit['train_rows'])
        np.testing.assert_array_equal(train_data['source_rows'][take_real], fit['train_rows'])
        train_design = tuple(train_data[key][take_real] for key in ('condition', 'group', 'weights'))
        area = fit['area']
        real = phase.prior.profile(train_data['fine_counts5ms'][take_real], *train_design, area)
        with np.load(train_path, allow_pickle=False) as saved:
            if str(saved['stage']) != 'train':
                raise ValueError('Expected training network archive')
            for actual, expected in zip(design(saved, 'sim_'), design(fit, 'sim_train_'), strict=True):
                np.testing.assert_array_equal(actual, expected)
            groups = saved['sim_groups']
            take = np.isin(groups, np.unique(groups)[:TRAIN_GROUPS])
            layout = design(saved, 'sim_', take)
            network, controls = joint.read_train_graph(saved, graph, take)
            if network['graph_seed'] in fit['test_graph_seeds'] or controls['seed'] in fit['test_seeds']:
                raise ValueError('Training graph or original seed overlaps held-out cases')
        controls['seed'] += CALIBRATION_OFFSET
        slow = previous['settings']['jointly_regional']['slow_rms_pa']
        grid = ([(fast, 1.) for fast in joint.FAST_AMPLITUDES] if amplitude is None
                else [(amplitude, scale) for scale in SCALES if scale != 1.])
        candidates = []
        for fast, scale in grid:
            simulated = joint.simulate(network, controls, setup, fast, scale, slow)
            counts, _ = phase.prior.readout(simulated, setup[0], area)
            profile = phase.prior.profile(counts, *layout, area)
            candidates.append(dict(fast=fast, scale=scale, graph=graph, **joint.loss(real, profile)))
    print(json.dumps(dict(stage='training', fold=case['fold'], graph=graph, gate=amplitude is not None)), flush=True)
    return dict(fold=case['fold'], graph=graph, trials=int(take.sum()), seed=controls['seed'],
                target_zero_lag=real[1][:, phase.prior.ZERO].tolist(),
                target_contrast=phase.prior.contrast(real[1]).tolist(), candidates=candidates)


def aggregate(train, gates=()):
    actual_r = train[0]['target_zero_lag']
    actual_contrast = train[0]['target_contrast']
    candidates = {}
    for draw in (*train, *gates):
        np.testing.assert_array_equal(draw['target_zero_lag'], actual_r)
        np.testing.assert_array_equal(draw['target_contrast'], actual_contrast)
        for row in draw['candidates']:
            candidates.setdefault((row['fast'], row['scale']), []).append(row)
    rows = []
    baseline = np.mean([row['variance_log_error'] for row in candidates[0., 1.]])
    for (fast, scale), simulations in candidates.items():
        if {row['graph'] for row in simulations} != {0, 1} or len(simulations) != 2:
            raise ValueError('Expected paired calibration graphs at each setting')
        means = {key: np.mean([row[key] for row in simulations], axis=0) for key in
                 ('zero_lag', 'timing_contrast', 'rate_mae_hz', 'psth_rmse_hz', 'variance_log_error')}
        losses = abs(means['zero_lag'] - actual_r) + .5 * abs(means['timing_contrast'] - actual_contrast)
        rows.append(dict(fast=fast, scale=scale, **{key: value.tolist() for key, value in means.items()},
                         losses=losses.tolist(), variance_guard=bool(means['variance_log_error'] <= baseline + .15),
                         graph_scores=sorted(simulations, key=lambda row: row['graph'])))
    return rows


def choose_pre(rows, frozen):
    eligible = [row for row in rows if row['variance_guard']
                and row['rate_mae_hz'] <= frozen['rate_mae_hz'] + .60
                and row['psth_rmse_hz'] <= frozen['psth_rmse_hz'] + .60]
    return min(eligible, key=lambda row: row['losses'][0])['fast'] if eligible else 0.


def choose_post(rows, fast, frozen):
    eligible = [row for row in rows if row['fast'] == fast and row['variance_guard']
                and row['rate_mae_hz'] <= frozen['rate_mae_hz'] + .60
                and row['psth_rmse_hz'] <= frozen['psth_rmse_hz'] + .60]
    if eligible:
        return min(eligible, key=lambda row: (row['losses'][1], abs(row['scale'] - .5)))
    return next(row for row in rows if row['fast'] == 0. and row['scale'] == 1.)


def settings(previous, composition, winner):
    old = previous['settings']['jointly_regional']
    return dict(frozen=(0., 1., (0., 0.)),
                previous_combined=(composition['fast_rms_pa'], composition['post_scale'], (composition['regional_rms_pa'],) * 2),
                jointly_regional=(old['fast_rms_pa'], old['post_scale'], old['slow_rms_pa']),
                robust_regional=(winner['fast'], winner['scale'], old['slow_rms_pa']))


def evaluate(job):
    case, earlier, graph, model_settings, out = job
    fold = case['fold']
    with (context(case, earlier) as (setup, fit),
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        p, area = setup[0], fit['area']
        network, controls = phase.load_graph(frozen, graph)
        if network['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
            raise ValueError('Wrong held-out graph or original simulation seed')
        test = phase.prior.fit.real_data(tuple(case['pair'].split('/')))
        test_rows = np.isin(test['source_rows'], fit['test_rows'])
        np.testing.assert_array_equal(test['source_rows'][test_rows], fit['test_rows'])
        np.testing.assert_array_equal(test['fine_counts5ms'][test_rows], fit['real_counts5ms'])
        real = phase.prior.profile(fit['real_counts5ms'], *design(fit, 'real_'), area)
        numer, denom = phase.prior.fit.real_isi(test, test_rows)
        real_isi = numer[:, 2] / denom
        layout = design(fit, 'sim_')
        n_trials = controls['n_trials']
        controls['condition_gain_by_trial_area'] = np.tile(controls['condition_gain_by_trial_area'], (N_REPLICATES, 1))
        controls['n_trials'] *= N_REPLICATES
        controls['seed'] += EVALUATION_OFFSET
        raw = dict(fold=fold, graph=graph, area=area, dt_s=p.dt_s, start_s=p.start_s, fresh_seed=controls['seed'],
                   real_curve=real[0], real_lag=real[1], real_variance=real[2],
                   conditions=layout[0], groups=layout[1], weights=layout[2])
        rows = []
        for arm, (fast, scale, slow) in model_settings.items():
            result = joint.simulate(network, controls, setup, fast, scale, slow)
            for repeat in range(N_REPLICATES):
                first = repeat * n_trials
                trial_ids = result['spike_trial']
                keep = (trial_ids >= first) & (trial_ids < first + n_trials)
                events = {key: result[key][keep].copy() for key in phase.EVENTS if key != 'n_trials'}
                events['n_trials'] = np.asarray(n_trials)
                events['spike_trial'] -= first
                row = phase.save_comparison(raw, arm, repeat, events, p, area, layout, real, real_isi)
                rows.append(dict(row, graph=graph, replicate=repeat))
    path = out / 'raw' / f'fold{fold}_graph{graph}.npz'
    phase.atomic_savez(path, raw)
    print(json.dumps(dict(stage='heldout', fold=fold, graph=graph)), flush=True)
    return dict(fold=fold, graph=graph, raw_sha256=phase.digest(path), seed=controls['seed'], outer=rows,
                real_zero_lag=real[1][:, phase.prior.ZERO].tolist(), real_contrast=phase.prior.contrast(real[1]).tolist())


def average_metrics(records):
    return {arm: {key: np.mean([row[key] for case in records for row in case['outer'] if row['arm'] == arm], axis=0).tolist()
                  for key in phase.SCORE_KEYS} for arm in ARMS}


def fold_average(records):
    metrics = {}
    for arm in ARMS:
        results = []
        for case in records:
            subset = [row for row in case['outer'] if row['arm'] == arm]
            real = np.asarray(case['real_zero_lag'])
            simulated = np.mean([row['zero_lag'] for row in subset], axis=0)
            results.append(dict(zero_lag_abs_error=abs(simulated - real),
                                epoch_drop_abs_error=float(abs((simulated[0] - simulated[1]) - (real[0] - real[1])))))
        metrics[arm] = {key: np.mean([row[key] for row in results], axis=0).tolist() for key in results[0]}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    cases, parent_sha = phase.prior.prepare()
    pair = joint.previous.PAIR
    cases = [case for case in cases if case['pair'] == pair]
    composition_path = joint.previous.OUT / 'summary.json'
    past_path = joint.OUT / 'summary.json'
    old = json.loads(past_path.read_text())
    composite = json.loads(composition_path.read_text())
    if old['config']['recovery_manifest'] != parent_sha or old['config']['previous_sha256'] != phase.digest(composition_path):
        raise ValueError('Expected paired frozen baselines')
    by_fold = {row['fold']: row for row in old['records']}
    old_combined = {row['fold']: row for row in composite['records']}
    for case in old['records']:
        if case['config'] != old['config']:
            raise ValueError('Inconsistent parent case configuration')
    for file, sha in old['config']['source_sha256'].items():
        phase.assert_hash(file, sha)
    (args.output_dir / 'raw').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        stationary = list(pool.map(training, [(case, dict(by_fold[case['fold']], sources=old_combined[case['fold']]['sources']), graph, None)
                                               for case in cases for graph in range(2)]))
        frozen = {}
        for case in cases:
            fold = case['fold']
            file = joint.REGIONAL_PARENT / f'fold{fold}.json'
            phase.assert_hash(file, old['config']['slow_inputs'][str(file)])
            frozen[fold] = json.loads(file.read_text())['train'][0]
        pre = {fold: choose_pre(aggregate([row for row in stationary if row['fold'] == fold]), frozen[fold]) for fold in by_fold}
        gates = list(pool.map(training, [(case, dict(by_fold[case['fold']], sources=old_combined[case['fold']]['sources']), graph, pre[case['fold']])
                                          for case in cases for graph in range(2) if pre[case['fold']] > 0.]))
        choices = {}
        for fold in by_fold:
            rows = aggregate([row for row in stationary if row['fold'] == fold], [row for row in gates if row['fold'] == fold])
            choice = choose_post(rows, pre[fold], frozen[fold])
            choices[fold] = dict(settings=settings(by_fold[fold], old_combined[fold], choice), train=rows)
            print(json.dumps(dict(stage='selected', fold=fold, fast=choice['fast'], scale=choice['scale'])), flush=True)
        evaluation = list(pool.map(evaluate, [(case, old_combined[case['fold']], graph, choices[case['fold']]['settings'], args.output_dir)
                                              for case in cases for graph in range(2)]))
    training_seeds = {row['seed'] for row in stationary}
    heldout_seeds = {row['seed'] for row in evaluation}
    if training_seeds & heldout_seeds or len(heldout_seeds) != 8:
        raise ValueError('Simulation seed sets overlap or held-out seeds are duplicated')
    records = []
    for fold in sorted(by_fold):
        graphs = [row for row in evaluation if row['fold'] == fold]
        np.testing.assert_array_equal(graphs[0]['real_zero_lag'], graphs[1]['real_zero_lag'])
        records.append(dict(fold=fold, **choices[fold], real_zero_lag=graphs[0]['real_zero_lag'],
                            real_contrast=graphs[0]['real_contrast'], graphs=graphs,
                            outer=[row for graph in graphs for row in graph['outer']]))
    historical = {arm: old['overall'][source] for arm, source in
                  zip(ARMS[:-1], ('frozen', 'previous_combined', 'jointly_regional'), strict=True)}
    summary = dict(status='complete', pair=pair, cases=len(records), records=records, historical=historical,
                   overall=average_metrics(records), fold_average=fold_average(records),
                   real_zero_lag=np.mean([row['real_zero_lag'] for row in records], axis=0).tolist(),
                   training_seeds=sorted(training_seeds), heldout_seeds=sorted(heldout_seeds),
                   scope='New simulated trial streams on the same fixed graphs and recorded folds. '
                   'Two simulated replicates per graph share a seed stream and have distinct trials. '
                   'Slow gains inherited each fold, fast RMS and gate retuned on two training graphs and four simulated groups per graph.',
                   inputs={str(past_path): phase.digest(past_path), str(composition_path): phase.digest(composition_path)},
                   source_sha256=phase.digest(__file__))
    phase.save_json(args.output_dir / 'summary.json', summary)
    print(json.dumps(summary['overall']), flush=True)


if __name__ == '__main__':
    main()
