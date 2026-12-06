"""Test visual-state-dependent fast input sharing on frozen recording folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_fast_background_experiment as prior
import mechanistic_phase_background_model as engine
from mechanistic_clockrefine_experiment import assert_hash, atomic_savez, digest, load_graph, save_json
from mechanistic_recoveryvoltage_experiment import load_and_validate


OUT = prior.OUT.with_name('mechanistic_phase_background')
POST_SCALES = (0., .5, 1.)
ARMS = ('frozen', 'stationary_previous', 'stationary_matched', 'visual_gate')
EVENTS = ('spike_step', 'spike_trial', 'spike_unit', 'n_trials')
SCORE_KEYS = ('rate_mae_hz', 'psth_rmse_hz', 'variance_ratio', 'variance_log_error', 'zero_lag',
              'zero_lag_abs_error', 'timing_contrast', 'timing_contrast_abs_error', 'lag_rmse',
              'epoch_drop', 'epoch_drop_abs_error', 'short_isi_abs_error')


def run(network, controls, setup, amplitude, shared, *, post_scale=1., regional_rms_pa=0.):
    p, mechanism, pulses, rise = setup
    visual = prior.parent.VISUAL
    waveform = visual.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], visual.SPEED)
    ref_steps = np.full(len(network['area']), round(p.refractory_s / p.dt_s), dtype=int)
    return engine.simulate(network, p, pulses, rms_pa=amplitude, shared=shared,
                           post_scale=post_scale, regional_rms_pa=regional_rms_pa,
                           **controls, mechanism=mechanism, tau_by_area=rise, **visual.MODEL,
                           earlier_waveform=waveform, state_threshold=visual.state.THRESHOLD,
                           refractory_steps_by_unit=ref_steps)


def snapshot(archive, prefix):
    return {field: archive[prefix + field] for field in EVENTS}


def save_comparison(raw, arm, graph, result, p, area, design, real, real_isi):
    counts, events = prior.readout(result, p, area)
    simulated = prior.profile(counts, *design, area)
    stem = f'{arm}_graph{graph}_'
    raw.update({stem + key: value for key, value in events.items()})
    raw[stem + 'lag'] = simulated[1]
    raw[stem + 'curve'] = simulated[0]
    metrics = prior.score(real, simulated)
    drop = metrics['zero_lag'][0] - metrics['zero_lag'][1]
    recorded_drop = real[1][0, prior.ZERO] - real[1][1, prior.ZERO]
    intervals = prior.short_gaps(events, p, area)
    return dict(arm=arm, graph=graph, **metrics, epoch_drop=drop,
                epoch_drop_abs_error=float(abs(recorded_drop - drop)),
                short_isi_abs_error=np.abs(real_isi - intervals).tolist())


def choose_pre(grid):
    eligible = [setting for setting in grid if setting['rate_mae_hz'] <= grid[0]['rate_mae_hz'] + .50]
    return min(eligible, key=lambda setting: sum(setting[key][0] for key in
               ('zero_lag_abs_error', 'timing_contrast_abs_error')))


def choose_post(grid, baseline):
    for setting in grid:
        setting['eligible'] = (setting['rate_mae_hz'] <= baseline['rate_mae_hz'] + .50
                               and setting['psth_rmse_hz'] <= baseline['psth_rmse_hz'] + .50
                               and setting['variance_log_error'] <= baseline['variance_log_error'] + .15)
    eligible = [setting for setting in grid if setting['eligible']]
    return min(eligible, key=lambda setting: sum(setting[key][1] for key in
               ('zero_lag_abs_error', 'timing_contrast_abs_error'))) if eligible else None


def review_train(prior_case, case, setup, fit, train_real, train_path):
    pre = choose_pre(prior_case['train'])
    amplitude = pre['rms_pa']
    anchor = dict(pre, post_scale=1.)
    if amplitude == 0.:
        return amplitude, 1., [anchor]
    with np.load(train_path, allow_pickle=False) as training:
        if str(training['stage']) != 'train':
            raise ValueError('Expected the training simulation archive')
        for field in ('conditions', 'groups', 'weights'):
            np.testing.assert_array_equal(training['sim_' + field], fit['sim_train_' + field])
        groups = training['sim_groups']
        take = np.isin(groups, np.unique(groups)[:prior.TRAIN_DESIGN_GROUPS])
        design = (training['sim_conditions'][take], groups[take], training['sim_weights'][take])
        network, controls = prior.training_graph(training, take)
        if network['graph_seed'] in fit['test_graph_seeds'] or controls['seed'] in fit['test_seeds']:
            raise ValueError(f'Train/holdout graph or seed overlap in {case["pair"]}')
        grid = [anchor]
        for scale in POST_SCALES[:-1]:
            result = run(network, controls, setup, amplitude, True, post_scale=scale)
            counts, _ = prior.readout(result, setup[0], fit['area'])
            metrics = prior.score(train_real, prior.profile(counts, *design, fit['area']))
            for key in ('zero_lag', 'timing_contrast'):
                np.testing.assert_array_equal(metrics[key][0], pre[key][0], err_msg=key)
            grid.append(dict(metrics, rms_pa=amplitude, post_scale=scale))
    winner = choose_post(grid, prior_case['train'][0])
    return (0., 1., grid) if winner is None else (amplitude, winner['post_scale'], grid)


def run_case(job):
    case, earlier, output, fingerprint = job
    tag = case['pair'].replace('/', '_') + f"_fold{case['fold']}"
    record_path, raw_path = output / f'{tag}.json', output / 'raw' / f'{tag}.npz'
    if record_path.exists():
        saved = json.loads(record_path.read_text())
        if saved['config'] != fingerprint:
            raise ValueError(f'Incompatible checkpoint: {record_path}')
        assert_hash(raw_path, saved['archive_sha256'])
        return saved
    old_raw_path = Path(fingerprint['stationary_summary']).parent / 'raw' / f'{tag}.npz'
    assert_hash(old_raw_path, earlier['archive_sha256'])
    for archive, checksum in earlier['sources'].items():
        assert_hash(archive, checksum)
    baseline = case['baseline']
    assert_hash(baseline['raw_path'], baseline['raw_sha256'])
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(baseline['raw_path'], allow_pickle=False) as frozen,
          np.load(old_raw_path, allow_pickle=False) as old):
        setup = load_and_validate(source, case)
        p, area = setup[0], fit['area']
        data = prior.fit.real_data(tuple(case['pair'].split('/')))
        if any(fingerprint['mat_sha256'].get(name + '.mat') != sha for name, sha in data['sources'].items()):
            raise ValueError('Recorded source hash differs')
        train = np.isin(data['source_rows'], fit['train_rows'])
        if np.intersect1d(fit['train_rows'], fit['test_rows']).size:
            raise ValueError('Training and holdout rows overlap')
        np.testing.assert_array_equal(data['source_rows'][train], fit['train_rows'])
        train_real = prior.profile(data['fine_counts5ms'][train], data['condition'][train], data['group'][train],
                                   data['weights'][train], area)
        index, = np.flatnonzero(fit['variant_names'] == 'marginalburst_candidate')
        train_path = str(fit['train_archive_paths'][index])
        assert_hash(train_path, str(fit['train_archive_sha256'][index]))
        amplitude, scale, grid = review_train(earlier, case, setup, fit, train_real, train_path)
        print(json.dumps(dict(stage='train', case=tag, rms_pa=amplitude, post_scale=scale)), flush=True)

        real_design = tuple(fit['real_' + key] for key in ('conditions', 'groups', 'weights'))
        design = tuple(fit['sim_' + key] for key in ('conditions', 'groups', 'weights'))
        real = prior.profile(fit['real_counts5ms'], *real_design, area)
        raw = dict(pair=case['pair'], fold=case['fold'], area=area, dt_s=p.dt_s, start_s=p.start_s,
                   real_lag=real[1], real_curve=real[0], real_variance=real[2],
                   conditions=design[0], groups=design[1], weights=design[2], rms_pa=amplitude, post_scale=scale)
        rows = []
        for graph in range(2):
            network, controls = load_graph(frozen, graph)
            if network['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
                raise ValueError('Wrong held-out network or seed')
            anchor = snapshot(old, f'frozen_graph{graph}_')
            previous = snapshot(old, f'fast_shared_graph{graph}_')
            if amplitude == 0:
                match = anchor
            elif amplitude == earlier['rms_pa']:
                match = previous
            else:
                match = run(network, controls, setup, amplitude, True)
            gated = match if scale == 1. else run(network, controls, setup, amplitude, True, post_scale=scale)
            for arm, events in zip(ARMS, (anchor, previous, match, gated), strict=True):
                rows.append(save_comparison(raw, arm, graph, events, p, area, design, real, earlier['real_short_isi']))
            step_zero = round(-p.start_s / p.dt_s)
            mask = [(events['spike_step'] <= step_zero) & (events['spike_unit'] < len(area))
                    for events in (match, gated)]
            for key in EVENTS[:-1]:
                np.testing.assert_array_equal(match[key][mask[0]], gated[key][mask[1]], err_msg=key)
    atomic_savez(raw_path, raw)
    record = dict(pair=case['pair'], fold=case['fold'], rms_pa=amplitude, post_scale=scale, train=grid,
                  config=fingerprint, outer=rows, archive_sha256=digest(raw_path),
                  real_zero_lag=real[1][:, prior.ZERO].tolist(), real_timing_contrast=prior.contrast(real[1]).tolist())
    save_json(record_path, record)
    print(json.dumps(dict(stage='complete', case=tag, rms_pa=amplitude, post_scale=scale)), flush=True)
    return record


def summarize(cases):
    result = {}
    for arm in ARMS:
        rows = [row for case in cases for row in case['outer'] if row['arm'] == arm]
        result[arm] = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in SCORE_KEYS}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    cases, manifest_sha = prior.prepare()
    path = prior.OUT / 'summary.json'
    earlier = json.loads(path.read_text())
    old = {(case['pair'], case['fold']): case for case in earlier['records']}
    model_files = (__file__, engine.__file__, prior.__file__, prior.engine.__file__)
    fingerprint = dict(source_sha256={str(Path(filename).resolve()): digest(filename) for filename in model_files},
                       recovery_manifest=manifest_sha, stationary_summary=str(path), stationary_sha256=digest(path),
                       mat_sha256={Path(name).name: sha for name, sha in earlier['config']['mat_sha256'].items()},
                       post_scales=list(POST_SCALES), tau_s=engine.FAST_TAU_S)
    if (earlier['config']['driver_sha256'] != digest(prior.__file__)
            or earlier['config']['engine_sha256'] != digest(prior.engine.__file__)):
        raise ValueError('Stationary archive source does not match')
    (args.output_dir / 'raw').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_case, [(case, old[case['pair'], case['fold']], args.output_dir, fingerprint) for case in cases]))
    summary = dict(config=fingerprint, cases=len(rows), records=rows, overall=summarize(rows),
                   real_zero_lag=np.mean([row['real_zero_lag'] for row in rows], axis=0).tolist(),
                   scope='Retrospective held-out folds. Pre RMS and sharing gate were selected using TRAIN only. PRE then POST, CIP then V3A.',
                   by_pair={pair: summarize([row for row in rows if row['pair'] == pair]) for pair in sorted({row['pair'] for row in rows})})
    save_json(args.output_dir / 'summary.json', summary)
    print(json.dumps(dict(cases=len(rows), overall=summary['overall'])), flush=True)


if __name__ == '__main__':
    main()
