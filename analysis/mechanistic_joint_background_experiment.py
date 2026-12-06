"""Jointly calibrate slow regional amplitudes and fast sharing on recording pair 2."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_combined_background_experiment as previous
import mechanistic_phase_background_experiment as phase
from mechanistic_regional_background_experiment import design


OUT = phase.OUT.with_name('mechanistic_joint_background')
REGIONAL_PARENT = phase.OUT.with_name('mechanistic_regional_background_extended')
ARMS = ('frozen', 'phase_only', 'previous_combined', 'jointly_symmetric', 'jointly_regional')
FAST_AMPLITUDES = (0., 10., 15., 20.)
POST_SCALES = (0., .5, 1.)
JOINT_ARMS = ARMS[-2:]


def simulate(network, controls, setup, fast, scale, slow):
    if slow[0] == slow[1]:
        return phase.run(network, controls, setup, fast, True, post_scale=scale, regional_rms_pa=slow[0])
    p, mechanism, pulses, rise = setup
    visual = phase.prior.parent.VISUAL
    waveform = visual.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], visual.SPEED)
    settings = dict(**controls, mechanism=mechanism, tau_by_area=rise, **visual.MODEL,
                    earlier_waveform=waveform, state_threshold=visual.state.THRESHOLD,
                    refractory_steps_by_unit=np.full(len(network['area']), round(p.refractory_s / p.dt_s), dtype=int))
    engine = phase.engine
    current = engine.BackgroundCurrent(p, pulses, network, settings, fast, True, scale, 1.)
    regional_scale = np.asarray(slow)
    current.regional.innovation = current.regional.innovation * regional_scale
    current.regional.state *= regional_scale
    return engine.driven_solver()(network, p, pulses, fast_current=current, **settings)


def slow_seeds(regional):
    eligible = [row for row in regional['train'] if row['eligible']]
    symmetric = float(regional['rms_pa'])
    regional_values = [float(min(eligible, key=lambda row: abs(np.log(row['variance_ratio'][area])))['rms_pa'])
                       for area in range(2)]
    return (symmetric, symmetric), tuple(regional_values)


def read_train_graph(archive, graph, take):
    prefix = f'train_graph{graph}_'
    stem = prefix + 'network_'
    network = {key.removeprefix(stem): archive[key] for key in archive.files if key.startswith(stem)}
    network['n_observed'] = len(network['observed_area'])
    controls = {field: float(archive[prefix + field]) for field in
                ('state_fraction', 'state_cross_fraction', 'state_tau_s', 'feedback_jump_pa')}
    controls.update(n_trials=int(take.sum()), seed=int(archive[prefix + 'simulation_seed']),
                    condition_gain_by_trial_area=archive[prefix + 'condition_gains'][take],
                    dendritic_mode='marginalburst', aftercurrent_peak_pa=float(archive[prefix + 'marginalburst_peak_pa']))
    return network, controls


def loss(observed, generated):
    metrics = phase.prior.score(observed, generated)
    metrics['pre_error'] = metrics['zero_lag_abs_error'][0] + .5 * metrics['timing_contrast_abs_error'][0]
    metrics['post_error'] = metrics['zero_lag_abs_error'][1] + .5 * metrics['timing_contrast_abs_error'][1]
    return metrics


def calibrate(train_real, train_design, graphs, setup, area, slow, frozen_train):
    def evaluate(graph, fast, scale):
        network, controls = graphs[graph]
        result = simulate(network, controls, setup, fast, scale, slow)
        counts, _ = phase.prior.readout(result, setup[0], area)
        return loss(train_real, phase.prior.profile(counts, *train_design, area))

    def eligible(metrics, slow_anchor):
        return (metrics['rate_mae_hz'] <= frozen_train['rate_mae_hz'] + .60
                and metrics['psth_rmse_hz'] <= frozen_train['psth_rmse_hz'] + .60
                and metrics['variance_log_error'] <= slow_anchor['variance_log_error'] + .15)

    stationary = {fast: evaluate(0, fast, 1.) for fast in FAST_AMPLITUDES}
    no_fast = stationary[0.]
    shortlist = [fast for fast, metrics in stationary.items() if eligible(metrics, no_fast)]
    best = min(shortlist, key=lambda fast: stationary[fast]['pre_error']) if shortlist else 0.
    rows = []
    for scale in POST_SCALES if best else (1.,):
        first = stationary[best] if scale == 1. else evaluate(0, best, scale)
        second = evaluate(1, best, scale)
        metrics = {key: float(np.mean([first[key], second[key]])) for key in
                   ('pre_error', 'post_error', 'rate_mae_hz', 'psth_rmse_hz', 'variance_log_error')}
        rows.append(dict(scale=scale, eligible=eligible(metrics, no_fast), **metrics,
                         graph_scores=[first, second]))
    viable = [row for row in rows if row['eligible']]
    winner = min(viable, key=lambda row: row['post_error']) if viable else None
    return dict(slow_rms_pa=list(slow), fast_rms_pa=best if winner else 0.,
                post_scale=winner['scale'] if winner else 1.,
                used_fallback=winner is None, candidates=rows, stationary=stationary)


def run_case(job):
    case, old, fingerprint, output = job
    fold = case['fold']
    raw_path, checkpoint = output / 'raw' / f'fold{fold}.npz', output / f'fold{fold}.json'
    if checkpoint.exists():
        record = json.loads(checkpoint.read_text())
        if record['config'] != fingerprint:
            raise ValueError(f'Incompatible checkpoint: {checkpoint}')
        phase.assert_hash(raw_path, record['archive_sha256'])
        return record
    regional_path = REGIONAL_PARENT / f'fold{fold}.json'
    phase.assert_hash(regional_path, fingerprint['slow_inputs'][str(regional_path)])
    regional = json.loads(regional_path.read_text())
    if regional['fold'] != fold or regional['pair'] != case['pair']:
        raise ValueError('Regional archive identity differs')
    slow_options = slow_seeds(regional)
    archived_raw = previous.OUT / 'raw' / f'fold{fold}.npz'
    phase.assert_hash(archived_raw, old['archive_sha256'])
    for archive, sha in old['sources'].items():
        phase.assert_hash(archive, sha)
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen,
          np.load(archived_raw, allow_pickle=False) as old_events):
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        data = phase.prior.fit.real_data(tuple(case['pair'].split('/')))
        for name, checksum in data['sources'].items():
            if regional['provenance']['mat_sha256'][name] != checksum:
                raise ValueError(f'Unexpected recording hash: {name}')
        train = np.isin(data['source_rows'], fit['train_rows'])
        test = np.isin(data['source_rows'], fit['test_rows'])
        np.testing.assert_array_equal(data['source_rows'][train], fit['train_rows'])
        np.testing.assert_array_equal(data['source_rows'][test], fit['test_rows'])
        if np.any(train & test):
            raise ValueError('Train and holdout rows overlap')
        train_fields = tuple(data[key][train] for key in ('condition', 'group', 'weights'))
        train_real = phase.prior.profile(data['fine_counts5ms'][train], *train_fields, area)
        index, = np.flatnonzero(fit['variant_names'] == 'marginalburst_candidate')
        train_path = str(fit['train_archive_paths'][index])
        train_sha = str(fit['train_archive_sha256'][index])
        phase.assert_hash(train_path, train_sha)
        if regional['sources'][train_path] != train_sha:
            raise ValueError('Calibration archive differs from the regional input search')
        with np.load(train_path, allow_pickle=False) as training:
            if str(training['stage']) != 'train':
                raise ValueError('Expected the training archive')
            for expected, actual in zip(design(fit, 'sim_train_'), design(training, 'sim_'), strict=True):
                np.testing.assert_array_equal(expected, actual)
            groups = training['sim_groups']
            take = np.isin(groups, np.unique(groups)[:phase.prior.TRAIN_DESIGN_GROUPS])
            train_design = design(training, 'sim_', take)
            graphs = [read_train_graph(training, graph, take) for graph in range(2)]
            for network, controls in graphs:
                if network['graph_seed'] in fit['test_graph_seeds'] or controls['seed'] in fit['test_seeds']:
                    raise ValueError('Train and holdout graphs or seeds overlap')
            settings = {}
            for arm, slow in zip(JOINT_ARMS, slow_options, strict=True):
                settings[arm] = calibrate(train_real, train_design, graphs, setup, area, slow, regional['train'][0])
                choice = settings[arm]
                print(json.dumps(dict(stage='train', fold=fold, arm=arm,
                                      slow=choice['slow_rms_pa'], fast=choice['fast_rms_pa'], scale=choice['post_scale'])), flush=True)

        real = phase.prior.profile(fit['real_counts5ms'], *design(fit, 'real_'), area)
        for field, value in dict(real_curve=real[0], real_lag=real[1], real_variance=real[2], area=area).items():
            np.testing.assert_array_equal(old_events[field], value, err_msg=field)
        numer, denom = phase.prior.fit.real_isi(data, test)
        real_isi = numer[:, 2] / denom
        outer_design = design(fit, 'sim_')
        for name, value in zip(('conditions', 'groups', 'weights'), outer_design, strict=True):
            np.testing.assert_array_equal(old_events[name], value, err_msg=name)
        raw = dict(fold=fold, pair=case['pair'], area=area, dt_s=p.dt_s, start_s=p.start_s,
                   real_curve=real[0], real_lag=real[1], real_variance=real[2],
                   conditions=outer_design[0], groups=outer_design[1], weights=outer_design[2])
        outer = []
        for graph in range(2):
            network, controls = phase.load_graph(frozen, graph)
            if network['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
                raise ValueError('Unexpected held-out graph or simulation seed')
            for arm, old_arm in zip(ARMS[:3], ('frozen', 'visual_gate', 'combined'), strict=True):
                events = phase.snapshot(old_events, f'{old_arm}_graph{graph}_')
                outer.append(phase.save_comparison(raw, arm, graph, events, p, area, outer_design, real, real_isi))
            for arm, choice in settings.items():
                events = simulate(network, controls, setup, choice['fast_rms_pa'], choice['post_scale'], choice['slow_rms_pa'])
                outer.append(phase.save_comparison(raw, arm, graph, events, p, area, outer_design, real, real_isi))
    phase.atomic_savez(raw_path, raw)
    record = dict(pair=case['pair'], fold=fold, config=fingerprint, settings=settings, outer=outer,
                  archive_sha256=phase.digest(raw_path), real_zero_lag=real[1][:, phase.prior.ZERO].tolist())
    phase.save_json(checkpoint, record)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    all_cases, recovery_sha = phase.prior.prepare()
    cases = [case for case in all_cases if case['pair'] == previous.PAIR]
    old_path = previous.OUT / 'summary.json'
    old = json.loads(old_path.read_text())
    if old['status'] != 'complete' or old['recovery_manifest'] != recovery_sha:
        raise ValueError('Expected the frozen four-fold composition reference')
    old_by_fold = {case['fold']: case for case in old['records']}
    if set(old_by_fold) != {case['fold'] for case in cases} or len(cases) != 4:
        raise ValueError('Expected four paired folds')
    fingerprint = dict(recovery_manifest=recovery_sha, previous_sha256=phase.digest(old_path),
                       source_sha256={str(Path(p).resolve()): phase.digest(p) for p in
                                      (__file__, phase.__file__, phase.engine.__file__, phase.prior.__file__)},
                       slow_inputs={str(path): phase.digest(path) for path in sorted(REGIONAL_PARENT.glob('fold?.json'))},
                       fast_amplitudes=list(FAST_AMPLITUDES), post_scales=list(POST_SCALES))
    (args.output_dir / 'raw').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, [(case, old_by_fold[case['fold']], fingerprint, args.output_dir) for case in cases]))
    overall = {}
    for arm in ARMS:
        rows = [row for record in records for row in record['outer'] if row['arm'] == arm]
        overall[arm] = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in phase.SCORE_KEYS}
    summary = dict(status='complete', pair=previous.PAIR, cases=len(records), config=fingerprint, records=records,
                   overall=overall, real_zero_lag=old['real_zero_lag'], scope='Retrospective pair-2 outer folds. '
                   'Regional RMS seeds and all fast parameters use TRAIN only. Fast RMS shortlist uses TRAIN graph 0; '
                   'post scale uses both TRAIN graphs. Each model is evaluated on two different held-out graphs per fold.')
    phase.save_json(args.output_dir / 'summary.json', summary)
    print(json.dumps(overall), flush=True)


if __name__ == '__main__':
    main()
