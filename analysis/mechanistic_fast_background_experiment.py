"""Calibrate a fast stochastic input on TRAIN and compare paired held-out spike trains."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_fast_background_model as engine
import mechanistic_lif_fit as fit
import mechanistic_recoverycomponents_experiment as parent
from mechanistic_clockrefine_experiment import assert_hash, atomic_savez, digest, load_graph, save_json
from mechanistic_lif_validation import LAGS, PRE_BINS, area_curve, covariance, lagged_correlation
from mechanistic_recoveryvoltage_experiment import load_and_validate
from mechanistic_structure_constraints import ZERO, rates
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals


OUT = parent.OUT.with_name('mechanistic_fast_background_refined')
AMPLITUDES = (0., 5., 10., 15., 20.)
NEAR = abs(LAGS * 5) <= 5
FLANK = abs(LAGS * 5) >= 20
ARMS = ('frozen', 'fast_independent', 'fast_shared')
TRAIN_DESIGN_GROUPS = 2


def prepare():
    manifest_path = parent.OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['status'] != 'complete':
        raise ValueError('The recovery archive must be complete')
    cases = []
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = parent.OUT / name
        assert_hash(path, checksum)
        case = json.loads(path.read_text())
        baseline, = (arm for arm in case['variants'] if arm['name'] == parent.BASE)
        cases.append(dict(case, baseline=baseline))
    if len({(case['pair'], case['fold']) for case in cases}) != 16:
        raise ValueError('The parent must cover all four recording pairs and four folds')
    return cases, digest(manifest_path)


def training_graph(archive, take):
    prefix = 'train_graph0_'
    network_prefix = prefix + 'network_'
    network = {key.removeprefix(network_prefix): archive[key]
               for key in archive.files if key.startswith(network_prefix)}
    network['n_observed'] = len(network['observed_area'])
    controls = {field: float(archive[prefix + field]) for field in
                ('state_fraction', 'state_cross_fraction', 'state_tau_s', 'feedback_jump_pa')}
    controls.update(n_trials=int(take.sum()), seed=int(archive[prefix + 'simulation_seed']),
                    condition_gain_by_trial_area=archive[prefix + 'condition_gains'][take],
                    dendritic_mode='marginalburst', aftercurrent_peak_pa=float(archive[prefix + 'marginalburst_peak_pa']))
    return network, controls


def run(network, controls, setup, amplitude, shared):
    p, mechanism, pulses, rise = setup
    visual = parent.VISUAL
    waveform = visual.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], visual.SPEED)
    ref_steps = np.full(len(network['area']), round(p.refractory_s / p.dt_s), dtype=int)
    return engine.simulate(network, p, pulses, rms_pa=amplitude, shared=shared, **controls,
                           mechanism=mechanism, tau_by_area=rise, **visual.MODEL,
                           earlier_waveform=waveform, state_threshold=visual.state.THRESHOLD,
                           refractory_steps_by_unit=ref_steps)


def readout(result, p, area):
    keep = result['spike_unit'] < len(area)
    events = {key: result[key][keep] for key in ('spike_step', 'spike_trial', 'spike_unit')}
    events['n_trials'] = result['n_trials']
    return fit.simulated_counts(events, p, len(area), .005), events


def profile(counts, condition, group, weights, area):
    curve = area_curve(counts, area, weights)
    values = np.stack([counts[:, :, area == a].mean(axis=2) for a in (0, 1)], axis=-1)
    cells, c, g, w = collapse_group_condition_cells(values.reshape(len(values), -1), condition, group, weights)
    residual = condition_group_residuals(cells, c, g, w).reshape(-1, counts.shape[1], 2)
    dof = (len(np.unique(c)) - 1) * (len(np.unique(g)) - 1)
    post = residual[:, PRE_BINS:]
    return (curve, np.stack([lagged_correlation(residual[:, :PRE_BINS]), lagged_correlation(post)]),
            np.diag(covariance(post, dof)))


def contrast(lag):
    return lag[:, NEAR].mean(axis=1) - lag[:, FLANK].mean(axis=1)


def score(real, sim):
    real_curve, real_lag, real_variance = real
    sim_curve, sim_lag, sim_variance = sim
    rate_error = np.abs(rates(real_curve) - rates(sim_curve))
    return dict(rate_mae_hz=float(rate_error.mean()), rates_hz=rates(sim_curve).tolist(),
                psth_rmse_hz=float(np.sqrt(np.mean((real_curve[PRE_BINS:] - sim_curve[PRE_BINS:]) ** 2))),
                variance_ratio=(sim_variance / real_variance).tolist(),
                variance_log_error=float(np.abs(np.log(sim_variance / real_variance)).mean()),
                zero_lag=sim_lag[:, ZERO].tolist(), zero_lag_abs_error=np.abs(real_lag[:, ZERO] - sim_lag[:, ZERO]).tolist(),
                timing_contrast=contrast(sim_lag).tolist(),
                timing_contrast_abs_error=np.abs(contrast(real_lag) - contrast(sim_lag)).tolist(),
                lag_rmse=np.sqrt(np.mean((real_lag - sim_lag) ** 2, axis=1)).tolist())


def selection(scored):
    base = scored[0]
    for row in scored:
        row['eligible'] = (row['rate_mae_hz'] <= base['rate_mae_hz'] + .50
                           and row['psth_rmse_hz'] <= base['psth_rmse_hz'] + .50
                           and row['variance_log_error'] <= base['variance_log_error'] + .15)
        row['timing_error'] = float((np.mean(row['zero_lag_abs_error']) + np.mean(row['timing_contrast_abs_error'])) / 2)
    return min((row for row in scored if row['eligible']), key=lambda row: row['timing_error'])['rms_pa']


def short_gaps(events, p, area):
    step, trial, unit = (events[field] for field in ('spike_step', 'spike_trial', 'spike_unit'))
    start = round(-p.start_s / p.dt_s)
    keep = (step >= start) & (step < start + round(.5 / p.dt_s))
    step, trial, unit = step[keep], trial[keep], unit[keep]
    order = np.lexsort((step, unit, trial))
    step, trial, unit = step[order], trial[order], unit[order]
    same = (trial[1:] == trial[:-1]) & (unit[1:] == unit[:-1])
    gap, segment_area = np.diff(step)[same], area[unit[1:][same]]
    return np.bincount(segment_area[gap < round(.005 / p.dt_s)], minlength=2) / np.bincount(segment_area, minlength=2)


def run_case(job):
    case, output, config = job
    pair, fold = case['pair'], case['fold']
    tag = pair.replace('/', '_') + f'_fold{fold}'
    checkpoint, raw_path = output / f'{tag}.json', output / 'raw' / f'{tag}.npz'
    if checkpoint.exists():
        result = json.loads(checkpoint.read_text())
        if result['config'] != config:
            raise ValueError(f'Incompatible checkpoint: {checkpoint}')
        assert_hash(raw_path, result['archive_sha256'])
        return result

    baseline = case['baseline']
    sources = {case['source_path']: case['source_sha256'], case['parent_fit_path']: case['parent_fit_sha256'],
               baseline['raw_path']: baseline['raw_sha256']}
    for path, checksum in sources.items():
        assert_hash(path, checksum)
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as archived_fit,
          np.load(baseline['raw_path'], allow_pickle=False) as outer):
        setup = load_and_validate(source, case)
        p = setup[0]
        area = archived_fit['area']
        data = fit.real_data(tuple(pair.split('/')))
        train = np.isin(data['source_rows'], archived_fit['train_rows'])
        test = np.isin(data['source_rows'], archived_fit['test_rows'])
        if np.any(train & test) or set(data['sources'].values()) - set(config['mat_sha256'].values()):
            raise ValueError('Raw recording provenance or split mismatch')
        np.testing.assert_array_equal(data['source_rows'][train], archived_fit['train_rows'])
        np.testing.assert_array_equal(data['source_rows'][test], archived_fit['test_rows'])
        np.testing.assert_array_equal(data['fine_counts5ms'][test], archived_fit['real_counts5ms'])
        np.testing.assert_array_equal(data['area'], area)
        train_real = profile(data['fine_counts5ms'][train], data['condition'][train], data['group'][train],
                             data['weights'][train], area)
        branch, = np.flatnonzero(archived_fit['variant_names'] == 'marginalburst_candidate')
        train_path = str(archived_fit['train_archive_paths'][branch])
        sources[train_path] = str(archived_fit['train_archive_sha256'][branch])
        assert_hash(train_path, sources[train_path])
        candidates = []
        with np.load(train_path, allow_pickle=False) as training:
            if str(training['stage']) != 'train':
                raise ValueError('Requested calibration archive is not a TRAIN archive')
            for field in ('conditions', 'groups', 'weights'):
                np.testing.assert_array_equal(training['sim_' + field], archived_fit['sim_train_' + field])
            groups = training['sim_groups']
            take = np.isin(groups, np.unique(groups)[:TRAIN_DESIGN_GROUPS])
            train_design = (training['sim_conditions'][take], groups[take], training['sim_weights'][take])
            network, controls = training_graph(training, take)
            if network['graph_seed'] in archived_fit['test_graph_seeds'] or controls['seed'] in archived_fit['test_seeds']:
                raise ValueError('TRAIN graph or random seed overlaps a held-out case')

            for amplitude in config['amplitudes']:
                generated = run(network, controls, setup, amplitude, True)
                counts, _ = readout(generated, p, area)
                candidates.append(dict(rms_pa=amplitude, **score(train_real, profile(counts, *train_design, area))))
        selected = selection(candidates)
        print(json.dumps(dict(stage='train_selected', pair=pair, fold=fold, rms_pa=selected)), flush=True)

        real = profile(archived_fit['real_counts5ms'], archived_fit['real_conditions'], archived_fit['real_groups'],
                       archived_fit['real_weights'], area)
        real_isi_n, real_isi_d = fit.real_isi(data, test)
        real_isi = real_isi_n[:, 2] / real_isi_d
        outer_design = tuple(archived_fit['sim_' + key] for key in ('conditions', 'groups', 'weights'))
        arrays = dict(pair=pair, fold=fold, rms_pa=selected, area=area, dt_s=p.dt_s, start_s=p.start_s,
                      real_lag=real[1], real_variance=real[2], real_curve=real[0],
                      conditions=outer_design[0], groups=outer_design[1], weights=outer_design[2])
        rows = []
        for graph in range(2):
            network, controls = load_graph(outer, graph)
            if network['graph_seed'] != archived_fit['test_graph_seeds'][graph] or controls['seed'] != archived_fit['test_seeds'][graph]:
                raise ValueError('Held-out graph or random seed differs from the parent')
            prefix = f'outer_graph{graph}_'
            frozen = {field: outer[prefix + field] for field in ('spike_step', 'spike_trial', 'spike_unit', 'n_trials')}
            if graph == 0 and fold == 0:
                replay = run(network, controls, setup, 0., False)
                for key in frozen:
                    np.testing.assert_array_equal(replay[key], frozen[key], err_msg=key)
            for arm in ARMS:
                generated = (frozen if arm == 'frozen' or selected == 0 else
                             run(network, controls, setup, selected, arm == 'fast_shared'))
                counts, events = readout(generated, p, area)
                simulated = profile(counts, *outer_design, area)
                interval = short_gaps(events, p, area)
                stem = f'{arm}_graph{graph}_'
                arrays.update({stem + key: value for key, value in events.items()})
                arrays[stem + 'lag'] = simulated[1]
                arrays[stem + 'curve'] = simulated[0]
                rows.append(dict(arm=arm, graph=graph, **score(real, simulated),
                                 fraction_isi_under_5ms=interval.tolist(),
                                 short_isi_abs_error=np.abs(real_isi - interval).tolist()))

    atomic_savez(raw_path, arrays)
    result = dict(pair=pair, fold=fold, config=config, sources=sources, rms_pa=selected,
                  train=candidates, outer=rows, real_zero_lag=real[1][:, ZERO].tolist(),
                  real_timing_contrast=contrast(real[1]).tolist(), real_short_isi=real_isi.tolist(),
                  archive_sha256=digest(raw_path))
    save_json(checkpoint, result)
    print(json.dumps(dict(stage='case_complete', pair=pair, fold=fold, rms_pa=selected)), flush=True)
    return result


def summarize(cases):
    result = {}
    for arm in ARMS:
        rows = [row for case in cases for row in case['outer'] if row['arm'] == arm]
        result[arm] = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in (
            'rate_mae_hz', 'psth_rmse_hz', 'variance_ratio', 'variance_log_error', 'zero_lag',
            'zero_lag_abs_error', 'timing_contrast', 'timing_contrast_abs_error', 'lag_rmse', 'short_isi_abs_error')}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--fold', type=int, choices=range(4), action='append')
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--amplitudes', type=float, nargs='+', default=AMPLITUDES)
    args = parser.parse_args()
    if (args.amplitudes[0] != 0 or not np.isfinite(args.amplitudes).all()
            or any(a >= b for a, b in zip(args.amplitudes, args.amplitudes[1:]))):
        parser.error('Provide strictly increasing finite amplitudes starting at 0 pA')
    cases, manifest_sha = prepare()
    adequacy = json.loads((parent.OUT / 'manifest.json').read_text())
    mat_hashes = {key: value for key, value in adequacy['input_sha256'].items() if Path(key).suffix == '.mat'}
    config = dict(driver_sha256=digest(__file__), engine_sha256=digest(engine.__file__), parent_manifest_sha256=manifest_sha,
                  mat_sha256=mat_hashes, amplitudes=list(args.amplitudes), fast_tau_s=engine.FAST_TAU_S, train_groups=TRAIN_DESIGN_GROUPS)
    selected = [case for case in cases if args.fold is None or case['fold'] in args.fold]
    (args.output_dir / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, args.output_dir, config) for case in selected]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_case, jobs))
    summary = dict(config=config, cases=len(rows), scope='Retrospective outer folds conditional on frozen earlier modeling decisions. '
                   'Fast amplitude selected using TRAIN only. Arms share all inherited mechanisms. PRE then POST; CIP then V3A.',
                   real_zero_lag=np.mean([row['real_zero_lag'] for row in rows], axis=0).tolist(), overall=summarize(rows),
                   by_pair={pair: summarize([row for row in rows if row['pair'] == pair]) for pair in sorted({row['pair'] for row in rows})},
                   records=rows)
    name = 'summary.json' if args.fold is None else 'summary_folds_' + '_'.join(map(str, sorted(set(args.fold)))) + '.json'
    save_json(args.output_dir / name, summary)
    print(json.dumps(dict(cases=len(rows), overall=summary['overall'])), flush=True)


if __name__ == '__main__':
    main()
