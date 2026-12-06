"""Test two post-spike conductance rules on held-out pair-4 trials."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_burst_control_model as engine
import mechanistic_joint_background_experiment as joint
import mechanistic_phase_background_experiment as phase
import mechanistic_transfer_background_experiment as previous
import mechanistic_transfer_timing_audit as timing
from mechanistic_regional_background_experiment import design


PAIR = 'CIP_4/V3A_4'
OUT = previous.OUT.with_name('mechanistic_burst_control')
ARMS = ('partitioned', *engine.TRIGGERS)
JUMPS_NS = (0., 4., 10., 20.)
WINDOWS_MS = ((-250, 0), (0, 500), (50, 100), (250, 500))
TRAIN_OFFSET = 575000013


def run(network, controls, setup, background, jump=0., trigger='every_spike', dc=(0., 0.), force=False):
    return engine.simulate(network, controls, setup, *background, jump_ns=jump, trigger=trigger, dc_pa=dc, force=force)


def event_order(events):
    tick, trial, unit = events
    order = np.lexsort((tick, unit, trial))
    tick, trial, unit = tick[order], trial[order], unit[order]
    consecutive = (trial[:-1] == trial[1:]) & (unit[:-1] == unit[1:])
    return tick, trial, unit, consecutive


def simulated_events(result, p, nobs):
    keep = result['spike_unit'] < nobs
    events = [result[key][keep] for key in ('spike_step', 'spike_trial', 'spike_unit')]
    events[0] = events[0] - round(-p.start_s / p.dt_s)
    return tuple(events)


def interval_windows(events, weights, area, hz):
    tick, trial, unit, consecutive = event_order(events)
    gaps = np.diff(tick)
    metrics = []
    for start, end in WINDOWS_MS:
        lo, hi = np.rint(np.array([start, end]) * hz / 1_000).astype(int)
        keep = consecutive & (tick[:-1] >= lo) & (tick[1:] < hi)
        region = area[unit[1:][keep]]
        wh = weights[trial[1:][keep]]
        intervals = np.bincount(region, weights=wh, minlength=2)
        short = np.bincount(region, weights=wh * (gaps[keep] < round(.005 * hz)), minlength=2)
        metrics.append(dict(short_fraction=(short / intervals).tolist(),
                            short_events_per_unit_s=(short / (weights.sum() * np.bincount(area) * (hi - lo) / hz)).tolist()))
    return metrics


def trigger_rates(result, p, network, duration=.75):
    nobs, area = network['n_observed'], network['observed_area']
    e_cells = ~network['inhibitory'][:nobs]
    tick, trial, unit, same = event_order(simulated_events(result, p, nobs))
    window = (tick >= round(-.25 / p.dt_s)) & (tick < round(.5 / p.dt_s)) & e_cells[unit]
    repeated = np.r_[False, same & (np.diff(tick) < round(engine.BURST_WINDOW_S / p.dt_s))]
    counts = np.bincount(area[e_cells], minlength=2) * duration * int(result['n_trials'])
    return dict(every_spike=np.bincount(area[unit[window]], minlength=2) / counts,
                recent_pair=np.bincount(area[unit[window & repeated]], minlength=2) / counts)


def compensation(jump, trigger_hz, p):
    voltage = (p.threshold_mv + p.reset_mv) / 2. - engine.recovery.RECOVERY_REVERSAL_MV
    return np.clip(jump * trigger_hz * engine.TAU_S * voltage, 0., 50.)


def assess(training_result, real, real_timing, layout, p, area):
    counts, _ = phase.prior.readout(training_result, p, area)
    metrics = phase.prior.score(real, phase.prior.profile(counts, *layout, area))
    simulated = timing.timing_profile(simulated_events(training_result, p, len(area)), layout[2], area, round(1. / p.dt_s))
    errors = timing.errors(real_timing, simulated)
    short_band = [abs(row['real_isi_bands'][2] - row['sim_isi_bands'][2]) for row in errors]
    return dict(**metrics, gap_2_to_5_mae=float(np.mean(short_band)), timing=errors)


def calibrate(graphs, setup, background, target, layout, area, real_timing):
    control_runs = [run(network, controls, setup, background) for network, controls in graphs]
    rates = [trigger_rates(events, setup[0], network) for events, (network, _) in zip(control_runs, graphs, strict=True)]
    baseline = [assess(events, target, real_timing, layout, setup[0], area) for events in control_runs]
    chosen = {}
    for trigger in engine.TRIGGERS:
        mean_rate = np.mean([row[trigger] for row in rates], axis=0)
        grid = []
        for jump in JUMPS_NS:
            offset = compensation(jump, mean_rate, setup[0]).tolist()
            outputs = baseline if jump == 0. else [assess(run(network, controls, setup, background, jump, trigger, offset),
                                                          target, real_timing, layout, setup[0], area)
                                                    for network, controls in graphs]
            changes = {key: np.mean([row[key] for row in outputs], axis=0) - np.mean([row[key] for row in baseline], axis=0)
                       for key in ('rate_mae_hz', 'psth_rmse_hz', 'zero_lag_abs_error', 'variance_log_error')}
            eligible = (changes['rate_mae_hz'] <= .75 and changes['psth_rmse_hz'] <= .75
                        and max(changes['zero_lag_abs_error']) <= .015 and changes['variance_log_error'] <= .15)
            grid.append(dict(jump_ns=jump, dc_pa=offset, eligible=bool(eligible),
                             gap_2_to_5_mae=float(np.mean([row['gap_2_to_5_mae'] for row in outputs])),
                             guard_changes={key: value.tolist() for key, value in changes.items()}, graphs=outputs))
        best = min((row for row in grid if row['eligible']), key=lambda row: row['gap_2_to_5_mae'])
        chosen[trigger] = dict(jump_ns=best['jump_ns'], dc_pa=best['dc_pa'], candidates=grid)
    return chosen


def run_case(job):
    case, earlier, config, out = job
    fold = case['fold']
    checkpoint = out / f'fold{fold}.json'
    if checkpoint.exists():
        row = json.loads(checkpoint.read_text())
        if row['config'] != config:
            raise ValueError('Incompatible existing case')
        for graph in row['graphs']:
            phase.assert_hash(out / graph['raw_path'], graph['raw_sha256'])
        return row
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        names = case['pair'].split('/')
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in names]
        train_native = timing.trial_events(sessions, fit['train_rows'])
        recorded_native = timing.trial_events(sessions, fit['test_rows'])
        train_real = phase.prior.profile(data['fine_counts5ms'][train], *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        train_timing = timing.timing_profile(train_native, data['weights'][train], area, timing.TICK_HZ)
        recorded = phase.prior.profile(fit['real_counts5ms'], *design(fit, 'real_'), area)
        real_weights = fit['real_weights']
        recorded_timing = timing.timing_profile(recorded_native, real_weights, area, timing.TICK_HZ)
        recorded_windows = interval_windows(recorded_native, real_weights, area, timing.TICK_HZ)
        real_isi = [item['isi_cdf'][2] for item in recorded_timing]
        branch, = np.flatnonzero(fit['variant_names'] == 'marginalburst_candidate')
        train_path = str(fit['train_archive_paths'][branch])
        phase.assert_hash(train_path, str(fit['train_archive_sha256'][branch]))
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
                raise ValueError('Training and holdout overlap')
            controls['seed'] += TRAIN_OFFSET
        background = (earlier['rms_pa'], earlier['post_scale'], earlier['calibration']['selected'])
        chosen = calibrate(graphs, setup, background, train_real, train_design, area, train_timing)
        print(json.dumps(dict(stage='calibrated', fold=fold, choices={k: v['jump_ns'] for k, v in chosen.items()})), flush=True)
        outer_design = design(fit, 'sim_')
        outer = []
        graph_records = []
        for graph in range(2):
            network, controls = phase.load_graph(frozen, graph)
            if network['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
                raise ValueError('Unexpected held-out graph and seed')
            source_info = earlier['graphs'][graph]
            raw_path = previous.OUT / source_info['raw_path']
            phase.assert_hash(raw_path, source_info['raw_sha256'])
            controls['seed'] += previous.TEST_SEED_OFFSET
            if controls['seed'] != source_info['seed']:
                raise ValueError('Held-out random seed differs from paired archive')
            with np.load(raw_path, allow_pickle=False) as saved:
                if str(saved['pair']) != PAIR or int(saved['fold']) != fold or int(saved['graph']) != graph:
                    raise ValueError('Wrong held-out archive identity')
                baseline = phase.snapshot(saved, 'partitioned_graph0_')
            if graph == 0 and fold in (0, 2):
                replay = run(network, controls, setup, background, force=True)
                _, events = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(events[key], baseline[key], err_msg=key)
            arrays = dict(pair=PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area, start_s=p.start_s, dt_s=p.dt_s,
                          conditions=outer_design[0], groups=outer_design[1], weights=outer_design[2])
            for arm in ARMS:
                result = baseline if arm == 'partitioned' or chosen[arm]['jump_ns'] == 0. else run(
                    network, controls, setup, background, chosen[arm]['jump_ns'], arm, chosen[arm]['dc_pa'])
                metrics = phase.save_comparison(arrays, arm, graph, result, p, area, outer_design, recorded, real_isi)
                events = simulated_events(result, p, len(area))
                hz = round(1. / p.dt_s)
                sim_timing = timing.timing_profile(events, outer_design[2], area, hz)
                outer.append(dict(**metrics, timing=timing.errors(recorded_timing, sim_timing),
                                  windows=interval_windows(events, outer_design[2], area, hz)))
            filename = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(out / filename, arrays)
            graph_records.append(dict(graph=graph, raw_path=str(filename), raw_sha256=phase.digest(out / filename)))
        row = dict(pair=PAIR, fold=fold, config=config, choices=chosen, real_windows=recorded_windows,
                   graphs=graph_records, outer=outer)
        phase.save_json(checkpoint, row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def summarize(cases):
    result = {}
    for arm in ARMS:
        rows = [row for case in cases for row in case['outer'] if row['arm'] == arm]
        result[arm] = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in phase.SCORE_KEYS}
        result[arm]['timing'] = [{key: np.mean([row['timing'][region][key] for row in rows], axis=0).tolist()
                                  for key in rows[0]['timing'][region]} for region in range(2)]
        result[arm]['windows'] = [{key: np.mean([row['windows'][w][key] for row in rows], axis=0).tolist()
                                   for key in rows[0]['windows'][w]} for w in range(len(WINDOWS_MS))]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    cases, root_sha = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == PAIR]
    source = previous.OUT / 'summary.json'
    old = json.loads(source.read_text())
    earlier = {row['fold']: row for row in old['records'] if row['pair'] == PAIR}
    if len(earlier) != 4 or len(cases) != 4 or old['config']['recovery_manifest'] != root_sha:
        raise ValueError('Expected four held-out folds from the completed transfer run')
    for path, sha in old['config']['source_sha256'].items():
        phase.assert_hash(path, sha)
    config = dict(recovery_manifest=root_sha, transfer_sha256=phase.digest(source), mat_sha256=old['config']['mat_sha256'],
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__, timing.__file__)},
                  jump_grid_ns=list(JUMPS_NS), tau_s=engine.TAU_S, burst_window_s=engine.BURST_WINDOW_S)
    (args.output_dir / 'raw').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, [(case, earlier[case['fold']], config, args.output_dir) for case in cases]))
    summary = dict(status='complete', pair=PAIR, config=config, cases=len(records), arms=ARMS, windows_ms=WINDOWS_MS,
                   records=records, overall=summarize(records), scope='Retrospective same-trial-type held-out folds from pair4. '
                   'Both training graphs select on the 2–5 ms interval band with rate, time-course, variance and correlation guards. '
                   'An approximate tonic compensation derives from the branch trigger rate in TRAIN only.')
    phase.save_json(args.output_dir / 'summary.json', summary)
    print(json.dumps({arm: v['short_isi_abs_error'] for arm, v in summary['overall'].items()}), flush=True)


if __name__ == '__main__':
    main()
