"""Compare charge-preserving delayed outward feedback with spike-matched omission."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_deferred_burst_model as engine
import mechanistic_quiet_doublet_experiment as quiet


phase, previous, design, timing, burst = quiet.phase, quiet.previous, quiet.design, quiet.timing, quiet.burst
OUT = quiet.OUT.with_name('mechanistic_deferred_burst')
ARMS = ('every_spike', 'quiet_doublet', 'omitted_matched', 'deferred', 'deferred_stronger')
GAINS = {'deferred': 1., 'deferred_stronger': 1.5}
HOLDS = (.0011, .0008)
MAX_SUB_MS = .00025


def simulate(network, controls, setup, background, outward, hold, gain):
    return engine.simulate(network, controls, setup, background, outward['jump_ns'], outward['dc_pa'], hold, gain)


def short_first(events, weights, area, hz):
    step, trial, unit, same = burst.event_order(events)
    keep = same & (step[:-1] >= 0) & (step[1:] < round(.5 * hz))
    units = area[unit[1:][keep]]
    mass = weights[trial[1:][keep]]
    short = np.diff(step)[keep] < round(.001 * hz)
    return np.bincount(units, weights=mass * short, minlength=2) / np.bincount(units, weights=mass, minlength=2)


def calibrate(graphs, setup, background, outward, train_real, real_bands, layout, prior):
    p = setup[0]
    reference = next(row for row in prior['candidates'] if row['hold_s'] == 0.)
    chosen = {}
    for arm, gain in GAINS.items():
        candidates = [dict(reference)]
        for hold in HOLDS:
            scores = []
            for net, controls in graphs:
                area = net['observed_area']
                result = simulate(net, controls, setup, background, outward, hold, gain)
                metrics = quiet.train_score(result, p, area, train_real, real_bands, layout)
                first = short_first(burst.simulated_events(result, p, len(area)), layout[2], area, round(1. / p.dt_s))
                scores.append(dict(metrics, sub1=first.tolist(), deferred_events=result['deferred_events']))
            mean = {key: np.mean([row[key] for row in scores], axis=0) for key in
                    ('ultra_mae', 'excess_mae', 'rate_mae_hz', 'psth_rmse_hz', 'variance_log_error', 'zero_lag_abs_error', 'sub1')}
            eligible = (np.all(mean['sub1'] <= MAX_SUB_MS)
                        and mean['excess_mae'] <= reference['excess_mae'] + .015
                        and mean['rate_mae_hz'] <= reference['rate_mae_hz'] + .5
                        and mean['psth_rmse_hz'] <= reference['psth_rmse_hz'] + .5
                        and mean['variance_log_error'] <= reference['variance_log_error'] + .15
                        and np.all(mean['zero_lag_abs_error'] <= np.asarray(reference['zero_lag_abs_error']) + .015))
            candidates.append(dict(hold_s=hold, eligible=bool(eligible), graphs=scores,
                                   **{key: val.tolist() for key, val in mean.items()}))
        best = min((row for row in candidates if row['eligible']), key=lambda row: row['ultra_mae'] + .5 * row['excess_mae'])
        chosen[arm] = dict(hold_s=best['hold_s'], gain=gain, candidates=candidates)
    return chosen


def exact_prefix(delayed, omitted, n_observed):
    first_changed = delayed['deferred_events']['first_delivery']
    if first_changed is None:
        raise ValueError('A selected deferred treatment must deliver outward events')
    left = (delayed['spike_step'] <= first_changed) & (delayed['spike_unit'] < n_observed)
    right = (omitted['spike_step'] <= first_changed) & (omitted['spike_unit'] < n_observed)
    for key in phase.EVENTS[:-1]:
        np.testing.assert_array_equal(delayed[key][left], omitted[key][right], err_msg=key)


def run_case(job):
    case, earlier, outward_case, transfer, config, output = job
    fold = case['fold']
    checkpoint = output / f'fold{fold}.json'
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved['config'] != config:
            raise ValueError('Incompatible existing fold checkpoint')
        for graph in saved['graphs']:
            phase.assert_hash(output / graph['raw_path'], graph['raw_sha256'])
        return saved
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        real_train = phase.prior.profile(data['fine_counts5ms'][train], *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        train_bands = quiet.bands(timing.trial_events(sessions, fit['train_rows']), data['weights'][train], area, timing.TICK_HZ)
        parent_arm, = np.flatnonzero(fit['variant_names'] == 'marginalburst_candidate')
        train_path = str(fit['train_archive_paths'][parent_arm])
        phase.assert_hash(train_path, str(fit['train_archive_sha256'][parent_arm]))
        with np.load(train_path, allow_pickle=False) as archive:
            if str(archive['stage']) != 'train':
                raise ValueError('Expected training graph archive')
            for actual, expected in zip(design(archive, 'sim_'), design(fit, 'sim_train_'), strict=True):
                np.testing.assert_array_equal(actual, expected)
            groups = archive['sim_groups']
            use = np.isin(groups, np.unique(groups)[:2])
            train_layout = design(archive, 'sim_', use)
            networks = [burst.joint.read_train_graph(archive, graph, use) for graph in range(2)]
        for net, controls in networks:
            if net['graph_seed'] in fit['test_graph_seeds'] or controls['seed'] in fit['test_seeds']:
                raise ValueError('Training and holdout overlap')
            controls['seed'] += quiet.TRAIN_OFFSET
        outward = outward_case['choices']['every_spike']
        background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
        selected = calibrate(networks, setup, background, outward, real_train, train_bands, train_layout, earlier)
        print(json.dumps(dict(stage='calibrated', fold=fold, choices={key: row['hold_s'] for key, row in selected.items()})), flush=True)

        recorded = phase.prior.profile(fit['real_counts5ms'], *design(fit, 'real_'), area)
        native = timing.trial_events(sessions, fit['test_rows'])
        real_bands = quiet.bands(native, fit['real_weights'], area, timing.TICK_HZ)
        if real_bands != earlier['real_bands']:
            raise ValueError('Native interval reference differs from the archived control')
        recorded_timing = timing.timing_profile(native, fit['real_weights'], area, timing.TICK_HZ)
        real_isi = [item['isi_cdf'][2] for item in recorded_timing]
        layout = design(fit, 'sim_')
        outer, files = [], []
        for graph in range(2):
            net, controls = phase.load_graph(frozen, graph)
            if net['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            source = earlier['graphs'][graph]
            path = quiet.OUT / source['raw_path']
            phase.assert_hash(path, source['raw_sha256'])
            with np.load(path, allow_pickle=False) as raw:
                if (int(raw['graph']), int(raw['fold']), int(raw['seed'])) != (graph, fold, controls['seed']):
                    raise ValueError('Unexpected archived control layout')
                for key, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[key], expected)
                baseline = phase.snapshot(raw, f'every_spike_graph{graph}_')
                previous_quiet = phase.snapshot(raw, f'quiet_doublet_graph{graph}_')
            target_hold = selected['deferred']['hold_s']
            omitted = (baseline if target_hold == 0. else previous_quiet if target_hold == earlier['hold_s'] else
                       quiet.simulate(net, controls, setup, background, outward, target_hold, True))
            generated = {}
            for arm, chosen in selected.items():
                attack = chosen['hold_s']
                generated[arm] = simulate(net, controls, setup, background, outward, attack, chosen['gain']) if attack else baseline
                if attack:
                    eligible = quiet.validate_clock(generated[arm], net, p.dt_s, attack)
                    if eligible != generated[arm]['deferred_events']['scheduled']:
                        raise ValueError('Deferred event count differs from quiet launches')
            if target_hold:
                exact_prefix(generated['deferred'], omitted, len(area))
            result = dict(every_spike=baseline, quiet_doublet=previous_quiet, omitted_matched=omitted, **generated)
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area, dt_s=p.dt_s, start_s=p.start_s,
                          conditions=layout[0], groups=layout[1], weights=layout[2])
            for arm in ARMS:
                events = result[arm]
                scores = phase.save_comparison(arrays, arm, graph, events, p, area, layout, recorded, real_isi)
                spikes = burst.simulated_events(events, p, len(area))
                hz = round(1. / p.dt_s)
                timing_profile = timing.timing_profile(spikes, layout[2], area, hz)
                outer.append(dict(scores, timing=timing.errors(recorded_timing, timing_profile),
                                  bands=quiet.bands(spikes, layout[2], area, hz),
                                  deferred_events=events.get('deferred_events')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(output / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(output / path)))
    row = dict(fold=fold, config=config, selected=selected, real_bands=real_bands, outer=outer, graphs=files)
    phase.save_json(checkpoint, row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def summarize(records):
    result = {}
    for arm in ARMS:
        rows = [row for case in records for row in case['outer'] if row['arm'] == arm]
        metrics = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in phase.SCORE_KEYS}
        metrics['bands'] = {key: np.mean([row['bands'][key] for row in rows], axis=0).tolist()
                            for key in ('fractions', 'events_per_unit_s')}
        metrics['timing'] = [{key: np.mean([row['timing'][area][key] for row in rows], axis=0).tolist()
                              for key in rows[0]['timing'][area]} for area in range(2)]
        result[arm] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    input_paths = [module.OUT / 'summary.json' for module in (quiet, burst, previous)]
    prior, outward, transfer = [json.loads(path.read_text()) for path in input_paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in (prior, outward, transfer)):
        raise ValueError('Expected all four folds from one frozen recording archive')
    for report in (prior, outward, transfer):
        for path, sha in report['config']['source_sha256'].items():
            phase.assert_hash(path, sha)
    saved = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR}
             for report in (prior, outward, transfer)]
    config = dict(recovery_manifest=manifest, mat_sha256=prior['config']['mat_sha256'],
                  sources={str(path): phase.digest(path) for path in input_paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)},
                  delay_s=engine.DELAY_S, gains=GAINS, hold_s=list(HOLDS), max_train_sub1=MAX_SUB_MS)
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(index[case['fold']] for index in saved), config, OUT) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_case, jobs))
    report = dict(status='complete', pair=burst.PAIR, cases=len(rows), config=config, arms=ARMS, bands_ms=quiet.BAND_EDGES_MS,
                  records=rows, overall=summarize(rows),
                  real_bands={key: np.mean([row['real_bands'][key] for row in rows], axis=0).tolist()
                              for key in ('fractions', 'events_per_unit_s')},
                  scope='Retrospective paired pair-4 holdouts. A fixed 1.9 ms delay applies only to outward conductance '
                  'omitted at the quiet early-release launch. Omitted matched arm uses the equal-gain delayed winner\'s hold. '
                  'Hold is selected on two training graphs independently for the two delayed strengths.')
    phase.save_json(OUT / 'summary.json', report)
    print(json.dumps({arm: row['bands']['fractions'] for arm, row in report['overall'].items()}), flush=True)


if __name__ == '__main__':
    main()
