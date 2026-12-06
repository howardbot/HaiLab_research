"""Test a gradual E-cell release after intervals shorter than 15 ms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_graded_recovery_model as engine
import mechanistic_inhibitory_aftercurrent_experiment as parent


phase, previous, design, timing, burst, quiet, history = (parent.phase, parent.previous, parent.design, parent.timing,
                                                         parent.burst, parent.quiet, parent.history)
OUT = parent.OUT.with_name('mechanistic_graded_recovery')
BASE = engine.BASE
INHERITED_ARM = 'charge_matched_amplitude'
ARMS = (BASE, *engine.MODES)
TAUS = (.006, .002)
RECOVERY_GUARDS = {'rate_mae_hz': .35, 'psth_rmse_hz': .35, 'variance_log_error': .15,
                   'zero_lag_abs_error': .015, 'excess_mae': .15, 'long_history_mae': .015,
                   'total_ultra_mae': .015}


def short_history(rates):
    return np.asarray(rates)[:, 2:4, 0].sum(axis=1)


def train_selection(graphs, setup, background, outward, held, e_fraction, inhibitory_tau, real, target, layout):
    target = np.asarray(target['events_per_unit_s'])
    grid = [(BASE, 0.), *((mode, tau) for tau in TAUS for mode in engine.MODES)]
    rows = []
    keys = ('short_history_mae', *RECOVERY_GUARDS, 'sub_ms_fraction')
    for mode, tau in grid:
        scores = []
        for net, controls in graphs:
            p, area = setup[0], net['observed_area']
            result = engine.simulate(net, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau, mode)
            counts, _ = phase.prior.readout(result, p, area)
            score = phase.prior.score(real, phase.prior.profile(counts, *layout, area))
            spikes = burst.simulated_events(result, p, len(area))
            hz = round(1. / p.dt_s)
            profile = history.history_profile(spikes, layout[2], area, hz)
            rates = np.asarray(profile['events_per_unit_s'])
            total_errors = np.abs((rates - target).sum(axis=1)).mean(axis=0)
            scores.append(dict(score, short_history_mae=float(np.abs(short_history(rates) - short_history(target)).mean()),
                               long_history_mae=float(np.abs(rates[:, 4, 0] - target[:, 4, 0]).mean()),
                               total_ultra_mae=total_errors[0], excess_mae=total_errors[1],
                               sub_ms_fraction=parent.parent.prior.short_first(spikes, layout[2], area, hz).tolist(),
                               history_events_per_unit_s=rates.tolist(), inward_reduction=result['inward_reduction']))
        mean = {key: np.mean([item[key] for item in scores], axis=0) for key in keys}
        anchor = mean if not rows else rows[0]
        eligible = (all(np.all(mean[key] <= np.asarray(anchor[key]) + margin) for key, margin in RECOVERY_GUARDS.items())
                    and np.all(mean['sub_ms_fraction'] <= parent.parent.prior.MAX_SUB_MS))
        rows.append(dict(mode=mode, tau_s=tau, eligible=bool(eligible), graphs=scores,
                         **{key: value.tolist() for key, value in mean.items()}))
    if not rows[0]['eligible']:
        raise ValueError('Inherited sub-ms rate failed the frozen safety threshold')
    return min((row for row in rows if row['eligible']), key=lambda row: row['short_history_mae']), rows


def run_case(job):
    case, inherited, postspike, delayed, outward_case, transfer, config = job
    fold = case['fold']
    check = OUT / f'fold{fold}.json'
    if check.exists():
        row = json.loads(check.read_text())
        if row['config'] != config:
            raise ValueError('The graded recovery checkpoint belongs to a different run')
        for graph in row['graphs']:
            phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
        return row
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        train_profile = phase.prior.profile(data['fine_counts5ms'][train],
                                            *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        train_history = history.history_profile(timing.trial_events(sessions, fit['train_rows']),
                                                data['weights'][train], area, timing.TICK_HZ)
        graphs, train_layout = parent.training_graphs(fit)
        outward = outward_case['choices']['every_spike']
        background = transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected']
        held = delayed['selected'][parent.parent.SOURCE_ARM]
        e_fraction, inhibitory_tau = postspike['fraction'], inherited['tau_s']
        winner, train_rows = train_selection(graphs, setup, background, outward, held, e_fraction, inhibitory_tau,
                                             train_profile, train_history, train_layout)
        tau = winner['tau_s']
        print(json.dumps(dict(stage='calibrated', fold=fold, mode=winner['mode'], tau_s=tau)), flush=True)

        native = timing.trial_events(sessions, fit['test_rows'])
        real_bands = quiet.bands(native, fit['real_weights'], area, timing.TICK_HZ)
        real_history = history.history_profile(native, fit['real_weights'], area, timing.TICK_HZ)
        if real_bands != inherited['real_bands'] or real_history != inherited['real_history']:
            raise ValueError('Recorded history differs from the frozen comparator')
        layout = design(fit, 'sim_')
        score = parent.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(inherited['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('The held-out graph or input seed differs')
            controls['seed'] += previous.TEST_SEED_OFFSET
            raw_path = parent.OUT / descriptor['raw_path']
            phase.assert_hash(raw_path, descriptor['raw_sha256'])
            with np.load(raw_path, allow_pickle=False) as raw:
                if (int(raw['graph']), int(raw['fold']), int(raw['seed'])) != (graph, fold, controls['seed']):
                    raise ValueError('Inherited raw archive belongs to a different run')
                for field, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[field], expected)
                anchor = phase.snapshot(raw, f'{INHERITED_ARM}_graph{graph}_')
            if graph == 0 and fold == 0:
                replay = engine.simulate(net, controls, setup, background, outward, held, e_fraction, inhibitory_tau, 0., BASE)
                _, events = phase.prior.readout(replay, p, area)
                for field in phase.EVENTS:
                    np.testing.assert_array_equal(events[field], anchor[field], err_msg=field)
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          dt_s=p.dt_s, start_s=p.start_s, conditions=layout[0], groups=layout[1], weights=layout[2],
                          synthetic_inhibitory=net['inhibitory'][:len(area)])
            rows.append(score(arrays, BASE, graph, anchor))
            for mode in engine.MODES:
                result = (anchor if tau == 0. else engine.simulate(net, controls, setup, background, outward, held,
                                                                   e_fraction, inhibitory_tau, tau, mode))
                partial = 0 if tau == 0. else engine.validate_clock(result, net, p.dt_s, held['hold_s'], tau)
                rows.append(dict(score(arrays, mode, graph, result), shortened_spikes=partial,
                                 inward_reduction=result.get('inward_reduction')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    row = dict(fold=fold, config=config, selected=winner['mode'], tau_s=tau, train=train_rows,
               real_bands=real_bands, real_history=real_history, outer=rows, graphs=files)
    phase.save_json(check, row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    paths = [module.OUT / 'summary.json' for module in (parent, parent.parent, parent.parent.prior, burst, previous)]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected the complete inherited pair-4 comparison')
    for report in reports:
        for path, sha in report['config']['source_sha256'].items():
            phase.assert_hash(path, sha)
    maps = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR}
            for report in reports]
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], tau_s=list(TAUS),
                  train_guards=RECOVERY_GUARDS, sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)})
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(lookup[case['fold']] for lookup in maps), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    selected = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
                for record in records]
    overall = {arm: parent.parent.mean_scores(records, arm) for arm in ARMS}
    overall['selected'] = parent.parent.mean_scores(selected, 'selected')
    for arm in (*ARMS, 'selected'):
        source = selected if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        overall[arm]['history_events_per_unit_s'] = parent.history_rates([row['history'] for row in rows])
    report = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                  previous_interval_ms=history.PREVIOUS_INTERVALS, current_interval_ms=history.CURRENT_INTERVALS,
                  real_history_events_per_unit_s=parent.history_rates([row['real_history'] for row in records]),
                  real_bands={key: np.mean([row['real_bands'][key] for row in records], axis=0).tolist()
                              for key in ('fractions', 'events_per_unit_s')},
                  scope='Four retrospective pair-4 folds. The binary baseline is the prior I-amplitude control. '
                        'Gradation changes the fast E subset only, with the old >=15 ms current launch rules intact. '
                        'Train chooses the branch and rate of recovery using 2–15 ms preceding intervals. '
                        'Both graded arms use the same train-selected tau for the held-out comparison.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
