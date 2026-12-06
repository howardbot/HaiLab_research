"""Test delayed outward conductance after a known preceding 2–5 ms interval."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_distributed_recovery_experiment as prior
import mechanistic_retimed_outward_model as engine


phase, previous, design, timing, burst, quiet, history, units = (prior.phase, prior.previous, prior.design, prior.timing,
                                                                prior.burst, prior.quiet, prior.history, prior.units)
inhibitory, postspike = prior.inhibitory, prior.postspike
OUT = prior.OUT.with_name('mechanistic_retimed_outward')
BASE = 'inherited_rotation'
ARMS = (BASE, *engine.MODES)
FRACTIONS = (0., .50, 1.)
GUARDS = {'rate_mae_hz': .25, 'psth_rmse_hz': .25, 'variance_log_error': .12,
          'zero_lag_abs_error': .015, 'excess_mae': .10, 'ultra_mae': .015, 'rank_w1': .008}


def solve(net, controls, settings, fraction, mode):
    *args, tau, inherited_mode = settings
    if tau == 0.:
        return prior.simulate(net, controls, settings, prior.BASE)
    if inherited_mode != engine.ROTATING:
        raise ValueError('An active retiming case requires the frozen rotating recovery allocation')
    return engine.simulate(net, controls, *args, tau, fraction, mode)


def train_selection(graphs, settings, layout, reference, native, weights, area):
    p = settings[0][0]
    tau = settings[-2]
    hz = round(1. / p.dt_s)
    target_short = inhibitory.short_rates(quiet.bands(native, weights, area, timing.TICK_HZ))
    target_recent = np.asarray(history.history_profile(native, weights, area, timing.TICK_HZ)['events_per_unit_s'])[:, 2, 0]
    target_units = units.profile(native, weights, area, timing.TICK_HZ)
    keys = (*GUARDS, 'recent_mae', 'recent_rate', 'sub_ms')
    rows = []
    for fraction in (FRACTIONS if tau > 0. else (0.,)):
        scores = []
        for net, controls in graphs:
            result = solve(net, controls, settings, fraction, 'retimed_outward')
            counts, _ = phase.prior.readout(result, p, area)
            profile = phase.prior.profile(counts, *layout, area)
            metrics = phase.prior.score(reference, profile)
            spikes = burst.simulated_events(result, p, len(area))
            rates = inhibitory.short_rates(quiet.bands(spikes, layout[2], area, hz))
            ultra_error, excess_error = np.abs(rates - target_short).mean(axis=0)
            recent = np.asarray(history.history_profile(spikes, layout[2], area, hz)['events_per_unit_s'])[:, 2, 0]
            unit_error = units.compare(target_units, units.profile(spikes, layout[2], area, hz), area)
            scores.append(dict(metrics, **unit_error, ultra_mae=ultra_error, excess_mae=excess_error,
                               recent_mae=float(np.abs(recent - target_recent).mean()), recent_rate=recent.tolist(),
                               sub_ms=postspike.prior.short_first(spikes, layout[2], area, hz).tolist()))
        mean = {key: np.mean([score[key] for score in scores], axis=0) for key in keys}
        anchor = rows[0] if rows else mean
        eligible = (all(np.all(mean[key] <= np.asarray(anchor[key]) + margin) for key, margin in GUARDS.items())
                    and np.all(mean['sub_ms'] <= np.maximum(anchor['sub_ms'], postspike.prior.MAX_SUB_MS)))
        rows.append(dict(fraction=fraction, eligible=bool(eligible), graphs=scores,
                         **{key: value.tolist() for key, value in mean.items()}))
    winner = min((row for row in rows if row['eligible']), key=lambda row: row['recent_mae'])
    return winner['fraction'], rows


def run_case(job):
    case, inherited, graded, i_case, e_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        row = json.loads(checkpoint.read_text())
        if row['config'] != config:
            raise ValueError('Retiming checkpoint belongs to another set of inputs')
        for graph in row['graphs']:
            phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
        return row
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        train_profile = phase.prior.profile(data['fine_counts5ms'][train],
                                            *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        train_graphs, train_layout = inhibitory.training_graphs(fit)
        background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
        outward = outward_case['choices']['every_spike']
        held = delayed['selected'][postspike.SOURCE_ARM]
        if graded['tau_s'] != inherited['inherited_tau_s']:
            raise ValueError('The inherited recovery constant differs from its frozen origin')
        tau = graded['tau_s']
        settings = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau,
                    inherited['selected'] if tau > 0. else graded['selected'])
        selected, train_rows = train_selection(train_graphs, settings, train_layout, train_profile, native_train,
                                                data['weights'][train], area)
        dose = (selected or FRACTIONS[1]) if tau > 0. else 0.
        print(json.dumps(dict(stage='calibrated', fold=fold, selected_fraction=selected, comparison_fraction=dose)), flush=True)

        real_bands = quiet.bands(native, fit['real_weights'], area, timing.TICK_HZ)
        real_history = history.history_profile(native, fit['real_weights'], area, timing.TICK_HZ)
        real_units = units.profile(native, fit['real_weights'], area, timing.TICK_HZ)
        if (real_bands, real_history, real_units) != (inherited['real_bands'], inherited['real_history'], inherited['real_units']):
            raise ValueError('The native recording reference differs from the rotating baseline')
        layout = design(fit, 'sim_')
        score = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(inherited['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out network or input seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            old_path = prior.OUT / descriptor['raw_path']
            phase.assert_hash(old_path, descriptor['raw_sha256'])
            with np.load(old_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Baseline archive belongs to another graph')
                for key, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[key], expected)
                anchor = phase.snapshot(raw, f'{inherited["selected"]}_graph{graph}_')
                trial_access = raw['trial_access'] if tau > 0. else None
            if (fold, graph) == (0, 0):
                replay = solve(net, controls, settings, 0., 'retimed_outward')
                _, events = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(events[key], anchor[key], err_msg=key)
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], dt_s=p.dt_s,
                          start_s=p.start_s, area=area, conditions=layout[0], groups=layout[1], weights=layout[2],
                          synthetic_inhibitory=net['inhibitory'][:len(area)])
            if trial_access is not None:
                arrays['trial_access'] = trial_access
            for arm in ARMS:
                result = anchor if arm == BASE or dose == 0. else solve(net, controls, settings, dose, arm)
                if result is not anchor:
                    np.testing.assert_array_equal(result['allocation'].trial_access[:, :len(area)], trial_access)
                    engine.distributed.validate_clock(result, net, p.dt_s, held['hold_s'], tau, engine.ROTATING)
                    engine.validate_launches(result, p.dt_s, tau, outward['jump_ns'], dose)
                spikes = burst.simulated_events(result, p, len(area))
                profile = units.profile(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), unit_profile=profile,
                                 unit_error=units.compare(real_units, profile, area),
                                 outward_events=result.get('deferred_events')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    row = dict(fold=fold, config=config, selected='retimed_outward' if selected > 0. else BASE,
               selected_fraction=selected, comparison_fraction=dose, train=train_rows, real_history=real_history,
               real_bands=real_bands, real_units=real_units, outer=rows, graphs=files)
    phase.save_json(checkpoint, row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    paths = [module.OUT / 'summary.json' for module in (prior, prior.prior, inhibitory, postspike, postspike.prior, burst, previous)]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected four complete frozen pair-4 folds')
    for report in reports:
        for path, sha in report['config']['source_sha256'].items():
            phase.assert_hash(path, sha)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], fractions=list(FRACTIONS),
                  train_guards=GUARDS, sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)})
    fold_rows = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(mapping[case['fold']] for mapping in fold_rows), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    selected = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
                for record in records]
    overall = {}
    for arm in (*ARMS, 'selected'):
        source = selected if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        overall[arm] = dict(postspike.mean_scores(source, arm), units=prior.mean_unit_scores(rows),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]))
    copied = reports[0]
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   real_bands=copied['real_bands'], real_units=copied['real_units'],
                   real_history_events_per_unit_s=inhibitory.history_rates([row['real_history'] for row in records]),
                   scope='Retrospective pair-4; fixed prior rotation and physiology. Outward conductance is moved from '
                         'a real simulated spike to 1.9 ms later, scoped to preceding 2–5 ms and assigned E cells. '
                         'Isolated conductance area is preserved by retiming. Early reduction is the matched control. '
                         'If training keeps the baseline in an active fold, diagnostic arms are compared at 0.5.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
