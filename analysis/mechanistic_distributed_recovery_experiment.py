"""Compare concentrated and distributed recovery at a matched nominal capacity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_distributed_recovery_model as engine
import mechanistic_graded_recovery_experiment as prior
import mechanistic_unit_recovery_metrics as units


inhibitory = prior.parent
postspike = inhibitory.parent
phase, previous, design, timing, burst, quiet, history = (prior.phase, prior.previous, prior.design, prior.timing,
                                                         prior.burst, prior.quiet, prior.history)
OUT = prior.OUT.with_name('mechanistic_distributed_recovery')
BASE = 'inherited_sparse'
ARMS = (BASE, *engine.MODES)
GUARDS = {'rate_mae_hz': .25, 'psth_rmse_hz': .30, 'variance_log_error': .12,
          'zero_lag_abs_error': .015, 'excess_mae': .12, 'ultra_mae': .015}


def simulate(network, controls, settings, mode):
    *params, tau, chosen = settings
    if mode == BASE:
        return prior.engine.simulate(network, controls, *params, tau, chosen)
    return engine.simulate(network, controls, *params, tau, mode)


def calibrate(graphs, settings, real, target_intervals, target_units, layout):
    p = settings[0][0]
    hz = round(1. / p.dt_s)
    tau = settings[-2]
    rows = []
    for arm in (ARMS if tau > 0. else (BASE,)):
        observations = []
        for net, controls in graphs:
            area = net['observed_area']
            result = simulate(net, controls, settings, arm)
            counts, _ = phase.prior.readout(result, p, area)
            score = phase.prior.score(real, phase.prior.profile(counts, *layout, area))
            spikes = burst.simulated_events(result, p, len(area))
            profile = units.profile(spikes, layout[2], area, hz)
            interval_rates = inhibitory.short_rates(quiet.bands(spikes, layout[2], area, hz))
            error = np.abs(interval_rates - target_intervals).mean(axis=0)
            observations.append(dict(score, **units.compare(target_units, profile, area), coverage=profile['coverage'],
                                     ultra_mae=error[0], excess_mae=error[1],
                                     sub_ms=postspike.prior.short_first(spikes, layout[2], area, hz).tolist()))
        keys = (*GUARDS, 'rank_w1', 'coverage', 'sub_ms')
        mean = {key: np.mean([row[key] for row in observations], axis=0) for key in keys}
        anchor = rows[0] if rows else mean
        eligible = (all(np.all(mean[key] <= np.asarray(anchor[key]) + margin) for key, margin in GUARDS.items())
                    and np.all(mean['sub_ms'] <= np.maximum(anchor['sub_ms'], postspike.prior.MAX_SUB_MS)))
        rows.append(dict(arm=arm, eligible=bool(eligible), graphs=observations,
                         **{key: value.tolist() for key, value in mean.items()}))
    best = min((row for row in rows if row['eligible']), key=lambda row: np.mean(row['rank_w1']))
    return best['arm'], rows


def checkpoints(fold, config):
    path = OUT / f'fold{fold}.json'
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if row['config'] != config:
        raise ValueError('Existing distribution checkpoint was produced with different inputs')
    for graph in row['graphs']:
        phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
    return row


def run_case(job):
    case, graded, i_case, e_case, deferred, outward_case, transfer, config = job
    fold = case['fold']
    cached = checkpoints(fold, config)
    if cached is not None:
        return cached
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
        train_reference = phase.prior.profile(data['fine_counts5ms'][train],
                                               *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        train_weights = data['weights'][train]
        target_intervals = inhibitory.short_rates(quiet.bands(native_train, train_weights, area, timing.TICK_HZ))
        target_units = units.profile(native_train, train_weights, area, timing.TICK_HZ)
        real_history = history.history_profile(native, fit['real_weights'], area, timing.TICK_HZ)
        real_bands = quiet.bands(native, fit['real_weights'], area, timing.TICK_HZ)
        if real_bands != graded['real_bands'] or real_history != graded['real_history']:
            raise ValueError('Frozen native references differ')
        real_units = units.profile(native, fit['real_weights'], area, timing.TICK_HZ)
        training_graphs, train_layout = inhibitory.training_graphs(fit)
        background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
        outward = outward_case['choices']['every_spike']
        held = deferred['selected'][postspike.SOURCE_ARM]
        tau, chosen = graded['tau_s'], graded['selected']
        settings = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, chosen)
        winner, train_rows = calibrate(training_graphs, settings, train_reference, target_intervals, target_units, train_layout)
        print(json.dumps(dict(stage='calibrated', fold=fold, arm=winner, inherited_tau_s=tau)), flush=True)

        layout = design(fit, 'sim_')
        score = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(graded['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            previous_path = prior.OUT / descriptor['raw_path']
            phase.assert_hash(previous_path, descriptor['raw_sha256'])
            with np.load(previous_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Inherited simulation graph identity differs')
                for key, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[key], expected)
                anchor = phase.snapshot(raw, f'{chosen}_graph{graph}_')
            if (fold, graph) == (0, 0):
                replay = simulate(net, controls, settings, BASE)
                _, saved = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(saved[key], anchor[key], err_msg=key)
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          dt_s=p.dt_s, start_s=p.start_s, conditions=layout[0], groups=layout[1], weights=layout[2],
                          synthetic_inhibitory=net['inhibitory'][:len(area)])
            for arm in ARMS:
                result = anchor if arm == BASE or tau == 0. else simulate(net, controls, settings, arm)
                diagnostics = None
                if result is not anchor:
                    diagnostics = engine.validate_clock(result, net, p.dt_s, held['hold_s'], tau, arm)
                    arrays['trial_access'] = result['allocation'].trial_access[:, :len(area)]
                spikes = burst.simulated_events(result, p, len(area))
                profile = units.profile(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), unit_profile=profile,
                                 unit_error=units.compare(real_units, profile, area), clock=diagnostics,
                                 inward_reduction=result.get('inward_reduction')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    row = dict(fold=fold, config=config, inherited_tau_s=tau, inherited_mode=chosen, selected=winner,
               train=train_rows, real_bands=real_bands, real_history=real_history, real_units=real_units,
               outer=rows, graphs=files)
    phase.save_json(OUT / f'fold{fold}.json', row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def mean_unit_scores(rows):
    profile_keys = ('coverage', 'effective_units')
    return {**{key: np.mean([row['unit_profile'][key] for row in rows], axis=0).tolist() for key in profile_keys},
            **{key: np.mean([row['unit_error'][key] for row in rows], axis=0).tolist()
               for key in ('rank_w1', 'band_rank_w1', 'peak_rate_error')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    paths = [module.OUT / 'summary.json' for module in (prior, inhibitory, postspike, postspike.prior, burst, previous)]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected four folds from the frozen pair-4 comparison')
    for report in reports:
        for path, sha in report['config']['source_sha256'].items():
            phase.assert_hash(path, sha)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=GUARDS,
                  sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__, units.__file__)})
    records_by_fold = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR}
                       for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(by_fold[case['fold']] for by_fold in records_by_fold), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    chosen = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
              for record in records]
    overall = {}
    for arm in (*ARMS, 'selected'):
        source = chosen if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        overall[arm] = dict(postspike.mean_scores(source, arm), units=mean_unit_scores(rows),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]))
    real_units = {key: np.mean([row['real_units'][key] for row in records], axis=0).tolist()
                  for key in ('coverage', 'effective_units')}
    report = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall, real_units=real_units,
                  real_bands={key: np.mean([row['real_bands'][key] for row in records], axis=0).tolist()
                              for key in ('fractions', 'events_per_unit_s')},
                  real_history_events_per_unit_s=inhibitory.history_rates([row['real_history'] for row in records]),
                  scope='Same pair-4 retrospective folds and inherited tau, including binary fallback. '
                        'At identical preceding gaps across the E pool, early-current weights and integer clock reductions '
                        'sum to the same budget. Realized shares depend on cell spikes and triggers. '
                        'Trial-varying access uses an independent balanced graph/seed draw without recorded spike identities. '
                        'Training selects allocation by rank-wise unit-rate error; alternate arms remain diagnostic.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
