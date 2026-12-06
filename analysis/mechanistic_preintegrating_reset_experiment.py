"""Separate voltage preparation from absolute refractory time in pair 4."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_preintegrating_reset_model as engine
import mechanistic_release_voltage_metrics as release_metrics
import mechanistic_retimed_outward_experiment as prior


phase, previous, timing, design, burst, quiet, history, units = (prior.phase, prior.previous, prior.timing, prior.design,
                                                                prior.burst, prior.quiet, prior.history, prior.units)
inhibitory, postspike = prior.inhibitory, prior.postspike
OUT = prior.OUT.with_name('mechanistic_preintegrating_reset')
BASE = 'inherited_clamp'
ARMS = (BASE, *engine.MODES)
GUARDS = prior.GUARDS


def simulate(net, controls, settings, arm):
    *params, tau, retimed_fraction, binary_mode = settings
    if tau == 0.:
        return prior.solve(net, controls, (*params, tau, binary_mode), 0., 'retimed_outward')
    return engine.simulate(net, controls, *params, tau, retimed_fraction, arm)


def score_train(graphs, settings, layout, real, native, weights, area):
    p = settings[0][0]
    hz = round(1. / p.dt_s)
    target = inhibitory.short_rates(quiet.bands(native, weights, area, timing.TICK_HZ))
    target_recent = np.asarray(history.history_profile(native, weights, area, timing.TICK_HZ)['events_per_unit_s'])[:, 2, 0]
    target_units = units.profile(native, weights, area, timing.TICK_HZ)
    rows = []
    for arm in (ARMS if settings[-3] > 0. else (BASE,)):
        results = []
        for net, controls in graphs:
            result = simulate(net, controls, settings, arm)
            counts, _ = phase.prior.readout(result, p, area)
            generated = phase.prior.profile(counts, *layout, area)
            scores = phase.prior.score(real, generated)
            spikes = burst.simulated_events(result, p, len(area))
            intervals = inhibitory.short_rates(quiet.bands(spikes, layout[2], area, hz))
            ultra_error, excess_error = np.abs(intervals - target).mean(axis=0)
            seq = np.asarray(history.history_profile(spikes, layout[2], area, hz)['events_per_unit_s'])
            recent = seq[:, 2, 0]
            unit_scores = units.compare(target_units, units.profile(spikes, layout[2], area, hz), area)
            results.append(dict(scores, **unit_scores, ultra_mae=ultra_error, excess_mae=excess_error,
                                recent_mae=float(np.abs(recent - target_recent).mean()), recent_rate=recent.tolist(),
                                sub_ms=postspike.prior.short_first(spikes, layout[2], area, hz).tolist()))
        mean = {key: np.mean([result[key] for result in results], axis=0)
                for key in (*GUARDS, 'recent_mae', 'recent_rate', 'sub_ms')}
        anchor = rows[0] if rows else mean
        eligible = (all(np.all(mean[key] <= np.asarray(anchor[key]) + margin) for key, margin in GUARDS.items())
                    and np.all(mean['sub_ms'] <= np.maximum(anchor['sub_ms'], postspike.prior.MAX_SUB_MS)))
        rows.append(dict(arm=arm, eligible=bool(eligible), graphs=results,
                         **{key: value.tolist() for key, value in mean.items()}))
    best = min((item for item in rows if item['eligible']), key=lambda item: item['recent_mae'])
    return best['arm'], rows


def record_release(arrays, arm, graph, result, p, area, weights):
    stem = f'{arm}_graph{graph}_release_'
    fields = (*release_metrics.RELEASE_FIELDS, 'spike_reset_clamp_steps')
    arrays.update({stem + key: result[key] for key in fields})
    return release_metrics.release_profile(result, p, area, weights)


def run_case(job):
    case, retiming, rotation, graded, i_case, e_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved['config'] != config:
            raise ValueError('Voltage preparation checkpoint belongs to another set of inputs')
        for desc in saved['graphs']:
            phase.assert_hash(OUT / desc['raw_path'], desc['raw_sha256'])
        return saved
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        train_reference = phase.prior.profile(data['fine_counts5ms'][train],
                                               *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        train_graphs, train_layout = inhibitory.training_graphs(fit)
        background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
        outward = outward_case['choices']['every_spike']
        held = delayed['selected'][postspike.SOURCE_ARM]
        tau, fraction = graded['tau_s'], retiming['selected_fraction']
        if (tau != rotation['inherited_tau_s'] or (tau and rotation['selected'] != engine.retimed.ROTATING)
                or (tau == 0. and fraction != 0.)):
            raise ValueError('The frozen recovery context is inconsistent')
        settings = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, fraction, graded['selected'])
        chosen, train_rows = score_train(train_graphs, settings, train_layout, train_reference, native_train,
                                         data['weights'][train], area)
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=chosen)), flush=True)
        real_bands = quiet.bands(native, fit['real_weights'], area, timing.TICK_HZ)
        real_history = history.history_profile(native, fit['real_weights'], area, timing.TICK_HZ)
        real_units = units.profile(native, fit['real_weights'], area, timing.TICK_HZ)
        if (real_bands, real_history, real_units) != tuple(retiming[key] for key in ('real_bands', 'real_history', 'real_units')):
            raise ValueError('Native recording targets differ from the frozen retiming experiment')

        layout = design(fit, 'sim_')
        score = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, desc in enumerate(retiming['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            old_path = prior.OUT / desc['raw_path']
            phase.assert_hash(old_path, desc['raw_sha256'])
            with np.load(old_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Baseline archive has a different graph identity')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                anchor = phase.snapshot(raw, f'{retiming["selected"]}_graph{graph}_')
                access = raw['trial_access'] if tau > 0. else None
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], dt_s=p.dt_s, start_s=p.start_s,
                          end_s=p.end_s, reset_mv=p.reset_mv, threshold_mv=p.threshold_mv, area=area,
                          conditions=layout[0], groups=layout[1], weights=layout[2], synthetic_inhibitory=net['inhibitory'][:len(area)])
            if access is not None:
                arrays['trial_access'] = access
            for arm in ARMS:
                result = anchor if tau == 0. else simulate(net, controls, settings, arm)
                clock = release = None
                if result is not anchor:
                    np.testing.assert_array_equal(result['allocation'].trial_access[:, :len(area)], access)
                    clock = engine.validate_clock(result, net, p.dt_s, held['hold_s'], tau, arm)
                    if fraction > 0.:
                        engine.retimed.validate_launches(result, p.dt_s, tau, outward['jump_ns'], fraction)
                    if arm == BASE:
                        _, events = phase.prior.readout(result, p, area)
                        for key in phase.EVENTS:
                            np.testing.assert_array_equal(events[key], anchor[key], err_msg=key)
                    release = record_release(arrays, arm, graph, result, p, area, layout[2])
                spikes = burst.simulated_events(result, p, len(area))
                profile = units.profile(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), unit_profile=profile,
                                 unit_error=units.compare(real_units, profile, area), release_voltage=release, clock=clock))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    saved = dict(fold=fold, config=config, selected=chosen, inherited_tau_s=tau, retimed_fraction=fraction,
                 train=train_rows, real_history=real_history, real_bands=real_bands, real_units=real_units, outer=rows, graphs=files)
    phase.save_json(checkpoint, saved)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return saved


def pool_release(rows):
    profiles = [row['release_voltage'] for row in rows if row['release_voltage'] is not None]
    all_areas = []
    for area in range(2):
        values = [profile[area] for profile in profiles]
        keys = ('observed_releases', 'at_reset_releases', 'weighted_observed_releases', 'weighted_at_reset_releases')
        pooled = {key: sum(value[key] for value in values) for key in keys}
        denominator = pooled['weighted_observed_releases']
        pooled['at_reset_fraction'] = pooled['weighted_at_reset_releases'] / denominator if denominator > 0 else None
        all_areas.append(pooled)
    return all_areas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    inputs = (prior, prior.prior, prior.prior.prior, inhibitory, postspike, postspike.prior, burst, previous)
    paths = [module.OUT / 'summary.json' for module in inputs]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected four complete folds of the frozen pair-4 experiment')
    for report in reports:
        for name, sha in report['config']['source_sha256'].items():
            phase.assert_hash(name, sha)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=GUARDS,
                  advance_s=engine.ADVANCE_S, sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path)
                                 for path in (__file__, engine.__file__, release_metrics.__file__)})
    fold_maps = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(mapping[case['fold']] for mapping in fold_maps), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    selected = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
                for record in records]
    overall = {}
    for arm in (*ARMS, 'selected'):
        source = selected if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        overall[arm] = dict(postspike.mean_scores(source, arm), units=prior.prior.mean_unit_scores(rows),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]),
                            release_voltage=pool_release(rows))
    report = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                  real_bands=reports[0]['real_bands'], real_units=reports[0]['real_units'],
                  real_history_events_per_unit_s=inhibitory.history_rates([row['real_history'] for row in records]),
                  scope='Retrospective pair-4 with the frozen retiming policy and exact previous E assignments. '
                        'Absolute holds and original synaptic gate states remain in effect. Clamp checks are modified '
                        'only after a known preceding 2–5 ms gap on trial-assigned E cells. '
                        'Release voltage is evaluated within the simulator at the last held integration sample, '
                        'and pooled over active folds only.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
