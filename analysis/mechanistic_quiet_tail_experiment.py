"""Compare history-specific late E and I interventions in the four frozen folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

import mechanistic_preparation_feedback_experiment as prior
import mechanistic_quiet_tail_model as engine


phase, previous, timing, design, burst, quiet, history, units = (prior.phase, prior.previous, prior.timing, prior.design,
                                                                prior.burst, prior.quiet, prior.history, prior.units)
inhibitory, postspike = prior.inhibitory, prior.postspike
OUT = prior.OUT.with_name('mechanistic_quiet_tail')
BASE = engine.BASE
ARMS = (BASE, *engine.MODES)
GUARDS = {**prior.prior.GUARDS, 'earlier_error': .015}
FLOORS = (.025, .05)


def tail_rates(events, weights, area, hz):
    tick, trial, unit, same = burst.event_order(events)
    gap = np.diff(tick)
    prev = np.full_like(gap, -1)
    prev[1:] = np.where(same[:-1], gap[:-1], -1)
    valid = same & (tick[:-1] >= 0) & (tick[1:] < round(.5 * hz))
    prev, gap = prev[valid], gap[valid]
    region, mass = area[unit[1:][valid]], weights[trial[1:][valid]]
    two, narrow, three, five, ten, fifteen = np.rint(np.array([2., 2.5, 3., 5., 10., 15.]) * hz / 1000).astype(int)
    sources = ((prev >= five) & (prev < ten), prev >= fifteen)
    windows = ((two, narrow), (narrow, three), (three, five))
    counts = np.asarray([[np.bincount(region, weights=mass * source * (gap >= lo) * (gap < hi), minlength=2)
                          for lo, hi in windows] for source in sources]).transpose(2, 0, 1)
    return counts / (.5 * weights.sum() * np.bincount(area)[:, None, None])


def train_arms(graphs, context, layout, actual, recorded, weights, area):
    p = context[0][0]
    hz = round(1. / p.dt_s)
    target = tail_rates(recorded, weights, area, timing.TICK_HZ)
    target_units = units.profile(recorded, weights, area, timing.TICK_HZ)
    target_bands = inhibitory.short_rates(quiet.bands(recorded, weights, area, timing.TICK_HZ))
    rows = []
    for arm in ARMS:
        scores = []
        for net, controls in graphs:
            result = engine.simulate(net, controls, *context, arm)
            counts, _ = phase.prior.readout(result, p, area)
            score = phase.prior.score(actual, phase.prior.profile(counts, *layout, area))
            spikes = burst.simulated_events(result, p, len(area))
            difference = np.abs(tail_rates(spikes, layout[2], area, hz) - target)
            total = inhibitory.short_rates(quiet.bands(spikes, layout[2], area, hz))
            ultra, excess = np.abs(total - target_bands).mean(axis=0)
            by_unit = units.compare(target_units, units.profile(spikes, layout[2], area, hz), area)
            scores.append(dict(score, **by_unit, ultra_mae=ultra, excess_mae=excess,
                               earlier_error=difference[:, :, 0].mean(axis=1).tolist(),
                               focused_error=[float(difference[:, 0, 1].mean()), float(difference[:, 1, 2].mean())],
                               sub_ms=postspike.prior.short_first(spikes, layout[2], area, hz).tolist()))
        average = {key: np.mean([row[key] for row in scores], axis=0)
                   for key in (*GUARDS, 'focused_error', 'sub_ms')}
        anchor = rows[0] if rows else average
        eligible = (all(np.all(average[key] <= np.asarray(anchor[key]) + margin) for key, margin in GUARDS.items())
                    and np.all(average['sub_ms'] <= np.maximum(anchor['sub_ms'], postspike.prior.MAX_SUB_MS)))
        joint = float(np.mean(average['focused_error'] / np.maximum(anchor['focused_error'], FLOORS)))
        rows.append(dict(arm=arm, eligible=bool(eligible), joint_error=joint, graphs=scores,
                         **{key: value.tolist() for key, value in average.items()}))
    return min((row for row in rows if row['eligible']), key=lambda row: row['joint_error'])['arm'], rows


def audit_physiology(result, net, p, held, tau, fraction, selected, outward):
    if tau > 0.:
        engine.parent.parent.validate_clock(result, net, p.dt_s, held['hold_s'], tau, 'advance_clamp')
        engine.parent.validate_feedback(result, net, p.dt_s, outward['jump_ns'], selected)
    else:
        quiet.validate_clock(result, net, p.dt_s, held['hold_s'])
    if fraction > 0.:
        engine.retimed.validate_launches(result, p.dt_s, tau, outward['jump_ns'], fraction)


def run_case(job):
    case, frozen_policy, graded, i_case, e_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        row = json.loads(checkpoint.read_text())
        if row['config'] != config:
            raise ValueError('Quiet-tail checkpoint differs from frozen inputs')
        for desc in row['graphs']:
            phase.assert_hash(OUT / desc['raw_path'], desc['raw_sha256'])
        return row
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native = timing.trial_events(sessions, fit['test_rows'])
        native_train = timing.trial_events(sessions, fit['train_rows'])
        real = phase.prior.profile(data['fine_counts5ms'][train],
                                   *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        graphs, train_layout = inhibitory.training_graphs(fit)
        background = transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected']
        outward = outward_case['choices']['every_spike']
        held = delayed['selected'][postspike.SOURCE_ARM]
        tau, fraction, selected = (frozen_policy[key] for key in ('inherited_tau_s', 'retimed_fraction', 'selected'))
        if tau != graded['tau_s']:
            raise ValueError('Unexpected frozen graded recovery setting')
        context = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, fraction, selected)
        chosen, train_rows = train_arms(graphs, context, train_layout, real, native_train, data['weights'][train], area)
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=chosen)), flush=True)
        actual_bands = quiet.bands(native, fit['real_weights'], area, timing.TICK_HZ)
        actual_history = history.history_profile(native, fit['real_weights'], area, timing.TICK_HZ)
        actual_tail = tail_rates(native, fit['real_weights'], area, timing.TICK_HZ)
        if (actual_bands, actual_history) != (frozen_policy['real_bands'], frozen_policy['real_history']):
            raise ValueError('The native target changed')
        layout = design(fit, 'sim_')
        score = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, desc in enumerate(frozen_policy['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            old_path = prior.OUT / desc['raw_path']
            phase.assert_hash(old_path, desc['raw_sha256'])
            with np.load(old_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Frozen archive is from a different case')
                for key, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[key], expected)
                anchor = phase.snapshot(raw, f'{selected}_graph{graph}_')
                access = raw['trial_access'] if tau > 0. else None
            if graph == 0 and fold in (0, 2):
                replay = engine.simulate(net, controls, *context, BASE)
                _, observed = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(observed[key], anchor[key], err_msg=key)
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], dt_s=p.dt_s,
                          start_s=p.start_s, end_s=p.end_s, area=area, conditions=layout[0], groups=layout[1], weights=layout[2],
                          synthetic_inhibitory=net['inhibitory'][:len(area)])
            for arm in ARMS:
                if arm == BASE:
                    result = anchor
                else:
                    result = engine.simulate(net, controls, *context, arm)
                    if access is not None:
                        np.testing.assert_array_equal(result['allocation'].trial_access[:, :len(area)], access)
                    audit_physiology(result, net, p, held, tau, fraction, selected, outward)
                spikes = burst.simulated_events(result, p, len(area))
                tail = tail_rates(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), tail_bands=tail.tolist(),
                                 e_delivery=result.get('deferred_events'), i_delivery=result.get('quiet_i_tail')))
            path = f'raw/fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=path, raw_sha256=phase.digest(OUT / path)))
    row = dict(fold=fold, config=config, selected=chosen, inherited_arm=selected, train=train_rows,
               real_bands=actual_bands, real_history=actual_history, real_tail_bands=actual_tail.tolist(), outer=rows, graphs=files)
    phase.save_json(checkpoint, row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    inputs = (prior, prior.rotation.prior, inhibitory, postspike, postspike.prior, burst, previous)
    paths = [module.OUT / 'summary.json' for module in inputs]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected all frozen pair-4 inputs')
    for report in reports:
        for name, sha in report['config']['source_sha256'].items():
            phase.assert_hash(name, sha)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=GUARDS,
                  error_floors=list(FLOORS), e_delay_s=engine.E_DELAY_S, e_tau_s=engine.E_TAU_S,
                  i_delay_s=engine.I_DELAY_S, e_fraction=engine.E_FRACTION, i_fraction=engine.I_FRACTION,
                  sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={path: phase.digest(path) for path in (__file__, engine.__file__)})
    by_fold = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(lookup[case['fold']] for lookup in by_fold), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    chosen = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
              for record in records]
    overall = {}
    for arm in (*ARMS, 'selected'):
        source = chosen if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        overall[arm] = dict(postspike.mean_scores(source, arm),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]),
                            tail_bands=np.mean([row['tail_bands'] for row in rows], axis=0).tolist())
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   real_bands=reports[0]['real_bands'], real_history_events_per_unit_s=reports[0]['real_history_events_per_unit_s'],
                   real_tail_bands=np.mean([row['real_tail_bands'] for row in records], axis=0).tolist(),
                   preceding_bins_ms=['5–10', '≥15'], current_bins_ms=['2–2.5', '2.5–3', '3–5'],
                   scope='All four retrospective pair-4 folds, including the inherited binary-recovery fold. '
                         'E tail targets a preceding 5–10 ms gap; I cutoff targets ≥15 ms during visual drive. '
                         'The first possible direct impact is 2.5 ms after the E launch and 3.0 ms after the I launch.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
