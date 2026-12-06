"""Test whether completed fast pairs recruit a separate burst-limiting response."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_feedback_model as engine
import mechanistic_quiet_tail_experiment as prior


phase, previous, design, timing, burst, quiet, history, units = (prior.phase, prior.previous, prior.design, prior.timing,
                                                                prior.burst, prior.quiet, prior.history, prior.units)
inhibitory, postspike = prior.inhibitory, prior.postspike
OUT = prior.OUT.with_name('mechanistic_doublet_feedback')
BASE = engine.BASE
ARMS = (BASE, *engine.MODES)
GUARDS = {**prior.prior.prior.GUARDS, 'pair_error': .008}


def doublet_profile(events, weights, area, hz):
    tick, trial, unit, same = burst.event_order(events)
    gap = np.diff(tick)
    one, two, five = (round(value * hz / 1000) for value in (1, 2, 5))
    current = np.r_[gap[1:], -1] if len(gap) else gap
    follows = np.r_[same[1:], False] if len(gap) else same
    source = same & (gap >= one) & (gap < two) & (tick[1:] >= 0) & (tick[1:] + five <= round(.5 * hz))
    region, mass = area[unit[1:]], weights[trial[1:]]

    def counts(mask):
        return np.bincount(region[mask], weights=mass[mask], minlength=2)

    risks = counts(source)
    continuation = counts(source & follows & (current >= two) & (current < five))
    exposure = .5 * weights.sum() * np.bincount(area, minlength=2)
    return dict(pair_rate=(risks / exposure).tolist(), continuation_rate=(continuation / exposure).tolist(),
                pair_count=risks.tolist(), continuation_count=continuation.tolist(),
                continuation_probability=[float(a / b) if b > 0. else None for a, b in zip(continuation, risks, strict=True)])


def calibrate(graphs, context, layout, real, native, weights, area):
    p = context[0][0]
    hz = round(1. / p.dt_s)
    target = doublet_profile(native, weights, area, timing.TICK_HZ)
    target_bands = inhibitory.short_rates(quiet.bands(native, weights, area, timing.TICK_HZ))
    target_units = units.profile(native, weights, area, timing.TICK_HZ)
    rows = []
    for arm in ARMS:
        scores = []
        for net, controls in graphs:
            result = engine.simulate(net, controls, *context, arm)
            counts, _ = phase.prior.readout(result, p, area)
            score = phase.prior.score(real, phase.prior.profile(counts, *layout, area))
            spikes = burst.simulated_events(result, p, len(area))
            pair = doublet_profile(spikes, layout[2], area, hz)
            bands = inhibitory.short_rates(quiet.bands(spikes, layout[2], area, hz))
            ultra_error, excess = np.abs(bands - target_bands).mean(axis=0)
            unit = units.compare(target_units, units.profile(spikes, layout[2], area, hz), area)
            scores.append(dict(score, **unit, ultra_mae=ultra_error, excess_mae=excess, doublets=pair,
                               pair_error=np.abs(np.asarray(pair['pair_rate']) - target['pair_rate']).tolist(),
                               continuation_error=float(np.abs(np.asarray(pair['continuation_rate']) - target['continuation_rate']).mean()),
                               sub_ms=postspike.prior.short_first(spikes, layout[2], area, hz).tolist()))
        mean = {key: np.mean([row[key] for row in scores], axis=0) for key in (*GUARDS, 'continuation_error', 'sub_ms')}
        anchor = rows[0] if rows else mean
        eligible = (all(np.all(mean[key] <= np.asarray(anchor[key]) + margin) for key, margin in GUARDS.items())
                    and np.all(mean['sub_ms'] <= np.maximum(anchor['sub_ms'], postspike.prior.MAX_SUB_MS)))
        rows.append(dict(arm=arm, eligible=bool(eligible), graphs=scores, **{key: value.tolist() for key, value in mean.items()}))
    return min((row for row in rows if row['eligible']), key=lambda row: row['continuation_error'])['arm'], rows


def validate_pulses(events, synthetic_i, hz, arm, n_steps, tally):
    step, _, unit, same = burst.event_order(events)
    gap = np.diff(step)
    lo, hi = (round(ms * hz / 1000) for ms in (1, 2))
    launch = same & (gap >= lo) & (gap < hi) & ~synthetic_i[unit[1:]]
    delay = 0 if arm == 'feedback_at_pair' else round(engine.DELAY_S * hz)
    scheduled, delivered = int(launch.sum()), int(np.count_nonzero(launch & (step[1:] + delay <= n_steps)))
    if (scheduled, delivered, scheduled - delivered) != tuple(tally[key] for key in ('doublet_scheduled','doublet_delivered','doublet_pending')):
        raise ValueError('Feedback schedule differs from the completed synthetic E pairs')


def run_case(job):
    case, quiet_case, preparation, i_case, e_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    destination = OUT / f'fold{fold}.json'
    if destination.exists():
        row = json.loads(destination.read_text())
        if row['config'] != config:
            raise ValueError('Checkpoint uses different doublet-feedback inputs')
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
        n_steps = round((p.end_s - p.start_s) / p.dt_s)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        real_train = phase.prior.profile(data['fine_counts5ms'][train],
                                          *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        graphs, train_layout = inhibitory.training_graphs(fit)
        background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
        held = delayed['selected'][postspike.SOURCE_ARM]
        outward = outward_case['choices']['every_spike']
        tau, fraction, chosen = (preparation[key] for key in ('inherited_tau_s', 'retimed_fraction', 'selected'))
        if chosen != quiet_case['inherited_arm']:
            raise ValueError('The ancestry of the selected quiet-tail arm differs')
        context = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, fraction, chosen, quiet_case['selected'])
        selected, training = calibrate(graphs, context, train_layout, real_train, native_train, data['weights'][train], area)
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=selected)), flush=True)

        weights = fit['real_weights']
        real_bands = quiet.bands(native, weights, area, timing.TICK_HZ)
        real_history = history.history_profile(native, weights, area, timing.TICK_HZ)
        if (real_bands, real_history) != (quiet_case['real_bands'], quiet_case['real_history']):
            raise ValueError('The frozen native reference has changed')
        layout = design(fit, 'sim_')
        score = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, desc in enumerate(quiet_case['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or stochastic input')
            controls['seed'] += previous.TEST_SEED_OFFSET
            old_path = prior.OUT / desc['raw_path']
            phase.assert_hash(old_path, desc['raw_sha256'])
            with np.load(old_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('The frozen comparator archive uses different seeds')
                for key, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[key], expected)
                anchor = phase.snapshot(raw, f'{quiet_case["selected"]}_graph{graph}_')
            if fold in (0, 2) and graph == 0:
                replay = engine.simulate(net, controls, *context, BASE)
                _, events = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(events[key], anchor[key], err_msg=key)
            synth_i = net['inhibitory'][:len(area)]
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area, synthetic_inhibitory=synth_i,
                          dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s, conditions=layout[0], groups=layout[1], weights=layout[2])
            for arm in ARMS:
                result = anchor if arm == BASE else engine.simulate(net, controls, *context, arm)
                spikes = burst.simulated_events(result, p, len(area))
                ledger = result.get('deferred_events')
                if arm != BASE:
                    prior.audit_physiology(result, net, p, held, tau, fraction, chosen, outward)
                    observed = spikes[0] + round(-p.start_s / p.dt_s), spikes[1], spikes[2]
                    validate_pulses(observed, synth_i, hz, arm, n_steps, ledger)
                rows.append(dict(score(arrays, arm, graph, result), doublets=doublet_profile(spikes, layout[2], area, hz),
                                 feedback_events=ledger, inherited_i_tail=result.get('quiet_i_tail')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    row = dict(fold=fold, selected=selected, inherited_arm=quiet_case['selected'], config=config, train=training,
               real_bands=real_bands, real_history=real_history,
               real_doublets=doublet_profile(native, weights, area, timing.TICK_HZ), outer=rows, graphs=files)
    phase.save_json(destination, row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def pool(profiles):
    count, hits = (np.sum([row[key] for row in profiles], axis=0) for key in ('pair_count','continuation_count'))
    return dict(**{key: np.mean([row[key] for row in profiles], axis=0).tolist()
                   for key in ('pair_rate','continuation_rate')}, pair_count=count.tolist(), continuation_count=hits.tolist(),
                continuation_probability=[float(a/b) if b > 0. else None for a,b in zip(hits,count,strict=True)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    parents = (prior, prior.prior, inhibitory, postspike, postspike.prior, burst, previous)
    paths = [module.OUT / 'summary.json' for module in parents]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected the complete frozen pair-4 recovery lineage')
    for report in reports:
        for name, expected in report['config']['source_sha256'].items():
            phase.assert_hash(name, expected)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=GUARDS,
                  delay_s=engine.DELAY_S, tau_s=engine.TAU_S, jump_scale=engine.JUMP_SCALE,
                  sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)})
    by_fold = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(lookup[case['fold']] for lookup in by_fold), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool_executor:
        records = list(pool_executor.map(run_case, jobs))
    selected = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
                for record in records]
    overall = {}
    for arm in (*ARMS, 'selected'):
        source = selected if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        overall[arm] = dict(postspike.mean_scores(source, arm), doublets=pool([row['doublets'] for row in rows]),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]))
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   real_doublets=pool([row['real_doublets'] for row in records]), real_bands=reports[0]['real_bands'],
                   real_history_events_per_unit_s=reports[0]['real_history_events_per_unit_s'],
                   scope='All four retrospective pair-4 folds. Identical conductance pulse area per launch in both '
                         'timing arms, triggered after an actual [1,2) ms gap in an observed model E cell. '
                         'Continuation scoring includes sources with a complete 5 ms window after pair completion.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
