"""Test doublet-only and broader slow recovery using complete 50 ms follow-up."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_late_gain_experiment as parent
import mechanistic_doublet_late_gain_diagnostics as measures
import mechanistic_slow_recovery_model as engine


memory, phase, timing, burst, design = parent.memory, parent.phase, parent.timing, parent.burst, parent.design
serial, latency, rescue = parent.serial, parent.latency, parent.parent
OUT = parent.OUT.with_name('mechanistic_slow_recovery')
BASE, FIXED = parent.BASE, engine.BASE
ARMS = (BASE, FIXED, *engine.MODES)
SHORT_MARGIN = .020
LATE_MARGIN = .010


def long_counts(spikes, weights, area, hz):
    ticks, trials, units, same = burst.event_order(spikes)
    gap = np.diff(ticks)
    prior = np.rint(np.asarray(measures.PRECEDING_MS) * hz / 1000).astype(int)
    edges = np.rint(np.asarray(measures.FOLLOWING_MS) * hz / 1000).astype(int)
    result = np.zeros((2, len(prior) - 1, len(edges) + 1))
    if not len(gap):
        return result
    following = np.r_[gap[1:], edges[-1]]
    following[~np.r_[same[1:], False]] = edges[-1]
    keep = (same & (ticks[1:] >= 0) & (ticks[1:] + edges[-1] <= round(.5 * hz))
            & (gap >= prior[0]) & (gap < prior[-1]))
    p = np.searchsorted(prior[1:], gap[keep], side='right')
    n = np.searchsorted(edges, following[keep], side='right')
    np.add.at(result, (area[units[1:][keep]], p, n), weights[trials[1:][keep]])
    return result


def long_fractions(matrix):
    start, end = (measures.FOLLOWING_MS.index(bound) + 1 for bound in (20, 40))
    total = matrix.sum(axis=-1)
    return np.divide(matrix[..., start:end].sum(axis=-1), total, out=np.zeros_like(total), where=total > 0.)


def calibrate(graphs, context, layout, reference, native, weights, area, inherited):
    p = context[0][0]
    hz = round(1. / p.dt_s)
    target = long_fractions(long_counts(native, weights, area, timing.TICK_HZ))
    real = memory.history_fractions(memory.history_counts(native, weights, area, timing.TICK_HZ))
    target_pairs = np.asarray(memory.feedback.doublet_profile(native, weights, area, timing.TICK_HZ)['pair_rate'])
    quiet = memory.prior.prior.quiet
    target_bands = memory.inhibitory.short_rates(quiet.bands(native, weights, area, timing.TICK_HZ))
    target_units = memory.feedback.units.profile(native, weights, area, timing.TICK_HZ)
    keys = (*memory.GUARDS, 'slow_error', 'late_probability_error', 'sub_ms')
    scores = []
    for arm in ARMS:
        rows = []
        for net, controls in graphs:
            output = engine.simulate(net, controls, *context, arm=inherited if arm == BASE else arm)
            counted, _ = phase.prior.readout(output, p, area)
            score = phase.prior.score(reference, phase.prior.profile(counted, *layout, area))
            spikes = burst.simulated_events(output, p, len(area))
            slow = long_fractions(long_counts(spikes, layout[2], area, hz))
            fractions = memory.history_fractions(memory.history_counts(spikes, layout[2], area, hz))
            pairs = np.asarray(memory.feedback.doublet_profile(spikes, layout[2], area, hz)['pair_rate'])
            bands = memory.inhibitory.short_rates(quiet.bands(spikes, layout[2], area, hz))
            ultra, excess = np.abs(bands - target_bands).mean(axis=0)
            profile = memory.feedback.units.profile(spikes, layout[2], area, hz)
            rows.append(dict(score, **memory.feedback.units.compare(target_units, profile, area), ultra_mae=ultra,
                             excess_mae=excess, pair_error=np.abs(pairs - target_pairs).tolist(),
                             early_probability_error=np.abs(fractions[:, 1, 2] - real[:, 1, 2]).tolist(),
                             late_probability_error=float(np.abs(fractions[:, 1:3, 4] - real[:, 1:3, 4]).mean()),
                             slow_error=float(np.abs(slow - target).mean()),
                             sub_ms=memory.postspike.prior.short_first(spikes, layout[2], area, hz).tolist()))
        mean = {key: np.mean([row[key] for row in rows], axis=0) for key in keys}
        anchor = scores[0] if scores else mean
        valid = (all(np.all(mean[key] <= np.asarray(anchor[key]) + tol) for key, tol in memory.GUARDS.items())
                 and np.all(mean['sub_ms'] <= np.maximum(anchor['sub_ms'], memory.postspike.prior.MAX_SUB_MS)))
        scores.append(dict(arm=arm, inherited_guards=bool(valid), graphs=rows, **{k: v.tolist() for k, v in mean.items()}))
    fixed = scores[1]
    for score in scores:
        score['eligible'] = bool(score['inherited_guards'] and score['excess_mae'] <= fixed['excess_mae'] + SHORT_MARGIN
                                 and score['late_probability_error'] <= fixed['late_probability_error'] + LATE_MARGIN)
    eligible = [score for score in scores if score['eligible']]
    return (min(eligible, key=lambda score: score['slow_error'])['arm'] if eligible else BASE), scores


def audit_slow(events, result, synth_i, hz, onset, finish, arm):
    wait, width, lo, hi = (round(value * hz) for value in (engine.WAIT_S, engine.WIDTH_S, .001,
                                                          .002 if arm == 'pair_slow' else .020))
    rows = []
    scheduled = canceled = pending = stopped = 0
    for (trial, unit), stamps in memory.prior.spike_trains(events).items():
        if synth_i[unit]:
            continue
        gaps = np.diff(stamps)
        for i in np.flatnonzero((gaps >= lo) & (gaps < hi) & (stamps[1:] >= onset)):
            anchor = int(stamps[i + 1])
            due = anchor + wait
            following = int(stamps[i + 2]) if i + 2 < len(stamps) else finish + width + 1
            scheduled += 1
            if following <= due:
                canceled += 1
            elif due > finish:
                pending += 1
            else:
                rows.append((due, trial, unit, anchor, int(gaps[i])))
                stopped += due < following < due + width
    reported = result['slow_deliveries']
    np.testing.assert_array_equal(reported, np.asarray(sorted(rows), dtype=np.int32).reshape(-1, 5))
    expected = dict(scheduled=scheduled, delivered=len(rows), canceled=canceled, pending=pending, spike_stops=stopped)
    if result['inward_reduction']['slow_recovery'] != expected:
        raise ValueError('Slow recovery ledger does not match source spike trains')
    return reported


def matched_slow(control, treated, journal, weights, area, hz, onset):
    first = np.full(len(weights), np.iinfo(np.int32).max, dtype=int)
    np.minimum.at(first, journal[:, 1], journal[:, 0])
    left, right = control[0] <= first[control[1]], treated[0] <= first[treated[1]]
    for a, b in zip(control, treated, strict=True):
        np.testing.assert_array_equal(a[left], b[right], err_msg='Matched spikes before slow recovery')

    prior_edges = np.rint(np.asarray(measures.PRECEDING_MS[1:]) * hz / 1000).astype(int)
    edges = np.rint(np.asarray(measures.FOLLOWING_MS) * hz / 1000).astype(int)
    schedules = [memory.prior.spike_trains(events) for events in (control, treated)]
    counts = np.zeros((2, 2, len(prior_edges), len(edges) + 1))
    for due, trial, unit, anchor, before in journal:
        if due != first[trial] or anchor + edges[-1] > onset + round(.5 * hz):
            continue
        category = np.searchsorted(prior_edges, before, side='right')
        for side, trains in enumerate(schedules):
            spikes = trains[trial, unit]
            j = np.searchsorted(spikes, anchor, side='right')
            gap = spikes[j] - anchor if j != len(spikes) else edges[-1]
            counts[side, area[unit], category, np.searchsorted(edges, gap, side='right')] += weights[trial]
    return counts.tolist()


def run_case(job):
    case, gain_case, rescue_case, latency_case, shunt_case, memory_case, *archives, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        report = json.loads(checkpoint.read_text())
        if report['config'] != config:
            raise ValueError('Unexpected slow-recovery checkpoint configuration')
        for graph in report['graphs']:
            phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
        return report

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = memory.prior.previous.source_fit(case, fit, config)
        context = serial.parent.case_context(case, source, archives)
        setup, _, outward, held, _, _, tau, fraction, prep, _, _ = context
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        onset, finish = round(-p.start_s * hz), round((p.end_s - p.start_s) * hz)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        real = memory.history_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        long_real = long_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        np.testing.assert_array_equal(real, gain_case['real_history_counts'])
        reference = phase.prior.profile(data['fine_counts5ms'][train],
                                       *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = memory.inhibitory.training_graphs(fit)
        archived_choice = gain_case['selected']
        if archived_choice == BASE:
            previous = rescue_case['selected']
            if previous == BASE:
                previous = latency_case['selected']
            if previous == BASE:
                previous = shunt_case['selected']
            if previous == BASE:
                previous = shunt_case['prior_selected']
            if previous == BASE:
                previous = memory_case['selected']
            if previous == BASE:
                previous = memory_case['prior_selected']
        else:
            previous = archived_choice
        winner, train_scores = calibrate(training_graphs, context, train_layout, reference, native_train,
                                         data['weights'][train], area, previous)
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)

        layout = design(fit, 'sim_')
        score = memory.inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(gain_case['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += memory.prior.previous.TEST_SEED_OFFSET
            previous_path = parent.OUT / descriptor['raw_path']
            phase.assert_hash(previous_path, descriptor['raw_sha256'])
            with np.load(previous_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Archived comparator belongs to a different graph')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                archived = {label: phase.snapshot(raw, f'{arm}_graph{graph}_') for label, arm in ((BASE, archived_choice), (FIXED, FIXED))}
            baseline = tuple(archived[FIXED][key] for key in phase.EVENTS[:3])
            synth_i = net['inhibitory'][:len(area)]
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          synthetic_inhibitory=synth_i, dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s,
                          conditions=layout[0], groups=layout[1], weights=layout[2])
            matched = {}
            for arm in ARMS:
                result = archived[arm] if arm in archived else engine.simulate(net, controls, *context, arm=arm)
                spikes = burst.simulated_events(result, p, len(area))
                if arm in engine.MODES:
                    memory.feedback.prior.audit_physiology(result, net, p, held, tau, fraction, prep, outward)
                    memory.inward.verify_triggers(spikes, synth_i, hz, result['inward_reduction'])
                    absolute = spikes[0] + onset, spikes[1], spikes[2]
                    serial.audit_shunt(absolute, result, synth_i, onset, finish, hz, latency.SHUNT)
                    pulses = latency.audit_pulses(absolute, result, synth_i, hz, onset, finish, rescue.EARLY)
                    pulses.update(rescue.audit_doublet(absolute, result, synth_i, hz, onset, finish, FIXED))
                    pulses['slow_deliveries'] = audit_slow(absolute, result, synth_i, hz, onset, finish, arm)
                    pulses.update({k: result[k] for k in ('serial_anchors', 'serial_onsets')})
                    matched[arm] = matched_slow(baseline, absolute, pulses['slow_deliveries'], layout[2], area, hz, onset)
                    arrays.update({f'{arm}_graph{graph}_{key}': item for key, item in pulses.items()})
                counts = memory.history_counts(spikes, layout[2], area, hz)
                long = long_counts(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), history_counts=counts.tolist(), long_counts=long.tolist()))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path), matched=matched))
    report = dict(fold=fold, config=config, selected=winner, prior_selected=archived_choice, train=train_scores,
                  real_history_counts=real.tolist(), real_long_counts=long_real.tolist(), outer=rows, graphs=files)
    phase.save_json(checkpoint, report)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    ancestry = (parent, rescue, latency, serial, memory, memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
                memory.inhibitory, memory.postspike, memory.postspike.prior, burst, memory.prior.previous)
    paths = [module.OUT / 'summary.json' for module in ancestry]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected the complete frozen recovery lineage')
    for report in reports:
        for path, digest in report['config']['source_sha256'].items():
            phase.assert_hash(path, digest)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=memory.GUARDS,
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)},
                  sources={str(path): phase.digest(path) for path in paths},
                  wait_s=engine.WAIT_S, width_s=engine.WIDTH_S, peak_pa=engine.PEAK_PA,
                  short_train_tolerance=SHORT_MARGIN, late_train_tolerance=LATE_MARGIN,
                  selection='Use inherited model guards and preserve short-rate and 10–20 ms errors. '
                            'Minimize mean 20–40 ms probability error across four prior interval strata in each area.')
    indices = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(index[case['fold']] for index in indices), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    picked = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
              for record in records]
    overall = {}
    for arm in (*ARMS, 'selected'):
        source = picked if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        counts = np.sum([row['history_counts'] for row in rows], axis=0)
        overall[arm] = dict(memory.postspike.mean_scores(source, arm), history_counts=counts.tolist(),
                            long_counts=np.sum([row['long_counts'] for row in rows], axis=0).tolist(),
                            history_events_per_unit_s=memory.inhibitory.history_rates([row['history'] for row in rows]))
    reference = reports[0]
    for arm, counterpart in ((BASE, 'selected'), (FIXED, FIXED)):
        np.testing.assert_array_equal(overall[arm]['history_counts'], reference['overall'][counterpart]['history_counts'])
    real = np.sum([row['real_history_counts'] for row in records], axis=0)
    np.testing.assert_array_equal(real, reference['real_history_counts'])
    matches = {arm: np.sum([graph['matched'][arm] for row in records for graph in row['graphs']], axis=0).tolist()
               for arm in engine.MODES}
    report = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                  real_history_counts=real.tolist(), real_following_counts=real[:, 1].tolist(),
                  real_history_events_per_unit_s=reference['real_history_events_per_unit_s'],
                  real_long_counts=np.sum([row['real_long_counts'] for row in records], axis=0).tolist(),
                  matched=matches, matched_directions=['control', 'treatment'],
                  preceding_edges_ms=measures.PRECEDING_MS, following_edges_ms=measures.FOLLOWING_MS,
                  scope='Pair 4, four reused trial folds and two simulated graphs per fold. 50 ms complete risk '
                        'for slow timing. Matched episodes use a common spike prefix to the first slow delivery.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
