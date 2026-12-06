"""Evaluate inward pulse timing on frozen broad-shunt networks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_serial_outward_experiment as serial
import mechanistic_recovery_latency_model as engine


memory, phase, timing, burst, design = serial.memory, serial.phase, serial.timing, serial.burst, serial.design
OUT = serial.OUT.with_name('mechanistic_recovery_latency')
BASE, SHUNT = serial.BASE, engine.BASE
ARMS = (BASE, SHUNT, *engine.MODES)
LATE_EDGES_MS = (8, 10, 12.5, 15, 17.5, 20)
SHORT_MARGIN = .015


def late_timing(events, weights, area, hz):
    tick, trial, unit, same = burst.event_order(events)
    gap = np.diff(tick)
    anchors = np.rint(np.array([1, 2, 5]) * hz / 1000).astype(int)
    edges = np.rint(np.array(LATE_EDGES_MS) * hz / 1000).astype(int)
    matrix = np.zeros((2, 2, len(edges) - 1))
    if not len(gap):
        return matrix
    next_gap = np.r_[gap[1:], edges[-1]]
    take = same & np.r_[same[1:], False] & (tick[1:] >= 0) & (tick[1:] + edges[-1] <= round(.5 * hz))
    take &= (gap >= anchors[0]) & (gap < anchors[-1]) & (next_gap >= edges[0]) & (next_gap < edges[-1])
    history = (gap[take] >= anchors[1]).astype(int)
    band = np.searchsorted(edges[1:], next_gap[take], side='right')
    np.add.at(matrix, (area[unit[1:][take]], history, band), weights[trial[1:][take]])
    return matrix


def audit_pulses(events, result, synth_i, hz, onset, finish, arm):
    """Recreate pulse arrivals, nominal dose, and exact fixed-window stops."""
    dt = 1. / hz
    wait, early, width = (round(s * hz) for s in (engine.recovery.DELAY_S, engine.EARLY_DELAY_S, engine.tail.WINDOW_S))
    lo, hi = (round(s * hz) for s in engine.SCOPE_S)
    profile = engine.tail.memory
    normal = engine.recovery.RISE_S, engine.recovery.DECAY_S
    compact = engine.FAST_RISE_S, engine.frontload_decay(dt)
    pulses, retimed, stops = [], [], []
    scheduled = canceled = pending = 0
    for (trial, unit), steps in memory.prior.spike_trains(events).items():
        if synth_i[unit]:
            continue
        trace = 1.
        for k, step in enumerate(steps[1:], 1):
            gap = int(step - steps[k - 1])
            signal = trace * np.exp(-gap * (dt / profile.TRACE_TAU_S))
            trace = 1. + signal
            amp = profile.PEAK_PA * np.clip((signal - profile.FLOOR) / (profile.SATURATION - profile.FLOOR), 0., 1.)
            if step < onset or amp <= 0.:
                continue
            scheduled += 1
            scoped = lo <= gap < hi
            due = int(step) + (early if scoped and arm == 'history_early' else wait)
            if k + 1 < len(steps) and steps[k + 1] <= due:
                canceled += 1
            elif due > finish:
                pending += 1
            else:
                row = due, trial, unit, gap, amp
                pulses.append(row)
                if scoped:
                    retimed.append(row)
                if due + width <= finish:
                    rise, decay = compact if scoped and arm == 'frontload' else normal
                    residual = amp * (np.exp(-width * dt / decay) - np.exp(-width * dt / rise)) / engine.kernel_peak(rise, decay)
                    stops.append((due + width, trial, unit, due, residual))
    out = {}
    for name, rows in (('memory_deliveries', pulses), ('retimed_deliveries', retimed), ('tail_stops', stops)):
        expected = np.asarray(sorted(rows), dtype=float).reshape(-1, 5)
        logged = result[name]
        np.testing.assert_array_equal(logged[:, :4], expected[:, :4], err_msg=name)
        np.testing.assert_allclose(logged[:, 4], expected[:, 4], rtol=1e-10, atol=1e-10, err_msg=name)
        out[name] = logged
    stats = result['inward_reduction']
    if stats['memory'] != dict(scheduled=scheduled, delivered=len(pulses), canceled=canceled, pending=pending) or stats['tail_stops'] != len(stops):
        raise ValueError('Unexpected late pulse accounting')
    return out


def matched_arrivals(baseline, treated, journal, weights, area, hz, onset, arm):
    """Compare the first changed delivery per trial using an exact shared prefix."""
    trial_id = journal[:, 1].astype(int)
    first = np.full(len(weights), np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(first, trial_id, journal[:, 0].astype(int))
    left, right = baseline[0] <= first[baseline[1]], treated[0] <= first[treated[1]]
    for a, b in zip(baseline, treated, strict=True):
        np.testing.assert_array_equal(a[left], b[right], err_msg='Matched history before first changed late pulse')
    delay = round((engine.EARLY_DELAY_S if arm == 'history_early' else engine.recovery.DELAY_S) * hz)
    ends = np.rint(np.array(LATE_EDGES_MS) * hz / 1000).astype(int)
    two = round(.002 * hz)
    common = (journal[:, 0] == first[trial_id]) & (journal[:, 0] - delay + ends[-1] <= onset + round(.5 * hz))
    counts = np.zeros((2, 2, 2, len(ends) + 1))
    trains = tuple(memory.prior.spike_trains(source) for source in (baseline, treated))
    for due, trial, unit, preceding in journal[common, :4].astype(int):
        anchor = due - delay
        for view, records in enumerate(trains):
            stamps = records[trial, unit]
            j = np.searchsorted(stamps, anchor, side='right')
            next_gap = stamps[j] - anchor if j < len(stamps) else ends[-1]
            band = np.searchsorted(ends, next_gap, side='right')
            counts[view, area[unit], int(preceding >= two), band] += weights[trial]
    return counts.tolist()


def run_case(job):
    case, shunt_case, memory_case, *archives, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        report = json.loads(checkpoint.read_text())
        if report['config'] != config:
            raise ValueError('Unexpected late-latency checkpoint configuration')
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
        time_real = late_timing(native, fit['real_weights'], area, timing.TICK_HZ)
        np.testing.assert_array_equal(real, shunt_case['real_history_counts'])
        np.testing.assert_array_equal(time_real[:, :, 1:].sum(axis=-1), real[:, 1:3, 4])
        reference = phase.prior.profile(data['fine_counts5ms'][train],
                                       *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = memory.inhibitory.training_graphs(fit)
        rebind = engine.serial.inward.rebind
        calibrate = rebind(rebind(memory.train_selection, 'engine', engine), 'ARMS', ARMS)
        archived_choice = shunt_case['selected']
        previous = archived_choice if archived_choice != BASE else shunt_case['prior_selected']
        previous = previous if previous != BASE else memory_case['selected']
        previous = previous if previous != BASE else memory_case['prior_selected']
        _, train_scores = calibrate(training_graphs, context, train_layout, reference, native_train,
                                    data['weights'][train], area, previous)
        short_reference = next(row['excess_mae'] for row in train_scores if row['arm'] == SHUNT)
        for row in train_scores:
            row['retains_short_gain'] = row['excess_mae'] <= short_reference + SHORT_MARGIN
        eligible = [row for row in train_scores if row['eligible'] and row['retains_short_gain']]
        winner = min(eligible, key=lambda row: row['late_probability_error'])['arm'] if eligible else BASE
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)

        layout = design(fit, 'sim_')
        score = memory.inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(shunt_case['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += memory.prior.previous.TEST_SEED_OFFSET
            previous_path = serial.OUT / descriptor['raw_path']
            phase.assert_hash(previous_path, descriptor['raw_sha256'])
            with np.load(previous_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Archived comparator belongs to a different graph')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                archived = {label: phase.snapshot(raw, f'{arm}_graph{graph}_') for label, arm in ((BASE, archived_choice), (SHUNT, SHUNT))}
            baseline = tuple(archived[SHUNT][key] for key in phase.EVENTS[:3])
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
                    serial.audit_shunt(absolute, result, synth_i, onset, finish, hz, SHUNT)
                    pulses = audit_pulses(absolute, result, synth_i, hz, onset, finish, arm)
                    pulses.update({k: result[k] for k in ('serial_anchors', 'serial_onsets')})
                    matched[arm] = matched_arrivals(baseline, absolute, pulses['retimed_deliveries'], layout[2], area, hz, onset, arm)
                    arrays.update({f'{arm}_graph{graph}_{key}': item for key, item in pulses.items()})
                counts = memory.history_counts(spikes, layout[2], area, hz)
                bins = late_timing(spikes, layout[2], area, hz)
                np.testing.assert_array_equal(bins[:, :, 1:].sum(axis=-1), counts[:, 1:3, 4])
                rows.append(dict(score(arrays, arm, graph, result), history_counts=counts.tolist(), late_timing_counts=bins.tolist()))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path), matched=matched))
    report = dict(fold=fold, config=config, selected=winner, prior_selected=archived_choice, train=train_scores,
                  real_history_counts=real.tolist(), real_late_timing_counts=time_real.tolist(), outer=rows, graphs=files)
    phase.save_json(checkpoint, report)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    ancestry = (serial, memory, memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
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
                  sources={str(path): phase.digest(path) for path in paths}, early_delay_s=engine.EARLY_DELAY_S,
                  scope_s=engine.SCOPE_S, frontload_fast_rise_s=engine.FAST_RISE_S,
                  frontload_decay_at_100us_s=engine.frontload_decay(.0001), short_train_tolerance=SHORT_MARGIN,
                  selection='Use inherited guards and require the 2–5 ms whole-rate training error within 0.015 '
                            'intervals/unit/s of the unchanged broad shunt. Minimize late probability error among '
                            'eligible candidates, falling back to the previous training choice.')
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
                            late_timing_counts=np.sum([row['late_timing_counts'] for row in rows], axis=0).tolist(),
                            history_events_per_unit_s=memory.inhibitory.history_rates([row['history'] for row in rows]))
    reference = reports[0]
    for arm, counterpart in ((BASE, 'selected'), (SHUNT, SHUNT)):
        np.testing.assert_array_equal(overall[arm]['history_counts'], reference['overall'][counterpart]['history_counts'])
    real = np.sum([row['real_history_counts'] for row in records], axis=0)
    np.testing.assert_array_equal(real, reference['real_history_counts'])
    matches = {arm: np.sum([graph['matched'][arm] for row in records for graph in row['graphs']], axis=0).tolist()
               for arm in engine.MODES}
    report = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                  real_history_counts=real.tolist(), real_following_counts=real[:, 1].tolist(),
                  real_history_events_per_unit_s=reference['real_history_events_per_unit_s'],
                  real_late_timing_counts=np.sum([row['real_late_timing_counts'] for row in records], axis=0).tolist(),
                  late_edges_ms=LATE_EDGES_MS, matched_arrivals=matches, matched_directions=['control', 'treatment'],
                  matched_edges_ms=LATE_EDGES_MS,
                  scope='Pair 4, four reused trial folds and eight simulated graphs. First changed pulses have '
                        'exactly matching preceding spike trajectories. Peak and sampled in-window charge are '
                        'matched per pulse; dynamic changes to later opportunities are part of the intervention.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
