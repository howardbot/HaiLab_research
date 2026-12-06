"""Test whether outward feedback after a late return constrains short intervals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_persistent_recovery_experiment as parent
import mechanistic_postreturn_recovery_model as engine


memory, phase, timing, burst, design = parent.memory, parent.phase, parent.timing, parent.burst, parent.design
serial, latency, rescue, measures, slow = parent.serial, parent.latency, parent.rescue, parent.measures, parent.slow
OUT = parent.OUT.with_name('mechanistic_postreturn_recovery')
BASE, FIXED, OLD = parent.BASE, engine.BASE, parent.FIXED
TRAIN_ARMS = (BASE, FIXED, *engine.MODES)
ARMS = (BASE, FIXED, OLD, *engine.MODES)
SLOW_MARGIN = .010
FOLLOW_EDGES_MS = (2, 5, 10, 20)


def audit_outward(events, persistent, result, synth_i, hz, finish, arm):
    """Rebuild which actual spikes terminated the active state and their successors."""
    units = memory.prior.spike_trains(events)
    sources = set()
    for due, trial, unit, _, _ in persistent:
        stamps = units[trial, unit]
        i = np.searchsorted(stamps, due, side='right')
        if i < len(stamps) and stamps[i] > due + 1:
            sources.add((trial, unit, int(stamps[i])))
    start = round(engine.WINDOW_S[0] * hz) - 1
    limit, one = (round(v * hz) for v in (engine.CHAIN_S, .001))
    anchors, onsets = [], []
    for (trial, unit), stamps in units.items():
        if synth_i[unit]:
            continue
        root = 0
        for i, spike in enumerate(stamps):
            if (trial, unit, spike) in sources:
                root, kind = int(spike), 1
            elif arm == 'chain_shunt' and root > 0 and spike - root < limit and spike - stamps[i - 1] >= one:
                kind = 2
            else:
                continue
            row = int(spike), trial, unit, root, kind
            anchors.append(row)
            if spike + start < finish and (i + 1 == len(stamps) or stamps[i + 1] > spike + start):
                onsets.append(row)
    for key, rows in (('postreturn_anchors', anchors), ('postreturn_onsets', onsets)):
        np.testing.assert_array_equal(result[key], np.asarray(sorted(rows), dtype=np.int32).reshape(-1, 5), err_msg=key)
    return {key: result[key] for key in ('postreturn_anchors', 'postreturn_onsets')}


def matched_return(control, treated, ledger, weights, area, hz, onset):
    """Compare short continuations after the first actual state-terminating spike."""
    delay = round(engine.WINDOW_S[0] * hz) - 1
    trial_id = ledger[:, 1]
    first = np.full(len(weights), np.iinfo(np.int32).max, dtype=int)
    np.minimum.at(first, trial_id, ledger[:, 0])
    left = control[0] <= first[control[1]] + delay
    right = treated[0] <= first[treated[1]] + delay
    for a, b in zip(control, treated, strict=True):
        np.testing.assert_array_equal(a[left], b[right], err_msg='Matched prefix through the earliest planned direct shunt')
    edges = np.rint(np.asarray(FOLLOW_EDGES_MS) * hz / 1000.).astype(int)
    complete = (ledger[:, 0] == first[trial_id]) & (ledger[:, 0] + edges[-1] <= onset + round(.5 * hz))
    traces = tuple(memory.prior.spike_trains(events) for events in (control, treated))
    counts = np.zeros((2, 2, len(edges) + 1))
    for source, trial, unit, _, _ in ledger[complete]:
        for side, trains in enumerate(traces):
            stamps = trains[trial, unit]
            i = np.searchsorted(stamps, source, side='right')
            gap = stamps[i] - source if i < len(stamps) else edges[-1]
            counts[side, area[unit], np.searchsorted(edges, gap, side='right')] += weights[trial]
    return counts.tolist()


def run_case(job):
    case, persistent_case, tail_case, adaptive_case, slow_case, gain_case, rescue_case, latency_case, shunt_case, memory_case, *archives, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        report = json.loads(checkpoint.read_text())
        if report['config'] != config:
            raise ValueError('Unexpected post-return-recovery checkpoint configuration')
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
        long_real = slow.long_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        horizon_real = parent.horizon_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        np.testing.assert_array_equal(real, persistent_case['real_history_counts'])
        np.testing.assert_array_equal(long_real, persistent_case['real_long_counts'])
        reference = phase.prior.profile(data['fine_counts5ms'][train],
                                       *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = memory.inhibitory.training_graphs(fit)
        archived_choice = persistent_case['selected']
        previous = archived_choice
        for earlier_case in (tail_case, adaptive_case, slow_case, gain_case, rescue_case, latency_case, shunt_case, memory_case):
            if previous != BASE:
                break
            previous = earlier_case['selected']
        if previous == BASE:
            previous = memory_case['prior_selected']
        rebind = serial.engine.inward.rebind
        train_selection = rebind(rebind(slow.calibrate, 'engine', engine), 'ARMS', TRAIN_ARMS)
        train_selection = rebind(train_selection, 'long_counts', parent.horizon_counts)
        train_selection = rebind(train_selection, 'long_fractions', parent.training_probabilities)
        _, train_scores = train_selection(training_graphs, context, train_layout, reference, native_train,
                                          data['weights'][train], area, previous)
        for entry in train_scores:
            entry['preserves_slow_error'] = entry['slow_error'] <= train_scores[1]['slow_error'] + SLOW_MARGIN
        accepted = [entry for entry in train_scores if entry['eligible'] and entry['preserves_slow_error']]
        winner = min(accepted, key=lambda entry: (entry['excess_mae'], entry['slow_error']))['arm'] if accepted else BASE
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)

        layout = design(fit, 'sim_')
        score = memory.inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(persistent_case['graphs']):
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
                archived = {label: phase.snapshot(raw, f'{arm}_graph{graph}_') for label, arm in ((BASE, archived_choice), (FIXED, FIXED), (OLD, OLD))}
            baseline = tuple(archived[FIXED][key] for key in phase.EVENTS[:3])
            synth_i = net['inhibitory'][:len(area)]
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          synthetic_inhibitory=synth_i, dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s,
                          conditions=layout[0], groups=layout[1], weights=layout[2])
            matched, first, doses = {}, {}, {}
            for arm in ARMS:
                result = archived[arm] if arm in archived else engine.simulate(net, controls, *context, arm=arm)
                spikes = burst.simulated_events(result, p, len(area))
                if arm in engine.MODES:
                    memory.feedback.prior.audit_physiology(result, net, p, held, tau, fraction, prep, outward)
                    memory.inward.verify_triggers(spikes, synth_i, hz, result['inward_reduction'])
                    absolute = spikes[0] + onset, spikes[1], spikes[2]
                    serial.audit_shunt(absolute, result, synth_i, onset, finish, hz, latency.SHUNT)
                    pulses = latency.audit_pulses(absolute, result, synth_i, hz, onset, finish, rescue.EARLY)
                    pulses.update(rescue.audit_doublet(absolute, result, synth_i, hz, onset, finish, 'extended_shunt'))
                    book = slow.audit_slow(absolute, result, synth_i, hz, onset, finish, 'broad_slow')
                    tail, _ = parent.parent.audit_tail(absolute, book, result, layout[2], area, hz, finish, OLD)
                    opened, doses[arm] = parent.audit_state(absolute, tail, result, layout[2], area, hz, finish, FIXED)
                    pulses.update(audit_outward(absolute, opened, result, synth_i, hz, finish, arm))
                    pulses.update(slow_deliveries=book, tail_deliveries=tail, persistent_deliveries=opened,
                                  serial_anchors=result['serial_anchors'], serial_onsets=result['serial_onsets'])
                    anchors = pulses['postreturn_anchors']
                    direct = anchors[anchors[:, 4] == 1]
                    first[arm] = parent.parent.parent.first_deliveries(direct, len(layout[2]))
                    matched[arm] = matched_return(baseline, absolute, direct, layout[2], area, hz, onset)
                    arrays.update({f'{arm}_graph{graph}_{key}': item for key, item in pulses.items()})
                counts = memory.history_counts(spikes, layout[2], area, hz)
                long = slow.long_counts(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), history_counts=counts.tolist(),
                                 long_counts=long.tolist(), horizon_counts=parent.horizon_counts(spikes, layout[2], area, hz).tolist()))
            for arm in engine.MODES[1:]:
                np.testing.assert_array_equal(first[engine.MODES[0]], first[arm], err_msg='Common first state-terminating spike')
                np.testing.assert_array_equal(matched[engine.MODES[0]][0], matched[arm][0])
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path), matched=matched, doses=doses))
    report = dict(fold=fold, config=config, selected=winner, prior_selected=archived_choice, train=train_scores,
                  real_history_counts=real.tolist(), real_long_counts=long_real.tolist(),
                  real_horizon_counts=horizon_real.tolist(), outer=rows, graphs=files)
    phase.save_json(checkpoint, report)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    ancestry = (parent, parent.parent, parent.parent.parent, slow, slow.parent, rescue, latency, serial, memory, memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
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
                  window_s=engine.WINDOW_S, rise_s=engine.RISE_S, chain_s=engine.CHAIN_S, peak_ns=engine.PEAK_NS,
                  short_train_tolerance=slow.SHORT_MARGIN, late_train_tolerance=slow.LATE_MARGIN,
                  slow_margin=SLOW_MARGIN,
                  selection='Use inherited rate, timing and 10–20 ms guards. Keep the slow-window '
                            'error within one percentage point of the equal-charge comparator. '
                            'Minimize the whole 2–5 ms interval rate error among eligible arms.')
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
                            horizon_counts=np.sum([row['horizon_counts'] for row in rows], axis=0).tolist(),
                            history_events_per_unit_s=memory.inhibitory.history_rates([row['history'] for row in rows]))
    reference = reports[0]
    for arm, counterpart in ((BASE, 'selected'), (FIXED, FIXED), (OLD, OLD)):
        np.testing.assert_array_equal(overall[arm]['history_counts'], reference['overall'][counterpart]['history_counts'])
        np.testing.assert_array_equal(overall[arm]['long_counts'], reference['overall'][counterpart]['long_counts'])
    real = np.sum([row['real_history_counts'] for row in records], axis=0)
    np.testing.assert_array_equal(real, reference['real_history_counts'])
    matches = {arm: np.sum([graph['matched'][arm] for row in records for graph in row['graphs']], axis=0).tolist()
               for arm in engine.MODES}
    doses = {arm: np.sum([graph['doses'][arm] for row in records for graph in row['graphs']], axis=0).tolist()
             for arm in engine.MODES}
    report = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                  real_history_counts=real.tolist(), real_following_counts=real[:, 1].tolist(),
                  real_history_events_per_unit_s=reference['real_history_events_per_unit_s'],
                  real_long_counts=np.sum([row['real_long_counts'] for row in records], axis=0).tolist(),
                  matched=matches, matched_directions=['control', 'treatment'],
                  real_horizon_counts=np.sum([row['real_horizon_counts'] for row in records], axis=0).tolist(),
                  horizon_edges_ms=parent.HORIZON_EDGES_MS, matched_edges_ms=FOLLOW_EDGES_MS,
                  doses=doses, dose_columns=['weighted_state_deliveries', 'actual_pc', 'nominal_pc'],
                  preceding_edges_ms=measures.PRECEDING_MS, following_edges_ms=measures.FOLLOWING_MS,
                  scope='Pair 4, four reused trial splits and two graph seeds per split. Both variants '
                        'retain the equal-charge inward state. The latter suppresses fast serial follow-ups '
                        'within 20 ms of the actual spike that terminated that state.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
