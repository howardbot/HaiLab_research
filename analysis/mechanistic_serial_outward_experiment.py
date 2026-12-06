"""Test timed outward conductance against frozen late-recovery networks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_tail_experiment as parent
import mechanistic_serial_outward_model as engine


memory, phase, timing, burst, design = parent.memory, parent.phase, parent.timing, parent.burst, parent.design
OUT = parent.OUT.with_name('mechanistic_serial_outward')
BASE, FIXED = parent.BASE, 'fixed_window'
ARMS = (BASE, FIXED, *engine.MODES)
LATE_MARGIN = .01
SEQUENCE_LABELS = ('no predecessor', '<1', '1–2', '2–5', '5–10', '10–20', '20–50', '≥50')
MATCH_KEYS = ('episodes', 'fixed_short', 'shunt_short', 'fixed_late', 'shunt_late')


def sequence_rates(events, weights, area, hz):
    """Rate of 2–5 ms intervals by the interval immediately before them."""
    tick, trial, unit, same = burst.event_order(events)
    gaps = np.diff(tick)
    preceding = np.full(gaps.shape, -1, dtype=int)
    preceding[1:] = np.where(same[:-1], gaps[:-1], -1)
    edges = np.rint(np.array([0, 1, 2, 5, 10, 20, 50]) * hz / 1000).astype(int)
    hit = same & (tick[:-1] >= 0) & (tick[1:] < round(.5 * hz)) & (gaps >= edges[2]) & (gaps < edges[3])
    previous = np.searchsorted(edges, preceding[hit], side='right')
    cells = len(SEQUENCE_LABELS) * area[unit[1:][hit]] + previous
    counts = np.bincount(cells, weights=weights[trial[1:][hit]], minlength=2 * len(SEQUENCE_LABELS)).reshape(2, -1)
    return counts / (.5 * weights.sum() * np.bincount(area, minlength=2))[:, None]


def audit_shunt(events, result, synth_i, onset, finish, hz, arm):
    first = round(engine.WINDOW_S[0] * hz) - 1
    lo, hi, quiet = (round(boundary * hz) for boundary in (*engine.SERIAL_S, engine.QUIET_S))
    anchors, onsets = [], []
    for (trial, unit), steps in memory.prior.spike_trains(events).items():
        if synth_i[unit]:
            continue
        gaps = np.diff(steps)
        serial = (gaps >= lo) & (gaps < hi)
        eligible = serial | ((arm == 'serial_and_quiet_shunt') & (gaps >= quiet))
        for k in np.flatnonzero(eligible & (steps[1:] >= onset)) + 1:
            source = int(steps[k])
            row = source, trial, unit, int(gaps[k - 1])
            anchors.append(row)
            if source + first < finish and (k + 1 == len(steps) or steps[k + 1] > source + first):
                onsets.append(row)
    for name, rows in (('serial_anchors', anchors), ('serial_onsets', onsets)):
        np.testing.assert_array_equal(result[name], np.asarray(sorted(rows), dtype=np.int32).reshape(-1, 4), err_msg=name)


def matched_opening(control, treated, journal, weights, area, hz, onset):
    """Compare first shunt episodes with identical pre-conductance spike histories."""
    start = round(engine.WINDOW_S[0] * hz) - 1
    trial_id = journal[:, 1]
    first = np.full(len(weights), np.iinfo(np.int32).max, dtype=int)
    np.minimum.at(first, trial_id, journal[:, 0])
    left = control[0] <= first[control[1]] + start
    right = treated[0] <= first[treated[1]] + start
    for a, b in zip(control, treated, strict=True):
        np.testing.assert_array_equal(a[left], b[right], err_msg='Matched trajectory through first shunt onset')
    trains = tuple(memory.prior.spike_trains(events) for events in (control, treated))
    two, five, ten, twenty = (round(ms * hz / 1000) for ms in (2, 5, 10, 20))
    totals = {key: np.zeros(2) for key in MATCH_KEYS}
    for source, trial, unit, _ in journal[(journal[:, 0] == first[trial_id]) & (journal[:, 0] + twenty <= onset + round(.5 * hz))]:
        gaps = []
        for records in trains:
            steps = records[trial, unit]
            j = np.searchsorted(steps, source, side='right')
            gaps.append(steps[j] - source if j < len(steps) else twenty)
        a, b = gaps
        for key, yes in zip(MATCH_KEYS, (True, two <= a < five, two <= b < five, ten <= a < twenty, ten <= b < twenty), strict=True):
            totals[key][area[unit]] += weights[trial] * yes
    return {key: value.tolist() for key, value in totals.items()}


def run_case(job):
    case, tail_case, memory_case, *archives, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        entry = json.loads(checkpoint.read_text())
        if entry['config'] != config:
            raise ValueError('Mismatched short-interval recovery checkpoint')
        for graph in entry['graphs']:
            phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
        return entry

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = memory.prior.previous.source_fit(case, fit, config)
        context = parent.case_context(case, source, archives)
        setup, _, outward, held, _, _, tau, fraction, prep, _, _ = context
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        onset, finish = round(-p.start_s * hz), round((p.end_s - p.start_s) * hz)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        real = memory.history_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        real_sequence = sequence_rates(native, fit['real_weights'], area, timing.TICK_HZ)
        np.testing.assert_array_equal(real, tail_case['real_history_counts'])
        reference = phase.prior.profile(data['fine_counts5ms'][train],
                                       *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = memory.inhibitory.training_graphs(fit)
        rebind = engine.inward.rebind
        calibrate = rebind(rebind(memory.train_selection, 'engine', engine), 'ARMS', ARMS)
        inherited = tail_case['selected']
        replay = inherited if inherited != BASE else memory_case['selected']
        replay = replay if replay != BASE else memory_case['prior_selected']
        _, train_scores = calibrate(training_graphs, context, train_layout, reference, native_train,
                                    data['weights'][train], area, replay)
        late_reference = next(row['late_probability_error'] for row in train_scores if row['arm'] == FIXED)
        for row in train_scores:
            row['comparable_late'] = row['late_probability_error'] <= late_reference + LATE_MARGIN
        eligible = [row for row in train_scores if row['eligible'] and row['comparable_late']]
        winner = min(eligible, key=lambda row: (row['excess_mae'], row['late_probability_error']))['arm'] if eligible else BASE
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)

        layout = design(fit, 'sim_')
        score = memory.inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(tail_case['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += memory.prior.previous.TEST_SEED_OFFSET
            previous_path = parent.OUT / descriptor['raw_path']
            phase.assert_hash(previous_path, descriptor['raw_sha256'])
            with np.load(previous_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Frozen comparator belongs to a different graph')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                archived = {own: phase.snapshot(raw, f'{arm}_graph{graph}_') for own, arm in ((BASE, inherited), (FIXED, FIXED))}
            fixed_spikes = tuple(archived[FIXED][key] for key in phase.EVENTS[:3])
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
                    pulses = memory.audit_deliveries(absolute, result, ~synth_i, onset, finish, hz, 'spike_trace')
                    stops = parent.audit_stops(absolute, pulses, result, FIXED, hz, finish)
                    audit_shunt(absolute, result, synth_i, onset, finish, hz, arm)
                    matched[arm] = matched_opening(fixed_spikes, absolute, result['serial_onsets'], layout[2], area, hz, onset)
                    arrays.update({f'{arm}_graph{graph}_{key}': item for key, item in
                                   dict(serial_anchors=result['serial_anchors'], serial_onsets=result['serial_onsets'],
                                        memory_deliveries=pulses, tail_stops=stops).items()})
                metric = score(arrays, arm, graph, result)
                rates = sequence_rates(spikes, layout[2], area, hz)
                np.testing.assert_allclose(rates.sum(axis=1), np.asarray(metric['history']['events_per_unit_s'])[:, :, 1].sum(axis=1))
                counts = memory.history_counts(spikes, layout[2], area, hz)
                rows.append(dict(metric, history_counts=counts.tolist(), sequence_rates=rates.tolist()))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path), matched=matched))
    report = dict(fold=fold, config=config, selected=winner, prior_selected=inherited, train=train_scores,
                  real_history_counts=real.tolist(), real_sequence_rates=real_sequence.tolist(), outer=rows, graphs=files)
    phase.save_json(checkpoint, report)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    ancestry = (parent, memory, memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
                memory.inhibitory, memory.postspike, memory.postspike.prior, burst, memory.prior.previous)
    paths = [module.OUT / 'summary.json' for module in ancestry]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected the complete frozen short-interval lineage')
    for report in reports:
        for path, digest in report['config']['source_sha256'].items():
            phase.assert_hash(path, digest)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=memory.GUARDS,
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)},
                  sources={str(path): phase.digest(path) for path in paths}, conductance_peak_ns=engine.PEAK_NS,
                  window_s=engine.WINDOW_S, serial_s=engine.SERIAL_S, quiet_s=engine.QUIET_S,
                  late_train_tolerance=LATE_MARGIN,
                  selection='Use inherited guards and require late error within one percentage point of fixed-window '
                            'training reference. Minimize the whole 2–5 ms interval rate error, retaining the old '
                            'training choice when no candidate passes.')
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
                            following_counts=counts[:, 1].tolist(),
                            following_fraction=memory.history_fractions(counts)[:, 1].tolist(),
                            sequence_rates=np.mean([row['sequence_rates'] for row in rows], axis=0).tolist(),
                            history_events_per_unit_s=memory.inhibitory.history_rates([row['history'] for row in rows]))
    reference = reports[0]
    for arm, counterpart in ((BASE, 'selected'), (FIXED, FIXED)):
        np.testing.assert_array_equal(overall[arm]['history_counts'], reference['overall'][counterpart]['history_counts'])
    real = np.sum([row['real_history_counts'] for row in records], axis=0)
    np.testing.assert_array_equal(real, reference['real_history_counts'])
    matches = {arm: {key: np.sum([graph['matched'][arm][key] for row in records for graph in row['graphs']], axis=0).tolist()
                     for key in MATCH_KEYS} for arm in engine.MODES}
    report = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                  real_history_counts=real.tolist(), real_following_counts=real[:, 1].tolist(),
                  real_history_events_per_unit_s=reference['real_history_events_per_unit_s'],
                  real_sequence_rates=np.mean([row['real_sequence_rates'] for row in records], axis=0).tolist(),
                  sequence_labels=SEQUENCE_LABELS, matched_openings=matches,
                  following_labels=reference['following_labels'], interval_edges_s=reference['interval_edges_s'],
                  scope='Pair 4, four reused trial folds and eight simulated graphs. Otherwise identical fixed-window '
                        'late recovery, with a brief same-cell conductance active for END ages 2.5–4.5 ms after eligible spikes.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
