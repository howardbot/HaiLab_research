"""Separate suppression of early doublet continuations from late inward recovery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_recovery_latency_experiment as parent
import mechanistic_doublet_rescue_model as engine


memory, phase, timing, burst, design = parent.memory, parent.phase, parent.timing, parent.burst, parent.design
serial = parent.serial
OUT = parent.OUT.with_name('mechanistic_doublet_rescue')
BASE, EARLY = parent.BASE, engine.BASE
ARMS = (BASE, EARLY, *engine.PROFILES)
DOUBLE_EDGES_MS = (2.5, 4.5, 5, 6.5, 9, 10, 20)
LATE_MARGIN = .005


def doublet_timing(events, weights, area, hz):
    tick, trial, unit, same = burst.event_order(events)
    gaps = np.diff(tick)
    edges = np.rint(np.array(DOUBLE_EDGES_MS) * hz / 1000).astype(int)
    if len(gaps) == 0:
        return np.zeros((2, len(edges) + 1))
    following = np.r_[gaps[1:], edges[-1]]
    following[~np.r_[same[1:], False]] = edges[-1]
    one, two = round(.001 * hz), round(.002 * hz)
    take = same & (gaps >= one) & (gaps < two) & (tick[1:] >= 0) & (tick[1:] + edges[-1] <= round(.5 * hz))
    band = np.searchsorted(edges, following[take], side='right')
    cells = (len(edges) + 1) * area[unit[1:][take]] + band
    return np.bincount(cells, weights=weights[trial[1:][take]], minlength=2 * (len(edges) + 1)).reshape(2, -1)


def audit_doublet(events, result, synth_i, hz, onset, finish, arm):
    first = round(engine.PROFILES[arm][0] * hz) - 1
    one, two = round(.001 * hz), round(.002 * hz)
    observed = {'doublet_anchors': [], 'doublet_onsets': []}
    for (trial, unit), steps in memory.prior.spike_trains(events).items():
        if synth_i[unit]:
            continue
        gaps = np.diff(steps)
        for i in np.flatnonzero((gaps >= one) & (gaps < two) & (steps[1:] >= onset)) + 1:
            step = int(steps[i])
            row = (step, trial, unit, int(gaps[i - 1]))
            observed['doublet_anchors'].append(row)
            if step + first < finish and (i + 1 == len(steps) or steps[i + 1] > step + first):
                observed['doublet_onsets'].append(row)
    for key, rows in observed.items():
        np.testing.assert_array_equal(result[key], np.asarray(sorted(rows), dtype=np.int32).reshape(-1, 4), err_msg=key)
    return {key: result[key] for key in observed}


def matched_openings(control, treated, journal, weights, area, hz, onset, arm):
    """Check the exact observed spike prefix and outcomes after the first new shunt."""
    delay = round(engine.PROFILES[arm][0] * hz) - 1
    first = np.full(len(weights), np.iinfo(np.int32).max, dtype=int)
    trials = journal[:, 1]
    np.minimum.at(first, trials, journal[:, 0])
    left, right = control[0] <= first[control[1]] + delay, treated[0] <= first[treated[1]] + delay
    for a, b in zip(control, treated, strict=True):
        np.testing.assert_array_equal(a[left], b[right], err_msg='Common prefix before the first new doublet shunt')
    edges = np.rint(np.array(DOUBLE_EDGES_MS) * hz / 1000).astype(int)
    trains = [memory.prior.spike_trains(events) for events in (control, treated)]
    counts = np.zeros((2, 2, len(edges) + 1))
    same = (journal[:, 0] == first[trials]) & (journal[:, 0] + edges[-1] <= onset + round(.5 * hz))
    for source, trial, unit, _ in journal[same]:
        for side, records in enumerate(trains):
            steps = records[trial, unit]
            i = np.searchsorted(steps, source, side='right')
            gap = steps[i] - source if i < len(steps) else edges[-1]
            counts[side, area[unit], np.searchsorted(edges, gap, side='right')] += weights[trial]
    return counts.tolist()


def run_case(job):
    case, latency_case, shunt_case, memory_case, *archives, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        report = json.loads(checkpoint.read_text())
        if report['config'] != config:
            raise ValueError('Unexpected doublet-rescue checkpoint configuration')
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
        time_real = parent.late_timing(native, fit['real_weights'], area, timing.TICK_HZ)
        doublet_real = doublet_timing(native, fit['real_weights'], area, timing.TICK_HZ)
        np.testing.assert_array_equal(real, latency_case['real_history_counts'])
        np.testing.assert_array_equal(doublet_real.sum(axis=-1), real[:, 1].sum(axis=-1))
        np.testing.assert_array_equal(time_real[:, :, 1:].sum(axis=-1), real[:, 1:3, 4])
        reference = phase.prior.profile(data['fine_counts5ms'][train],
                                       *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = memory.inhibitory.training_graphs(fit)
        rebind = serial.engine.inward.rebind
        calibrate = rebind(rebind(memory.train_selection, 'engine', engine), 'ARMS', ARMS)
        archived_choice = latency_case['selected']
        previous = archived_choice if archived_choice != BASE else latency_case['prior_selected']
        previous = previous if previous != BASE else shunt_case['prior_selected']
        previous = previous if previous != BASE else memory_case['selected']
        previous = previous if previous != BASE else memory_case['prior_selected']
        _, train_scores = calibrate(training_graphs, context, train_layout, reference, native_train,
                                    data['weights'][train], area, previous)
        early = next(row for row in train_scores if row['arm'] == EARLY)
        for row in train_scores:
            row['retains_late_gain'] = row['late_probability_error'] <= early['late_probability_error'] + LATE_MARGIN
        eligible = [row for row in train_scores if row['eligible'] and row['retains_late_gain']]
        winner = min(eligible, key=lambda row: (np.mean(row['early_probability_error']),
                                               row['late_probability_error']))['arm'] if eligible else BASE
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)

        layout = design(fit, 'sim_')
        score = memory.inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(latency_case['graphs']):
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
                archived = {label: phase.snapshot(raw, f'{arm}_graph{graph}_') for label, arm in ((BASE, archived_choice), (EARLY, EARLY))}
            baseline = tuple(archived[EARLY][key] for key in phase.EVENTS[:3])
            synth_i = net['inhibitory'][:len(area)]
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          synthetic_inhibitory=synth_i, dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s,
                          conditions=layout[0], groups=layout[1], weights=layout[2])
            matched = {}
            for arm in ARMS:
                result = archived[arm] if arm in archived else engine.simulate(net, controls, *context, arm=arm)
                spikes = burst.simulated_events(result, p, len(area))
                if arm in engine.PROFILES:
                    memory.feedback.prior.audit_physiology(result, net, p, held, tau, fraction, prep, outward)
                    memory.inward.verify_triggers(spikes, synth_i, hz, result['inward_reduction'])
                    absolute = spikes[0] + onset, spikes[1], spikes[2]
                    serial.audit_shunt(absolute, result, synth_i, onset, finish, hz, parent.SHUNT)
                    pulses = parent.audit_pulses(absolute, result, synth_i, hz, onset, finish, EARLY)
                    pulses.update(audit_doublet(absolute, result, synth_i, hz, onset, finish, arm))
                    pulses.update({k: result[k] for k in ('serial_anchors', 'serial_onsets')})
                    matched[arm] = matched_openings(baseline, absolute, pulses['doublet_onsets'], layout[2], area, hz, onset, arm)
                    arrays.update({f'{arm}_graph{graph}_{key}': item for key, item in pulses.items()})
                counts = memory.history_counts(spikes, layout[2], area, hz)
                bins = parent.late_timing(spikes, layout[2], area, hz)
                doublet = doublet_timing(spikes, layout[2], area, hz)
                np.testing.assert_array_equal(doublet.sum(axis=-1), counts[:, 1].sum(axis=-1))
                np.testing.assert_array_equal(doublet[:, 6], counts[:, 1, 4])
                np.testing.assert_array_equal(bins[:, :, 1:].sum(axis=-1), counts[:, 1:3, 4])
                rows.append(dict(score(arrays, arm, graph, result), history_counts=counts.tolist(), late_timing_counts=bins.tolist(),
                                 doublet_timing_counts=doublet.tolist()))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path), matched=matched))
    report = dict(fold=fold, config=config, selected=winner, prior_selected=archived_choice, train=train_scores,
                  real_history_counts=real.tolist(), real_late_timing_counts=time_real.tolist(),
                  real_doublet_timing_counts=doublet_real.tolist(), outer=rows, graphs=files)
    phase.save_json(checkpoint, report)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    ancestry = (parent, serial, memory, memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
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
                  profiles={name: list(profile) for name, profile in engine.PROFILES.items()},
                  nominal_integral_ns_ms=24., late_train_tolerance=LATE_MARGIN,
                  selection='Use inherited guards and keep late error within 0.5 percentage point of the earlier '
                            'pulse on training data. Among eligible arms, minimize 2–5 ms probability error '
                            'after a doublet, falling back to the previous training choice.')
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
                            doublet_timing_counts=np.sum([row['doublet_timing_counts'] for row in rows], axis=0).tolist(),
                            history_events_per_unit_s=memory.inhibitory.history_rates([row['history'] for row in rows]))
    reference = reports[0]
    for arm, counterpart in ((BASE, 'selected'), (EARLY, EARLY)):
        np.testing.assert_array_equal(overall[arm]['history_counts'], reference['overall'][counterpart]['history_counts'])
    real = np.sum([row['real_history_counts'] for row in records], axis=0)
    np.testing.assert_array_equal(real, reference['real_history_counts'])
    matches = {arm: np.sum([graph['matched'][arm] for row in records for graph in row['graphs']], axis=0).tolist()
               for arm in engine.PROFILES}
    report = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                  real_history_counts=real.tolist(), real_following_counts=real[:, 1].tolist(),
                  real_history_events_per_unit_s=reference['real_history_events_per_unit_s'],
                  real_late_timing_counts=np.sum([row['real_late_timing_counts'] for row in records], axis=0).tolist(),
                  real_doublet_timing_counts=np.sum([row['real_doublet_timing_counts'] for row in records], axis=0).tolist(),
                  late_edges_ms=parent.LATE_EDGES_MS, matched=matches, matched_directions=['control', 'treatment'],
                  matched_edges_ms=DOUBLE_EDGES_MS,
                  scope='Pair 4, four reused trial folds and two simulated graphs per fold. Interventions share '
                        'the earlier inward pulse, and differ in added outward conductance after fast pairs. '
                        'Matched episodes use the first new conductance onset in each trial.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
