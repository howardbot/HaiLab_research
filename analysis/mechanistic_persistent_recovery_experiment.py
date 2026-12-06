"""Compare decaying recovery states on the frozen 40–50 ms network."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_recovery_tail50_experiment as parent
import mechanistic_persistent_recovery_model as engine


memory, phase, timing, burst, design = parent.memory, parent.phase, parent.timing, parent.burst, parent.design
serial, latency, rescue, measures, slow = parent.serial, parent.latency, parent.rescue, parent.measures, parent.slow
OUT = parent.OUT.with_name('mechanistic_persistent_recovery')
BASE, FIXED = parent.BASE, engine.BASE
ARMS = (BASE, FIXED, *engine.MODES)
HORIZON_EDGES_MS = (20, 40, 50, 60, 80, 100)


def horizon_counts(spikes, weights, area, hz):
    """Count next-spike fates from anchors with a complete 100 ms follow-up."""
    tick, trial, unit, same = burst.event_order(spikes)
    gap = np.diff(tick)
    prior = np.rint(np.asarray(measures.PRECEDING_MS) * hz / 1000.).astype(int)
    edges = np.rint(np.asarray(HORIZON_EDGES_MS) * hz / 1000.).astype(int)
    matrix = np.zeros((2, len(prior) - 1, len(edges) + 1))
    if not len(gap):
        return matrix
    following = np.r_[gap[1:], edges[-1]]
    following[~np.r_[same[1:], False]] = edges[-1]
    take = same & (tick[1:] >= 0) & (tick[1:] <= round(.4 * hz)) & (gap >= prior[0]) & (gap < prior[-1])
    p = np.searchsorted(prior[1:], gap[take], side='right')
    n = np.searchsorted(edges, following[take], side='right')
    np.add.at(matrix, (area[unit[1:][take]], p, n), weights[trial[1:][take]])
    return matrix


def training_probabilities(matrix):
    mass = np.stack((matrix[..., 1], matrix[..., 2], matrix[..., 3:6].sum(axis=-1)), axis=-1)
    denominator = matrix.sum(axis=-1, keepdims=True)
    return np.divide(mass, denominator, out=np.zeros_like(mass), where=denominator > 0.)


def audit_state(events, tail, result, weights, area, hz, finish, arm):
    """Reconstruct state admission and sample the realized current charge."""
    profile, nominal = engine.recovery_profile(1. / hz, arm, finish + 1)
    charge = np.r_[0., np.cumsum(profile)] / hz
    peaks = engine.tail.adaptive.waveform_bank(1. / hz, engine.tail.BASE).max(axis=1)
    trains = memory.prior.spike_trains(events)
    wait = round(engine.tail.TAIL_WIDTH_S * hz)
    rows = []
    doses = np.zeros((2, 3))
    for tail_due, trial, unit, anchor, before in tail:
        due = tail_due + wait
        stamps = trains[trial, unit]
        j = np.searchsorted(stamps, tail_due, side='right')
        next_spike = stamps[j] if j != len(stamps) else finish + 1
        if due > finish or next_spike <= due:
            continue
        rows.append((due, trial, unit, anchor, before))
        duration = min(finish, next_spike) - due
        doses[area[unit]] += weights[trial] * np.array([1., peaks[before] * charge[duration], peaks[before] * nominal])
    ledger = np.asarray(sorted(rows), dtype=np.int32).reshape(-1, 5)
    np.testing.assert_array_equal(result['persistent_deliveries'], ledger)
    return ledger, doses.tolist()


def matched_state(control, treated, ledger, weights, area, hz, onset):
    """Compare outcomes for the first changed state per trial with an identical prefix."""
    opening = np.full(len(weights), np.iinfo(np.int32).max, dtype=int)
    np.minimum.at(opening, ledger[:, 1], ledger[:, 0])
    left, right = control[0] <= opening[control[1]], treated[0] <= opening[treated[1]]
    for a, b in zip(control, treated, strict=True):
        np.testing.assert_array_equal(a[left], b[right], err_msg='Exact spike prefix through the first +50 ms gate')
    edges = np.rint(np.asarray(HORIZON_EDGES_MS) * hz / 1000.).astype(int)
    prior = np.rint(np.asarray(measures.PRECEDING_MS[1:]) * hz / 1000.).astype(int)
    trains = [memory.prior.spike_trains(spikes) for spikes in (control, treated)]
    counts = np.zeros((2, 2, len(prior), len(edges) + 1))
    for due, trial, unit, anchor, before in ledger:
        if due != opening[trial] or anchor > onset + round(.4 * hz):
            continue
        category = np.searchsorted(prior, before, side='right')
        for side, schedules in enumerate(trains):
            spikes = schedules[trial, unit]
            idx = np.searchsorted(spikes, anchor, side='right')
            gap = spikes[idx] - anchor if idx != len(spikes) else edges[-1]
            counts[side, area[unit], category, np.searchsorted(edges, gap, side='right')] += weights[trial]
    return counts.tolist()


def run_case(job):
    case, tail_case, adaptive_case, slow_case, gain_case, rescue_case, latency_case, shunt_case, memory_case, *archives, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        report = json.loads(checkpoint.read_text())
        if report['config'] != config:
            raise ValueError('Unexpected persistent-recovery checkpoint configuration')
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
        horizon_real = horizon_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        np.testing.assert_array_equal(real, tail_case['real_history_counts'])
        np.testing.assert_array_equal(long_real, tail_case['real_long_counts'])
        reference = phase.prior.profile(data['fine_counts5ms'][train],
                                       *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = memory.inhibitory.training_graphs(fit)
        archived_choice = tail_case['selected']
        previous = archived_choice
        for earlier_case in (adaptive_case, slow_case, gain_case, rescue_case, latency_case, shunt_case, memory_case):
            if previous != BASE:
                break
            previous = earlier_case['selected']
        if previous == BASE:
            previous = memory_case['prior_selected']
        rebind = serial.engine.inward.rebind
        train_selection = rebind(rebind(slow.calibrate, 'engine', engine), 'ARMS', ARMS)
        train_selection = rebind(train_selection, 'long_counts', horizon_counts)
        train_selection = rebind(train_selection, 'long_fractions', training_probabilities)
        winner, train_scores = train_selection(training_graphs, context, train_layout, reference, native_train,
                                                data['weights'][train], area, previous)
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
                    raise ValueError('Archived comparator belongs to a different graph')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                archived = {label: phase.snapshot(raw, f'{arm}_graph{graph}_') for label, arm in ((BASE, archived_choice), (FIXED, FIXED))}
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
                    tail, _ = parent.audit_tail(absolute, book, result, layout[2], area, hz, finish, FIXED)
                    opened, doses[arm] = audit_state(absolute, tail, result, layout[2], area, hz, finish, arm)
                    pulses.update(slow_deliveries=book, tail_deliveries=tail, persistent_deliveries=opened,
                                  serial_anchors=result['serial_anchors'], serial_onsets=result['serial_onsets'])
                    first[arm] = parent.parent.first_deliveries(opened, len(layout[2]))
                    matched[arm] = matched_state(baseline, absolute, opened, layout[2], area, hz, onset)
                    arrays.update({f'{arm}_graph{graph}_{key}': item for key, item in pulses.items()})
                counts = memory.history_counts(spikes, layout[2], area, hz)
                long = slow.long_counts(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), history_counts=counts.tolist(),
                                 long_counts=long.tolist(), horizon_counts=horizon_counts(spikes, layout[2], area, hz).tolist()))
            for arm in engine.MODES[1:]:
                np.testing.assert_array_equal(first[engine.MODES[0]], first[arm], err_msg='Common first +50 cohort')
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
    ancestry = (parent, parent.parent, slow, slow.parent, rescue, latency, serial, memory, memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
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
                  rise_s=engine.RISE_S, transient_tau_s=engine.TRANSIENT_TAU_S,
                  persistent_tau_s=engine.PERSISTENT_TAU_S, gain=engine.GAIN,
                  short_train_tolerance=slow.SHORT_MARGIN, late_train_tolerance=slow.LATE_MARGIN,
                  selection='Use inherited short and late guards. Give equal weight to the errors in '
                            '20–40, 40–50, and 50–100 ms after each of four preceding ISIs per area.')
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
    for arm, counterpart in ((BASE, 'selected'), (FIXED, FIXED)):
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
                  horizon_edges_ms=HORIZON_EDGES_MS,
                  doses=doses, dose_columns=['weighted_state_deliveries', 'actual_pc', 'nominal_pc'],
                  preceding_edges_ms=measures.PRECEDING_MS, following_edges_ms=measures.FOLLOWING_MS,
                  scope='Pair 4, four reused trial splits and two graph seeds per split. Complete 100 ms '
                        'risk for primary outcomes. Independent arms share first state admission through +50 ms. '
                        'Transient and persistent states share peak, and the third arm matches transient nominal charge.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
