"""Compare graded slow pulse amplitude with and without history-timed kinetics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_slow_recovery_experiment as parent
import mechanistic_adaptive_recovery_model as engine


memory, phase, timing, burst, design = parent.memory, parent.phase, parent.timing, parent.burst, parent.design
serial, latency, rescue, measures = parent.serial, parent.latency, parent.rescue, parent.measures
OUT = parent.OUT.with_name('mechanistic_adaptive_recovery')
BASE, FIXED, BROAD = parent.BASE, engine.BASE, 'broad_slow'
TRAIN_ARMS = (BASE, FIXED, *engine.MODES)
ARMS = (BASE, FIXED, BROAD, *engine.MODES)


def training_probabilities(matrix):
    """Give equal weight to total 20–40 ms probability and its three bins."""
    start, end = (measures.FOLLOWING_MS.index(bound) + 1 for bound in (20, 40))
    total = matrix.sum(axis=-1, keepdims=True)
    values = matrix[..., start:end]
    combined = np.concatenate((np.repeat(values.sum(axis=-1, keepdims=True), 3, axis=-1), values), axis=-1)
    return np.divide(combined, total, out=np.zeros_like(combined), where=total > 0.)


def realized_charge(spikes, journal, weights, area, hz, finish, arm):
    """Reconstruct additional charge actually integrated before a spike or trial end."""
    charge = np.c_[np.zeros(round(.020 * hz)), np.cumsum(engine.waveform_bank(1. / hz, arm), axis=1)] / hz
    trains = memory.prior.spike_trains(spikes)
    result = np.zeros((2, 3))
    width = charge.shape[1] - 1
    for due, trial, unit, _, gap in journal:
        stamps = trains[trial, unit]
        k = np.searchsorted(stamps, due, side='right')
        finish_pulse = stamps[k] if k != len(stamps) else finish
        used = min(width, finish - due, finish_pulse - due)
        result[area[unit]] += weights[trial] * np.array([1, charge[gap, used], charge[gap, width]])
    return result.tolist()


def first_deliveries(journal, n_trials):
    first = np.full(n_trials, np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(first, journal[:, 1], journal[:, 0])
    return journal[journal[:, 0] == first[journal[:, 1]]]


def run_case(job):
    case, slow_case, gain_case, rescue_case, latency_case, shunt_case, memory_case, *archives, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        report = json.loads(checkpoint.read_text())
        if report['config'] != config:
            raise ValueError('Unexpected history-adaptive recovery checkpoint configuration')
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
        long_real = parent.long_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        np.testing.assert_array_equal(real, slow_case['real_history_counts'])
        np.testing.assert_array_equal(long_real, slow_case['real_long_counts'])
        reference = phase.prior.profile(data['fine_counts5ms'][train],
                                       *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = memory.inhibitory.training_graphs(fit)
        archived_choice = slow_case['selected']
        previous = archived_choice
        for earlier_case in (gain_case, rescue_case, latency_case, shunt_case, memory_case):
            if previous != BASE:
                break
            previous = earlier_case['selected']
        if previous == BASE:
            previous = memory_case['prior_selected']
        rebind = serial.engine.inward.rebind
        train_selection = rebind(rebind(parent.calibrate, 'engine', engine), 'ARMS', TRAIN_ARMS)
        train_selection = rebind(train_selection, 'long_fractions', training_probabilities)
        winner, train_scores = train_selection(training_graphs, context, train_layout, reference, native_train,
                                                data['weights'][train], area, previous)
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)

        layout = design(fit, 'sim_')
        score = memory.inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(slow_case['graphs']):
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
                archived = {label: phase.snapshot(raw, f'{arm}_graph{graph}_') for label, arm in ((BASE, archived_choice), (FIXED, FIXED), (BROAD, BROAD))}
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
                    pulses.update(rescue.audit_doublet(absolute, result, synth_i, hz, onset, finish, FIXED))
                    pulses['slow_deliveries'] = parent.audit_slow(absolute, result, synth_i, hz, onset, finish, BROAD)
                    first[arm] = first_deliveries(pulses['slow_deliveries'], len(layout[2]))
                    doses[arm] = realized_charge(absolute, pulses['slow_deliveries'], layout[2], area, hz, finish, arm)
                    pulses.update({k: result[k] for k in ('serial_anchors', 'serial_onsets')})
                    matched[arm] = parent.matched_slow(baseline, absolute, pulses['slow_deliveries'], layout[2], area, hz, onset)
                    arrays.update({f'{arm}_graph{graph}_{key}': item for key, item in pulses.items()})
                counts = memory.history_counts(spikes, layout[2], area, hz)
                long = parent.long_counts(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), history_counts=counts.tolist(), long_counts=long.tolist()))
            a, b = engine.MODES
            np.testing.assert_array_equal(first[a], first[b], err_msg='Common first delivery cohort')
            np.testing.assert_array_equal(matched[a][0], matched[b][0])
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path), matched=matched, doses=doses))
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
    ancestry = (parent, parent.parent, rescue, latency, serial, memory, memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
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
                  wait_s=engine.slow.WAIT_S, width_s=engine.slow.WIDTH_S,
                  peak_floor_pa=engine.PEAK_FLOOR_PA, peak_range_pa=engine.PEAK_RANGE_PA,
                  dose_half_s=engine.DOSE_HALF_S, minimum_rise_s=engine.MIN_RISE_S,
                  fast_history_s=engine.FAST_HISTORY_S,
                  short_train_tolerance=parent.SHORT_MARGIN, late_train_tolerance=parent.LATE_MARGIN,
                  selection='Use inherited short and late guards. Weight whole 20–40 ms probability and '
                            'within-window bin error equally across both areas and four preceding intervals.')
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
    for arm, counterpart in ((BASE, 'selected'), (FIXED, FIXED), (BROAD, BROAD)):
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
                  doses=doses, dose_columns=['weighted_deliveries', 'actual_pc', 'nominal_pc'],
                  preceding_edges_ms=measures.PRECEDING_MS, following_edges_ms=measures.FOLLOWING_MS,
                  scope='Pair 4, four reused trial folds and two simulated graphs per fold. 50 ms complete risk '
                        'for slow timing. The adaptive arms share a first delivery cohort, peak and nominal charge; only timing differs.')
    phase.save_json(OUT / 'summary.json', report)


if __name__ == '__main__':
    main()
