"""Compare persistent, clock-terminated, and spike-terminated inward pulses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_memory_experiment as memory
import mechanistic_doublet_tail_model as engine


phase, timing, burst, design = memory.phase, memory.timing, memory.burst, memory.design
OUT = memory.OUT.with_name('mechanistic_doublet_tail')
BASE = memory.BASE
TRACE = 'spike_trace'
ARMS = (BASE, TRACE, *engine.MODES)
STRICT_KEYS = ('episodes', 'persistent', 'cut', 'both')


def audit_stops(spikes, pulses, result, arm, hz, finish):
    """Recreate stop times and the discarded current from saved spike/pulse events."""
    trains = memory.prior.spike_trains(spikes)
    rows = []
    duration = round(engine.WINDOW_S * hz)
    rise, decay = engine.memory.recovery.RISE_S, engine.memory.recovery.DECAY_S
    peak_time = np.log(decay / rise) / (1. / rise - 1. / decay)
    norm = np.exp(-peak_time / decay) - np.exp(-peak_time / rise)
    empty = np.empty(0, dtype=np.int32)
    for due, trial, unit, _, peak in pulses:
        trial, unit = int(trial), int(unit)
        if arm == 'cut_tail':
            record = trains.get((trial, unit), empty)
            next_index = np.searchsorted(record, due, side='right')
            if next_index == len(record):
                continue
            stop = int(record[next_index])
        else:
            stop = int(due) + duration
        if stop <= finish:
            elapsed = (stop - due) / hz
            residual = peak * (np.exp(-elapsed / decay) - np.exp(-elapsed / rise)) / norm
            rows.append((stop, trial, unit, due, residual))
    expected = np.asarray(sorted(rows), dtype=float).reshape(-1, 5)
    actual = result['tail_stops']
    if result['inward_reduction']['tail_stops'] != len(expected):
        raise ValueError(f'{arm} logged stop count differs from modelled spike history')
    np.testing.assert_array_equal(actual[:, :4], expected[:, :4], err_msg=arm)
    np.testing.assert_allclose(actual[:, 4], expected[:, 4], rtol=1e-10, atol=1e-10, err_msg=arm)
    return actual


def paired_stops(retained, treated, stops, weights, area, hz, onset):
    """Require exact shared spike trajectories through each trial's first stop."""
    times = np.full(len(weights), np.iinfo(np.int32).max, dtype=np.int32)
    trial_ids = stops[:, 1].astype(int)
    np.minimum.at(times, trial_ids, stops[:, 0].astype(int))
    left = retained[0] <= times[retained[1]]
    right = treated[0] <= times[treated[1]]
    for a, b in zip(retained, treated, strict=True):
        np.testing.assert_array_equal(a[left], b[right], err_msg='Shared trajectory through first current removal')
    traces = [memory.prior.spike_trains(spikes) for spikes in (retained, treated)]
    totals = {k: np.zeros(2) for k in STRICT_KEYS}
    low, high, boundary = round(.002 * hz), round(.005 * hz), onset + round(.5 * hz)
    first = (stops[:, 0] == times[trial_ids]) & (stops[:, 0] + high <= boundary)
    for stop, trial, unit, _, _ in stops[first]:
        trial, unit = int(trial), int(unit)
        short = []
        for trains in traces:
            events = trains.get((trial, unit), np.empty(0, dtype=int))
            index = np.searchsorted(events, stop, side='right')
            short.append(index < len(events) and low <= events[index] - stop < high)
        region = area[unit]
        for key, outcome in zip(STRICT_KEYS, (True, *short, all(short)), strict=True):
            totals[key][region] += weights[trial] * outcome
    return {key: count.tolist() for key, count in totals.items()}


def case_context(case, source, archives):
    from_inward, from_feedback, from_quiet, preparation, i_case, e_case, delayed, outward_case, transfer = archives
    setup = phase.load_and_validate(source, case)
    background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
    outward = outward_case['choices']['every_spike']
    held = delayed['selected'][memory.postspike.SOURCE_ARM]
    tau, fraction, prep = (preparation[k] for k in ('inherited_tau_s', 'retimed_fraction', 'selected'))
    if (from_inward['selected'] != 'interruption_and_feedback' or from_inward['inherited_arm'] != from_feedback['selected']
            or from_feedback['inherited_arm'] != from_quiet['selected'] or from_quiet['inherited_arm'] != prep):
        raise ValueError('Unexpected inherited circuit')
    return (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, fraction,
            prep, from_quiet['selected'], from_feedback['selected'])


def run_case(job):
    case, memory_case, *archives, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        record = json.loads(checkpoint.read_text())
        if record['config'] != config:
            raise ValueError('Existing checkpoint has different tail-test inputs')
        for graph in record['graphs']:
            phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
        return record

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = memory.prior.previous.source_fit(case, fit, config)
        context = case_context(case, source, archives)
        setup, _, outward, held, _, _, tau, fraction, prep, _, _ = context
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        onset = round(-p.start_s * hz)
        finish = round((p.end_s - p.start_s) * hz)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        reference = phase.prior.profile(data['fine_counts5ms'][train],
                                        *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = memory.inhibitory.training_graphs(fit)
        rebind = engine.memory.recovery.parent.rebind
        select = rebind(rebind(memory.train_selection, 'engine', engine), 'ARMS', ARMS)
        old_choice = memory_case['selected']
        inherited = memory_case['prior_selected'] if old_choice == BASE else old_choice
        winner, train_scores = select(training_graphs, context, train_layout, reference, native_train,
                                      data['weights'][train], area, inherited)
        real = memory.history_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        np.testing.assert_array_equal(real, memory_case['real_history_counts'])
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)

        layout = design(fit, 'sim_')
        score = memory.inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(memory_case['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += memory.prior.previous.TEST_SEED_OFFSET
            path = memory.OUT / descriptor['raw_path']
            phase.assert_hash(path, descriptor['raw_sha256'])
            with np.load(path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Frozen comparator belongs to a different graph')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                stored = {BASE: phase.snapshot(raw, f'{old_choice}_graph{graph}_'),
                          TRACE: phase.snapshot(raw, f'{TRACE}_graph{graph}_')}
                persistent_pulses = raw[f'{TRACE}_graph{graph}_memory_deliveries']
            if graph == 0 and fold in (0, 2):
                replay = engine.simulate(net, controls, *context, arm=TRACE)
                _, events = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(events[key], stored[TRACE][key], err_msg=key)
                np.testing.assert_array_equal(replay['memory_deliveries'], persistent_pulses)
            synth_i = net['inhibitory'][:len(area)]
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          synthetic_inhibitory=synth_i, dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s,
                          conditions=layout[0], groups=layout[1], weights=layout[2],
                          **{f'{TRACE}_graph{graph}_memory_deliveries': persistent_pulses})
            persistent = tuple(stored[TRACE][key] for key in phase.EVENTS[:3])
            matched = None
            for arm in ARMS:
                result = stored[arm] if arm in stored else engine.simulate(net, controls, *context, arm=arm)
                spikes = burst.simulated_events(result, p, len(area))
                if arm in engine.MODES:
                    memory.feedback.prior.audit_physiology(result, net, p, held, tau, fraction, prep, outward)
                    memory.inward.verify_triggers(spikes, synth_i, hz, result['inward_reduction'])
                    absolute = spikes[0] + onset, spikes[1], spikes[2]
                    pulses = memory.audit_deliveries(absolute, result, ~synth_i, onset, finish, hz, TRACE)
                    stops = audit_stops(absolute, pulses, result, arm, hz, finish)
                    paired = paired_stops(persistent, absolute, stops, layout[2], area, hz, onset)
                    if arm == 'cut_tail':
                        matched = paired
                    arrays[f'{arm}_graph{graph}_memory_deliveries'] = pulses
                    arrays[f'{arm}_graph{graph}_tail_stops'] = stops
                counts = memory.history_counts(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), history_counts=counts.tolist(),
                                 following_counts=counts[:, 1].tolist(), recovery=result.get('inward_reduction')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path), strict_cut=matched))
    record = dict(fold=fold, config=config, selected=winner, prior_selected=old_choice, train=train_scores,
                  real_history_counts=real.tolist(), outer=rows, graphs=files)
    phase.save_json(checkpoint, record)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    ancestry = (memory, memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
                memory.inhibitory, memory.postspike, memory.postspike.prior, burst, memory.prior.previous)
    paths = [module.OUT / 'summary.json' for module in ancestry]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected the complete frozen recovery lineage')
    for report in reports:
        for path, digest in report['config']['source_sha256'].items():
            phase.assert_hash(path, digest)
    inherited = reports[0]
    config = dict(recovery_manifest=manifest, mat_sha256=inherited['config']['mat_sha256'], train_guards=memory.GUARDS,
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)},
                  sources={str(path): phase.digest(path) for path in paths}, fixed_window_s=engine.WINDOW_S,
                  selection=inherited['config']['selection'])
    indexed = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(index[case['fold']] for index in indexed), config) for case in cases]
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
                            history_events_per_unit_s=memory.inhibitory.history_rates([row['history'] for row in rows]))
    for arm, expected in ((BASE, 'selected'), (TRACE, TRACE)):
        np.testing.assert_array_equal(overall[arm]['history_counts'], inherited['overall'][expected]['history_counts'])
    real = np.sum([record['real_history_counts'] for record in records], axis=0)
    np.testing.assert_array_equal(real, inherited['real_history_counts'])
    strict = {key: np.sum([g['strict_cut'][key] for r in records for g in r['graphs']], axis=0).tolist()
              for key in STRICT_KEYS}
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   real_history_counts=real.tolist(), real_following_counts=real[:, 1].tolist(),
                   real_history_events_per_unit_s=inherited['real_history_events_per_unit_s'],
                   following_labels=inherited['following_labels'], interval_edges_s=inherited['interval_edges_s'],
                   strict_cut=dict(area_order=['CIP', 'V3A'], **strict),
                   scope='Pair 4, four retrospective trial folds and two graph seeds per fold. The same-cell arm '
                         'stops the pulse after the first new spike, and the fixed arm stops at a 10 ms duration. '
                         'Matched outcomes use first stops per trial including simultaneous stops, and complete 5 ms risk.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
