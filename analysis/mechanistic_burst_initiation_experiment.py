"""Test whether brief first-spike afterdepolarizations restore missing short gaps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_burst_initiation_model as engine
import mechanistic_crossarea_timing as clock
import mechanistic_postreturn_transfer_experiment as transfer


post, phase, memory, timing = transfer.post, transfer.phase, transfer.memory, transfer.timing
OUT = transfer.OUT.with_name('mechanistic_burst_initiation')
BASE = transfer.STATE
ARMS = (BASE, *engine.ARMS)
PREDECESSOR_MS = (2, 5, 8)


def spike_metrics(events, weights, area, hz):
    """Measure 2–5 ms occurrence and complete-follow-up entry/recurrence probabilities."""
    steps, trials, units, same = post.burst.event_order(events)
    gaps = np.diff(steps)
    previous = np.full(len(steps), -1, dtype=int)
    previous[1:] = np.where(same, gaps, -1)
    two, five, eight = np.rint(np.asarray(PREDECESSOR_MS) * hz / 1000.).astype(int)
    stop = round(.5 * hz)
    take = same & (steps[:-1] >= 0) & (steps[1:] < stop)
    short = take & (gaps >= two) & (gaps < five)
    occurrences = np.bincount(area[units[:-1][short]], weights=weights[trials[:-1][short]], minlength=2)
    inside = (steps >= 0) & (steps < stop)
    spike_count = np.bincount(area[units[inside]], weights=weights[trials[inside]], minlength=2)
    exposure = .5 * weights.sum() * np.bincount(area, minlength=2)
    complete = (steps >= 0) & (steps <= stop - five)
    next_short = np.zeros(len(steps), dtype=bool)
    next_short[:-1] = same & (gaps >= two) & (gaps < five)
    cohorts = [complete & (previous >= eight), complete & (previous >= two) & (previous < five)]
    counts = np.zeros((2, 2, 2))
    for i, cohort in enumerate(cohorts):
        for j, mask in enumerate((cohort, cohort & next_short)):
            counts[:, i, j] = np.bincount(area[units[mask]], weights=weights[trials[mask]], minlength=2)
    horizon = post.parent.horizon_counts(events, weights, area, hz)
    return dict(short_rate=(occurrences / exposure).tolist(), spike_rate=(spike_count / exposure).tolist(),
                opportunities_hits=counts.tolist(), horizon_counts=horizon.tolist())


def audit_anchors(result, observed, inhibitory, hz, onset, finish):
    """Rebuild each scheduled event using only emitted spikes and fixed history rules."""
    by_unit = memory.prior.spike_trains(observed)
    lockout, quiet = (round(time * hz) for time in (engine.OUTWARD_S[1], engine.QUIET_S))
    anchors = []
    for (trial, unit), spikes in by_unit.items():
        if inhibitory[unit]:
            continue
        emitted = spikes + onset
        last = -lockout
        for spike, previous in zip(emitted, np.r_[0, emitted[:-1]], strict=True):
            if (onset <= spike <= finish - lockout and spike - last >= lockout
                    and (previous == 0 or spike - previous >= quiet)):
                anchors.append((spike, trial, unit, previous))
                last = spike
    expected = np.asarray(sorted(anchors), dtype=np.int32).reshape(-1, 4)
    actual = result['packet_anchors']
    # The inherited current initializes its last-spike clock before step zero.
    # Treat that sentinel as a missing predecessor in the spike-only audit.
    np.testing.assert_array_equal(actual[:, :3], expected[:, :3])
    np.testing.assert_array_equal(np.maximum(actual[:, 3], 0), expected[:, 3])
    return actual


def first_following(event_sets, journal, layout, area, hz, onset):
    """Use common first admissions, with an identical history before any injected current."""
    weights = layout[2]
    first = np.full(len(weights), np.iinfo(np.int32).max, dtype=int)
    np.minimum.at(first, journal[:, 1], journal[:, 0] - onset)
    delay, two, five = np.rint(np.array([engine.BEGIN_S, .002, .005]) * hz).astype(int)
    prefix = [tuple(column[events[0] <= first[events[1]] + delay] for column in events) for events in event_sets]
    for events in prefix[1:]:
        for actual, expected in zip(events, prefix[0], strict=True):
            np.testing.assert_array_equal(actual, expected, err_msg='The first packet must have a common pre-injection trajectory')
    counts = np.zeros((len(event_sets), 2, 2))
    for side, events in enumerate(event_sets):
        trains = memory.prior.spike_trains(events)
        for anchor, trial, unit, _ in journal:
            start = anchor - onset
            if start != first[trial]:
                continue
            spikes = trains[trial, unit]
            j = np.searchsorted(spikes, start, side='right')
            gap = spikes[j] - start if j < len(spikes) else five
            counts[side, area[unit]] += weights[trial] * np.array([1., two <= gap < five])
    np.testing.assert_array_equal(counts[..., 0], np.broadcast_to(counts[0, :, 0], counts.shape[:2]))
    return counts.tolist()


def run_case(job):
    case, ancestry, prior, config = job
    pair, fold = case['pair'], case['fold']
    tag = f'{pair.replace("/", "_")}_fold{fold}'
    checkpoint = OUT / f'{tag}.json'
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved['config'] != config:
            raise ValueError(f'Incompatible checkpoint {checkpoint}')
        for graph in saved['graphs']:
            phase.assert_hash(graph['raw_path'], graph['raw_sha256'])
        return saved
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        memory.prior.previous.source_fit(case, fit, config)
        context = post.serial.parent.case_context(case, source, ancestry)
        p, area = context[0][0], fit['area']
        hz = round(1. / p.dt_s)
        onset, finish = round(-p.start_s * hz), round((p.end_s - p.start_s) * hz)
        for arm in engine.ARMS:
            wave = engine.waveform(p.dt_s, arm)
            charge = p.dt_s * np.array([wave.clip(0).sum(), -wave.clip(max=0).sum()])
            np.testing.assert_allclose(charge, engine.CHARGE_PC, rtol=1e-12)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in pair.split('/')]
        native = timing.trial_events(sessions, fit['test_rows'])
        real_design = post.design(fit, 'real_')
        layout = post.design(fit, 'sim_')
        native_scores = spike_metrics(native, real_design[2], area, timing.TICK_HZ)
        native_measures = clock.population_measures_from_events(native[0] / timing.TICK_HZ, *native[1:], len(real_design[0]), area)
        reference = clock.prepare_reference(native_measures, *real_design, taus_s=(.005,), required_conditions=np.arange(96))
        rows, graphs = [], []
        for item in prior['graphs']:
            graph = item['graph']
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Frozen seed mismatch')
            controls['seed'] += memory.prior.previous.TEST_SEED_OFFSET
            phase.assert_hash(item['raw_path'], item['raw_sha256'])
            with np.load(item['raw_path'], allow_pickle=False) as raw:
                if (str(raw['pair']), int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (pair, fold, graph, controls['seed']):
                    raise ValueError('Frozen equal-charge baseline identity mismatch')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                baseline = phase.snapshot(raw, f'{BASE}_graph{graph}_')
            inhibitory = net['inhibitory'][:len(area)]
            arrays = dict(pair=pair, fold=fold, graph=graph, seed=controls['seed'], area=area, inhibitory=inhibitory,
                          dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s, conditions=layout[0], groups=layout[1], weights=layout[2])
            traces, journals = [], []
            for arm in ARMS:
                result = baseline if arm == BASE else engine.simulate(net, controls, *context, arm=arm)
                events = post.burst.simulated_events(result, p, len(area))
                traces.append(events)
                measures = clock.population_measures_from_events(events[0] / hz, *events[1:], len(layout[0]), area)
                population = clock.score_mean_embedding(reference, measures, *layout)['summary_rows']
                rows.append(dict(arm=arm, graph=graph, **spike_metrics(events, layout[2], area, hz), population=population))
                if arm != BASE:
                    journals.append(audit_anchors(result, events, inhibitory, hz, onset, finish))
                    arrays[f'{arm}_anchors'] = journals[-1]
                arrays.update({f'{arm}_{key}': value for key, value in zip(phase.EVENTS[:3], (events[0] + onset, *events[1:]), strict=True)})
            matched = first_following(traces, journals[0], layout, area, hz, onset)
            np.testing.assert_array_equal(matched, first_following(traces, journals[1], layout, area, hz, onset))
            path = (OUT / 'raw' / f'{tag}_graph{graph}.npz').resolve()
            phase.atomic_savez(path, arrays)
            graphs.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(path), matched=matched))
            print(f'Audited {pair} fold {fold} graph {graph}', flush=True)
    report = dict(pair=pair, fold=fold, config=config, recorded=native_scores, arms=rows, graphs=graphs)
    phase.save_json(checkpoint, report)
    return report


def aggregate(rows):
    return {key: (np.mean if key.endswith('rate') else np.sum)([row[key] for row in rows], axis=0).tolist()
            for key in ('short_rate', 'spike_rate', 'opportunities_hits', 'horizon_counts')}


def group_summary(records):
    scores = dict(recorded=aggregate([row['recorded'] for row in records]))
    for arm in ARMS:
        rows = [row for record in records for row in record['arms'] if row['arm'] == arm]
        scores[arm] = aggregate(rows)
        population = [[row['population'][i] for row in rows] for i in range(2)]
        scores[arm]['population_5ms'] = {part[0]['area']: {key: float(np.mean([row[key] for row in part]))
                                           for key in ('real_sim_d2', 'real_repeat_d2', 'signed_mean_discrepancy')}
                                          for part in population}
    scores['first_matched'] = np.sum([item['matched'] for record in records for item in record['graphs']], axis=0).tolist()
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    previous = transfer.OUT / 'summary.json'
    prior = json.loads(previous.read_text())
    if prior['status'] != 'complete' or prior['config']['recovery_manifest'] != manifest:
        raise ValueError('Expected the verified transfer reference')
    phase.assert_hash(previous, json.loads((transfer.OUT / 'condition_stability.json').read_text())['summary_sha256'])
    modules = (memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
               memory.inhibitory, memory.postspike, memory.postspike.prior, post.burst, memory.prior.previous)
    archive = []
    for module in modules:
        path = str((module.OUT / 'summary.json').resolve())
        phase.assert_hash(path, prior['config']['sources'][path])
        archive.append({row['fold']: row for row in json.loads(Path(path).read_text())['records']
                        if row.get('pair', transfer.DONOR) == transfer.DONOR})
    by_case = {(row['pair'], row['fold']): row for row in prior['records']}
    config = dict(arms=list(ARMS), recovery_manifest=manifest, mat_sha256=prior['config']['mat_sha256'],
                  baseline_sha256=phase.digest(previous), quiet_s=engine.QUIET_S, inward_begin_s=engine.BEGIN_S,
                  inward_end_s=engine.INWARD_END, outward_s=list(engine.OUTWARD_S), charge_pc=engine.CHARGE_PC,
                  source_sha256={str(Path(name).resolve()): phase.digest(name) for name in (__file__, engine.__file__, clock.__file__)})
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(case, [entry[case['fold']] for entry in archive], by_case[case['pair'], case['fold']], config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    pairs = {pair: group_summary([row for row in records if row['pair'] == pair]) for pair in sorted(prior['pairs'])}
    for pair, results in pairs.items():
        np.testing.assert_allclose(results[BASE]['short_rate'], prior['pairs'][pair]['arms'][BASE]['short_rate'])
        np.testing.assert_allclose(results['recorded']['short_rate'], prior['pairs'][pair]['recorded']['short_rate'])
    phase.save_json(OUT / 'summary.json', dict(status='complete', config=config, records=records, pairs=pairs))


if __name__ == '__main__':
    main()
