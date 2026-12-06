"""Transfer three fixed late-recovery variants from recording pair 4 to the other pairs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_postreturn_recovery_experiment as post


phase, memory, timing = post.phase, post.memory, post.timing
OUT = post.OUT.with_name('mechanistic_postreturn_transfer')
DONOR = post.burst.PAIR
TAIL, STATE, CHAIN = post.OLD, post.FIXED, 'chain_shunt'
ARMS = TAIL, STATE, CHAIN


def short_rate(history_rates):
    """Intervals in [2, 5) ms per recorded unit per post-onset second."""
    return np.asarray(history_rates)[:, :, 1].sum(axis=1).tolist()


def recorded_reference(native, weights, area):
    history = memory.inhibitory.history.history_profile(native, weights, area, timing.TICK_HZ)
    horizon = post.parent.horizon_counts(native, weights, area, timing.TICK_HZ)
    return dict(short_rate=short_rate(history['events_per_unit_s']), horizon_counts=horizon.tolist())


def audited_chain(result, spikes, net, area, layout, context, hz, onset, finish):
    (p, *_), _, outward, held, _, _, tau, fraction, prep, _, _ = context
    inhibitory = net['inhibitory'][:len(area)]
    memory.feedback.prior.audit_physiology(result, net, p, held, tau, fraction, prep, outward)
    memory.inward.verify_triggers(spikes, inhibitory, hz, result['inward_reduction'])
    absolute = spikes[0] + onset, spikes[1], spikes[2]
    post.serial.audit_shunt(absolute, result, inhibitory, onset, finish, hz, post.latency.SHUNT)
    post.latency.audit_pulses(absolute, result, inhibitory, hz, onset, finish, post.rescue.EARLY)
    post.rescue.audit_doublet(absolute, result, inhibitory, hz, onset, finish, 'extended_shunt')
    slow = post.slow.audit_slow(absolute, result, inhibitory, hz, onset, finish, 'broad_slow')
    tail, _ = post.parent.parent.audit_tail(absolute, slow, result, layout[2], area, hz, finish, TAIL)
    state, _ = post.parent.audit_state(absolute, tail, result, layout[2], area, hz, finish, STATE)
    books = post.audit_outward(absolute, state, result, inhibitory, hz, finish, CHAIN)
    return dict(books, persistent_deliveries=state)


def run_case(job):
    case, context_records, config = job
    pair, fold = case['pair'], case['fold']
    tag = pair.replace('/', '_') + f'_fold{fold}'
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
        context = post.serial.parent.case_context(case, source, context_records)
        p, area = context[0][0], fit['area']
        hz = round(1. / p.dt_s)
        onset, finish = round(-p.start_s * hz), round((p.end_s - p.start_s) * hz)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in pair.split('/')]
        native = timing.trial_events(sessions, fit['test_rows'])
        recorded = recorded_reference(native, fit['real_weights'], area)
        layout = post.design(fit, 'sim_')
        score = memory.inhibitory.score_holdout(fit, p, area, native, layout)
        rows, graphs = [], []
        for graph, (expected_graph_seed, expected_seed) in enumerate(zip(fit['test_graph_seeds'], fit['test_seeds'], strict=True)):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (expected_graph_seed, expected_seed):
                raise ValueError('Archived graph or simulation seed mismatch')
            np.testing.assert_array_equal(net['observed_area'], area)
            controls['seed'] += memory.prior.previous.TEST_SEED_OFFSET
            arrays = dict(pair=pair, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          synthetic_inhibitory=net['inhibitory'][:len(area)], dt_s=p.dt_s,
                          start_s=p.start_s, end_s=p.end_s, conditions=layout[0], groups=layout[1], weights=layout[2])
            for arm in ARMS:
                result = post.engine.simulate(net, controls, *context, arm=arm)
                spikes = post.burst.simulated_events(result, p, len(area))
                rows.append(dict(score(arrays, arm, graph, result),
                                 horizon_counts=post.parent.horizon_counts(spikes, layout[2], area, hz).tolist()))
                if arm == CHAIN:
                    books = audited_chain(result, spikes, net, area, layout, context, hz, onset, finish)
                    arrays.update({f'{CHAIN}_graph{graph}_{key}': value for key, value in books.items()})
                    anchors = books['postreturn_anchors']
                    matched = post.matched_return(baseline, (spikes[0] + onset, spikes[1], spikes[2]),
                                                  anchors[anchors[:, 4] == 1], layout[2], area, hz, onset)
                if arm == STATE:
                    baseline = (spikes[0] + onset, spikes[1], spikes[2])
            path = (OUT / 'raw' / f'{tag}_graph{graph}.npz').resolve()
            phase.atomic_savez(path, arrays)
            graphs.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(path), matched=matched))
            print(json.dumps(dict(pair=pair, fold=fold, graph=graph, stage='audited')), flush=True)
    record = dict(pair=pair, fold=fold, recorded=recorded, n_units=np.bincount(area, minlength=2).tolist(),
                  graphs=graphs, outer=rows, config=config)
    phase.save_json(checkpoint, record)
    return record


def archived_cases(reference, cases):
    """Use the previous development result as a positive control on the same protocol."""
    records = []
    for entry in reference['records']:
        case = cases[entry['fold']]
        with np.load(case['parent_fit_path'], allow_pickle=False) as fit:
            area = fit['area']
            sessions = [timing.native_trial_spikes(timing.load(name)) for name in DONOR.split('/')]
            native = timing.trial_events(sessions, fit['test_rows'])
            recorded = recorded_reference(native, fit['real_weights'], area)
        np.testing.assert_array_equal(recorded['horizon_counts'], entry['real_horizon_counts'])
        graphs = []
        for item in entry['graphs']:
            path = (post.OUT / item['raw_path']).resolve()
            phase.assert_hash(path, item['raw_sha256'])
            graphs.append(dict(graph=item['graph'], raw_path=str(path), raw_sha256=item['raw_sha256'], matched=item['matched'][CHAIN]))
        rows = [row for row in entry['outer'] if row['arm'] in ARMS]
        records.append(dict(pair=DONOR, fold=entry['fold'], n_units=np.bincount(area, minlength=2).tolist(),
                            recorded=recorded, graphs=graphs, outer=rows))
    return records


def aggregate(records):
    pair = records[0]['pair']
    n_units = records[0]['n_units']
    if (sorted(row['fold'] for row in records) != list(range(4))
            or any(row['pair'] != pair or row['n_units'] != n_units or len(row['graphs']) != 2 for row in records)):
        raise ValueError(f'Incomplete four-fold comparison for {pair}')
    native = [row['recorded'] for row in records]
    recorded = dict(short_rate=np.mean([row['short_rate'] for row in native], axis=0).tolist(),
                    horizon_counts=np.sum([row['horizon_counts'] for row in native], axis=0).tolist())
    arms = {}
    for arm in ARMS:
        rows = [row for case in records for row in case['outer'] if row['arm'] == arm]
        rates = memory.inhibitory.history_rates([row['history'] for row in rows])
        arms[arm] = dict(memory.postspike.mean_scores(records, arm), short_rate=short_rate(rates),
                         horizon_counts=np.sum([row['horizon_counts'] for row in rows], axis=0).tolist())
    matched = np.sum([graph['matched'] for case in records for graph in case['graphs']], axis=0)
    np.testing.assert_array_equal(matched[0].sum(axis=-1), matched[1].sum(axis=-1))
    return dict(scope='development' if pair == DONOR else 'transfer', n_units=n_units, recorded=recorded,
                arms=arms, matched=matched.tolist(), n_folds=len(records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    ancestry = (memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
                memory.inhibitory, memory.postspike, memory.postspike.prior, post.burst, memory.prior.previous)
    paths = [(module.OUT / 'summary.json').resolve() for module in (post, *ancestry)]
    reference, *ancestors = [json.loads(path.read_text()) for path in paths]
    for report in (reference, *ancestors):
        if report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest:
            raise ValueError('Expected compatible, complete donor archives')
        for path, sha in report['config']['source_sha256'].items():
            phase.assert_hash(path, sha)
    contexts = [{row['fold']: row for row in report['records'] if row.get('pair', DONOR) == DONOR}
                for report in ancestors]
    config = dict(recovery_manifest=manifest, mat_sha256=reference['config']['mat_sha256'],
                  sources={str(path): phase.digest(path) for path in paths}, donor_pair=DONOR, arms=list(ARMS),
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, post.engine.__file__)},
                  donor_rule='Use the complete pair-4 intervention context at the same fold index for all target pairs.',
                  target_rule='Retain the archived target-specific graph, controls, visual drive, condition gains and seeds. No target recalibration.')
    OUT.mkdir(parents=True, exist_ok=True)
    donors = {case['fold']: case for case in cases if case['pair'] == DONOR}
    jobs = [(case, [index[case['fold']] for index in contexts], config) for case in cases if case['pair'] != DONOR]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = archived_cases(reference, donors) + list(pool.map(run_case, jobs))
    pairs = {pair: aggregate([row for row in records if row['pair'] == pair])
             for pair in sorted({row['pair'] for row in records})}
    np.testing.assert_allclose(pairs[DONOR]['recorded']['short_rate'], short_rate(reference['real_history_events_per_unit_s']))
    phase.save_json(OUT / 'summary.json', dict(status='complete', config=config, pairs=pairs, records=records,
                                              horizon_edges_ms=post.parent.HORIZON_EDGES_MS,
                                              preceding_edges_ms=post.measures.PRECEDING_MS,
                                              matched_edges_ms=post.FOLLOW_EDGES_MS,
                                              matched_arms=[STATE, CHAIN]))


if __name__ == '__main__':
    main()
