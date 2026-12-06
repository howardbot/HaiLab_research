"""Compare a fast same-cell pulse with a spike-gated within-area loop."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_burst_initiation_experiment as prior_experiment
import mechanistic_burst_relay_model as engine


post, phase = prior_experiment.post, prior_experiment.phase
memory, timing, clock = prior_experiment.memory, prior_experiment.timing, prior_experiment.clock
OUT = prior_experiment.OUT.with_name('mechanistic_burst_relay')
BASE, INTRINSIC, FORWARD, RELAY = prior_experiment.BASE, 'fast_packet', *engine.ARMS
ARMS = (BASE, INTRINSIC, *engine.ARMS)
PEER_JOURNAL = 'relay_spikes'


def audit_relay(result, observed, area, hz, onset):
    """Require a distinct within-area partner and its first actual spike after transmission."""
    routes = dict(result['relay_routes'])
    if set(routes) != set(routes.values()) or any(k == v or area[k] != area[v] for k, v in routes.items()):
        raise ValueError('Each readout E neuron must route to a different E neuron in its own area')
    forward = round(engine.FORWARD_S[0] * hz)
    deadline = round(engine.RELAY_DEADLINE_S * hz)
    trains = memory.prior.spike_trains(observed)
    expected = []
    for step, trial, unit, _ in result['packet_anchors']:
        partner = routes[unit]
        spikes = trains.get((trial, partner), np.empty(0, dtype=int))
        i = np.searchsorted(spikes, step - onset + forward, side='right')
        if i < len(spikes) and spikes[i] <= step - onset + deadline:
            expected.append((step, trial, unit, partner, int(spikes[i] + onset)))
    ledger = result[PEER_JOURNAL]
    # Simultaneous relays can be journaled in either source or event order.
    np.testing.assert_array_equal(np.asarray(sorted(map(tuple, ledger))).reshape(-1, 5),
                                  np.asarray(sorted(expected)).reshape(-1, 5))
    return ledger


def matched_returns(forward, relay, ledger, weights, area, hz, onset):
    """Use only a trial's first return, before the two simulations can diverge."""
    delay = round(engine.RETURN_DELAY_S * hz)
    first = np.full(len(weights), np.iinfo(np.int32).max, dtype=int)
    np.minimum.at(first, ledger[:, 1], ledger[:, 4] - onset + delay)
    prefix = [tuple(column[events[0] <= first[events[1]]] for column in events) for events in (forward, relay)]
    for a, b in zip(*prefix, strict=True):
        np.testing.assert_array_equal(a, b)
    trains = [memory.prior.spike_trains(events) for events in (forward, relay)]
    two, five = (round(ms * hz / 1000.) for ms in (2, 5))
    counts = np.zeros((2, 2, 2))
    for source, trial, unit, _, peer in ledger:
        if peer - onset + delay != first[trial]:
            continue
        anchor = source - onset
        a = trains[0][trial, unit]
        pointer = np.searchsorted(a, anchor, side='right')
        if pointer < len(a) and a[pointer] <= first[trial]:
            continue  # The source had already continued before feedback could affect it.
        for side, trace in enumerate(trains):
            stamps = trace[trial, unit]
            j = np.searchsorted(stamps, anchor, side='right')
            hit = j < len(stamps) and two <= stamps[j] - anchor < five
            counts[side, area[unit]] += weights[trial] * np.array([1, hit])
    return counts.tolist()


def run_case(job):
    case, context_rows, previous, config = job
    pair, fold = case['pair'], case['fold']
    tag = f'{pair.replace("/", "_")}_fold{fold}'
    checkpoint = OUT / f'{tag}.json'
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved['config'] != config:
            raise ValueError(f'Stale checkpoint {checkpoint}')
        for graph in saved['graphs']:
            phase.assert_hash(graph['raw_path'], graph['raw_sha256'])
        return saved

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        memory.prior.previous.source_fit(case, fit, config)
        context = post.serial.parent.case_context(case, source, context_rows)
        p, area = context[0][0], fit['area']
        hz = round(1. / p.dt_s)
        onset, finish = round(-p.start_s * hz), round((p.end_s - p.start_s) * hz)
        native_design = post.design(fit, 'real_')
        layout = post.design(fit, 'sim_')
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in pair.split('/')]
        native = timing.trial_events(sessions, fit['test_rows'])
        measures = clock.population_measures_from_events(native[0] / timing.TICK_HZ, *native[1:], len(native_design[0]), area)
        reference = clock.prepare_reference(measures, *native_design, taus_s=(.005,), required_conditions=np.arange(96))
        rows = [row for row in previous['arms'] if row['arm'] in (BASE, INTRINSIC)]
        graphs = []
        for archived in previous['graphs']:
            graph = archived['graph']
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Frozen graph and input seed mismatch')
            controls['seed'] += memory.prior.previous.TEST_SEED_OFFSET
            phase.assert_hash(archived['raw_path'], archived['raw_sha256'])
            with np.load(archived['raw_path'], allow_pickle=False) as raw:
                np.testing.assert_array_equal((raw['fold'].item(), raw['graph'].item(), raw['seed'].item()),
                                              (fold, graph, controls['seed']))
                for key, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[key], expected)
                baseline = tuple(raw[f'{BASE}_{key}'] for key in phase.EVENTS[:3])
            inhibitory = net['inhibitory'][:len(area)]
            arrays = dict(pair=pair, fold=fold, graph=graph, seed=controls['seed'], area=area, inhibitory=inhibitory,
                          dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s, conditions=layout[0], groups=layout[1], weights=layout[2])
            observed, journals, return_ledgers, totals = {}, {}, {}, {}
            for arm in engine.ARMS:
                result = engine.simulate(net, controls, *context, arm=arm)
                events = post.burst.simulated_events(result, p, len(area))
                observed[arm] = events
                measures = clock.population_measures_from_events(events[0] / hz, *events[1:], len(layout[0]), area)
                population = clock.score_mean_embedding(reference, measures, *layout)['summary_rows']
                rows.append(dict(arm=arm, graph=graph, population=population,
                                 **prior_experiment.spike_metrics(events, layout[2], area, hz)))
                journal = prior_experiment.audit_anchors(result, events, inhibitory, hz, onset, finish)
                ledger = audit_relay(result, events, area, hz, onset)
                journals[arm], return_ledgers[arm] = journal, ledger
                arrays.update({f'{arm}_{key}': value for key, value in zip(phase.EVENTS[:3], (events[0] + onset, *events[1:]), strict=True)})
                arrays.update({f'{arm}_anchors': journal, f'{arm}_relay_spikes': ledger})
                totals[arm] = [np.bincount(area[items[:, 2]], weights=layout[2][items[:, 1]], minlength=2).tolist()
                               for items in (journal, ledger)]
            arrays['relay_routes'] = result['relay_routes']

            first = np.full(len(layout[2]), np.iinfo(np.int32).max, dtype=int)
            np.minimum.at(first, journals[FORWARD][:, 1], journals[FORWARD][:, 0])
            deadline = first + round(engine.FORWARD_S[0] * hz)
            other = (observed[FORWARD][0] + onset, *observed[FORWARD][1:])
            for a, b in zip(baseline, other, strict=True):
                np.testing.assert_array_equal(a[baseline[0] <= deadline[baseline[1]]], b[other[0] <= deadline[other[1]]])
            matched = matched_returns(observed[FORWARD], observed[RELAY], return_ledgers[FORWARD], layout[2], area, hz, onset)
            np.testing.assert_array_equal(matched, matched_returns(observed[FORWARD], observed[RELAY], return_ledgers[RELAY],
                                                                   layout[2], area, hz, onset))
            path = (OUT / 'raw' / f'{tag}_graph{graph}.npz').resolve()
            phase.atomic_savez(path, arrays)
            graphs.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(path),
                               prior_raw_path=archived['raw_path'], prior_raw_sha256=archived['raw_sha256'],
                               route_counts=totals, matched_return=matched))
            print(f'Audited {pair} fold {fold} graph {graph}', flush=True)
    report = dict(pair=pair, fold=fold, config=config, recorded=previous['recorded'], arms=rows, graphs=graphs)
    phase.save_json(checkpoint, report)
    return report


def aggregate(records):
    scores = dict(recorded=prior_experiment.aggregate([row['recorded'] for row in records]))
    for arm in ARMS:
        rows = [row for record in records for row in record['arms'] if row['arm'] == arm]
        scores[arm] = prior_experiment.aggregate(rows)
        scores[arm]['population_5ms'] = {area: {key: float(np.mean([row['population'][i][key] for row in rows]))
                                               for key in ('real_sim_d2', 'real_repeat_d2', 'signed_mean_discrepancy')}
                                        for i, area in enumerate(('CIP', 'V3A'))}
    graphs = [graph for row in records for graph in row['graphs']]
    scores['matched_return'] = np.sum([item['matched_return'] for item in graphs], axis=0).tolist()
    scores['route_counts'] = {arm: np.sum([item['route_counts'][arm] for item in graphs], axis=0).tolist() for arm in engine.ARMS}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    previous = prior_experiment.OUT / 'summary.json'
    phase.assert_hash(previous, json.loads((previous.parent / 'condition_stability.json').read_text())['summary_sha256'])
    prior = json.loads(previous.read_text())
    transfer_prior = prior_experiment.transfer.OUT / 'summary.json'
    phase.assert_hash(transfer_prior, prior['config']['baseline_sha256'])
    transfer_config = json.loads(transfer_prior.read_text())['config']
    modules = (memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
               memory.inhibitory, memory.postspike, memory.postspike.prior, post.burst, memory.prior.previous)
    ancestry = []
    for module in modules:
        path = str((module.OUT / 'summary.json').resolve())
        phase.assert_hash(path, transfer_config['sources'][path])
        ancestry.append({row['fold']: row for row in json.loads(Path(path).read_text())['records']
                         if row.get('pair', post.burst.PAIR) == post.burst.PAIR})
    if prior['status'] != 'complete' or manifest != prior['config']['recovery_manifest']:
        raise ValueError('Expected the four-pair intrinsic reference with verified provenance')
    config = dict(arms=list(ARMS), recovery_manifest=manifest, mat_sha256=prior['config']['mat_sha256'],
                  previous_sha256=phase.digest(previous), forward_s=list(engine.FORWARD_S),
                  relay_deadline_s=engine.RELAY_DEADLINE_S, return_delay_s=engine.RETURN_DELAY_S,
                  charge_pc=engine.initiation.CHARGE_PC,
                  source_sha256={str(Path(path).resolve()): phase.digest(path)
                                 for path in (__file__, engine.__file__, engine.initiation.__file__)})
    lookup = {(row['pair'], row['fold']): row for row in prior['records']}
    jobs = [(case, [index[case['fold']] for index in ancestry], lookup[case['pair'], case['fold']], config) for case in cases]
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    pairs = {pair: aggregate([row for row in records if row['pair'] == pair]) for pair in sorted(prior['pairs'])}
    for pair, result in pairs.items():
        for arm in ('recorded', BASE, INTRINSIC):
            for key in ('short_rate', 'spike_rate', 'opportunities_hits', 'horizon_counts'):
                np.testing.assert_allclose(result[arm][key], prior['pairs'][pair][arm][key])
    phase.save_json(OUT / 'summary.json', dict(status='complete', config=config, pairs=pairs, records=records,
                                              matched_arms=list(engine.ARMS), route_rows=['admissions', 'partner_emissions']))


if __name__ == '__main__':
    main()
