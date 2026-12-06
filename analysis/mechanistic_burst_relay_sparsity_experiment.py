"""Compare sparse strong and broad weak local relays at equal nominal area budget."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_burst_initiation_stability as stability
import mechanistic_burst_relay_experiment as previous
import mechanistic_burst_relay_observables as peer
import mechanistic_burst_relay_sparsity_model as engine


initiation, post, phase = previous.prior_experiment, previous.post, previous.phase
memory, timing, clock = previous.memory, previous.timing, previous.clock
OUT = previous.OUT.with_name('mechanistic_burst_relay_sparsity')
OLD = (previous.BASE, previous.INTRINSIC, previous.RELAY)
ARMS = ('recorded', *OLD, *engine.ARMS)
PRIMARY_BIN = peer.PRIMARY_BIN
N_CONDITIONS = stability.N_CONDITIONS


def condition_counts(trials, layout, area, hz):
    condition, group, weights = layout
    counts = stability.count_trains(trials, condition, weights, area, hz)
    resolved = peer.count_peer_timing(trials, condition, group, weights, area, hz)
    diagonal = np.arange(2)
    cross_unit = resolved[..., PRIMARY_BIN, :][:, diagonal, diagonal].sum(axis=2)
    return np.concatenate((counts, cross_unit), axis=-1)


def scored(table):
    values = np.moveaxis(table, -1, 0)
    return dict(short_rate=values[stability.SHORT] / values[stability.EXPOSURE],
                spike_rate=values[stability.SPIKES] / values[stability.EXPOSURE],
                entry_probability=stability.ratio(values[stability.ENTRY_HIT], values[stability.ENTRY_RISK]),
                repeat_probability=stability.ratio(values[stability.REPEAT_HIT], values[stability.REPEAT_RISK]),
                peer_excess=1000. * stability.ratio(values[-2] - values[-1], values[-3]))


def operational_charge(result, area, weights, hz):
    """Count only commanded routes in actual exposure, and integrate delivered doses."""
    source = result['relay_routes'][:, 0]
    scales = np.zeros((2, len(area)))
    scales[:, source] = result['route_scales']
    anchors = result['packet_anchors']
    returns = result['relay_spikes']
    rows = []
    for level, journal in enumerate((anchors, returns)):
        trial, unit = journal[:, 1:3].T
        mass, scale = weights[trial], scales[level, unit]
        rows.extend(np.bincount(area[unit], weights=mass * value, minlength=2) for value in
                    (np.ones(len(unit)), scale > 0., engine.broad.initiation.CHARGE_PC * scale))
    dt = 1. / hz
    direct_start = round(engine.broad.initiation.BEGIN_S * hz)
    direct_stop = round(engine.broad.initiation.INWARD_END['fast_packet'] * hz)
    inward = engine.broad.initiation.waveform(dt, 'fast_packet')[direct_start:direct_stop]
    available = round((.005 - engine.broad.RETURN_DELAY_S) * hz) - (returns[:, 4] - returns[:, 0])
    early_charge = (dt * np.r_[0., np.cumsum(inward)])[np.clip(available, 0, len(inward))]
    trial, unit = returns[:, 1:3].T
    rows.append(np.bincount(area[unit], weights=weights[trial] * scales[1, unit] * early_charge, minlength=2))
    return np.stack(rows)


def simulated_table(arrays, result, events, layout, area, hz, onset, arm):
    arrays.update({f'{arm}_{key}': value for key, value in zip(phase.EVENTS[:3], (events[0] + onset, *events[1:]), strict=True)})
    arrays.update({f'{arm}_{name}': result[key] for name, key in (('anchors', 'packet_anchors'),
                    ('relay_spikes', 'relay_spikes'), ('route_scales', 'route_scales'))})
    return condition_counts(stability.unpack_trains(arrays, arm), layout, area, hz)


def measure_archived(graph, archives, area, layout, hz, onset):
    tables, baseline = {}, None
    for prefix, arms in (('prior_', OLD[:2]), ('', OLD[2:])):
        phase.assert_hash(graph[f'{prefix}raw_path'], graph[f'{prefix}raw_sha256'])
        with np.load(graph[f'{prefix}raw_path'], allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw['area'], area)
            for field, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                np.testing.assert_array_equal(raw[field], expected)
            for arm in arms:
                tables[arm] = condition_counts(stability.unpack_trains(raw, arm), layout, area, hz)
            if prefix:
                baseline = (raw[f'{OLD[0]}_spike_step'] - onset, raw[f'{OLD[0]}_spike_trial'], raw[f'{OLD[0]}_spike_unit'])
            expected = next(row for row in archives if row['arm'] == arms[-1] and row['graph'] == graph['graph'])
            np.testing.assert_allclose(scored(tables[arms[-1]].sum(axis=0))['short_rate'], expected['short_rate'], rtol=1e-12)
    return tables, baseline


def verify_prefix(base, events, result, area, n_trials, hz, onset):
    limits = np.full(n_trials, np.iinfo(np.int32).max, dtype=int)
    anchors, returns = (result[key] for key in ('packet_anchors', 'relay_spikes'))
    selected = np.zeros((2, len(area)), dtype=bool)
    selected[:, result['relay_routes'][:, 0]] = result['route_scales'] > 0.
    for phase_index, (journal, shift, source_col) in enumerate(((anchors, engine.broad.FORWARD_S[0], 0),
            (returns, engine.broad.RETURN_DELAY_S, 4))):
        rows = journal[selected[phase_index, journal[:, 2]]]
        np.minimum.at(limits, rows[:, 1], rows[:, source_col] - onset + round(shift * hz))
    for control, treated in zip(base, events, strict=True):
        np.testing.assert_array_equal(control[base[0] <= limits[base[1]]], treated[events[0] <= limits[events[1]]])


def run_case(job):
    case, ancestors, old, config = job
    pair, fold = case['pair'], case['fold']
    tag = f'{pair.replace("/", "_")}_fold{fold}'
    checkpoint = OUT / f'{tag}.json'
    if checkpoint.exists():
        record = json.loads(checkpoint.read_text())
        if record['config'] != config:
            raise ValueError(f'Stale checkpoint {checkpoint}')
        for item in record['graphs']:
            phase.assert_hash(item['raw_path'], item['raw_sha256'])
        return record

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        memory.prior.previous.source_fit(case, fit, config)
        context = post.serial.parent.case_context(case, source, ancestors)
        p, area = context[0][0], fit['area']
        hz = round(1. / p.dt_s)
        onset, finish = round(-p.start_s * hz), round((p.end_s - p.start_s) * hz)
        layout, actual = post.design(fit, 'sim_'), post.design(fit, 'real_')
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in pair.split('/')]
        trials = [sessions[0][i] + sessions[1][i] for i in fit['test_rows']]
        native = timing.trial_events(sessions, fit['test_rows'])
        reference = clock.prepare_reference(clock.population_measures_from_events(native[0] / timing.TICK_HZ, *native[1:],
                                            len(actual[0]), area), *actual, taus_s=(.005,), required_conditions=np.arange(N_CONDITIONS))
        recorded = condition_counts(trials, actual, area, timing.TICK_HZ)
        np.testing.assert_allclose(scored(recorded.sum(axis=0))['short_rate'], old['recorded']['short_rate'], rtol=1e-12)
        graphs = []
        for item in old['graphs']:
            graph = item['graph']
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Frozen graph and simulation seed mismatch')
            controls['seed'] += memory.prior.previous.TEST_SEED_OFFSET
            inhibitory = net['inhibitory'][:len(area)]
            arrays = dict(pair=pair, fold=fold, graph=graph, seed=controls['seed'], area=area, inhibitory=inhibitory,
                          dt_s=np.asarray(p.dt_s), start_s=np.asarray(p.start_s), end_s=p.end_s,
                          conditions=layout[0], groups=layout[1], weights=layout[2])
            conditions, baseline = measure_archived(item, old['arms'], area, layout, hz, onset)
            measures = {row['arm']: row['population'] for row in old['arms'] if row['arm'] in OLD and row['graph'] == graph}
            dose, budget = {}, {}
            for arm in engine.ARMS:
                result = engine.simulate(net, controls, *context, arm=arm)
                events = post.burst.simulated_events(result, p, len(area))
                initiation.audit_anchors(result, events, inhibitory, hz, onset, finish)
                previous.audit_relay(result, events, area, hz, onset)
                verify_prefix(baseline, events, result, area, len(layout[0]), hz, onset)
                conditions[arm] = simulated_table(arrays, result, events, layout, area, hz, onset, arm)
                simulation = clock.population_measures_from_events(events[0] / hz, *events[1:], len(layout[0]), area)
                measures[arm] = clock.score_mean_embedding(reference, simulation, *layout)['summary_rows']
                dose[arm] = operational_charge(result, area, layout[2], hz).tolist()
                budget[arm] = np.array([np.bincount(area[result['relay_routes'][:, 0]], weights=s, minlength=2)
                                        for s in result['route_scales']]).tolist()
            np.testing.assert_allclose(budget['broad_weak'], budget['sparse_strong'], rtol=1e-12)
            arrays['relay_routes'] = result['relay_routes']
            arrays.update({f'condition_counts_{arm}': values for arm, values in dict(recorded=recorded, **conditions).items()})
            path = (OUT / 'raw' / f'{tag}_graph{graph}.npz').resolve()
            phase.atomic_savez(path, arrays)
            graphs.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(path), charge=dose,
                               budget=budget, population=measures))
            print(f'Audited {pair} fold {fold} graph {graph}', flush=True)
    report = dict(pair=pair, fold=fold, config=config, graphs=graphs)
    phase.save_json(checkpoint, report)
    return report


def summarize_pair(records, bootstrap):
    total = {arm: np.zeros((N_CONDITIONS, 2, 10)) for arm in ARMS}
    graphs = [item for row in records for item in row['graphs']]
    for item in graphs:
        with np.load(item['raw_path'], allow_pickle=False) as raw:
            for arm in ARMS:
                total[arm] += raw[f'condition_counts_{arm}']
    samples = {arm: scored(np.einsum('dc,cak->dak', bootstrap, aggregate)) for arm, aggregate in total.items()}
    points = {arm: {key: values[0].tolist() for key, values in result.items()} for arm, result in samples.items()}
    for arm in ARMS[1:]:
        points[arm]['population_ratio_5ms'] = [float(np.mean([row['population'][arm][i]['real_sim_d2'] for row in graphs])
            / np.mean([row['population'][arm][i]['real_repeat_d2'] for row in graphs])) for i in range(2)]
    contrasts = {}
    for target, control in (('sparse_strong', 'broad_weak'), ('weak_forward', 'silent_forward'),
                            *((arm, previous.BASE) for arm in engine.ARMS), *((arm, previous.INTRINSIC) for arm in engine.ARMS)):
        differences = {key: abs(value - samples['recorded'][key]) - abs(samples[control][key] - samples['recorded'][key])
                       for key, value in samples[target].items()}
        contrasts[f'{target}_minus_{control}'] = {key: dict(estimate=value[0].tolist(),
            percentile95=np.percentile(value[1:], (2.5, 97.5), axis=0).T.tolist()) for key, value in differences.items()}
    dose = {arm: np.sum([item['charge'][arm] for item in graphs], axis=0).tolist() for arm in engine.ARMS}
    return dict(points=points, absolute_error=contrasts, dose=dose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    prior_path = previous.OUT / 'summary.json'
    audit_path = previous.OUT / 'peer_timing.json'
    audit = json.loads(audit_path.read_text())
    phase.assert_hash(prior_path, audit['source_summary_sha256'])
    prior = json.loads(prior_path.read_text())
    if prior['status'] != 'complete' or prior['config']['recovery_manifest'] != manifest:
        raise ValueError('Expected the complete four-pair matched relay archive')
    init_path = initiation.OUT / 'summary.json'
    phase.assert_hash(init_path, prior['config']['previous_sha256'])
    parent = json.loads(init_path.read_text())
    transfer_path = initiation.transfer.OUT / 'summary.json'
    phase.assert_hash(transfer_path, parent['config']['baseline_sha256'])
    sources = json.loads(transfer_path.read_text())['config']['sources']
    modules = (memory.inward, memory.feedback, memory.feedback.prior, memory.feedback.prior.prior,
               memory.inhibitory, memory.postspike, memory.postspike.prior, post.burst, memory.prior.previous)
    ancestors = []
    for module in modules:
        path = str((module.OUT / 'summary.json').resolve())
        phase.assert_hash(path, sources[path])
        ancestors.append({row['fold']: row for row in json.loads(Path(path).read_text())['records']
                          if row.get('pair', post.burst.PAIR) == post.burst.PAIR})
    config = dict(recovery_manifest=manifest, mat_sha256=prior['config']['mat_sha256'], arms=list(ARMS),
                  previous_sha256=phase.digest(prior_path), previous_peer_sha256=phase.digest(audit_path),
                  retained_fraction=engine.RETAINED_FRACTION, weak_forward_fraction=engine.WEAK_FORWARD_FRACTION,
                  charge_pc=engine.broad.initiation.CHARGE_PC, lag_ms=list(peer.LAGS_MS[PRIMARY_BIN:PRIMARY_BIN + 2]),
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__,
                                  engine.broad.__file__, stability.__file__, peer.__file__, clock.__file__)})
    lookup = {(row['pair'], row['fold']): row for row in prior['records']}
    jobs = [(case, [index[case['fold']] for index in ancestors], lookup[case['pair'], case['fold']], config) for case in cases]
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    rng = np.random.default_rng(peer.SEED)
    bootstrap = np.vstack((np.ones(N_CONDITIONS), rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=10000)))
    pairs = {pair: summarize_pair([row for row in records if row['pair'] == pair], bootstrap) for pair in sorted(prior['pairs'])}
    for pair, result in pairs.items():
        for arm in ARMS[:4]:
            np.testing.assert_allclose(result['points'][arm]['short_rate'], prior['pairs'][pair][arm]['short_rate'], rtol=1e-12)
            exact = audit['pairs'][pair]['same_area_primary']['excess'][arm]['all_outcomes']['estimate']
            np.testing.assert_allclose(result['points'][arm]['peer_excess'], 1000. * np.asarray(exact), atol=1e-10)
    phase.save_json(OUT / 'summary.json', dict(status='complete', config=config, pairs=pairs, records=records, draws=len(bootstrap) - 1,
                    dose_rows=['possible_forward', 'commanded_forward', 'forward_pc', 'possible_returns',
                               'commanded_returns', 'return_pc', 'return_pc_before_5ms'],
                    scope='Condition resampling is paired across native, arms, folds and graph seeds within each pair. '
                          'Nominal budget matches summed route charge scales within each area. Realized activity and return eligibility can differ.'))


if __name__ == '__main__':
    main()
