"""Recount the fixed late-recovery transfer from native timestamps and archived spikes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS, simulated_trains
from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite
from mechanistic_transfer_background_experiment import TEST_SEED_OFFSET


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_postreturn_transfer'
TAIL, STATE, CHAIN = ARMS = ('added_tail', 'equal_charge_state', 'chain_shunt')
CONTRASTS = ((STATE, TAIL), (CHAIN, STATE))
SEED = 20261204


def count_spikes(trials, weights, conditions, n_units, hz, predecessor, horizon):
    """Keep condition and unit axes for aggregation and unit-exclusion checks."""
    edges = np.rint(np.asarray(horizon) * hz / 1000).astype(int)
    previous = np.rint(np.asarray(predecessor) * hz / 1000).astype(int)
    two, five, anchor_end, end = (round(t * hz) for t in (.002, .005, .400, .500))
    short = np.zeros((N_CONDITIONS, n_units, 2))
    following = np.zeros((N_CONDITIONS, n_units, len(previous) - 1, len(edges) + 1))
    for row, weight, condition in zip(trials, weights, conditions, strict=True):
        short[condition, :, 0] += .5 * weight
        for unit, train in enumerate(row):
            gaps = np.diff(train)
            before_end = (train[:-1] >= 0) & (train[1:] < end)
            short[condition, unit, 1] += weight * np.count_nonzero(before_end & (gaps >= two) & (gaps < five))
            eligible = (train[1:] >= 0) & (train[1:] <= anchor_end)
            eligible &= (gaps >= previous[0]) & (gaps < previous[-1])
            if eligible.any():
                before = np.searchsorted(previous[1:], gaps[eligible], side='right')
                after = np.searchsorted(edges, np.r_[gaps[1:], edges[-1]][eligible], side='right')
                np.add.at(following[condition, unit], (before, after), weight)
    return short, following


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(denominator, np.nan, dtype=float), where=denominator > 0)


def verify_counts(tables, area, short_rate, horizon_counts):
    short, horizon = tables
    by_region = [short[:, area == region].sum(axis=(0, 1)) for region in (0, 1)]
    mass, hits = np.asarray(by_region).T
    np.testing.assert_allclose(ratio(hits, mass), short_rate, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal([horizon[:, area == region].sum(axis=(0, 1)) for region in (0, 1)], horizon_counts)


def matched_return(raw, graph, trains, area, hz, boundary_ms):
    """Recount intervals after each trial's first actual state-terminating spike."""
    onset = round(-raw['start_s'].item() * hz)
    table = np.zeros((N_CONDITIONS, 2, 2, len(boundary_ms) + 1))
    limits = np.rint(np.asarray(boundary_ms) * hz / 1000).astype(int)
    anchors = raw[f'{CHAIN}_graph{graph}_postreturn_anchors']
    direct = anchors[anchors[:, 4] == 1]
    for trial in np.unique(direct[:, 1]):
        sources = direct[direct[:, 1] == trial]
        first = sources[:, 0].min()
        relative = first - onset
        if relative + limits[-1] > round(.5 * hz):
            continue
        for unit in sources[sources[:, 0] == first, 2]:
            for arm_num, arm in enumerate((STATE, CHAIN)):
                stamps = trains[arm][trial][unit]
                next_index = np.searchsorted(stamps, relative, side='right')
                if not next_index or stamps[next_index - 1] != relative:
                    raise ValueError('First matched spike missing from the recorded simulation trajectory')
                gap = stamps[next_index] - relative if next_index < len(stamps) else limits[-1]
                gap_bin = np.searchsorted(limits, gap, side='right')
                table[raw['conditions'][trial], arm_num, area[unit], gap_bin] += raw['weights'][trial]
    return table


def collect_pair(report, pair, records):
    recordings = [load_recording(name) for name in pair.split('/')]
    for data, *_ in recordings:
        np.testing.assert_equal(data['sha256'], report['config']['mat_sha256'][f"{data['name']}.mat"])
    area = np.repeat((0, 1), [len(data['labels']) for data, *_ in recordings])
    n_units = len(area)
    ordered = sorted(records, key=lambda row: row['fold'])
    np.testing.assert_array_equal([row['fold'] for row in ordered], np.arange(4))
    predecessor, horizon = report['preceding_edges_ms'], report['horizon_edges_ms']
    folds, all_rows = [], []
    for row in ordered:
        fold = row['fold']
        fit_path = FITS / f'{pair.replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids, weights, conditions = (fit[key] for key in ('test_rows', 'real_weights', 'real_conditions'))
            all_rows.extend(ids)
            np.testing.assert_array_equal(fit['area'], area)
            np.testing.assert_array_equal(np.bincount(conditions, weights=weights), np.full(N_CONDITIONS, 2.))
            for _, _, valid_rows, native_conditions, _, native_weights, cells in recordings:
                native_groups = {index: group for (group, _), members in cells.items() for index in members}
                np.testing.assert_array_equal(np.intersect1d(ids, valid_rows), np.unique(ids))
                np.testing.assert_array_equal(native_conditions[ids], conditions)
                np.testing.assert_array_equal(native_weights[ids], weights)
                np.testing.assert_array_equal([native_groups[i] for i in ids], fit['real_groups'])
            trials = [recordings[0][1][i] + recordings[1][1][i] for i in ids]
            native = count_spikes(trials, weights, conditions, n_units, TICK_HZ, predecessor, horizon)
            verify_counts(native, area, **row['recorded'])
            graphs = []
            np.testing.assert_array_equal(sorted(item['graph'] for item in row['graphs']), [0, 1])
            for item in sorted(row['graphs'], key=lambda item: item['graph']):
                graph, path = item['graph'], Path(item['raw_path'])
                verify_archive(path, item['raw_sha256'])
                with np.load(path, allow_pickle=False) as raw:
                    np.testing.assert_equal(raw['pair'].item(), pair)
                    np.testing.assert_array_equal([raw['fold'].item(), raw['graph'].item(), raw['seed'].item()],
                                                  [fold, graph, fit['test_seeds'][graph] + TEST_SEED_OFFSET])
                    for key in ('weights', 'conditions', 'groups'):
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                    np.testing.assert_array_equal(raw['area'], area)
                    np.testing.assert_array_equal(np.bincount(raw['conditions'], weights=raw['weights']),
                                                  np.full(N_CONDITIONS, 2.))
                    hz = round(1. / raw['dt_s'].item())
                    traces = {arm: simulated_trains(raw, arm, graph) for arm in ARMS}
                    tables = {}
                    for arm, trains in traces.items():
                        np.testing.assert_equal(raw[f'{arm}_graph{graph}_n_trials'].item(), len(raw['conditions']))
                        result = next(x for x in row['outer'] if (x['arm'], x['graph']) == (arm, graph))
                        counts = count_spikes(trains, raw['weights'], raw['conditions'], n_units, hz, predecessor, horizon)
                        expected = np.asarray(result['history']['events_per_unit_s'])[:, :, 1].sum(axis=1)
                        verify_counts(counts, area, expected, result['horizon_counts'])
                        tables[arm] = counts
                    matched = matched_return(raw, graph, traces, area, hz, report['matched_edges_ms'])
                    np.testing.assert_array_equal(matched.sum(axis=0), item['matched'])
                    graphs.append((tables, matched))
            folds.append((native, graphs))
    for _, _, rows, *_ in recordings:
        np.testing.assert_array_equal(np.sort(all_rows), rows)
    return folds, area, recordings[1][0]['labels']


def sum_tables(tables):
    return tuple(sum(values) for values in zip(*tables, strict=True))


def verify_pair(folds, area, reference):
    recorded = sum_tables([native for native, _ in folds])
    verify_counts(recorded, area, **reference['recorded'])
    np.testing.assert_array_equal(np.bincount(area, minlength=2), reference['n_units'])
    for arm in ARMS:
        simulate = sum_tables([tables[arm] for _, graphs in folds for tables, _ in graphs])
        verify_counts(simulate, area, reference['arms'][arm]['short_rate'], reference['arms'][arm]['horizon_counts'])
    matched = sum(table.sum(axis=0) for _, graphs in folds for _, table in graphs)
    np.testing.assert_array_equal(matched, reference['matched'])


def v3a_metrics(tables, units, blocks):
    short, horizon = (blocks @ table[:, units].sum(axis=1).reshape(N_CONDITIONS, -1) for table in tables)
    doublet = horizon.reshape(*horizon.shape[:-1], 4, 7)[..., 0, :]
    anchors = doublet.sum(axis=-1)
    return dict(short_rate=ratio(short[..., 1], short[..., 0]),
                next_20_to_50=ratio(doublet[..., 1:3].sum(axis=-1), anchors),
                next_50_to_100=ratio(doublet[..., 3:6].sum(axis=-1), anchors))


def compare(target, control, benchmark):
    delta = {metric: value - control[metric] for metric, value in target.items()}
    delta.update({f'{metric}_absolute_error': np.abs(value - benchmark[metric]) - np.abs(control[metric] - benchmark[metric])
                  for metric, value in target.items()})
    return delta


def pair_stability(folds, units, blocks):
    native = sum_tables([row for row, _ in folds])
    simulations = {arm: sum_tables([tables[arm] for _, graphs in folds for tables, _ in graphs]) for arm in ARMS}
    matched = sum(table for _, graphs in folds for _, table in graphs)
    data = {'recorded': native, **simulations}
    points = {arm: v3a_metrics(tables, units, blocks[0]) for arm, tables in data.items()}
    samples = {arm: v3a_metrics(tables, units, blocks[1:]) for arm, tables in data.items()}
    by_graph = [(v3a_metrics(row, units, blocks[0]),
                 {arm: v3a_metrics(tables[arm], units, blocks[0]) for arm in ARMS})
                for row, graphs in folds for tables, _ in graphs]
    effects = {}
    for arm, base in CONTRASTS:
        point = compare(points[arm], points[base], points['recorded'])
        draws = compare(samples[arm], samples[base], samples['recorded'])
        graph = [compare(scores[arm], scores[base], real) for real, scores in by_graph]
        effects[f'{arm}_minus_{base}'] = {
            key: dict(estimate=float(value), percentile95=np.nanpercentile(draws[key], (2.5, 97.5)),
                      by_fold_graph=np.asarray([scores[key] for scores in graph]),
                      valid_draws=int(np.isfinite(draws[key]).sum())) for key, value in point.items()}
    cohort = matched[:, :, 1, :]
    pooled = np.einsum('dc,cas->das', blocks, cohort)
    hit, exposure = pooled[..., 1], pooled.sum(axis=-1)
    rates = ratio(hit, exposure)
    difference = rates[:, 1] - rates[:, 0]
    paired = dict(arms=[STATE, CHAIN], rate=rates[0], hits=hit[0], exposures=exposure[0],
                  estimate=float(difference[0]), percentile95=np.nanpercentile(difference[1:], (2.5, 97.5)),
                  valid_draws=int(np.isfinite(difference[1:]).sum()))
    return dict(points=points, contrasts=effects, first_matched_return_v3a=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--output', type=Path, default=OUT / 'condition_stability.json')
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    summary_bytes = args.summary.read_bytes()
    report = json.loads(summary_bytes)
    pairs = {'/'.join(pair) for pair in PAIRS}
    if report['status'] != 'complete' or set(report['pairs']) != pairs:
        raise ValueError('Expected the complete four-pair transfer summary')
    np.testing.assert_array_equal(report['preceding_edges_ms'], [1, 2, 5, 10, 20])
    np.testing.assert_array_equal(report['horizon_edges_ms'], [20, 40, 50, 60, 80, 100])
    np.testing.assert_array_equal(report['matched_edges_ms'], [2, 5, 10, 20])
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=args.draws)
    blocks = np.vstack((np.ones(N_CONDITIONS, dtype=int), draws))
    results = {}
    dominant = None
    for pair in sorted(pairs):
        folds, area, labels = collect_pair(report, pair, [row for row in report['records'] if row['pair'] == pair])
        verify_pair(folds, area, report['pairs'][pair])
        units = np.flatnonzero(area == 1)
        results[pair] = pair_stability(folds, units, blocks)
        if pair == 'CIP_1/V3A_3':
            _, horizon = sum_tables([native for native, _ in folds])
            exposures = horizon[:, units, 0, :].sum(axis=(0, 2))
            top = np.argmax(exposures)
            scores = pair_stability(folds, np.delete(units, top), blocks)
            dominant = dict(pair=pair, excluded_output_index=int(units[top]), excluded_recorded_unit=labels[top],
                            recorded_doublet_anchor_share=float(exposures[top] / exposures.sum()),
                            points=scores['points'], contrasts=scores['contrasts'])
        print(f'Verified native timestamps and 24 arm/graph traces for {pair}', flush=True)
    output = dict(summary_sha256=hashlib.sha256(summary_bytes).hexdigest(), condition_count=N_CONDITIONS,
                  draws=args.draws, seed=SEED, pairs=results, dominant_unit_sensitivity=dominant,
                  scope='Conditions resampled jointly across each pair’s recordings, arms, folds and graph seeds. '
                        'Intervals describe sensitivity across conditions within each pair. Biological replication is '
                        'at the recording-pair level. Fold-graph estimates are ordered by fold and then seed index. '
                        'The unit-exclusion result masks the recorded benchmark and corresponding fitted simulation '
                        'output channel after the run, leaving the simulated trajectories intact.')
    write(args.output, json_nonfinite(output))
    print(args.output)


if __name__ == '__main__':
    main()
