"""Score observed peer timing around short-gap opportunities against a trial shift."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_burst_initiation_stability import unpack_trains
from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS
from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording
from mechanistic_postreturn_transfer_audit import ratio
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite
from mechanistic_transfer_background_experiment import TEST_SEED_OFFSET


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_burst_relay'
LAGS_MS = (.2, 1.2, 2.7, 5., 8.)
PEER_AREAS = ('CIP', 'V3A')
SOURCE_OUTCOMES = ('other', 'next_2_to_5_ms')
FIELDS = ('anchor_peer_opportunities', 'same_trial_spikes', 'shifted_spikes')
WINDOW_END_S = .5
PRIMARY_BIN = 1
SEED = 20261204


def repeat_partners(conditions, groups, weights):
    """Give each other repeat group equal mass within the current condition."""
    partners = [None] * len(conditions)
    for condition in np.unique(conditions):
        rows = np.flatnonzero(conditions == condition)
        cells = {group: rows[groups[rows] == group] for group in np.unique(groups[rows])}
        if len(cells) < 2:
            raise ValueError('A trial-shift predictor requires two distinct repeats per condition')
        for group, source_rows in cells.items():
            other_cells = [repeat for other, repeat in cells.items() if other != group]
            indices = np.concatenate(other_cells)
            normalized = np.concatenate([weights[repeat] / weights[repeat].sum() for repeat in other_cells])
            for source in source_rows:
                partners[source] = indices, normalized / len(other_cells)
    return partners


def bin_counts(train, edges):
    """Count spikes in half-open intervals for every anchor."""
    return np.diff(np.searchsorted(train, edges), axis=1)


def count_peer_timing(trials, conditions, groups, weights, area, hz):
    """Return condition × source area × peer area × outcome × lag × statistic counts.

    The source has an observed preceding gap of at least 8 ms and the full
    8 ms follow-up is observable. Same-trial peers and condition-matched repeat
    peers are evaluated at the same exact anchor time. The source index is
    excluded on both sides. Outcome is defined on the original source trace.
    """
    conditions, groups, weights, area = map(np.asarray, (conditions, groups, weights, area))
    if not (conditions.shape == groups.shape == weights.shape == (len(trials),)
            and np.all(np.isin(conditions, np.arange(N_CONDITIONS))) and np.all(np.isfinite(weights) & (weights > 0.))
            and area.ndim == 1 and np.all(np.isin(area, np.arange(len(PEER_AREAS))))
            and all(len(row) == len(area) for row in trials)):
        raise ValueError('Unexpected condition, group, weight or observed-unit design')
    conditions, area = conditions.astype(int), area.astype(int)
    trials = [tuple(np.asarray(train) for train in row) for row in trials]
    units = [np.flatnonzero(area == region) for region in range(len(PEER_AREAS))]
    pooled = [tuple(np.sort(np.concatenate([row[index] for index in indices])) if len(indices) else np.empty(0)
                    for indices in units) for row in trials]
    quiet, lower, upper, end = (round(s * hz) for s in (.008, .002, .005, WINDOW_END_S))
    lag_ticks = np.rint(np.asarray(LAGS_MS) * hz / 1_000.).astype(int)
    np.testing.assert_allclose(lag_ticks * 1_000. / hz, LAGS_MS, rtol=0., atol=1e-9)
    partners = repeat_partners(conditions, groups, weights)
    total = np.zeros((N_CONDITIONS, len(PEER_AREAS), len(PEER_AREAS), len(SOURCE_OUTCOMES),
                      len(lag_ticks) - 1, len(FIELDS)))
    for trial, row in enumerate(trials):
        shifted_rows, mixtures = partners[trial]
        for source, (tr, source_area) in enumerate(zip(row, area, strict=True)):
            gaps = np.diff(tr)
            anchors = tr[1:]
            keep = (gaps >= quiet) & (anchors >= 0) & (anchors <= end - lag_ticks[-1])
            if not np.any(keep):
                continue
            next_gap = np.r_[gaps[1:], upper][keep]
            outcome = ((next_gap >= lower) & (next_gap < upper)).astype(int)
            queries = anchors[keep, None] + lag_ticks
            target = total[conditions[trial], source_area]
            for region, indices in enumerate(units):
                opportunity = len(indices) - int(region == source_area)
                same_trial = bin_counts(pooled[trial][region], queries)
                shifted = sum(fraction * bin_counts(pooled[repeat][region], queries)
                              for repeat, fraction in zip(shifted_rows, mixtures, strict=True))
                if region == source_area:
                    same_trial -= bin_counts(tr, queries)
                    shifted -= sum(fraction * bin_counts(trials[repeat][source], queries)
                                   for repeat, fraction in zip(shifted_rows, mixtures, strict=True))
                statistics = np.stack((np.full_like(same_trial, opportunity), same_trial, shifted), axis=-1)
                np.add.at(target[region], outcome, weights[trial] * statistics)
    return total


def rates(counts):
    """Express excess peer spikes per anchor and possible peer in each bin."""
    opportunities, same, shifted = np.moveaxis(np.asarray(counts), -1, 0)
    return dict(same_trial=ratio(same, opportunities), shifted=ratio(shifted, opportunities),
                excess=ratio(same - shifted, opportunities))


def peer_timing(trials, conditions, groups, weights, area, hz):
    counts = count_peer_timing(trials, conditions, groups, weights, area, hz)
    pooled = counts.sum(axis=0)
    return json_nonfinite(dict(lag_edges_ms=LAGS_MS, source_areas=PEER_AREAS, peer_areas=PEER_AREAS,
                               source_outcomes=SOURCE_OUTCOMES, fields=FIELDS, by_condition=counts,
                               by_outcome=rates(pooled), all_outcomes=rates(pooled.sum(axis=2))))


def graph_counts(item, arms, pair, fold, fit):
    """Audit and score both the present and inherited trajectory archives."""
    present, inherited = arms, ()
    if 'prior_raw_path' in item:
        inherited = ('equal_charge_state', 'fast_packet')
        present = tuple(arm for arm in arms if arm not in inherited)
    counts = {}
    for prefix, group in (('', present), ('prior_', inherited)):
        if not group:
            continue
        path = Path(item[f'{prefix}raw_path'])
        verify_archive(path, item[f'{prefix}raw_sha256'])
        with np.load(path, allow_pickle=False) as raw:
            graph = item['graph']
            np.testing.assert_equal(raw['pair'].item(), pair)
            np.testing.assert_array_equal([raw['fold'].item(), raw['graph'].item(), raw['seed'].item()],
                                          [fold, graph, fit['test_seeds'][graph] + TEST_SEED_OFFSET])
            area = raw['area']
            np.testing.assert_array_equal(area, fit['area'])
            design = [raw[key] for key in ('conditions', 'groups', 'weights')]
            for key, actual in zip(('conditions', 'groups', 'weights'), design, strict=True):
                np.testing.assert_array_equal(actual, fit[f'sim_{key}'])
            hz = round(1. / raw['dt_s'].item())
            for arm in group:
                trials = unpack_trains(raw, arm)
                counts[arm] = count_peer_timing(trials, *design, area, hz)
    return counts


def collect_archive(report, pair):
    """Use the audited pre-existing native and initiation-arm trial designs."""
    sessions = [load_recording(name) for name in pair.split('/')]
    for data, *_ in sessions:
        np.testing.assert_equal(data['sha256'], report['config']['mat_sha256'][f"{data['name']}.mat"])
    selected = sorted((row for row in report['records'] if row['pair'] == pair), key=lambda row: row['fold'])
    np.testing.assert_array_equal([row['fold'] for row in selected], np.arange(4))
    arms = tuple(report['config']['arms'])
    counts = {arm: [] for arm in ('recorded', *arms)}
    fold_graph = []
    for row in selected:
        fold = row['fold']
        fit_path = FITS / f'{pair.replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids, area = fit['test_rows'], fit['area']
            trains = [sessions[0][1][index] + sessions[1][1][index] for index in ids]
            design = [fit[f'real_{key}'] for key in ('conditions', 'groups', 'weights')]
            for _, _, valid, native_conditions, _, native_weights, cells in sessions:
                cell_groups = {index: group for (group, _), members in cells.items() for index in members}
                np.testing.assert_array_equal(np.intersect1d(ids, valid), np.sort(ids))
                np.testing.assert_array_equal(native_conditions[ids], design[0])
                np.testing.assert_array_equal([cell_groups[index] for index in ids], design[1])
                np.testing.assert_array_equal(native_weights[ids], design[2])
            native = count_peer_timing(trains, *design, area, TICK_HZ)
            counts['recorded'].append(native)
            np.testing.assert_array_equal(sorted(entry['graph'] for entry in row['graphs']), [0, 1])
            for item in sorted(row['graphs'], key=lambda entry: entry['graph']):
                simulated = graph_counts(item, arms, pair, fold, fit)
                for arm, values in simulated.items():
                    counts[arm].append(values)
                fold_graph.append(dict(fold=fold, graph=item['graph'], counts=dict(recorded=native, **simulated)))
    return {arm: np.sum(rows, axis=0) for arm, rows in counts.items()}, fold_graph


def primary_excess(table, blocks):
    """Keep same-area peers and the fixed [1.2, 2.7) ms window."""
    indices = np.arange(len(PEER_AREAS))
    lag = table[..., PRIMARY_BIN, :]
    same_area = lag[:, indices, indices]
    sampled = (blocks @ same_area.reshape(N_CONDITIONS, -1)).reshape(len(blocks), len(PEER_AREAS), 2, len(FIELDS))
    return dict(by_outcome=rates(sampled)['excess'], all_outcomes=rates(sampled.sum(axis=2))['excess'])


def focus(counts, fold_graph, blocks):
    point = {arm: primary_excess(value, blocks) for arm, value in counts.items()}
    individual = []
    for row in fold_graph:
        scores = {arm: primary_excess(value, blocks[:1]) for arm, value in row['counts'].items()}
        individual.append(dict(fold=row['fold'], graph=row['graph'], scores={arm: {k: v[0] for k, v in value.items()}
                                                                             for arm, value in scores.items()}))

    def summarize(samples):
        return {key: dict(estimate=series[0], percentile95=np.moveaxis(np.nanpercentile(series[1:], (2.5, 97.5),
                                                                                       axis=0), 0, -1))
                for key, series in samples.items()}

    comparisons = {}
    for target, control in (('relay_packet', 'forward_only'), ('relay_packet', 'fast_packet'),
                            ('fast_packet', 'equal_charge_state')):
        if target not in point or control not in point:
            continue
        effects = {key: point[target][key] - point[control][key] for key in point['recorded']}
        errors = {key: abs(point[target][key] - reference) - abs(point[control][key] - reference)
                  for key, reference in point['recorded'].items()}
        comparisons[f'{target}_minus_{control}'] = dict(excess=summarize(effects), absolute_error=summarize(errors))
    return dict(lag_ms=LAGS_MS[PRIMARY_BIN:PRIMARY_BIN + 2],
                excess={arm: summarize(values) for arm, values in point.items()},
                comparisons=comparisons, by_fold_graph=individual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--draws', type=int, default=10000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    content = args.summary.read_bytes()
    report = json.loads(content)
    pairs = sorted('/'.join(pair) for pair in PAIRS)
    if report['status'] != 'complete' or set(report['pairs']) != set(pairs):
        raise ValueError('Expected four pairs in the completed source experiment')
    filename = 'peer_timing.json' if 'relay_packet' in report['config']['arms'] else 'peer_timing_baseline.json'
    output = args.output or OUT / filename
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=args.draws)
    blocks = np.vstack((np.ones(N_CONDITIONS), draws))
    result = {}
    for pair in pairs:
        counts, fold_graph = collect_archive(report, pair)
        result[pair] = dict(arms={arm: dict(counts=table.sum(axis=0), by_outcome=rates(table.sum(axis=0)),
                                            all_outcomes=rates(table.sum(axis=(0, 3)))) for arm, table in counts.items()},
                            same_area_primary=focus(counts, fold_graph, blocks))
        print(f'Recounted condition-shifted peer timing for {pair}', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, json_nonfinite(dict(source_summary_sha256=hashlib.sha256(content).hexdigest(),
                                    lag_edges_ms=LAGS_MS, source_areas=PEER_AREAS, peer_areas=PEER_AREAS,
                                    source_outcomes=SOURCE_OUTCOMES, fields=FIELDS, pairs=result, draws=args.draws, seed=SEED,
                                    scope='Positive lags are relative to an observed lead spike following a gap '
                                          'of at least 8 ms. Shifted peers come from all distinct same-condition '
                                          'repeat groups at unchanged stimulus-relative time. Conditional outcomes '
                                          'are labels on the original source trace. Peer opportunities exclude '
                                          'the source unit, use the same observed readout in both comparisons, and '
                                          'require complete 8 ms follow-up. Rates and errors use spikes per anchor '
                                          'per possible peer in each bin. Excess may reflect shared trial-varying '
                                          'drive. Percentile intervals describe sensitivity to condition resampling '
                                          'within each pair. Fold-by-graph scores are repeated comparisons.')))
    print(output)


if __name__ == '__main__':
    main()
