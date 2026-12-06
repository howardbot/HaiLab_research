"""Independently recount recovery timing and resample stimulus conditions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS, SEED, condition_counts, simulated_trains, verify_counts
from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording
from mechanistic_doublet_tail_stability import short_counts, verify_rates
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_recovery_tail50_long import FOLLOWING_MS, PRECEDING_LABELS, count_events, check_shorter_horizon
from mechanistic_slow_recovery_diagnostics import json_nonfinite


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_persistent_recovery'
PREVIOUS = OUT.with_name('mechanistic_recovery_tail50')
CONTROL = 'added_tail'
INCUMBENT = 'prior_selected'
CANDIDATES = ('transient_state', 'persistent_state', 'equal_charge_state')
ARMS = (INCUMBENT, CONTROL, *CANDIDATES)
HORIZON_EDGES = (20., 40., 50., 60., 80., 100.)
WINDOWS = ((20, 40), (40, 50), (20, 50), (50, 60), (60, 80), (80, 100), (50, 100), (20, 100))
SCORE_PREDECESSORS = slice(2, 6)
SNAPSHOT_FIELDS = ('spike_step', 'spike_trial', 'spike_unit', 'n_trials')


def align_horizon(counts):
    """Collapse the independent fine bins to the exact reported bins."""
    boundaries = [-np.inf, *FOLLOWING_MS]
    groups = np.searchsorted(HORIZON_EDGES, boundaries, side='right')
    return np.stack([counts[..., SCORE_PREDECESSORS, groups == j].sum(axis=-1)
                     for j in range(len(HORIZON_EDGES) + 1)], axis=-1)


def recount(trials, weights, conditions, area, hz):
    args = trials, weights, conditions, area, hz
    return count_events(*args, horizon=100.), condition_counts(*args), short_counts(*args)


def verify_tables(tables, horizon, history, short=None):
    np.testing.assert_array_equal(align_horizon(tables[0].sum(axis=0)), horizon)
    verify_counts(tables[1], history)
    if short is not None:
        verify_rates(tables[2], short)


def collect(report, previous, recordings, directory, previous_directory):
    if report['status'] != 'complete' or previous['status'] != 'complete' or report['pair'] != previous['pair']:
        raise ValueError('Expected complete reports from the same recording pair')
    if tuple(report['horizon_edges_ms']) != HORIZON_EDGES or set(report['overall']) != {*ARMS, 'selected'}:
        raise ValueError('Unexpected recovery arms or 100 ms scoring intervals')
    records = sorted(report['records'], key=lambda row: row['fold'])
    if [row['fold'] for row in records] != list(range(4)):
        raise ValueError('Expected one record for each held-out fold')
    earlier = {row['fold']: row for row in previous['records']}
    names = report['pair'].split('/')
    folds = []
    for record in records:
        fold = record['fold']
        old = earlier[fold]
        frozen = {row['graph']: row for row in old['graphs']}
        if len(record['graphs']) != 2 or {row['graph'] for row in record['graphs']} != {0, 1}:
            raise ValueError('Expected both held-out graph realizations per fold')
        fit_path = FITS / f'{report["pair"].replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids, area, weights, conditions = (fit[key] for key in ('test_rows', 'area', 'real_weights', 'real_conditions'))
            for name in names:
                np.testing.assert_array_equal(recordings[name][3][ids], conditions)
                np.testing.assert_array_equal(recordings[name][5][ids], weights)
            np.testing.assert_array_equal(np.unique(conditions), np.arange(N_CONDITIONS))
            native = [recordings[names[0]][1][i] + recordings[names[1]][1][i] for i in ids]
            args = native, weights, conditions, area, TICK_HZ
            table = {'native': recount(*args)}
            verify_tables(table['native'], record['real_horizon_counts'], record['real_history_counts'])
            check_shorter_horizon(args, record['real_long_counts'])
            for descriptor in record['graphs']:
                graph = descriptor['graph']
                current_path = directory / descriptor['raw_path']
                previous_path = previous_directory / frozen[graph]['raw_path']
                verify_archive(current_path, descriptor['raw_sha256'])
                verify_archive(previous_path, frozen[graph]['raw_sha256'])
                with np.load(current_path, allow_pickle=False) as raw, np.load(previous_path, allow_pickle=False) as base:
                    if (int(raw['fold']), int(raw['graph'])) != (fold, graph):
                        raise ValueError('Unexpected graph archive identity')
                    for key in ('fold', 'graph', 'seed', 'dt_s', 'start_s', 'end_s', 'area', 'synthetic_inhibitory'):
                        np.testing.assert_array_equal(raw[key], base[key])
                    np.testing.assert_array_equal(raw['area'], area)
                    for key in ('conditions', 'weights', 'groups'):
                        np.testing.assert_array_equal(raw[key], base[key])
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                    np.testing.assert_array_equal(np.unique(raw['conditions']), np.arange(N_CONDITIONS))
                    for arm, prior_arm in ((CONTROL, CONTROL), (INCUMBENT, old['selected'])):
                        for key in SNAPSHOT_FIELDS:
                            np.testing.assert_array_equal(raw[f'{arm}_graph{graph}_{key}'], base[f'{prior_arm}_graph{graph}_{key}'])
                    layout = raw['weights'], raw['conditions'], area, round(1. / float(raw['dt_s']))
                    for arm in ARMS:
                        args = simulated_trains(raw, arm, graph), *layout
                        row = next(x for x in record['outer'] if x['arm'] == arm and x['graph'] == graph)
                        counts = recount(*args)
                        verify_tables(counts, row['horizon_counts'], row['history_counts'], row['history']['events_per_unit_s'])
                        check_shorter_horizon(args, row['long_counts'])
                        if arm in table:
                            counts = tuple(a + b for a, b in zip(table[arm], counts, strict=True))
                        table[arm] = counts
        table['selected'] = table[record['selected']]
        folds.append(table)
    totals = {arm: tuple(sum(column) for column in zip(*(row[arm] for row in folds), strict=True))
              for arm in folds[0]}
    for arm, counts in totals.items():
        expected = ((report['real_horizon_counts'], report['real_history_counts'], report['real_history_events_per_unit_s'])
                    if arm == 'native' else tuple(report['overall'][arm][key]
                                                 for key in ('horizon_counts', 'history_counts', 'history_events_per_unit_s')))
        verify_tables(counts, *expected)
    return folds, totals


def fraction(hits, opportunities):
    return np.divide(hits, opportunities, out=np.full_like(opportunities, np.nan, dtype=float), where=opportunities > 0.)


def metrics(tables, aggregate):
    result = {}
    for arm, (long, late, short) in tables.items():
        bins = aggregate(align_horizon(long))
        late_mass, late_hits = np.moveaxis(aggregate(late), -1, 0)
        short_mass, short_hits = np.moveaxis(aggregate(short), -1, 0)
        exposure = bins.sum(axis=-1)
        item = {}
        for lo, hi in WINDOWS:
            start, end = (HORIZON_EDGES.index(edge) + 1 for edge in (lo, hi))
            outcomes = bins[..., start:end].sum(axis=-1)
            item[f'next_{lo}_to_{hi}_ms'] = fraction(outcomes, exposure)
            if lo == 50:
                item[f'next_{lo}_to_{hi}_ms_given_survival_50'] = fraction(outcomes, bins[..., start:].sum(axis=-1))
        item['late_10_to_20_complete_20_ms'] = fraction(late_hits, late_mass)
        item['all_2_to_5_per_unit_s'] = fraction(short_hits, short_mass)
        result[arm] = item
    for item in result.values():
        for window in ('20_to_40', '40_to_50', '20_to_50', '50_to_100'):
            key = f'next_{window}_ms'
            item[f'absolute_error_{window}'] = np.abs(item[key] - result['native'][key]).mean(axis=(-2, -1))
        item['mean_error_20_to_50_and_50_to_100'] = .5 * (item['absolute_error_20_to_50'] + item['absolute_error_50_to_100'])
        item['training_objective_error'] = np.mean([item[f'absolute_error_{span}']
                                                     for span in ('20_to_40', '40_to_50', '50_to_100')], axis=0)
    return result


def condition_stability(folds, total, draws):
    random = np.random.default_rng(SEED)
    blocks = random.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=draws)

    def pooled(array):
        return array.sum(axis=0)

    points = metrics(total, pooled)
    sampled = metrics(total, lambda array: np.tensordot(blocks, array, axes=1))
    per_fold = [metrics(row, pooled) for row in folds]
    comparisons = {}
    pairs = [(arm, CONTROL) for arm in CANDIDATES]
    pairs.extend((('persistent_state', 'transient_state'), ('equal_charge_state', 'persistent_state'),
                  ('equal_charge_state', 'transient_state'), ('selected', INCUMBENT)))
    for arm, reference in pairs:
        effects = {}
        for key in points[arm]:
            diff = sampled[arm][key] - sampled[reference][key]
            effects[key] = dict(change=points[arm][key] - points[reference][key],
                                percentile95=np.nanpercentile(diff, (2.5, 97.5), axis=0),
                                valid_draws=np.isfinite(diff).sum(axis=0),
                                by_fold=[row[arm][key] - row[reference][key] for row in per_fold])
        comparisons[f'{arm}_vs_{reference}'] = effects
    return points, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--previous', type=Path, default=PREVIOUS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--draws', type=int, default=10_000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')

    original = args.summary.read_bytes()
    report = json.loads(original)
    previous = json.loads((args.previous / 'summary.json').read_text())
    recordings = {name: load_recording(name) for pair in PAIRS for name in pair}
    folds, totals = collect(report, previous, recordings, args.summary.parent, args.previous)
    points, comparisons = condition_stability(folds, totals, args.draws)
    native = {}
    for pair in PAIRS:
        for region, name in enumerate(pair):
            meta, trains, rows, cond, _, weights, _ = recordings[name]
            area = np.full(len(meta['labels']), region, dtype=int)
            counts = count_events([trains[i] for i in rows], weights[rows], cond[rows], area, TICK_HZ, 100.).sum(axis=0)[region]
            native[name] = counts
            if name in report['pair'].split('/'):
                np.testing.assert_array_equal(counts, totals['native'][0].sum(axis=0)[region])

    output = args.output or args.summary.with_name('condition_stability.json')
    write(output, json_nonfinite(dict(
        summary_sha256=hashlib.sha256(original).hexdigest(), pair=report['pair'], area_order=['CIP', 'V3A'],
        preceding_labels_100_ms=PRECEDING_LABELS, following_edges_ms=FOLLOWING_MS,
        scored_preceding_intervals_ms=[1., 2., 5., 10., 20.], scored_following_edges_ms=HORIZON_EDGES,
        followup_ms=100, anchor_time_ms=[0, 400], condition_count=N_CONDITIONS, draws=args.draws, seed=SEED,
        scope='Whole conditions are resampled jointly across both areas, the native trials, simulated graphs and reused folds. '
              'Comparisons measure within-recording-pair condition sensitivity. Timing windows use the same complete 100 ms '
              'follow-up unless labeled 20 ms. Changes are candidate minus reference. Short rates are per unit per second.',
        point_estimates=points, comparisons=comparisons, native_recording_counts=native,
        horizon_counts={arm: values[0].sum(axis=0) for arm, values in totals.items()})))
    print(output)


if __name__ == '__main__':
    main()
