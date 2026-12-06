"""Independently recount adaptive-recovery spikes and resample 96 conditions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_late_gain_diagnostics import FOLLOWING_MS, HORIZON_MS, PRECEDING_MS, long_followup
from mechanistic_doublet_memory_stability import (
    FITS, N_CONDITIONS, SEED, TICK_HZ, condition_counts, load_recording, simulated_trains, verify_counts,
)
from mechanistic_doublet_tail_stability import short_counts, verify_rates
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_adaptive_recovery'
PREVIOUS = OUT.with_name('mechanistic_slow_recovery')
FIXED = 'extended_shunt'
INCUMBENT = 'prior_selected'
BROAD = 'broad_slow'
TEST_ARMS = ('amplitude_only', 'history_timed')
WINDOWS = ((2.5, 4.5), (8, 10), (10, 20), (20, 25), (25, 30), (30, 40), (20, 40), (40, 50))


def recount(trains, weights, conditions, area, hz):
    """Recompute independent numerator and exposure tables on the source clock."""
    return (long_followup(trains, weights, conditions, area, hz),
            condition_counts(trains, weights, conditions, area, hz),
            short_counts(trains, weights, conditions, area, hz))


def paired_folds(report, directory=OUT, previous_directory=PREVIOUS):
    previous = json.loads((previous_directory / 'summary.json').read_bytes())
    records = sorted(report['records'], key=lambda row: row['fold'])
    previous_records = {row['fold']: row for row in previous['records']}
    if report['status'] != 'complete' or [row['fold'] for row in records] != list(range(4)):
        raise ValueError('Expected four completed folds')
    if previous['status'] != 'complete' or previous['pair'] != report['pair']:
        raise ValueError('Previous summary must be complete and use the same recording pair')
    if (tuple(report['preceding_edges_ms']), tuple(report['following_edges_ms'])) != (PRECEDING_MS, FOLLOWING_MS):
        raise ValueError('Reported history and outcome edges must equal the independent definitions')
    arms = tuple(arm for arm in report['overall'] if arm != 'selected')
    if set(arms) != {FIXED, INCUMBENT, BROAD, *TEST_ARMS}:
        raise ValueError('Unexpected adaptive comparison arms')
    native = tuple(load_recording(name) for name in report['pair'].split('/'))
    folds = []
    for record in records:
        fold = record['fold']
        earlier = previous_records[fold]
        frozen = {row['graph']: row for row in earlier['graphs']}
        if {row['graph'] for row in record['graphs']} != {0, 1} or len(record['graphs']) != 2:
            raise ValueError('Expected both graph realizations in every fold')
        fit_path = FITS / f'{report["pair"].replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids, area, weights, conditions = (fit[k] for k in ('test_rows', 'area', 'real_weights', 'real_conditions'))
            np.testing.assert_array_equal(np.unique(conditions), np.arange(N_CONDITIONS))
            for recording in native:
                np.testing.assert_array_equal(recording[3][ids], conditions)
                np.testing.assert_array_equal(recording[5][ids], weights)
            native_trains = [native[0][1][i] + native[1][1][i] for i in ids]
            native_tables = recount(native_trains, weights, conditions, area, TICK_HZ)
            np.testing.assert_array_equal(native_tables[0].sum(axis=0), record['real_long_counts'])
            verify_counts(native_tables[1], record['real_history_counts'])
            table = {'native': native_tables}
            for descriptor in record['graphs']:
                graph = descriptor['graph']
                path = directory / descriptor['raw_path']
                frozen_path = previous_directory / frozen[graph]['raw_path']
                verify_archive(path, descriptor['raw_sha256'])
                verify_archive(frozen_path, frozen[graph]['raw_sha256'])
                with np.load(path, allow_pickle=False) as raw, np.load(frozen_path, allow_pickle=False) as baseline:
                    if (int(raw['fold']), int(raw['graph'])) != (fold, graph):
                        raise ValueError('Archive does not match the stated fold and graph')
                    np.testing.assert_array_equal(raw['area'], area)
                    for key in ('conditions', 'weights', 'groups'):
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                        np.testing.assert_array_equal(raw[key], baseline[key])
                    for field in ('fold', 'graph', 'seed', 'dt_s', 'start_s', 'end_s', 'area', 'synthetic_inhibitory'):
                        np.testing.assert_array_equal(raw[field], baseline[field])
                    np.testing.assert_array_equal(np.unique(raw['conditions']), np.arange(N_CONDITIONS))
                    for arm, reference in ((FIXED, FIXED), (BROAD, BROAD), (INCUMBENT, earlier['selected'])):
                        for key in ('spike_step', 'spike_trial', 'spike_unit', 'n_trials'):
                            np.testing.assert_array_equal(raw[f'{arm}_graph{graph}_{key}'],
                                                          baseline[f'{reference}_graph{graph}_{key}'])
                    layout = raw['weights'], raw['conditions'], area, round(1 / float(raw['dt_s']))
                    for arm in arms:
                        counts = recount(simulated_trains(raw, arm, graph), *layout)
                        row = next(x for x in record['outer'] if x['arm'] == arm and x['graph'] == graph)
                        np.testing.assert_array_equal(counts[0].sum(axis=0), row['long_counts'])
                        verify_counts(counts[1], row['history_counts'])
                        verify_rates(counts[2], row['history']['events_per_unit_s'])
                        if arm in table:
                            counts = tuple(left + right for left, right in zip(table[arm], counts, strict=True))
                        table[arm] = counts
        table['selected'] = table[record['selected']]
        folds.append(table)

    total = {arm: tuple(sum(column) for column in zip(*(fold[arm] for fold in folds), strict=True))
             for arm in folds[0]}
    for arm, (timing, late, short) in total.items():
        if arm == 'native':
            expected = report['real_long_counts'], report['real_history_counts'], report['real_history_events_per_unit_s']
        else:
            row = report['overall'][arm]
            expected = row['long_counts'], row['history_counts'], row['history_events_per_unit_s']
        np.testing.assert_array_equal(timing.sum(axis=0), expected[0])
        verify_counts(late, expected[1])
        verify_rates(short, expected[2])
    return folds, total


def metrics(tables, aggregate):
    points = {}
    for arm, (long, late, short) in tables.items():
        timing = aggregate(long)
        late_mass, late_hits = np.moveaxis(aggregate(late), -1, 0)
        short_exposure, short_hits = np.moveaxis(aggregate(short), -1, 0)
        anchor_mass = timing.sum(axis=-1)
        item = {}
        for lo, hi in WINDOWS:
            start, end = (FOLLOWING_MS.index(edge) + 1 for edge in (lo, hi))
            hits = timing[..., start:end].sum(axis=-1)
            item[f'next_{lo:g}_to_{hi:g}_ms'] = np.divide(hits, anchor_mass, out=np.full_like(anchor_mass, np.nan),
                                                        where=anchor_mass > 0)
            if (lo, hi) == (20, 40):
                at_risk = timing[..., start:].sum(axis=-1)
                item['next_20_to_40_ms_given_survival'] = np.divide(hits, at_risk, out=np.full_like(at_risk, np.nan),
                                                                  where=at_risk > 0)
        item['late_10_to_20_complete_20_ms'] = np.divide(late_hits, late_mass, out=np.full_like(late_mass, np.nan),
                                                        where=late_mass > 0)
        item['all_2_to_5_per_unit_s'] = short_hits / short_exposure
        points[arm] = item
    shape_keys = ('next_20_to_25_ms', 'next_25_to_30_ms', 'next_30_to_40_ms')
    for item in points.values():
        pooled_error = np.abs(item['next_20_to_40_ms'] - points['native']['next_20_to_40_ms']).mean(axis=(-2, -1))
        shape_error = np.mean([np.abs(item[key] - points['native'][key]).mean(axis=(-2, -1))
                               for key in shape_keys], axis=0)
        item['absolute_error_20_to_40'] = pooled_error
        item['absolute_error_timing_bins'] = shape_error
        item['training_objective_error'] = .5 * (pooled_error + shape_error)
    return points


def condition_stability(folds, total, draws):
    rng = np.random.default_rng(SEED)
    blocks = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=draws)
    def as_pooled(array):
        return array.sum(axis=0)

    points = metrics(total, as_pooled)
    sampled = metrics(total, lambda array: np.tensordot(blocks, array, axes=1))
    per_fold = [metrics(fold, as_pooled) for fold in folds]
    comparisons = {}
    pairs = [(arm, against) for arm in TEST_ARMS for against in (FIXED, BROAD)]
    pairs.extend((('history_timed', 'amplitude_only'), ('selected', INCUMBENT)))
    for arm, against in pairs:
        effects = {}
        for key, value in points[arm].items():
            distribution = sampled[arm][key] - sampled[against][key]
            valid = np.isfinite(distribution).sum(axis=0)
            effects[key] = dict(change=value - points[against][key],
                                percentile95=np.nanpercentile(distribution, (2.5, 97.5), axis=0),
                                valid_draws=valid, by_fold=[fold[arm][key] - fold[against][key] for fold in per_fold])
        comparisons[f'{arm}_vs_{against}'] = effects
    return points, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=10_000)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    original = args.summary.read_bytes()
    report = json.loads(original)
    folds, total = paired_folds(report, args.summary.parent)
    points, comparisons = condition_stability(folds, total, args.draws)
    output = args.output or args.summary.with_name('condition_stability.json')
    write(output, json_nonfinite(dict(
        summary_sha256=hashlib.sha256(original).hexdigest(), pair=report['pair'], area_order=['CIP', 'V3A'],
        preceding_edges_ms=PRECEDING_MS, following_edges_ms=FOLLOWING_MS, followup_ms=HORIZON_MS,
        seed=SEED, draws=args.draws, condition_count=N_CONDITIONS,
        units='Probabilities and probability errors are fractions. The short rate is intervals per unit per second.',
        scope='Sample all 96 stimulus conditions with replacement, using the same multiplicity for each condition '
              'across native and simulated trials and all frozen folds. These intervals describe sensitivity to stimulus '
              'conditions within the reused recording pair. Changes are candidate minus reference.',
        point_estimates=points, comparisons=comparisons)))
    print(output)


if __name__ == '__main__':
    main()
