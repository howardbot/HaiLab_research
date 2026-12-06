"""Recount fast-pair outcomes and resample the 96 frozen stimulus conditions."""

import argparse
import hashlib
import json

import numpy as np

from mechanistic_doublet_rescue_native import OUT, PREVIOUS, TICK_HZ, load_recording, next_after_doublet, verify_archive, write
from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS, SEED, simulated_trains
from mechanistic_doublet_tail_stability import short_counts, verify_rates


REFERENCE = 'history_early'
TEST_ARMS = ('compact_shunt', 'extended_shunt')
OLD_SELECTED = 'prior_selected'
EDGES_MS = (2.5, 4.5, 5, 6.5, 9, 10, 20)


def by_condition(trials, weights, conditions, area, hz):
    edges = np.rint(np.asarray(EDGES_MS) * hz / 1_000).astype(int)
    table = np.zeros((N_CONDITIONS, 2, len(edges) + 1))
    for row, weight, condition in zip(trials, weights, conditions, strict=True):
        for train, region in zip(row, area, strict=True):
            _, following = next_after_doublet(train, hz)
            np.add.at(table[condition, region], np.searchsorted(edges, following, side='right'), weight)
    return table, short_counts(trials, weights, conditions, area, hz)


def metrics(tables, aggregate):
    results = {}
    for arm, (counts, rates) in tables.items():
        timing = aggregate(counts)
        denom, short = np.moveaxis(aggregate(rates), -1, 0)
        total = timing.sum(axis=-1)
        no_early = timing[..., 6:].sum(axis=-1)
        results[arm] = dict(
            next_at_2p5_to_4p5=timing[..., 1] / total,
            next_at_4p5_to_6p5=timing[..., 2:4].sum(axis=-1) / total,
            next_at_5_to_10=timing[..., 3:6].sum(axis=-1) / total,
            next_at_10_to_20=timing[..., 6] / total,
            survives_to_10=no_early / total,
            next_at_10_to_20_given_survival=timing[..., 6] / no_early,
            all_2_to_5_per_unit_s=short / denom,
        )
    return results


def load_verified(report):
    old = json.loads((PREVIOUS / 'summary.json').read_text())
    real = tuple(load_recording(name) for name in report['pair'].split('/'))
    arms = (REFERENCE, *TEST_ARMS, OLD_SELECTED)
    records = sorted(report['records'], key=lambda r: r['fold'])
    if report['status'] != 'complete' or [r['fold'] for r in records] != list(range(4)):
        raise ValueError('Expected four complete fast-pair rescue folds')
    all_folds = []
    for record in records:
        fold = record['fold']
        previous = old['records'][fold]
        fit_path = FITS / f'{report["pair"].replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids = fit['test_rows']
            cond, weights, area = (fit[k] for k in ('real_conditions', 'real_weights', 'area'))
            for data in real:
                np.testing.assert_array_equal(data[3][ids], cond)
                np.testing.assert_array_equal(data[5][ids], weights)
            native = by_condition([real[0][1][i] + real[1][1][i] for i in ids], weights, cond, area, TICK_HZ)
            np.testing.assert_array_equal(native[0].sum(axis=0), record['real_doublet_timing_counts'])
            counts = {'native': native}
            for descriptor in record['graphs']:
                g = descriptor['graph']
                graph_path = OUT / descriptor['raw_path']
                old_descriptor = previous['graphs'][g]
                old_path = PREVIOUS / old_descriptor['raw_path']
                verify_archive(graph_path, descriptor['raw_sha256'])
                verify_archive(old_path, old_descriptor['raw_sha256'])
                with np.load(graph_path, allow_pickle=False) as archive, np.load(old_path, allow_pickle=False) as baseline:
                    np.testing.assert_array_equal(archive['area'], area)
                    for key in ('conditions', 'weights', 'groups'):
                        np.testing.assert_array_equal(archive[key], fit[f'sim_{key}'])
                    for arm, old_arm in ((REFERENCE, REFERENCE), (OLD_SELECTED, previous['selected'])):
                        for key in ('spike_step', 'spike_trial', 'spike_unit'):
                            np.testing.assert_array_equal(archive[f'{arm}_graph{g}_{key}'], baseline[f'{old_arm}_graph{g}_{key}'])
                    layout = archive['weights'], archive['conditions'], area, round(1 / float(archive['dt_s']))
                    for arm in arms:
                        timing, short = by_condition(simulated_trains(archive, arm, g), *layout)
                        outer = next(row for row in record['outer'] if row['graph'] == g and row['arm'] == arm)
                        np.testing.assert_array_equal(timing.sum(axis=0), outer['doublet_timing_counts'])
                        verify_rates(short, outer['history']['events_per_unit_s'])
                        previous_timing, previous_short = counts.get(arm, (0., 0.))
                        counts[arm] = timing + previous_timing, short + previous_short
            counts['selected'] = counts[record['selected']]
        all_folds.append(counts)

    whole = {arm: tuple(sum(v) for v in zip(*(fold[arm] for fold in all_folds), strict=True)) for arm in all_folds[0]}
    for arm, (timing, short) in whole.items():
        expected, rates = ((report['real_doublet_timing_counts'], report['real_history_events_per_unit_s']) if arm == 'native'
                           else (report['overall'][arm]['doublet_timing_counts'], report['overall'][arm]['history_events_per_unit_s']))
        np.testing.assert_array_equal(timing.sum(axis=0), expected)
        verify_rates(short, rates)
    return all_folds, whole


def resample(folds, whole, draws):
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1 / N_CONDITIONS), size=draws)
    summed = metrics(whole, lambda a: a.sum(axis=0))
    draws = metrics(whole, lambda a: np.tensordot(weights, a, axes=1))
    per_fold = [metrics(fold, lambda a: a.sum(axis=0)) for fold in folds]
    effects = {}
    for arm, against in (*((a, REFERENCE) for a in TEST_ARMS), ('selected', OLD_SELECTED)):
        compared = {}
        for name, value in summed[arm].items():
            outcome = draws[arm][name] - draws[against][name]
            compared[name] = dict(change=value - summed[against][name], percentile95=np.percentile(outcome, [2.5, 97.5], axis=0),
                                  by_fold=[s[arm][name] - s[against][name] for s in per_fold])
        effects[f'{arm}_vs_{against}'] = compared
    return summed, effects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=10_000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    raw = (OUT / 'summary.json').read_bytes()
    report = json.loads(raw)
    folds, whole = load_verified(report)
    points, effects = resample(folds, whole, args.draws)
    write(OUT / 'condition_stability.json', dict(
        summary_sha256=hashlib.sha256(raw).hexdigest(), pair=report['pair'], area_order=['CIP', 'V3A'],
        seed=SEED, draws=args.draws, condition_count=N_CONDITIONS, doublet_preceding_ms=[1, 2],
        scope='Draw exact visual stimulus conditions jointly and retain their raw rows, cohorts and folds. '
              'Intervals describe sensitivity to condition composition within the reused pair 4 recordings.',
        units='Probabilities are fractions. Rate is short intervals per unit per second. Changes are candidate minus reference.',
        point_estimates=points, comparisons=effects))


if __name__ == '__main__':
    main()
