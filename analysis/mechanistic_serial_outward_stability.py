"""Verify the serial recovery replay and quantify changes across 96 conditions."""

import argparse
import hashlib
import json
from types import FunctionType

import numpy as np

import mechanistic_doublet_tail_stability as prior
from mechanistic_serial_outward_model import MODES


OUT = prior.OUT.with_name('mechanistic_serial_outward')
BASE = 'prior_selected'
FIXED = 'fixed_window'
ARMS = (BASE, FIXED, *MODES)
PREVIOUS_INDICES = [3, 4, 7]
PREVIOUS_BINS = ('2–5', '5–10', '≥50')


def transitions(trains, weights, conditions, area, hz):
    """Count predecessor exposure and 2–5/5–10 ms following events per condition."""
    lo, middle, hi, quiet, end = (round(t * hz) for t in (.002, .005, .010, .050, .500))
    table = np.zeros((prior.N_CONDITIONS, 2, len(PREVIOUS_BINS), 3))
    for row, weight, condition in zip(trains, weights, conditions, strict=True):
        for stamps, region in zip(row, area, strict=True):
            gap = np.diff(stamps)
            inside = (stamps[1:-1] >= 0) & (stamps[2:] < end)
            before, after = gap[:-1][inside], gap[1:][inside]
            history = ((before >= lo) & (before < middle), (before >= middle) & (before < hi), before >= quiet)
            short, medium = (after >= lo) & (after < middle), (after >= middle) & (after < hi)
            for index, take in enumerate(history):
                table[condition, region, index] += weight * np.array([take.sum(), (take & short).sum(), (take & medium).sum()])
    return table


def shoulder_counts(report):
    """Recount every arm, keeping condition IDs aligned within each graph."""
    pair = report['pair']
    cip, v3a = (prior.load_recording(name) for name in pair.split('/'))
    totals = {}
    for record in report['records']:
        fold = record['fold']
        path = prior.FITS / f'{pair.replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(path, allow_pickle=False) as fit:
            area = fit['area']
            trial_rows = fit['test_rows']
            native = [cip[1][i] + v3a[1][i] for i in trial_rows]
            increments = {'native': transitions(native, fit['real_weights'], fit['real_conditions'], area, prior.TICK_HZ)}
        for graph in record['graphs']:
            number = graph['graph']
            with np.load(OUT / graph['raw_path'], allow_pickle=False) as raw:
                layout = raw['weights'], raw['conditions'], area, round(1 / float(raw['dt_s']))
                for arm in ARMS:
                    trains = prior.simulated_trains(raw, arm, number)
                    counts = transitions(trains, *layout)
                    increments[arm] = increments.get(arm, 0.) + counts
        increments['selected'] = increments[record['selected']]
        for arm, counts in increments.items():
            totals[arm] = totals.get(arm, 0.) + counts
    return totals


def report_metrics(data, redistribution, transform):
    collapsed = {a: tuple(transform(v) for v in vals) for a, vals in data.items()}
    originals = prior.measure(collapsed)
    result = {}
    for arm, (late, short, late_mae, short_error) in originals.items():
        histories = transform(redistribution[arm])
        seconds = collapsed[arm][1][..., 0]
        history_rates = histories[..., 1:] / seconds[..., None, None]
        eligible = histories[..., :1]
        fraction = np.divide(histories[..., 1:], eligible, out=np.zeros_like(history_rates), where=eligible > 0)
        result[arm] = dict(late_probability=late, short_rate=short, late_mae=late_mae, short_absolute_error=short_error,
                           sequence_rate=history_rates, sequence_probability=fraction)
    return result


def summaries(total, folds, graphs, redistribution, draws):
    rng = np.random.default_rng(prior.SEED)
    weights = rng.multinomial(prior.N_CONDITIONS, np.full(prior.N_CONDITIONS, 1 / prior.N_CONDITIONS), size=draws)
    points = report_metrics(total, redistribution, lambda v: v.sum(axis=0))
    ranges = report_metrics(total, redistribution, lambda v: np.tensordot(weights, v, axes=1))
    fold_metrics = [prior.measure(pooled_counts(row)) for row in folds]
    graph_metrics = [(f, g, prior.measure(pooled_counts(row))) for f, g, row in graphs]
    comparisons = {}
    for comparator in (FIXED, BASE):
        for arm in (*MODES, 'selected'):
            key = f'{arm}_vs_{comparator}'
            result = {}
            for metric in ('late_mae', 'short_rate', 'short_absolute_error', 'sequence_rate', 'sequence_probability'):
                change = points[comparator][metric] - points[arm][metric]
                sampled = ranges[comparator][metric] - ranges[arm][metric]
                result[f'{metric}_reduction'] = dict(change=change.tolist(),
                                                     percentile95=np.nanpercentile(sampled, [2.5, 97.5], axis=0).tolist(),
                                                     positive_fraction=np.nanmean(sampled > 0, axis=0).tolist())
            result['by_fold'] = [dict((name, value.tolist()) for name, value in
                                      prior.effect(row, comparator, arm).items()) for row in fold_metrics]
            result['by_graph'] = [dict(fold=f, graph=g, **{name: value.tolist() for name, value in
                                       prior.effect(row, comparator, arm).items()}) for f, g, row in graph_metrics]
            comparisons[key] = result
    return dict(point_estimates={a: {metric: value.tolist() for metric, value in arm.items()}
                                 for a, arm in points.items()}, comparisons=comparisons)


def pooled_counts(counts):
    return {arm: tuple(v.sum(axis=0) for v in values) for arm, values in counts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=10_000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    raw = (OUT / 'summary.json').read_bytes()
    report = json.loads(raw)
    # Preserve the previous validator and replace only the archive identities.
    recount = FunctionType(prior.load_verified.__code__, {**prior.load_verified.__globals__, 'OUT': OUT,
                           'MEMORY_OUT': prior.OUT, 'PERSISTENT': FIXED, 'CANDIDATES': MODES},
                           prior.load_verified.__name__)
    total, folds, graphs = recount(report)
    shoulder = shoulder_counts(report)
    measured = summaries(total, folds, graphs, shoulder, args.draws)
    for arm, points in measured['point_estimates'].items():
        if arm == 'native':
            expected = report['real_sequence_rates']
        else:
            expected = report['overall'][arm]['sequence_rates']
        np.testing.assert_allclose(np.asarray(points['sequence_rate'])[..., 0], np.asarray(expected)[:, PREVIOUS_INDICES],
                                   atol=1e-12, rtol=0.)
    data = dict(summary_sha256=hashlib.sha256(raw).hexdigest(), pair=report['pair'], seed=prior.SEED, draws=args.draws,
                area_order=['CIP', 'V3A'], condition_count=prior.N_CONDITIONS, predecessor_bins_ms=PREVIOUS_BINS,
                following_bins_ms=['2–5', '5–10'], units='Fractions or intervals per observed unit per second.',
                sequence_scope='The predecessor may begin before onset. Both endpoints of the following interval are in [0, 500) ms.',
                resampling='Draw condition IDs together and retain the associated trials, simulated graphs and folds.',
                scope='Conditional on this recording pair and frozen trial and graph cohorts; comparisons subtract the named arm from the comparator.',
                **measured)
    output = OUT / 'condition_stability.json'
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print(output)


if __name__ == '__main__':
    main()
