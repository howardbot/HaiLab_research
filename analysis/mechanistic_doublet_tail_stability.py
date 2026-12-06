"""Independently recount the tail comparison and resample whole stimulus conditions."""

import argparse
import hashlib
import json

import numpy as np

from mechanistic_doublet_memory_stability import (
    FITS, N_CONDITIONS, N_FOLDS, OUT as MEMORY_OUT, SEED, TICK_HZ,
    absolute_error, condition_counts, load_recording, probabilities, simulated_trains, verify_counts,
)


OUT = MEMORY_OUT.with_name('mechanistic_doublet_tail')
PERSISTENT = 'spike_trace'
CANDIDATES = ('fixed_window', 'cut_tail')
BASE = 'prior_selected'


def short_counts(spikes_by_row, weights, conditions, area, hz):
    """Per-condition counts and unit-seconds for intervals fully within [0, 500) ms."""
    table = np.zeros((N_CONDITIONS, 2, 2))
    lo, hi, end = (round(s * hz) for s in (.002, .005, .500))
    units = np.bincount(area, minlength=2)
    for row, weight, condition in zip(spikes_by_row, weights, conditions, strict=True):
        table[condition, :, 0] += weight * .5 * units
        for train, region in zip(row, area, strict=True):
            gaps = np.diff(train)
            hits = (train[:-1] >= 0) & (train[1:] < end) & (gaps >= lo) & (gaps < hi)
            table[condition, region, 1] += weight * hits.sum()
    return table


def verify_rates(counts, prior_history_rates):
    expected = np.asarray(prior_history_rates)[:, :, 1].sum(axis=1)
    np.testing.assert_allclose(probabilities(counts.sum(axis=0)), expected, rtol=1e-12, atol=1e-12)


def load_verified(report):
    pair = report['pair']
    c, v = (load_recording(name) for name in pair.split('/'))
    reference = json.loads((MEMORY_OUT / 'summary.json').read_text())
    records = sorted(report['records'], key=lambda record: record['fold'])
    if [r['fold'] for r in records] != list(range(N_FOLDS)) or report['status'] != 'complete':
        raise ValueError('The comparison must have four completed folds')
    arms = (BASE, PERSISTENT, *CANDIDATES)
    if set(report['overall']) != {*arms, 'selected'}:
        raise ValueError('Unexpected frozen comparison arms')
    folds, graphs = [], []
    for record in records:
        fold = record['fold']
        parent = reference['records'][fold]
        fit_path = FITS / f'{pair.replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            rows, area = fit['test_rows'], fit['area']
            w, cond = fit['real_weights'], fit['real_conditions']
            for recording in (c, v):
                np.testing.assert_array_equal(recording[3][rows], cond)
                np.testing.assert_array_equal(recording[5][rows], w)
            native = [c[1][i] + v[1][i] for i in rows]
            native_late = condition_counts(native, w, cond, area, TICK_HZ)
            native_short = short_counts(native, w, cond, area, TICK_HZ)
            verify_counts(native_late, record['real_history_counts'])
            counts = {'native': (native_late, native_short)}
            for desc in record['graphs']:
                graph = desc['graph']
                raw_path = OUT / desc['raw_path']
                with raw_path.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != desc['raw_sha256']:
                        raise ValueError(f'Changed graph archive {raw_path}')
                ref_path = MEMORY_OUT / parent['graphs'][graph]['raw_path']
                with (np.load(raw_path, allow_pickle=False) as raw, np.load(ref_path, allow_pickle=False) as archived):
                    assert (raw['fold'].item(), raw['graph'].item()) == (fold, graph)
                    for key in ('conditions', 'weights', 'groups'):
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                    np.testing.assert_array_equal(raw['area'], area)
                    np.testing.assert_array_equal(np.unique(raw['conditions']), np.arange(N_CONDITIONS))
                    for new, original in ((BASE, parent['selected']), (PERSISTENT, PERSISTENT)):
                        for key in ('spike_step', 'spike_trial', 'spike_unit'):
                            np.testing.assert_array_equal(raw[f'{new}_graph{graph}_{key}'],
                                                          archived[f'{original}_graph{graph}_{key}'])
                    hz = round(1 / float(raw['dt_s']))
                    graph_counts = {'native': (native_late, native_short)}
                    for arm in arms:
                        trains = simulated_trains(raw, arm, graph)
                        layout = raw['weights'], raw['conditions'], area, hz
                        late = condition_counts(trains, *layout)
                        short = short_counts(trains, *layout)
                        row = next(x for x in record['outer'] if x['arm'] == arm and x['graph'] == graph)
                        verify_counts(late, row['history_counts'])
                        verify_rates(short, row['history']['events_per_unit_s'])
                        left, right = counts.get(arm, (0., 0.))
                        counts[arm] = left + late, right + short
                        graph_counts[arm] = late, short
                    graph_counts['selected'] = graph_counts[record['selected']]
                    graphs.append((fold, graph, graph_counts))
            counts['selected'] = counts[record['selected']]
            folds.append(counts)
    total = {a: tuple(sum(fold[a][i] for fold in folds) for i in (0, 1)) for a in folds[0]}
    verify_counts(total['native'][0], report['real_history_counts'])
    verify_rates(total['native'][1], report['real_history_events_per_unit_s'])
    for arm in (*arms, 'selected'):
        verify_counts(total[arm][0], report['overall'][arm]['history_counts'])
        verify_rates(total[arm][1], report['overall'][arm]['history_events_per_unit_s'])
    return total, folds, graphs


def measure(data):
    points = {a: tuple(map(probabilities, vals)) for a, vals in data.items()}
    return {arm: (late, short, absolute_error(points['native'][0], late), np.abs(points['native'][1] - short))
            for arm, (late, short) in points.items()}


def effect(out, comparator, arm):
    other, new = out[comparator], out[arm]
    return {'late_mae_reduction': other[2] - new[2], 'short_rate_reduction': other[1] - new[1],
            'short_absolute_error_reduction': other[3] - new[3]}


def resample(total, folds, graphs, draws):
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1 / N_CONDITIONS), size=draws)
    pooled = measure({a: tuple(v.sum(axis=0) for v in vals) for a, vals in total.items()})
    sampled = measure({a: tuple(np.tensordot(weights, v, axes=1) for v in vals) for a, vals in total.items()})
    leaveout = measure({a: tuple(v.sum(axis=0) - v for v in vals) for a, vals in total.items()})
    per_fold = [measure({a: tuple(v.sum(axis=0) for v in vals) for a, vals in d.items()}) for d in folds]
    per_graph = [(f, g, measure({a: tuple(v.sum(axis=0) for v in vals) for a, vals in d.items()}))
                 for f, g, d in graphs]
    estimands = tuple(effect(pooled, PERSISTENT, 'cut_tail'))
    comparisons = {}
    for ref in (PERSISTENT, BASE):
        for arm in (*CANDIDATES, 'selected'):
            impacts = effect(pooled, ref, arm)
            distributions = effect(sampled, ref, arm)
            leave = effect(leaveout, ref, arm)
            folds = [effect(f, ref, arm) for f in per_fold]
            graphs = [(f, g, effect(d, ref, arm)) for f, g, d in per_graph]
            comparisons[f'{arm}_vs_{ref}'] = {
                e: dict(change=impacts[e].tolist(), percentile95=np.nanpercentile(distributions[e], [2.5, 97.5], axis=0).tolist(),
                        valid_draws=np.isfinite(distributions[e]).sum(axis=0).tolist(),
                        positive_fraction=np.nanmean(np.where(np.isfinite(distributions[e]), distributions[e] > 0, np.nan), axis=0).tolist(),
                        leaveout_range=[np.nanmin(leave[e], axis=0).tolist(), np.nanmax(leave[e], axis=0).tolist()],
                        by_fold=[value[e].tolist() for value in folds],
                        by_graph=[dict(fold=f, graph=g, change=x[e].tolist()) for f, g, x in graphs])
                for e in estimands
            }
    metrics = ('late_probability', 'short_rate', 'late_mae', 'short_absolute_error')
    return dict(point_estimates={a: dict(zip(metrics, (x.tolist() for x in vals), strict=True)) for a, vals in pooled.items()},
                comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=10_000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    raw = (OUT / 'summary.json').read_bytes()
    report = json.loads(raw)
    total, folds, graphs = load_verified(report)
    result = dict(summary_sha256=hashlib.sha256(raw).hexdigest(), pair=report['pair'], seed=SEED, draws=args.draws,
                  area_order=['CIP', 'V3A'], condition_count=N_CONDITIONS, predecessor_bins_ms=[[1, 2], [2, 5]],
                  late_window_ms=[10, 20], short_window_ms=[2, 5], observation_ms=[0, 500],
                  units='Probabilities are fractions. Short intervals are per unit per second.',
                  positivity='Positive changes favor the named arm for error reductions and indicate fewer short intervals for rate reduction.',
                  resampling='Draw condition IDs jointly and keep all trial rows and simulated graphs/folds within each sampled ID.',
                  scope='Conditional on this recording pair and frozen trial/graph/fold cohorts.',
                  **resample(total, folds, graphs, args.draws))
    output = OUT / 'condition_stability.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
