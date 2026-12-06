"""Condition-block resampling for the pair-4 short-ISI recovery comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_native_structure import TICK_HZ, load_recording
from paired_area_followup import ROOT


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_doublet_memory'
FITS = OUT.with_name('mechanistic_marginalburst')
N_CONDITIONS = 96
N_FOLDS = 4
BASE = 'prior_selected'
SEED = 20261201


def condition_counts(spikes_by_row, weights, conditions, area, hz):
    """Count all qualifying anchors and those followed by a spike at 10–20 ms."""
    table = np.zeros((N_CONDITIONS, 2, 2, 2))
    one, two, five, ten, twenty = (round(ms * hz / 1000) for ms in (1, 2, 5, 10, 20))
    end = round(.5 * hz)
    for spikes, weight, condition in zip(spikes_by_row, weights, conditions, strict=True):
        for train, region in zip(spikes, area, strict=True):
            gap = np.diff(train)
            anchors = train[1:]
            keep = ((gap >= one) & (gap < five) & (anchors >= 0) & (anchors + twenty <= end))
            previous_class = (gap[keep] >= two).astype(int)
            following = np.r_[gap[1:], twenty][np.flatnonzero(keep)]
            table[condition, region, :, 0] += weight * np.bincount(previous_class, minlength=2)
            table[condition, region, :, 1] += weight * np.bincount(
                previous_class, weights=(following >= ten) & (following < twenty), minlength=2)
    return table


def simulated_trains(raw, arm, graph):
    prefix = f'{arm}_graph{graph}_'
    relative = raw[prefix + 'spike_step'] - round(-float(raw['start_s']) / float(raw['dt_s']))
    rows = [[] for _ in raw['conditions']]
    trains = {}
    for index, (trial, unit) in enumerate(zip(raw[prefix + 'spike_trial'], raw[prefix + 'spike_unit'], strict=True)):
        trains.setdefault((trial, unit), []).append(relative[index])
    for trial, row in enumerate(rows):
        row.extend(np.asarray(trains.get((trial, unit), ()), dtype=np.int64) for unit in range(len(raw['area'])))
    return rows


def verify_counts(by_condition, matrix):
    matrix = np.asarray(matrix)[:, 1:3, :]
    expected = np.stack((matrix.sum(axis=-1), matrix[..., 4]), axis=-1)
    np.testing.assert_array_equal(by_condition.sum(axis=0), expected)


def read_counts(report):
    cip, v3a = (load_recording(name) for name in report['pair'].split('/'))
    folds = []
    fixed_arms = tuple(arm for arm in report['overall'] if arm != 'selected')
    for record in report['records']:
        fold = record['fold']
        archived = FITS / f'{report["pair"].replace("/", "_")}_fold{fold}_fit.npz'
        table = {arm: np.zeros((N_CONDITIONS, 2, 2, 2)) for arm in fixed_arms}
        with np.load(archived, allow_pickle=False) as fit:
            weights, cond, area = (fit[key] for key in ('real_weights', 'real_conditions', 'area'))
            rows = fit['test_rows']
            for recording in (cip, v3a):
                np.testing.assert_array_equal(recording[3][rows], cond)
                np.testing.assert_array_equal(recording[5][rows], weights)
            native_trains = [cip[1][i] + v3a[1][i] for i in rows]
            table['native'] = condition_counts(native_trains, weights, cond, area, TICK_HZ)
            verify_counts(table['native'], record['real_history_counts'])
            for descriptor in record['graphs']:
                graph = descriptor['graph']
                path = OUT / descriptor['raw_path']
                with path.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != descriptor['raw_sha256']:
                        raise ValueError(f'Graph archive hash changed for {path}')
                with np.load(path, allow_pickle=False) as raw:
                    assert (raw['fold'].item(), raw['graph'].item()) == (fold, graph)
                    np.testing.assert_array_equal(raw['area'], area)
                    np.testing.assert_array_equal(raw['conditions'], fit['sim_conditions'])
                    np.testing.assert_array_equal(raw['weights'], fit['sim_weights'])
                    np.testing.assert_array_equal(np.unique(raw['conditions']), np.arange(N_CONDITIONS))
                    hz = round(1 / float(raw['dt_s']))
                    for arm in fixed_arms:
                        counts = condition_counts(simulated_trains(raw, arm, graph), raw['weights'], raw['conditions'], area, hz)
                        outer = next(row for row in record['outer'] if row['arm'] == arm and row['graph'] == graph)
                        verify_counts(counts, outer['history_counts'])
                        table[arm] += counts
        table['selected'] = table[record['selected']]
        folds.append(table)
    if len(folds) != N_FOLDS or {row['fold'] for row in report['records']} != set(range(N_FOLDS)):
        raise ValueError('Expected one archive for each held-out fold')
    total = {key: sum(fold[key] for fold in folds) for key in folds[0]}
    verify_counts(total['native'], report['real_history_counts'])
    for arm in (*fixed_arms, 'selected'):
        verify_counts(total[arm], report['overall'][arm]['history_counts'])
    native = json.loads((OUT / 'native_history.json').read_text())
    selected_recordings = [next(row for row in native['recordings'] if row['recording'] == name)
                           for name in report['pair'].split('/')]
    expected = np.asarray([[[row['prior_gap'][label][field] for field in ('anchor_weight', 'late_weight')]
                            for label in ('1_to_2', '2_to_5')] for row in selected_recordings])
    np.testing.assert_array_equal(total['native'].sum(axis=0), expected)
    return total, folds


def probabilities(counts):
    return np.divide(counts[..., 1], counts[..., 0], out=np.full(counts.shape[:-1], np.nan), where=counts[..., 0] > 0)


def absolute_error(truth, candidate):
    return np.abs(candidate - truth).mean(axis=(-2, -1))


def properties(total, folds, n_draws):
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=n_draws)
    pooled = {arm: probabilities(counts.sum(axis=0)) for arm, counts in total.items()}
    bootstrap = {arm: probabilities(np.einsum('dc,cagi->dagi', draws, counts)) for arm, counts in total.items()}
    leave_condition = {arm: probabilities(counts.sum(axis=0) - counts) for arm, counts in total.items()}
    fold_probabilities = {arm: probabilities(np.stack([fold[arm].sum(axis=0) for fold in folds])) for arm in total}
    truth = pooled['native']
    all_mae = {arm: float(absolute_error(truth, value)) for arm, value in pooled.items() if arm != 'native'}

    def summarize(reference, arm):
        ref_sampled = absolute_error(bootstrap['native'], bootstrap[reference])
        delta = ref_sampled - absolute_error(bootstrap['native'], bootstrap[arm])
        leave = absolute_error(leave_condition['native'], leave_condition[reference]) - absolute_error(
            leave_condition['native'], leave_condition[arm])
        per_fold = absolute_error(fold_probabilities['native'], fold_probabilities[reference]) - absolute_error(
            fold_probabilities['native'], fold_probabilities[arm])
        return dict(reference=reference, mae=all_mae[arm], mae_reduction=all_mae[reference] - all_mae[arm],
                    condition_resampling_interval=np.nanpercentile(delta, [2.5, 97.5]).tolist(),
                    positive_draw_fraction=float(np.mean(delta[np.isfinite(delta)] > 0.)),
                    valid_draws=int(np.isfinite(delta).sum()),
                    leave_one_condition_out_range=[float(np.nanmin(leave)), float(np.nanmax(leave))],
                    per_fold_mae_reduction=per_fold.tolist())

    results = {arm: summarize(BASE, arm) for arm in all_mae if arm != BASE}
    return dict(late_probability={arm: vals.tolist() for arm, vals in pooled.items()}, baseline_mae=all_mae[BASE],
                comparisons=results, spike_trace_vs_last_gap=summarize('last_gap', 'spike_trace'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=10_000)
    args = parser.parse_args()
    summary_path = OUT / 'summary.json'
    original = summary_path.read_bytes()
    report = json.loads(original)
    total, folds = read_counts(report)
    result = dict(summary_sha256=hashlib.sha256(original).hexdigest(), pair=report['pair'], condition_count=N_CONDITIONS,
                  probability_unit='Fraction; multiply by 100 for percentage points.', prior_history_ms=[[1, 2], [2, 5]],
                  next_spike_window_ms=[10, 20], area_order=['CIP', 'V3A'], draws=args.draws, seed=SEED,
                  estimand='Unweighted mean absolute probability error across both areas and both preceding interval bins.',
                  resampling='Draw 96 condition IDs with replacement and apply the same weights to every native and simulated '
                             'trial of each condition across all four fixed folds and both simulated graphs. '
                             'Compute each probability from the aggregate numerator and denominator of that draw.',
                  interval_scope='Condition-block sensitivity conditional on this recording pair and the frozen simulator, '
                                 'fit, fold choices and recorded units. Graphs and repeated events do not count as separate animals.',
                  **properties(total, folds, args.draws))
    (OUT / 'condition_stability.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
