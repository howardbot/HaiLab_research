"""Recount the sources of short intervals and their held-out condition sensitivity."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS, SEED, simulated_trains
from mechanistic_doublet_native_structure import ROOT, TICK_HZ, load_recording
from mechanistic_persistent_recovery_stability import align_horizon, recount, verify_tables
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_postreturn_recovery'
PREVIOUS = OUT.with_name('mechanistic_persistent_recovery')
BASE, OLDER, INCUMBENT = 'equal_charge_state', 'added_tail', 'prior_selected'
MODES = ('return_shunt', 'chain_shunt')
PREVIOUS_MS = (0, 1, 2, 5, 10, 20, 40, 50, 60, 80, 100)
CONTEXTS = ('before_any_state_in_trial', 'other_units', 'first_return_after_gate', 'same_unit_after_return')
FIELDS = ('spike_step', 'spike_trial', 'spike_unit', 'n_trials')


def origin_counts(trials, weights, area, hz, inhibitory, openings=None):
    """Classify each short interval according to the lead spike's relation to a state."""
    end = round(.500 * hz)
    two, five, fifty = (round(hz * s) for s in (.002, .005, .050))
    edges = np.rint(np.asarray(PREVIOUS_MS) * hz / 1000.).astype(int)
    output = np.zeros((2, len(CONTEXTS), len(edges) + 1, 5))
    by_train = {}
    trial_opening = np.full(len(trials), end + 1, dtype=int)
    if openings is not None:
        for due, trial, unit, _, _ in openings:
            by_train.setdefault((trial, unit), []).append(due)
            trial_opening[trial] = min(trial_opening[trial], due)
    else:
        for i, trial in enumerate(trials):
            for u, spikes in enumerate(trial):
                if inhibitory[u] or len(spikes) < 2:
                    continue
                g = np.diff(spikes)
                next_gap = np.r_[g[1:], np.inf]
                candidates = (spikes[1:] >= 0) & (spikes[1:] + fifty <= end) & (g >= round(.001 * hz))
                candidates &= (g < round(.020 * hz)) & (next_gap > fifty)
                due = spikes[1:][candidates] + fifty
                if len(due):
                    by_train[i, u] = due
                    trial_opening[i] = min(trial_opening[i], due[0])

    for i, (trial, weight) in enumerate(zip(trials, weights, strict=True)):
        for u, (spikes, region) in enumerate(zip(trial, area, strict=True)):
            gap = np.diff(spikes)
            keep = (gap >= two) & (gap < five) & (spikes[:-1] >= 0) & (spikes[1:] < end)
            anchors = spikes[:-1][keep]
            previous = np.searchsorted(edges, np.r_[-1, gap][:-1][keep], side='right')
            phase = np.minimum(anchors // round(.100 * hz), 4)
            codes = np.where(anchors < trial_opening[i], 0, 1)
            if (i, u) in by_train:
                due = np.asarray(by_train[i, u])
                eligible = np.searchsorted(due, anchors, side='left') > 0
                codes[eligible] = 3
                ret = np.searchsorted(spikes, due, side='right')
                codes[np.isin(anchors, spikes[ret[ret < len(spikes)]])] = 2
            np.add.at(output[region], (codes, previous, phase), weight)
    unit_seconds = .5 * weights.sum() * np.bincount(area, minlength=2)
    return output / unit_seconds[:, None, None, None]


def short_after_return(trials, weights, conditions, area, hz):
    """Measure 2–5 ms intervals just after a 50–100 ms return with 105 ms follow-up."""
    values = np.zeros((N_CONDITIONS, 2, 4, 2))
    edges = np.rint(np.array([1, 2, 5, 10, 20]) * hz / 1000.).astype(int)
    fifty, hundred, upper = (round(hz * s) for s in (.050, .100, .395))
    for trial, weight, condition in zip(trials, weights, conditions, strict=True):
        for spikes, region in zip(trial, area, strict=True):
            if len(spikes) < 3:
                continue
            gaps = np.diff(spikes)
            prior, after = gaps[:-1], gaps[1:]
            anchor = spikes[1:-1]
            keep = (anchor >= 0) & (anchor <= upper) & (prior >= edges[0]) & (prior < edges[-1])
            keep &= (after >= fifty) & (after < hundred)
            cat = np.searchsorted(edges[1:], prior[keep], side='right')
            following = np.r_[gaps[2:], np.inf][keep]
            hit = (following >= edges[1]) & (following < edges[2])
            np.add.at(values[condition, region, :, 0], cat, weight)
            np.add.at(values[condition, region, :, 1], cat, weight * hit)
    return values


def baseline_origin(previous):
    out = {arm: [] for arm in (OLDER, BASE)}
    for row in previous['records']:
        for descriptor in row['graphs']:
            graph = descriptor['graph']
            path = PREVIOUS / descriptor['raw_path']
            verify_archive(path, descriptor['raw_sha256'])
            with np.load(path, allow_pickle=False) as raw:
                hz = round(1. / float(raw['dt_s']))
                onset = round(-float(raw['start_s']) * hz)
                opened = raw[f'{BASE}_graph{graph}_persistent_deliveries'] - np.array([onset, 0, 0, onset, 0])
                for arm in out:
                    trials = simulated_trains(raw, arm, graph)
                    layout = raw['weights'], raw['area'], hz, raw['synthetic_inhibitory']
                    counts = origin_counts(trials, *layout, opened if arm == BASE else None)
                    match = next(entry for entry in row['outer'] if (entry['graph'], entry['arm']) == (graph, arm))
                    expected = np.asarray(match['history']['events_per_unit_s'])[:, :, 1].sum(axis=1)
                    np.testing.assert_allclose(counts.sum(axis=(1, 2, 3)), expected, atol=1e-12, rtol=1e-12)
                    out[arm].append(counts)
    return {arm: np.mean(rows, axis=0) for arm, rows in out.items()}


def verify_comparators(raw, old, base, graph):
    for key in ('conditions', 'weights', 'groups', 'fold', 'graph', 'area', 'seed', 'dt_s', 'start_s', 'end_s',
                'synthetic_inhibitory'):
        np.testing.assert_array_equal(raw[key], old[key])
    for arm, reference in ((BASE, BASE), (OLDER, OLDER), (INCUMBENT, base['selected'])):
        for field in FIELDS:
            np.testing.assert_array_equal(raw[f'{arm}_graph{graph}_{field}'], old[f'{reference}_graph{graph}_{field}'])


def collect(current, previous):
    rows = {row['fold']: row for row in previous['records']}
    recordings = [load_recording(name) for name in current['pair'].split('/')]
    if current['pair'] != previous['pair'] or current['status'] != 'complete':
        raise ValueError('Expected a completed comparison for the same recording pair')
    folds = []
    for row in sorted(current['records'], key=lambda item: item['fold']):
        fold = row['fold']
        fit_path = FITS / f'{current["pair"].replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids, weights, conditions, area = (fit[key] for key in ('test_rows', 'real_weights', 'real_conditions', 'area'))
            native = [recordings[0][1][i] + recordings[1][1][i] for i in ids]
            for recording in recordings:
                np.testing.assert_array_equal(recording[3][ids], conditions)
                np.testing.assert_array_equal(recording[5][ids], weights)
            native_args = native, weights, conditions, area, TICK_HZ
            counts = recount(*native_args)
            verify_tables(counts, row['real_horizon_counts'], row['real_history_counts'])
            table = {'native': (*counts, short_after_return(*native_args))}
            old_graphs = {item['graph']: item for item in rows[fold]['graphs']}
            for descriptor in row['graphs']:
                graph = descriptor['graph']
                path = OUT / descriptor['raw_path']
                old_path = PREVIOUS / old_graphs[graph]['raw_path']
                verify_archive(path, descriptor['raw_sha256'])
                verify_archive(old_path, old_graphs[graph]['raw_sha256'])
                with np.load(path, allow_pickle=False) as raw, np.load(old_path, allow_pickle=False) as old:
                    verify_comparators(raw, old, rows[fold], graph)
                    for key in ('conditions', 'weights', 'groups'):
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                    np.testing.assert_array_equal(raw['area'], area)
                    np.testing.assert_array_equal(np.unique(raw['conditions']), np.arange(N_CONDITIONS))
                    layout = raw['weights'], raw['conditions'], area, round(1. / float(raw['dt_s']))
                    for arm in (INCUMBENT, OLDER, BASE, *MODES):
                        args = simulated_trains(raw, arm, graph), *layout
                        counts = recount(*args)
                        events = next(x for x in row['outer'] if (x['arm'], x['graph']) == (arm, graph))
                        verify_tables(counts, events['horizon_counts'], events['history_counts'],
                                      events['history']['events_per_unit_s'])
                        counts = (*counts, short_after_return(*args))
                        if arm in table:
                            counts = tuple(a + b for a, b in zip(table[arm], counts, strict=True))
                        table[arm] = counts
        table['selected'] = table[row['selected']]
        folds.append(table)
    if len(folds) != 4:
        raise ValueError('Expected four completed folds')
    return folds


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(denominator, np.nan), where=denominator > 0)


def metrics(table, aggregate):
    long, early_late, short, secondary = (aggregate(x) for x in table)
    bins = align_horizon(long)
    mass = bins.sum(axis=-1)
    return dict(next_20_to_50_ms=ratio(bins[..., 1:3].sum(-1), mass),
                next_50_to_100_ms=ratio(bins[..., 3:6].sum(-1), mass),
                next_80_to_100_ms=ratio(bins[..., 5], mass),
                next_10_to_20_ms=ratio(early_late[..., 1], early_late[..., 0]),
                all_2_to_5_per_unit_s=ratio(short[..., 1], short[..., 0]),
                short_after_return_by_predecessor=ratio(secondary[..., 1], secondary[..., 0]),
                short_after_return=ratio(secondary[..., 1].sum(-1), secondary[..., 0].sum(-1)))


def stability(folds, draws):
    rng = np.random.default_rng(SEED)
    blocks = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=draws)
    totals = {arm: tuple(sum(value) for value in zip(*(fold[arm] for fold in folds), strict=True)) for arm in folds[0]}
    def pooled(table):
        return metrics(table, lambda array: array.sum(axis=0))

    points = {arm: pooled(table) for arm, table in totals.items()}
    sampled = {arm: metrics(table, lambda array: np.tensordot(blocks, array, axes=1)) for arm, table in totals.items()}
    comparisons = {}
    for arm, reference in ((*((arm, BASE) for arm in MODES), (MODES[1], MODES[0]), ('selected', INCUMBENT))):
        effects = {}
        for key in points[arm]:
            delta = sampled[arm][key] - sampled[reference][key]
            effects[key] = dict(change=points[arm][key] - points[reference][key],
                                percentile95=np.nanpercentile(delta, (2.5, 97.5), axis=0),
                                by_fold=[pooled(fold[arm])[key] - pooled(fold[reference])[key] for fold in folds])
        comparisons[f'{arm}_vs_{reference}'] = effects
    raw_short = {arm: table[-1].sum(axis=0) for arm, table in totals.items()}
    return dict(points=points, comparisons=comparisons, secondary_denominator_and_hits=raw_short, draws=draws,
                conditions=N_CONDITIONS, seed=SEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--output', type=Path, default=OUT / 'short_interval_origin.json')
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    previous = json.loads((PREVIOUS / 'summary.json').read_text())
    origin = baseline_origin(previous)
    output = dict(pair=previous['pair'], areas=('CIP', 'V3A'), predecessor_edges_ms=PREVIOUS_MS,
                  context_order=CONTEXTS, phase_edges_ms=(0, 100, 200, 300, 400, 500),
                  short_intervals_per_unit_s_by_context_predecessor_phase=origin,
                  equal_charge_minus_added_tail=origin[BASE] - origin[OLDER],
                  description='Same-cell gate returns are determined from recorded state openings; the added-tail arm '
                              'uses a counterfactual no-current gate at the same clock. The 2–5 ms rate census uses '
                              'intervals entirely within 0–500 ms and classifies by lead spike. Differences are descriptive '
                              'because current changes exposure and later trajectories.')
    if not args.baseline_only:
        summary_bytes = (OUT / 'summary.json').read_bytes()
        summary = json.loads(summary_bytes)
        output['summary_sha256'] = hashlib.sha256(summary_bytes).hexdigest()
        output['stability'] = stability(collect(summary, previous), args.draws)
        output['secondary_scope'] = ('Next interval in [2,5) ms directly after a [50,100) ms return from a [1,20) ms prior '
                                     'interval, with anchors from 0 through 395 ms. Conditions resampled jointly across '
                                     'arms and folds. This measures condition sensitivity within one recording pair.')
    write(args.output, json_nonfinite(output))
    print(args.output)


if __name__ == '__main__':
    main()
