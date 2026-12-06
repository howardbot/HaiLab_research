"""Recount recovery through 100 ms after a spike on the original clocks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_late_gain_diagnostics import FOLLOWING_MS as FIFTY_MS
from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS, SEED, simulated_trains
from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_recovery_tail50'
PREVIOUS = OUT.with_name('mechanistic_adaptive_recovery')
BASE = 'amplitude_only'
OLDER = 'extended_shunt'
INCUMBENT = 'prior_selected'
ARMS = (INCUMBENT, OLDER, BASE, 'split_tail', 'added_tail')
PRECEDING_MS = (0., 1., 2., 5., 10., 20., 40., 80., 160.)
PRECEDING_LABELS = ('unknown', '<1', '1–2', '2–5', '5–10', '10–20', '20–40', '40–80', '80–160', '≥160')
FOLLOWING_MS = tuple(sorted(set(FIFTY_MS) | {42.5, 45., 47.5, 60., 80., 100.}))
WINDOWS = ((20, 40), (40, 42.5), (42.5, 45), (45, 47.5), (47.5, 50), (40, 50),
           (50, 60), (60, 80), (80, 100), (50, 100), (40, 100), (20, 100))


def count_events(trials, weights, conditions, area, hz, horizon):
    """Pool complete outcomes by trial condition, area and preceding ISI."""
    cutoffs = np.rint(np.asarray(PRECEDING_MS) * hz / 1000.).astype(int)
    edges_ms = [edge for edge in FOLLOWING_MS if edge <= horizon]
    edges = np.rint(np.asarray(edges_ms) * hz / 1000.).astype(int)
    first, end = round(-.250 * hz), round(.5 * hz)
    totals = np.zeros((N_CONDITIONS, 2, len(cutoffs) + 1, len(edges) + 1))
    for row, weight, condition in zip(trials, weights, conditions, strict=True):
        for spikes, region in zip(row, area, strict=True):
            train = spikes[(spikes >= first) & (spikes < end)]
            if len(train):
                delta = np.diff(train)
                anchors = (train >= 0) & (train <= end - edges[-1])
                before = np.searchsorted(cutoffs, np.r_[-1, delta][anchors], side='right')
                after = np.searchsorted(edges, np.r_[delta, edges[-1]][anchors], side='right')
                np.add.at(totals[condition, region], (before, after), weight)
    return totals


def check_shorter_horizon(args, expected):
    """Verify against the standard 50 ms table without comparing unequal risk sets."""
    combined = count_events(*args, horizon=50.).sum(axis=0)[:, 2:6]
    bounds = np.r_[-np.inf, [edge for edge in FOLLOWING_MS if edge <= 50.]]
    grouping = np.searchsorted(FIFTY_MS, bounds, side='right')
    standard = np.stack([combined[..., grouping == i].sum(axis=-1) for i in range(len(FIFTY_MS) + 1)], axis=-1)
    np.testing.assert_array_equal(standard, expected)


def collect(report, previous, recordings, directory, previous_directory):
    folds = []
    frozen_folds = {row['fold']: row for row in previous['records']}
    names = report['pair'].split('/')
    if report['status'] != 'complete' or previous['status'] != 'complete' or previous['pair'] != report['pair']:
        raise ValueError('Expected complete and aligned current and adaptive-recovery reports')
    for fold in sorted(report['records'], key=lambda row: row['fold']):
        number = fold['fold']
        earlier = frozen_folds[number]
        frozen_graphs = {row['graph']: row for row in earlier['graphs']}
        fit_path = FITS / f'{report["pair"].replace("/", "_")}_fold{number}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids, area, weights, conditions = (fit[key] for key in ('test_rows', 'area', 'real_weights', 'real_conditions'))
            for name in names:
                np.testing.assert_array_equal(recordings[name][3][ids], conditions)
                np.testing.assert_array_equal(recordings[name][5][ids], weights)
            native_trains = [recordings[names[0]][1][i] + recordings[names[1]][1][i] for i in ids]
            native_args = native_trains, weights, conditions, area, TICK_HZ
            check_shorter_horizon(native_args, fold['real_long_counts'])
            table = {'native': count_events(*native_args, horizon=100.)}
            if len(fold['graphs']) != 2 or {row['graph'] for row in fold['graphs']} != {0, 1}:
                raise ValueError('Expected two simulated graphs per fold')
            for descriptor in fold['graphs']:
                graph = descriptor['graph']
                old_descriptor = frozen_graphs[graph]
                current_path = directory / descriptor['raw_path']
                old_path = previous_directory / old_descriptor['raw_path']
                verify_archive(current_path, descriptor['raw_sha256'])
                verify_archive(old_path, old_descriptor['raw_sha256'])
                with (np.load(current_path, allow_pickle=False) as raw,
                      np.load(old_path, allow_pickle=False) as old):
                    if (int(raw['fold']), int(raw['graph'])) != (number, graph):
                        raise ValueError('Unexpected raw archive fold or graph identity')
                    for key in ('fold', 'graph', 'seed', 'dt_s', 'start_s', 'end_s', 'area', 'synthetic_inhibitory'):
                        np.testing.assert_array_equal(raw[key], old[key])
                    np.testing.assert_array_equal(raw['area'], area)
                    for key in ('conditions', 'weights', 'groups'):
                        np.testing.assert_array_equal(raw[key], old[key])
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                    for arm, reference in ((BASE, BASE), (OLDER, OLDER), (INCUMBENT, earlier['selected'])):
                        for field in ('spike_step', 'spike_trial', 'spike_unit', 'n_trials'):
                            np.testing.assert_array_equal(raw[f'{arm}_graph{graph}_{field}'], old[f'{reference}_graph{graph}_{field}'])
                    layout = raw['weights'], raw['conditions'], area, round(1. / float(raw['dt_s']))
                    for arm in ARMS:
                        args = (simulated_trains(raw, arm, graph), *layout)
                        row = next(row for row in fold['outer'] if row['arm'] == arm and row['graph'] == graph)
                        check_shorter_horizon(args, row['long_counts'])
                        counts = count_events(*args, horizon=100.)
                        table[arm] = table[arm] + counts if arm in table else counts
        table['selected'] = table[fold['selected']]
        folds.append(table)
    if len(folds) != 4 or {row['fold'] for row in report['records']} != set(range(4)):
        raise ValueError('Expected four aligned folds')
    return folds


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(denominator, np.nan), where=denominator > 0.)


def summarize(counts):
    total = counts.sum(axis=-1)
    output = {}
    for lo, hi in WINDOWS:
        start, end = (FOLLOWING_MS.index(edge) + 1 for edge in (lo, hi))
        outcomes = counts[..., start:end].sum(axis=-1)
        risk = counts[..., start:].sum(axis=-1)
        output[f'{lo:g}–{hi:g}'] = dict(events=outcomes, at_risk=risk, eligible=total,
                                         probability=divide(outcomes, total), conditional=divide(outcomes, risk))
    return output


def bootstrap(totals, draws):
    """Keep each stimulus-condition block aligned across all graph arms."""
    rng = np.random.default_rng(SEED)
    blocks = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=draws)
    stats = {arm: summarize(counts) for arm, counts in totals.items()}
    pairs = [('split_tail', BASE), ('added_tail', BASE), ('added_tail', 'split_tail'), ('selected', INCUMBENT)]
    output = {f'{arm}_vs_{baseline}': {} for arm, baseline in pairs}
    for window in ('20–40', '40–50', '50–100', '40–100', '20–100'):
        for kind, den_field in (('probability', 'eligible'), ('conditional', 'at_risk')):
            samples, points = {}, {}
            for arm, table in stats.items():
                row = table[window]
                num, den = row['events'], row[den_field]
                samples[arm] = divide(np.tensordot(blocks, num, axes=1), np.tensordot(blocks, den, axes=1))
                points[arm] = divide(num.sum(axis=0), den.sum(axis=0))
            for arm, baseline in pairs:
                delta = samples[arm] - samples[baseline]
                count = np.isfinite(delta).sum(axis=0)
                bounds = np.full((2, *count.shape), np.nan)
                bounds[:, count > 0] = np.nanpercentile(delta[:, count > 0], (2.5, 97.5), axis=0)
                output[f'{arm}_vs_{baseline}'][f'{window}_{kind}'] = dict(change=points[arm] - points[baseline],
                                                                       percentile95=bounds, valid_draws=count)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--previous', type=Path, default=PREVIOUS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--draws', type=int, default=10_000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')

    raw = args.summary.read_bytes()
    report = json.loads(raw)
    previous = json.loads((args.previous / 'summary.json').read_text())
    recordings = {name: load_recording(name) for pair in PAIRS for name in pair}
    folds = collect(report, previous, recordings, args.summary.parent, args.previous)
    totals = {key: sum(row[key] for row in folds) for key in folds[0]}
    native = {}
    for pair in PAIRS:
        for region, name in enumerate(pair):
            meta, trains, rows, cond, _, weights, _ = recordings[name]
            area = np.full(len(meta['labels']), region, dtype=int)
            counted = count_events([trains[i] for i in rows], weights[rows], cond[rows], area, TICK_HZ, 100.).sum(axis=0)[region]
            native[name] = dict(counts=counted, outcomes=summarize(counted))
            if name in report['pair'].split('/'):
                np.testing.assert_array_equal(counted, totals['native'].sum(axis=0)[region])

    pooled = {key: counts.sum(axis=0) for key, counts in totals.items()}
    output = args.output or args.summary.with_name('long_followup.json')
    write(output, json_nonfinite(dict(summary_sha256=hashlib.sha256(raw).hexdigest(), pair=report['pair'],
                                     area_order=['CIP', 'V3A'], preceding_edges_ms=PRECEDING_MS,
                                     preceding_labels=PRECEDING_LABELS, following_edges_ms=FOLLOWING_MS,
                                     horizon_ms=100, anchor_time_ms=[0, 400], condition_count=N_CONDITIONS,
                                     seed=SEED, draws=args.draws,
                                     scope='Every event has 100 ms of observation. The terminal category includes no spike '
                                           'within 100 ms; unknown means the first observed spike in [-250,500) ms. '
                                           'Conditional denominators are measured separately in each arm. '
                                           'Comparisons resample whole stimulus conditions with common multiplicities within the '
                                           'reused recording pair. Changes are candidate minus reference.',
                                     native_recordings=native, counts=pooled,
                                     outcomes={key: summarize(counts) for key, counts in pooled.items()},
                                     comparisons=bootstrap(totals, args.draws))))
    print(output)


if __name__ == '__main__':
    main()
