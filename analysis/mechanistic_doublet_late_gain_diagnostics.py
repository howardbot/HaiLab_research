"""Recount late next-spike intervals with a complete 50 ms follow-up."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS, SEED, condition_counts, simulated_trains, verify_counts
from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording
from mechanistic_recovery_latency_native import verify_archive, write


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_doublet_late_gain'
PREVIOUS = OUT.with_name('mechanistic_doublet_rescue')
CONTROL = 'extended_shunt'
ARMS = ('early_gain', 'late_lobe')
PRECEDING_MS = (1., 2., 5., 10., 20.)
FOLLOWING_MS = (2.5, 4.5, 5., 8., 9., 10., 12.5, 15., 17.5, 20., 25., 30., 40., 50.)
RANGES = {'2.5–4.5': (2.5, 4.5), '8–10': (8., 10.), '10–12.5': (10., 12.5),
          '10–20': (10., 20.), '17.5–20': (17.5, 20.), '20–40': (20., 40.), '40–50': (40., 50.)}
HORIZON_MS = 50.


def long_followup(trials, weights, conditions, area, hz):
    prior = np.rint(np.array(PRECEDING_MS) * hz / 1000.).astype(int)
    next_edges = np.rint(np.array(FOLLOWING_MS) * hz / 1000.).astype(int)
    clock_end = round((500. - HORIZON_MS) * hz / 1000.)
    counts = np.zeros((N_CONDITIONS, 2, len(prior) - 1, len(next_edges) + 1))
    for row, weight, condition in zip(trials, weights, conditions, strict=True):
        for train, region in zip(row, area, strict=True):
            gap = np.diff(train)
            anchors = train[1:]
            keep = (anchors >= 0) & (anchors <= clock_end) & (gap >= prior[0]) & (gap < prior[-1])
            previous = np.searchsorted(prior[1:], gap[keep], side='right')
            next_gap = np.r_[gap[1:], next_edges[-1]][np.flatnonzero(keep)]
            following = np.searchsorted(next_edges, next_gap, side='right')
            np.add.at(counts[condition, region], (previous, following), weight)
    return counts


def probability_ranges(counts):
    total = counts.sum(axis=-1)
    result = {}
    for name, (low, high) in RANGES.items():
        start, end = (FOLLOWING_MS.index(edge) + 1 for edge in (low, high))
        numerator = counts[..., start:end].sum(axis=-1)
        result[name] = np.divide(numerator, total, where=total > 0, out=np.full_like(total, np.nan))
    return result


def for_session(name, recording):
    details, spikes, rows, conditions, _, weights, _ = recording
    area = np.zeros(len(details['labels']), dtype=int)
    selected = [spikes[i] for i in rows]
    counts = long_followup(selected, weights[rows], conditions[rows], area, TICK_HZ).sum(axis=0)[0]
    return dict(name=name, by_preceding_and_following=counts, rates=probability_ranges(counts))


def collect(report, recordings):
    old = json.loads((PREVIOUS / 'summary.json').read_text())
    region_data = tuple(recordings[name] for name in report['pair'].split('/'))
    fixed_arms = tuple(arm for arm in report['overall'] if arm != 'selected')
    folds = []
    for record, previous in zip(report['records'], old['records'], strict=True):
        fold = record['fold']
        if previous['fold'] != fold:
            raise ValueError('Expected aligned previous and current folds')
        fit_path = FITS / f'{report["pair"].replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            rows = fit['test_rows']
            weights, cond, area = (fit[key] for key in ('real_weights', 'real_conditions', 'area'))
            for data in region_data:
                np.testing.assert_array_equal(data[3][rows], cond)
                np.testing.assert_array_equal(data[5][rows], weights)
            native = [region_data[0][1][i] + region_data[1][1][i] for i in rows]
            verify_counts(condition_counts(native, weights, cond, area, TICK_HZ), record['real_history_counts'])
            counts = {'native': long_followup(native, weights, cond, area, TICK_HZ)}
            counts.update({arm: np.zeros_like(counts['native']) for arm in fixed_arms})
            for descriptor, frozen in zip(record['graphs'], previous['graphs'], strict=True):
                graph = descriptor['graph']
                path = OUT / descriptor['raw_path']
                old_path = PREVIOUS / frozen['raw_path']
                verify_archive(path, descriptor['raw_sha256'])
                verify_archive(old_path, frozen['raw_sha256'])
                with np.load(path, allow_pickle=False) as raw, np.load(old_path, allow_pickle=False) as archived:
                    if (int(raw['fold']), int(raw['graph'])) != (fold, graph):
                        raise ValueError('Graph file belongs to another fold')
                    np.testing.assert_array_equal(raw['area'], area)
                    np.testing.assert_array_equal(raw['conditions'], fit['sim_conditions'])
                    np.testing.assert_array_equal(raw['weights'], fit['sim_weights'])
                    hz = round(1. / float(raw['dt_s']))
                    for arm, old_arm in (('prior_selected', previous['selected']), (CONTROL, CONTROL)):
                        for key in ('spike_step', 'spike_trial', 'spike_unit', 'n_trials'):
                            np.testing.assert_array_equal(raw[f'{arm}_graph{graph}_{key}'], archived[f'{old_arm}_graph{graph}_{key}'])
                    for arm in fixed_arms:
                        events = simulated_trains(raw, arm, graph)
                        row = next(item for item in record['outer'] if item['arm'] == arm and item['graph'] == graph)
                        args = (events, raw['weights'], raw['conditions'], area, hz)
                        verify_counts(condition_counts(*args), row['history_counts'])
                        counts[arm] += long_followup(*args)
        counts['selected'] = counts[record['selected']]
        folds.append(counts)
    if len(folds) != 4:
        raise ValueError('Expected four held-out folds')
    return folds


def compare(folds):
    total = {key: sum(fold[key] for fold in folds) for key in folds[0]}
    point = {arm: probability_ranges(counts.sum(axis=0)) for arm, counts in total.items()}
    random = np.random.default_rng(SEED)
    multiplicities = random.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=10000)
    replicas = {arm: probability_ranges(np.tensordot(multiplicities, counts, axes=(1, 0)))
                for arm, counts in total.items()}
    comparisons = {}
    for arm, reference in ((*((mode, CONTROL) for mode in ARMS), ('selected', 'prior_selected'))):
        ranges = {}
        for name in RANGES:
            sample = replicas[arm][name] - replicas[reference][name]
            ranges[name] = dict(change=point[arm][name] - point[reference][name],
                                percentile_95=np.nanpercentile(sample, (2.5, 97.5), axis=0))
        comparisons[arm] = dict(relative_to=reference, rates=ranges)
    return dict(followup_counts={arm: counts.sum(axis=0) for arm, counts in total.items()},
                rates=point, comparisons=comparisons,
                fold_rates=[{arm: probability_ranges(x.sum(axis=0)) for arm, x in f.items()} for f in folds])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-only', action='store_true', help='Recount native events without graph archives')
    parser.add_argument('--output', type=Path, default=OUT / 'late_followup.json')
    args = parser.parse_args()
    recordings = {name: load_recording(name) for pair in PAIRS for name in pair}
    native = [for_session(name, data) for name, data in recordings.items()]
    result = dict(area_order=['CIP', 'V3A'], preceding_edges_ms=PRECEDING_MS, following_edges_ms=FOLLOWING_MS,
                  followup_ms=HORIZON_MS, condition_count=N_CONDITIONS, draws=10000, seed=SEED,
                  scope='Anchor [0,450] ms with 50 ms of complete follow-up through 500 ms. Rates use all eligible '
                        'anchors in each preceding interval stratum. Terminal bin includes no next spike through 50 ms. '
                        'Archive comparison is pair 4 with four reused splits and two graph seeds per split. '
                        'Resampling treats visual conditions as paired blocks with fixed trial weights and graph seeds. '
                        'Percentile intervals describe condition sensitivity within these archives, not population uncertainty.',
                  native=native)
    if not args.native_only:
        report = json.loads((OUT / 'summary.json').read_text())
        if report['status'] != 'complete':
            raise ValueError('Retimed-pulse simulation is incomplete')
        result.update(compare(collect(report, recordings)))
        aggregate = sum(x['by_preceding_and_following'] for x in native if x['name'] == 'V3A_4')
        np.testing.assert_array_equal(result['followup_counts']['native'][1], aggregate)
    write(args.output, result)


if __name__ == '__main__':
    main()
