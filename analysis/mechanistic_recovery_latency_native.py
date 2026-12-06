"""Recount late-recovery opportunities and resample the frozen stimulus conditions."""

import argparse
import hashlib
import json
from collections import defaultdict

import numpy as np

from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS, SEED, simulated_trains
from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording
from mechanistic_doublet_tail_stability import short_counts


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_recovery_latency'
SERIAL = OUT.with_name('mechanistic_serial_outward')
TAIL = OUT.with_name('mechanistic_doublet_tail')
ARMS = ('fixed_window', 'serial_shunt', 'serial_and_quiet_shunt')
GAP_EDGES_MS = (1, 2, 5, 8, 10, 12.5, 15, 17.5, 20)
HISTORY = ('1–2', '2–5')


def timing_rows(train, hz):
    """Return every complete post-onset anchor and its next interval bin."""
    edges = np.rint(np.array(GAP_EDGES_MS) * hz / 1000).astype(int)
    gap = np.diff(train)
    anchors = train[1:]
    keep = np.flatnonzero((gap >= edges[0]) & (gap < edges[2]) & (anchors >= 0)
                          & (anchors + edges[-1] <= round(.5 * hz)))
    future = np.r_[gap[1:], edges[-1]][keep]
    return anchors[keep], (gap[keep] >= edges[1]).astype(int), np.searchsorted(edges, future, side='right')


def verify_archive(path, expected):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError(f'Graph archive hash changed for {path}')


def exposure_counts(trains, weights, hz, keep, kinds=None, onsets=None, deliveries=None, onset=0):
    """Group weighted next-interval counts by predecessor and observed exposure."""
    table = defaultdict(lambda: np.zeros((len(HISTORY), len(GAP_EDGES_MS) + 1)))
    phase_ticks = round(.125 * hz)
    for trial, (row, weight) in enumerate(zip(trains, weights, strict=True)):
        for unit in keep:
            stamps, previous, following = timing_rows(row[unit], hz)
            for stamp, history, gap in zip(stamps, previous, following, strict=True):
                table['all'][history, gap] += weight
                table[f'phase{stamp // phase_ticks}'][history, gap] += weight
                if kinds is None:
                    continue
                key = (stamp + onset, trial, unit)
                table['synthetic I' if kinds[unit] else 'synthetic E'][history, gap] += weight
                table['shunt started' if key in onsets else 'no shunt at anchor'][history, gap] += weight
                dose = deliveries.get(key)
                table['pulse delivered' if dose is not None else 'no pulse'][history, gap] += weight
                if dose is not None:
                    band = np.searchsorted([150., 250., 319.9999], dose, side='right')
                    table[f'dose{band}'][history, gap] += weight
    return table


def metrics(counts):
    denominator = counts.sum(axis=-1)
    late = counts[..., 5:9].sum(axis=-1)
    at_risk = counts[..., 5:].sum(axis=-1)

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

    return dict(anchor_count=denominator, survival_count=at_risk, next_interval_counts=counts,
                late_chance=ratio(late, denominator), late_chance_given_survival=ratio(late, at_risk),
                pre_late_chance=ratio(counts[..., 4], denominator), first_late_chance=ratio(counts[..., 5], denominator),
                first_late_share=ratio(counts[..., 5], late))


def write(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, default=lambda a: a.tolist(), allow_nan=False) + '\n')


def predecessor_report():
    archive = json.loads((SERIAL / 'summary.json').read_text())
    tail = json.loads((TAIL / 'summary.json').read_text())
    native = {}
    for pair in PAIRS:
        for name in pair:
            data, trains, rows, _, _, weights, _ = load_recording(name)
            counts = exposure_counts([trains[i] for i in rows], weights[rows], TICK_HZ,
                                     list(range(len(data['labels']))))
            native[name] = {key: metrics(value) for key, value in counts.items()}
    models = {arm: defaultdict(lambda: np.zeros((2, len(HISTORY), len(GAP_EDGES_MS) + 1))) for arm in ARMS}
    for record, tail_record in zip(archive['records'], tail['records'], strict=True):
        for graph, tail_graph in zip(record['graphs'], tail_record['graphs'], strict=True):
            path, old_path = SERIAL / graph['raw_path'], TAIL / tail_graph['raw_path']
            verify_archive(path, graph['raw_sha256'])
            verify_archive(old_path, tail_graph['raw_sha256'])
            with np.load(path, allow_pickle=False) as raw, np.load(old_path, allow_pickle=False) as old:
                number, hz = int(raw['graph']), round(1 / float(raw['dt_s']))
                onset = round(-float(raw['start_s']) * hz)
                for arm in ARMS:
                    prefix = f'{arm}_graph{number}_'
                    trains = simulated_trains(raw, arm, number)
                    journal = (old if arm == 'fixed_window' else raw)[prefix + 'memory_deliveries']
                    deliveries = {(int(due - round(.01 * hz)), int(trial), int(unit)): dose
                                  for due, trial, unit, _, dose in journal}
                    onsets = set(map(tuple, raw[prefix + 'serial_onsets'][:, :3])) if arm != 'fixed_window' else set()
                    for area in (0, 1):
                        table = exposure_counts(trains, raw['weights'], hz, np.flatnonzero(raw['area'] == area),
                                                raw['synthetic_inhibitory'], onsets, deliveries, onset)
                        for label, value in table.items():
                            models[arm][label][area] += value
    for arm, table in models.items():
        expected = np.asarray(archive['overall'][arm]['history_counts'])[:, 1:3]
        np.testing.assert_array_equal(table['all'].sum(axis=-1), expected.sum(axis=-1))
        np.testing.assert_array_equal(table['all'][..., 5:9].sum(axis=-1), expected[..., 4])
    write(OUT / 'predecessor_opportunities.json',
          dict(pair=archive['pair'], area_order=['CIP', 'V3A'], preceding_bins_ms=HISTORY,
               following_edges_ms=GAP_EDGES_MS, pulse_dose_bins_pa=['<150', '150–250', '250–320', '320'],
               scope='Native spikes use 30 kHz stamps. Anchors start after onset with a complete 20 ms window. '
                     'Eight graphs from pair 4 contribute to each simulated arm. Simulated E/I is assigned by the model. '
                     'Exposure and dose are outcomes of spike history; subgroup comparisons are descriptive.',
               zero_denominator='Fractions with zero anchors or zero outcomes are stored as zero; check denominators.',
               native={name: counts for name, counts in native.items()},
               prior_models={arm: {label: metrics(value) for label, value in table.items()}
                             for arm, table in models.items()}))


def condition_rows(trains, weights, conditions, area, hz):
    table = np.zeros((N_CONDITIONS, 2, len(HISTORY), len(GAP_EDGES_MS) + 1))
    for row, weight, condition in zip(trains, weights, conditions, strict=True):
        for train, region in zip(row, area, strict=True):
            _, previous, following = timing_rows(train, hz)
            np.add.at(table[condition, region], (previous, following), weight)
    return table, short_counts(trains, weights, conditions, area, hz)


def verify_timing(counts, history, late):
    total = counts.sum(axis=0)
    np.testing.assert_array_equal(total.sum(axis=-1), np.array(history)[:, 1:3].sum(axis=-1))
    np.testing.assert_array_equal(total[..., 4:9], np.array(late))


def condition_outcomes(table, reduce):
    result = {}
    for arm, (counts, short) in table.items():
        outcomes = metrics(reduce(counts))
        exposure, events = np.moveaxis(reduce(short), -1, 0)
        result[arm] = {key: outcomes[key] for key in ('pre_late_chance', 'first_late_chance', 'late_chance')}
        result[arm]['all_short_rate'] = events / exposure
    return result


def resample(total, folds, draws):
    rng = np.random.default_rng(SEED)
    resamples = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1 / N_CONDITIONS), size=draws)
    point = condition_outcomes(total, lambda v: v.sum(axis=0))
    boot = condition_outcomes(total, lambda v: np.tensordot(resamples, v, axes=1))
    fold_points = [condition_outcomes(fold, lambda v: v.sum(axis=0)) for fold in folds]
    comparison = {}
    for arm, base in (('frontload', 'serial_and_quiet_shunt'), ('history_early', 'serial_and_quiet_shunt'),
                      ('selected', 'prior_selected')):
        changes = {}
        for name in point[arm]:
            delta = point[arm][name] - point[base][name]
            reps = boot[arm][name] - boot[base][name]
            changes[name] = dict(
                change=delta, percentile95=np.percentile(reps, [2.5, 97.5], axis=0),
                positive_fraction=np.mean(reps > 0, axis=0),
                by_fold=[fold[arm][name] - fold[base][name] for fold in fold_points])
        comparison[f'{arm}_vs_{base}'] = changes
    return point, comparison


def stability_report(draws):
    path = OUT / 'summary.json'
    source = path.read_bytes()
    report = json.loads(source)
    cip, v3a = (load_recording(name) for name in report['pair'].split('/'))
    arms = [arm for arm in report['overall'] if arm != 'selected']
    folds = []
    records = sorted(report['records'], key=lambda record: record['fold'])
    if report['status'] != 'complete' or [record['fold'] for record in records] != list(range(4)):
        raise ValueError('The recovery-latency audit requires four completed folds')
    for record in records:
        fit_path = FITS / f'{report["pair"].replace("/", "_")}_fold{record["fold"]}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            rows = fit['test_rows']
            for recording in (cip, v3a):
                np.testing.assert_array_equal(recording[3][rows], fit['real_conditions'])
                np.testing.assert_array_equal(recording[5][rows], fit['real_weights'])
            native_trains = [cip[1][i] + v3a[1][i] for i in rows]
            table = {'native': condition_rows(native_trains, fit['real_weights'], fit['real_conditions'],
                                               fit['area'], TICK_HZ)}
            verify_timing(table['native'][0], record['real_history_counts'], record['real_late_timing_counts'])
            for graph in record['graphs']:
                graph_path = OUT / graph['raw_path']
                verify_archive(graph_path, graph['raw_sha256'])
                number = graph['graph']
                with np.load(graph_path, allow_pickle=False) as raw:
                    np.testing.assert_array_equal(raw['area'], fit['area'])
                    for key in ('conditions', 'weights', 'groups'):
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                    hz = round(1 / float(raw['dt_s']))
                    for arm in arms:
                        trains = simulated_trains(raw, arm, number)
                        c = condition_rows(trains, raw['weights'], raw['conditions'], raw['area'], hz)
                        row = next(i for i in record['outer'] if i['graph'] == number and i['arm'] == arm)
                        verify_timing(c[0], row['history_counts'], row['late_timing_counts'])
                        table[arm] = tuple(a + b for a, b in zip(table[arm], c, strict=True)) if arm in table else c
            table['selected'] = table[record['selected']]
            folds.append(table)
    total = {arm: tuple(sum(count) for count in zip(*(f[arm] for f in folds), strict=True)) for arm in folds[0]}
    for arm, (counts, _) in total.items():
        history, late = ((report['real_history_counts'], report['real_late_timing_counts']) if arm == 'native' else
                         (report['overall'][arm]['history_counts'], report['overall'][arm]['late_timing_counts']))
        verify_timing(counts, history, late)
    points, changes = resample(total, folds, draws)
    write(OUT / 'condition_stability.json', dict(
        summary_sha256=hashlib.sha256(source).hexdigest(), pair=report['pair'], seed=SEED, draws=draws,
        area_order=['CIP', 'V3A'], preceding_bins_ms=HISTORY, condition_count=N_CONDITIONS,
        labels=dict(pre_late_chance='[8,10) ms', first_late_chance='[10,12.5) ms', late_chance='[10,20) ms'),
        scope='Draw stimulus conditions with replacement, retaining all their trials, folds and graph realizations. '
              'Late fractions divide by all qualifying anchors, not only 10-ms survivors. The intervals describe '
              'condition-sampling sensitivity within reused pair 4 data, not biological population uncertainty.',
        point_estimates=points, comparisons=changes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stability', action='store_true')
    parser.add_argument('--draws', type=int, default=10_000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    if args.stability:
        stability_report(args.draws)
    else:
        predecessor_report()


if __name__ == '__main__':
    main()
