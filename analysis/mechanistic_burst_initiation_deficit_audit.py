"""Separate short-gap entry from recurrence in recorded and frozen simulated spikes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_stability import FITS, simulated_trains
from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording
from mechanistic_postreturn_transfer_audit import OUT as TRANSFER, STATE, ratio
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_burst_initiation'
EPOCH_EDGES = (-250, 0, 50, 150, 300, 500)
PRIOR_EDGES = (0, 1, 2, 5, 8, 10, 20, 40, 100)
UNKNOWN, LT_TWO, TWO_FIVE, FIVE_EIGHT, GE_EIGHT = slice(0, 1), slice(1, 3), slice(3, 4), slice(4, 5), slice(5, 10)
GROUPS = dict(unknown=UNKNOWN, below_2=LT_TWO, from_2_to_5=TWO_FIVE, from_5_to_8=FIVE_EIGHT,
              at_least_8=GE_EIGHT, at_least_5=slice(FIVE_EIGHT.start, GE_EIGHT.stop))
GAPS, OPPORTUNITIES, COMPLETE_GAPS = range(3)


def count(trials, weights, n_units, hz):
    """Index by unit, lead-spike epoch, preceding gap and statistic."""
    epoch = np.rint(np.asarray(EPOCH_EDGES) * hz / 1000).astype(int)
    prior = np.rint(np.asarray(PRIOR_EDGES) * hz / 1000).astype(int)
    short_lo, short_hi = (round(t * hz) for t in (.002, .005))
    table = np.zeros((n_units, len(epoch) - 1, len(prior) + 1, 3))
    for row, weight in zip(trials, weights, strict=True):
        for unit, train in enumerate(row):
            gap = np.diff(train)
            previous_class = np.searchsorted(prior, np.r_[-1, gap], side='right')
            next_gap = np.r_[gap, short_hi][:len(train)]
            in_bounds = (train >= epoch[0]) & (train < epoch[-1])
            end = np.where(train < 0, 0, epoch[-1])
            short = in_bounds & (next_gap >= short_lo) & (next_gap < short_hi) & (train + next_gap < end)
            opportunity = in_bounds & (train + short_hi <= end)
            time = np.searchsorted(epoch[1:], train, side='right')
            for measure, keep in ((GAPS, short), (OPPORTUNITIES, opportunity), (COMPLETE_GAPS, short & opportunity)):
                np.add.at(table[unit, :, :, measure], (time[keep], previous_class[keep]), weight)
    return table


def collect_pair(pair, records):
    sessions = [load_recording(name) for name in pair.split('/')]
    labels = [data['labels'] for data, *_ in sessions]
    area = np.repeat([0, 1], [len(x) for x in labels])
    native = simulated = repetitions = 0
    ordered = sorted(records, key=lambda item: item['fold'])
    np.testing.assert_array_equal([row['fold'] for row in ordered], np.arange(4))
    for row in ordered:
        fit_path = FITS / f'{pair.replace("/", "_")}_fold{row["fold"]}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids, weights = fit['test_rows'], fit['real_weights']
            for session in sessions:
                np.testing.assert_array_equal(session[5][ids], weights)
                np.testing.assert_array_equal(session[3][ids], fit['real_conditions'])
            np.testing.assert_array_equal(fit['area'], area)
            native_trains = [sessions[0][1][i] + sessions[1][1][i] for i in ids]
            native += count(native_trains, weights, len(area), TICK_HZ)
            repetitions += weights.sum()
            np.testing.assert_array_equal(sorted(item['graph'] for item in row['graphs']), [0, 1])
            for graph in row['graphs']:
                path = Path(graph['raw_path'])
                verify_archive(path, graph['raw_sha256'])
                with np.load(path, allow_pickle=False) as raw:
                    np.testing.assert_equal(raw['pair'].item(), pair)
                    np.testing.assert_equal(raw['fold'].item(), row['fold'])
                    np.testing.assert_equal(raw['graph'].item(), graph['graph'])
                    for key in ('conditions', 'groups', 'weights'):
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                    np.testing.assert_equal(raw['weights'].sum(), weights.sum())
                    hz = round(1. / raw['dt_s'].item())
                    simulated += .5 * count(simulated_trains(raw, STATE, graph['graph']), raw['weights'], len(area), hz)
    return native, simulated, repetitions, area, labels


def compare(native, simulated, unit_seconds):
    gap_delta = native[:, GAPS] - simulated[:, GAPS]
    results = {}
    for name, indices in GROUPS.items():
        recorded = native[indices].sum(axis=0)
        model = simulated[indices].sum(axis=0)
        results[name] = dict(recorded_gaps=recorded[GAPS], simulated_gaps=model[GAPS], missing_gaps=gap_delta[indices].sum(),
                             recorded_opportunities=recorded[OPPORTUNITIES], simulated_opportunities=model[OPPORTUNITIES],
                             recorded_complete_gaps=recorded[COMPLETE_GAPS], simulated_complete_gaps=model[COMPLETE_GAPS],
                             recorded_gap_probability=ratio(recorded[COMPLETE_GAPS], recorded[OPPORTUNITIES]),
                             simulated_gap_probability=ratio(model[COMPLETE_GAPS], model[OPPORTUNITIES]))
    total_gap = gap_delta.sum()
    safe_ref = np.divide(native[:, COMPLETE_GAPS], native[:, OPPORTUNITIES],
                         out=np.zeros(len(native)), where=native[:, OPPORTUNITIES] > 0)
    fixed_opportunity = np.dot(safe_ref, simulated[:, OPPORTUNITIES]) - simulated[:, COMPLETE_GAPS].sum()
    complete_gap = native[:, COMPLETE_GAPS].sum() - simulated[:, COMPLETE_GAPS].sum()
    return dict(recorded_gaps_per_unit_s=native[:, GAPS].sum() / unit_seconds,
                simulated_gaps_per_unit_s=simulated[:, GAPS].sum() / unit_seconds,
                recorded_gaps=native[:, GAPS].sum(), simulated_gaps=simulated[:, GAPS].sum(), missing_gaps=total_gap,
                recorded_opportunities=native[:, OPPORTUNITIES].sum(), simulated_opportunities=simulated[:, OPPORTUNITIES].sum(),
                missing_gaps_by_predecessor=gap_delta, predecessor_groups=results,
                share_deficit_previous_at_least_5=ratio(results['at_least_5']['missing_gaps'], total_gap),
                share_deficit_previous_at_least_8=ratio(results['at_least_8']['missing_gaps'], total_gap),
                share_complete_gap_deficit_at_fixed_sim_opportunities=ratio(fixed_opportunity, complete_gap))


def region_report(native, simulated, repetitions, labels):
    unit_seconds = repetitions * len(labels) / 1000
    rec, model = (counts.sum(axis=0) for counts in (native, simulated))
    post = compare(rec[1:].sum(axis=0), model[1:].sum(axis=0), 500 * unit_seconds)
    epochs = [compare(x, y, width * unit_seconds)
              for x, y, width in zip(rec, model, np.diff(EPOCH_EDGES), strict=True)]
    rec_by_unit, model_by_unit = (counts[:, 1:, :, GAPS].sum(axis=(1, 2)) for counts in (native, simulated))
    gap = rec_by_unit - model_by_unit
    return dict(post=post, epochs=epochs, post_gap_by_unit=dict(zip(labels, gap, strict=True)),
                post_recorded_gaps_by_unit=dict(zip(labels, rec_by_unit, strict=True)),
                post_simulated_gaps_by_unit=dict(zip(labels, model_by_unit, strict=True)),
                units_with_positive_deficit=int((gap > 0).sum()), share_deficit_top_three=ratio(np.sort(gap)[-3:].sum(), gap.sum()),
                effective_recorded_unit_count=ratio(rec_by_unit.sum() ** 2, np.square(rec_by_unit).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=TRANSFER / 'summary.json')
    parser.add_argument('--output', type=Path, default=OUT / 'deficit_origin.json')
    args = parser.parse_args()
    summary_bytes = args.summary.read_bytes()
    source = json.loads(summary_bytes)
    pairs = {}
    for cip, v3a in PAIRS:
        pair = f'{cip}/{v3a}'
        records = [record for record in source['records'] if record['pair'] == pair]
        native, simulated, repetitions, area, labels = collect_pair(pair, records)
        by_region = {name: region_report(native[area == i], simulated[area == i], repetitions, labels[i])
                     for i, name in enumerate((cip, v3a))}
        for key, reference in (('recorded', source['pairs'][pair]['recorded']), ('simulated', source['pairs'][pair]['arms'][STATE])):
            actual = [value['post'][f'{key}_gaps_per_unit_s'] for value in by_region.values()]
            np.testing.assert_allclose(actual, reference['short_rate'], rtol=1e-12, atol=1e-12)
        pairs[pair] = by_region
        print(f'Verified short-gap census for {pair}', flush=True)

    result = dict(summary_sha256=hashlib.sha256(summary_bytes).hexdigest(), arm=STATE,
                  epoch_edges_ms=EPOCH_EDGES, predecessor_edges_ms=PRIOR_EDGES, pairs=pairs,
                  scope='Counts are weighted equally across repetitions and average the two frozen graphs per fold. '
                        'Each interval is assigned by its lead spike, with both endpoints required within the same '
                        'pre- or post-onset observation window. Opportunity-level probabilities restrict lead spikes '
                        'to those with the next five milliseconds observable. The fixed-opportunity diagnostic applies '
                        'the native probability within each predecessor bin to the simulated exposure counts. '
                        'The strict eight-millisecond class describes observed prior spikes and omits unknown history. '
                        'These summaries describe timing in the recorded channels and do not assign cell types.')
    write(args.output, json_nonfinite(result))
    print(args.output)


if __name__ == '__main__':
    main()
