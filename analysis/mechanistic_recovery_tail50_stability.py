"""Independently recount late-tail outcomes and resample all stimulus conditions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import mechanistic_adaptive_recovery_stability as adaptive
from mechanistic_deferred_burst_model import rebind


OUT = adaptive.OUT.with_name('mechanistic_recovery_tail50')
PREVIOUS = adaptive.OUT
REFERENCE = 'amplitude_only'
INCUMBENT = 'prior_selected'
OLDER = 'extended_shunt'
CANDIDATES = ('split_tail', 'added_tail')


def load_counts(report, directory=OUT, previous_directory=PREVIOUS):
    """Verify eight graph archives, frozen comparators, and native counts."""
    extract = adaptive.paired_folds
    for name, value in (('FIXED', REFERENCE), ('INCUMBENT', INCUMBENT), ('BROAD', OLDER), ('TEST_ARMS', CANDIDATES)):
        extract = rebind(extract, name, value)
    return extract(report, directory, previous_directory)


def probability(hits, exposure):
    return np.divide(hits, exposure, out=np.full_like(exposure, np.nan), where=exposure > 0.)


def metrics(counts, aggregate):
    """Add tail conditional risk and error to the existing timing checks."""
    scores = adaptive.metrics(counts, aggregate)
    start, end = (adaptive.FOLLOWING_MS.index(ms) + 1 for ms in (40., 50.))
    for arm, (long, _, _) in counts.items():
        timing = aggregate(long)
        at_risk = timing[..., start:].sum(axis=-1)
        item = scores[arm]
        item['adaptive_timing_objective_error'] = item.pop('training_objective_error')
        item['survival_to_40_ms'] = probability(at_risk, timing.sum(axis=-1))
        item['next_40_to_50_ms_given_survival'] = probability(timing[..., start:end].sum(axis=-1), at_risk)
        item['absolute_error_40_to_50'] = np.abs(
            item['next_40_to_50_ms'] - scores['native']['next_40_to_50_ms']).mean(axis=(-2, -1))
        item['mean_error_20_to_40_and_40_to_50'] = .5 * (item['absolute_error_20_to_40'] + item['absolute_error_40_to_50'])
    return scores


def tail_counts(total):
    start, end = (adaptive.FOLLOWING_MS.index(ms) + 1 for ms in (40., 50.))
    result = {}
    for arm, (long, _, _) in total.items():
        timing = long.sum(axis=0)
        result[arm] = dict(eligible=timing.sum(axis=-1), at_risk_40=timing[..., start:].sum(axis=-1),
                           next_40_to_50=timing[..., start:end].sum(axis=-1))
    return result


def stability(folds, total, draws):
    rng = np.random.default_rng(adaptive.SEED)
    n = adaptive.N_CONDITIONS
    blocks = rng.multinomial(n, np.full(n, 1. / n), size=draws)

    def pooled(array):
        return array.sum(axis=0)

    points = metrics(total, pooled)
    sampled = metrics(total, lambda array: np.tensordot(blocks, array, axes=1))
    by_fold = [metrics(fold, pooled) for fold in folds]
    pairs = [(arm, baseline) for arm in CANDIDATES for baseline in (REFERENCE, OLDER)]
    pairs.extend((('added_tail', 'split_tail'), ('selected', INCUMBENT)))
    comparisons = {}
    for arm, baseline in pairs:
        effects = {}
        for key, value in points[arm].items():
            change = sampled[arm][key] - sampled[baseline][key]
            effects[key] = dict(change=value - points[baseline][key],
                                percentile95=np.nanpercentile(change, (2.5, 97.5), axis=0),
                                valid_draws=np.isfinite(change).sum(axis=0),
                                by_fold=[fold[arm][key] - fold[baseline][key] for fold in by_fold])
        comparisons[f'{arm}_vs_{baseline}'] = effects
    return points, comparisons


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
    folds, total = load_counts(report, args.summary.parent, args.previous)
    point_estimates, comparisons = stability(folds, total, args.draws)
    output = args.output or args.summary.with_name('condition_stability.json')
    adaptive.write(output, adaptive.json_nonfinite(dict(
        summary_sha256=hashlib.sha256(raw).hexdigest(), pair=report['pair'], area_order=['CIP', 'V3A'],
        preceding_edges_ms=adaptive.PRECEDING_MS, following_edges_ms=adaptive.FOLLOWING_MS,
        followup_ms=adaptive.HORIZON_MS, seed=adaptive.SEED, draws=args.draws,
        condition_count=adaptive.N_CONDITIONS,
        units='Probabilities and probability errors are fractions. Short rates are intervals per unit per second.',
        scope='Resample all 96 whole stimulus conditions with the same multiplicities in the real and simulated '
              'trials and all reused folds. Percentile intervals measure condition sensitivity within this recording '
              'pair. Effects are candidate minus reference. Each tail metric requires 50 ms of follow-up.',
        weighted_tail_counts=tail_counts(total), point_estimates=point_estimates, comparisons=comparisons)))
    print(output)


if __name__ == '__main__':
    main()
