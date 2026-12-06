"""Check same-trial CIP–V3A coupling in the condition-balanced recording archive."""

import json
import re
from collections import defaultdict
from itertools import permutations

import numpy as np

from mechanistic_clockrefine_experiment import ROOT, assert_hash, digest, read_json, save_json
from mechanistic_crossarea_recovery import SOURCE
from mechanistic_lif_validation import LAGS, PRE_BINS, lagged_correlation, population_residuals
from mechanistic_timing_reliability import matched_rows


OUT = ROOT / 'results/mechanistic_structure_pairing'
REFERENCE = ROOT / 'results/mechanistic_structure_constraints/summary.json'
N_SHUFFLES = 4_999
SEED = 20261127
BIN_MS = 5
ZERO = int(np.flatnonzero(LAGS == 0)[0])
NEAR_LAG = np.abs(LAGS * BIN_MS) <= 5
FLANK_LAG = np.abs(LAGS * BIN_MS) >= 20
LOCAL_BINS = 50 // BIN_MS


def balanced_recordings():
    manifest_path = SOURCE / 'manifest.json'
    model_archive = json.loads(read_json(manifest_path))
    hashes = {str(manifest_path): digest(manifest_path)}
    records = defaultdict(list)
    for filename, sha in sorted(model_archive['output_fit_sha256'].items()):
        path = SOURCE / filename
        assert_hash(path, sha)
        hashes[str(path)] = sha
        with np.load(path, allow_pickle=False) as fit:
            matched, excluded = matched_rows(fit)
            selected = matched > 0
            native, _ = population_residuals(fit['real_counts5ms'], fit['real_conditions'],
                                             fit['real_groups'], fit['real_weights'], fit['area'])
            records[str(fit['pair'])].append(
                dict(fold=int(fit['fold']), counts=fit['real_counts5ms'][selected],
                     condition=fit['real_conditions'][selected], block=fit['real_groups'][selected],
                     rows=fit['test_rows'][selected], area=fit['area'], labels=fit['unit_labels'],
                     archived_design_r0=float(lagged_correlation(native, [0])[0]),
                     omitted_duplicate_rows=excluded.tolist()))
    if len(records) != 4 or any(len(value) != 4 for value in records.values()):
        raise ValueError('Expected four folds of recordings for each of four pairs')
    return records, hashes


def balanced_grid(folds):
    fields = ('counts', 'condition', 'block', 'rows')
    counts, condition, block, rows = (np.concatenate([fold[field] for fold in folds]) for field in fields)
    order = np.lexsort((condition, block))
    groups = np.unique(block)
    if (counts.shape[0] != 96 * len(groups) or len(np.unique(rows)) != len(rows)
            or not np.array_equal(condition[order], np.tile(np.arange(96), len(groups)))):
        raise ValueError('Need exactly one original row per block and condition')
    for fold in folds[1:]:
        for key in ('area', 'labels'):
            np.testing.assert_array_equal(fold[key], folds[0][key])
    return counts[order].reshape(len(groups), 96, *counts.shape[1:]), groups


def residual(grid):
    values = np.asarray(grid, dtype=float)
    return (values - values.mean(axis=0, keepdims=True) - values.mean(axis=1, keepdims=True)
            + values.mean(axis=(0, 1), keepdims=True))


def population(counts, area):
    return np.stack([counts[..., area == i].mean(axis=-1) for i in (0, 1)], axis=-1)


def lag_profile(grid):
    return lagged_correlation(grid.reshape(-1, grid.shape[-2], 2), LAGS)


def zero_lag(x, y):
    return float(np.sum(x * y) / (np.linalg.norm(x) * np.linalg.norm(y)))


def exact_block_reference(cost, maps):
    blocks = np.arange(cost.shape[0])
    scores = cost[blocks, maps].sum(axis=-1)
    observed = float(cost.trace())
    extreme = int(np.count_nonzero(np.abs(scores) >= abs(observed) - 1e-12))
    return dict(observed=observed, permutations=len(scores), two_sided_extreme=extreme,
                two_sided_p=extreme / len(scores))


def resample_pairing(grid, rng, maps):
    """Re-pair whole V3A time series; keep the visual-condition label fixed."""
    x, y = grid.transpose(3, 1, 0, 2)
    conditions, groups, _ = x.shape
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    cost = np.einsum('cgt,cht->cgh', x, y) / scale
    index = np.arange(groups)
    obs = float(cost[:, index, index].sum())
    trials = rng.random((N_SHUFFLES, conditions, groups)).argsort(axis=-1)
    shuffle = cost[np.arange(conditions)[None, :, None], index[None, None, :], trials].sum(axis=(1, 2))
    global_cost = cost.sum(axis=0)
    by_block = [float(global_cost[index, (index + k) % groups].sum()) for k in range(1, groups)]
    # Whole-block re-pairings leave all within-block trial relationships intact.
    # No original trial is re-paired to itself. Use this as a descriptive reference.
    derangements = maps[np.all(maps != index, axis=1)]
    distinct = global_cost[index, derangements].sum(axis=-1)
    np.testing.assert_allclose(obs, zero_lag(x, y), rtol=0., atol=1e-12)
    return dict(observed_r0=obs, condition_shuffle_mean=float(shuffle.mean()),
                condition_shuffle_95=np.quantile(shuffle, (.025, .975)).tolist(),
                condition_shuffle_reference_tail=float((1 + np.count_nonzero(shuffle >= obs)) / (len(shuffle) + 1)),
                whole_block_circular_shift_r0=by_block,
                whole_block_derangements=len(distinct),
                whole_block_derangement_95=np.quantile(distinct, (.025, .975)).tolist(),
                whole_block_derangement_range=[float(distinct.min()), float(distinct.max())],
                whole_block_derangement_above_observed=int(np.count_nonzero(distinct >= obs)),
                exact_whole_block=exact_block_reference(global_cost, maps))


def local_center(grid):
    blocks, conditions, _, areas = grid.shape
    windows = grid.reshape(blocks, conditions, -1, LOCAL_BINS, areas)
    return (windows - windows.mean(axis=-2, keepdims=True)).reshape(grid.shape)


def normalized_block_products(cip, v3a):
    scale = np.linalg.norm(cip) * np.linalg.norm(v3a)
    return np.einsum('bct,dct->bd', cip, v3a) / scale


def timing_contrast(grid, maps):
    # Anchor each area in turn and shift the other within the same trial. Both
    # estimates use the same number of bins at every lag, without wraparound.
    start, end = int(max(abs(LAGS))), grid.shape[2] - int(max(abs(LAGS)))
    cip, v3a = np.moveaxis(grid[:, :, start:end], -1, 0)
    costs = []
    for lag in LAGS:
        later_v3a = grid[:, :, start + lag:end + lag, 1]
        earlier_cip = grid[:, :, start - lag:end - lag, 0]
        costs.append((normalized_block_products(cip, later_v3a)
                      + normalized_block_products(earlier_cip, v3a)) / 2)
    costs = np.asarray(costs)
    lag_r = np.trace(costs, axis1=1, axis2=2)
    contrast = costs[NEAR_LAG].mean(axis=0) - costs[FLANK_LAG].mean(axis=0)
    return dict(lag_r=lag_r.tolist(), near_r=float(lag_r[NEAR_LAG].mean()),
                flank_r=float(lag_r[FLANK_LAG].mean()),
                **exact_block_reference(contrast, maps))


def drop_groups(post, area, labels):
    units = residual(post).reshape(-1, len(labels))
    totals = [units[:, area == region].sum(axis=-1) for region in (0, 1)]
    tetrodes = defaultdict(list)
    for index, label in enumerate(labels):
        prefix = re.fullmatch(r'(.+:TT\d+)_u\d+', str(label))
        if prefix is None:
            raise ValueError(f'Expected tetrode identifier in archived label {label}')
        tetrodes[prefix.group(1)].append(index)
    rows = {}
    for kind, groups in (('omit_one_unit', {str(label): [i] for i, label in enumerate(labels)}),
                         ('omit_one_tetrode', tetrodes)):
        scores = {}
        for label, indices in groups.items():
            region = int(area[indices[0]])
            if len(indices) == sum(area == region):
                raise ValueError('Cannot omit the only contributing group in an area')
            updated = totals.copy()
            updated[region] = updated[region] - units[:, indices].sum(axis=-1)
            scores[label] = zero_lag(*updated)
        rows[kind] = dict(r0_by_omission=scores, r0_range=[min(scores.values()), max(scores.values())])
    return rows


def check_pair(folds, rng):
    counts, groups = balanced_grid(folds)
    maps = np.array(list(permutations(range(len(groups)))))
    area, labels = folds[0]['area'], folds[0]['labels']
    pop = population(counts, area)
    pre, post = pop[:, :, :PRE_BINS], pop[:, :, PRE_BINS:]
    before, after = residual(pre), residual(post)
    baseline = residual(pre.mean(axis=2)).reshape(-1, 2)
    trial_count, steps = baseline.shape[0], post.shape[2]
    flat = after.reshape(trial_count, steps * 2)
    adjustment = baseline @ np.linalg.lstsq(baseline, flat, rcond=None)[0]
    adjusted = (flat - adjustment).reshape(after.shape)
    lag = lag_profile(after)
    lag_adjusted = lag_profile(adjusted)
    drops = drop_groups(counts[:, :, PRE_BINS:], area, labels)
    fold_scores = []
    for fold in folds:
        fold_counts, _ = balanced_grid([fold])
        fold_post = population(fold_counts, area)[:, :, PRE_BINS:]
        fold_scores.append(float(lag_profile(residual(fold_post))[ZERO]))
    return dict(block_labels=groups.tolist(), matched_trials=int(len(groups) * 96),
                units_by_area=np.bincount(area).tolist(),
                fold_r0=fold_scores, retained_source_rows_by_fold=[fold['rows'].tolist() for fold in folds],
                omitted_duplicate_rows_by_fold=[fold['omitted_duplicate_rows'] for fold in folds],
                post_lag_r=lag.tolist(), pre_lag_r=lag_profile(before).tolist(),
                post_baseline_adjusted_lag_r=lag_adjusted.tolist(),
                baseline_adjusted_r0=float(lag_adjusted[ZERO]),
                omitted_block_r0={int(group): float(lag_profile(residual(np.delete(post, index, axis=0)))[ZERO])
                                  for index, group in enumerate(groups)},
                **drops, pairing=resample_pairing(after, rng, maps),
                timing_specificity={
                    epoch: dict(raw=timing_contrast(grid, maps),
                                local_centered=timing_contrast(local_center(grid), maps))
                    for epoch, grid in (('pre', before), ('post', after))
                })


def main():
    records, hashes = balanced_recordings()
    hashes[str(REFERENCE)] = digest(REFERENCE)
    recorded = json.loads(read_json(REFERENCE))['real_by_pair']
    rng = np.random.default_rng(SEED)
    results = {}
    for pair, folds in records.items():
        replay = [fold['archived_design_r0'] for fold in folds]
        np.testing.assert_allclose(replay, recorded[pair]['zero_lag_by_fold'], atol=1e-12, rtol=0.)
        results[pair] = check_pair(folds, rng)
        for fold, r0 in zip(folds, results[pair]['fold_r0'], strict=True):
            if not fold['omitted_duplicate_rows']:
                np.testing.assert_allclose(r0, fold['archived_design_r0'], atol=1e-12, rtol=0.)
    result = dict(status='complete', bin_ms=BIN_MS, lag_ms=(LAGS * BIN_MS).tolist(),
                  shuffle_draws=N_SHUFFLES, seed=SEED, by_pair=results,
                  timing_specificity=dict(near_ms=(LAGS[NEAR_LAG] * BIN_MS).tolist(),
                                          flank_ms=(LAGS[FLANK_LAG] * BIN_MS).tolist(),
                                          anchor_trim_ms=int(max(abs(LAGS))) * BIN_MS,
                                          anchors=['CIP', 'V3A'],
                                          local_centering_ms=LOCAL_BINS * BIN_MS),
                  scope='Within-animal descriptive sensitivity. The within-condition randomization tail assumes '
                        'exchangeable residual trial profiles across repeat blocks. Whole-block derangements '
                        'are descriptive. Exact two-sided references include all block permutations and '
                        'assume export-block exchangeability. The timing contrast is retrospective. '
                        'Local centering may depress flank correlation and is a sensitivity check. '
                        'A nonzero same-trial residual includes shared state and possible common recording effects.',
                  input_sha256=hashes, source_sha256=digest(__file__))
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / 'summary.json', result)
    for pair, row in results.items():
        print(json.dumps(dict(pair=pair, pairing=row['pairing'], baseline_adjusted_r0=row['baseline_adjusted_r0'],
                              omitted_tetrode_range=row['omit_one_tetrode']['r0_range'])), flush=True)


if __name__ == '__main__':
    main()
