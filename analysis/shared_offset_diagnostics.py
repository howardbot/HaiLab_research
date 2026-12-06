"""Plan B: is the slow component one shared offset? See publication/analysis_plan.md.

Pre-specified on 2026-10-21, before running. Exploratory and post hoc; blocks follow
export order, which is not verified chronology. No result here identifies a causal
source (shared physiology, shared hardware and task history are not separated).
Methods adapted from the user's marmoset project: cross-validated dPCA-style
marginals, offset-direction removal with random-direction and recenter controls,
and exact order permutation.
Run: OPENBLAS_NUM_THREADS=1 python analysis/shared_offset_diagnostics.py
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/hailab-matplotlib')
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paired_area_followup import ROOT, PAIRS, load, rates, design, residual, corr, bh
from slow_component_diagnostics import raw_groups
from tuning_shared_variability import table

OUT = ROOT / 'results' / 'shared_offset_diagnostics'
SEED, PARTITIONS, PERMUTATIONS, RANDOM_PER_PARTITION = 20261021, 200, 1000, 5
EDGES = np.linspace(-.5, .5, 21)  # twenty 50 ms bins around EID 118
BIN = .05
EARLY, LATE = (0, 1), (6, 7)  # first two and last two complete blocks
SHAPE_LIMIT, SUFFICIENCY_LIMIT, MIN_RECENTER_DROP = .25, .75, .10


def bin_counts(rel):
    """Half-open [edge_k, edge_k+1) counts of spike times relative to EID 118."""
    k = np.searchsorted(EDGES, np.asarray(rel, float), side='right') - 1
    return np.bincount(k[(k >= 0) & (k < len(EDGES) - 1)], minlength=len(EDGES) - 1)


def binned(s, rows):
    """trials x units x bins, Hz."""
    out = np.zeros((len(rows), len(s['labels']), len(EDGES) - 1))
    for n, i in enumerate(rows):
        for j, sp in enumerate(s['spikes'][i]):
            out[n, j] = bin_counts(sp - s['ev'][118][i])
    return out / BIN


def marginals(X):
    """X: ... x blocks x units x bins -> (flat block offset, block x time), same shape."""
    Xc = X - X.mean(axis=-3, keepdims=True)
    block = Xc.mean(axis=-1, keepdims=True)
    return np.broadcast_to(block, Xc.shape), Xc - block


def matched_partitions(rng, n_cond, n):
    """n random equal splits of the conditions; the same split is used in every block."""
    masks = np.zeros((n, n_cond), bool)
    for k in range(n):
        masks[k, rng.permutation(n_cond)[:n_cond // 2]] = True
    return masks


def cv_energy(cells, masks):
    """Cross-validated energy of (block, block x time) from matched condition halves.

    cells: conditions x blocks x units x bins. Within a half every block has the same
    conditions, so condition effects cancel in both marginals; the two halves share no
    trials, so the product of their marginals is unbiased for the signal energy.
    """
    w = masks.astype(float)
    flat = cells.reshape(len(cells), -1)
    shape = (len(masks),) + cells.shape[1:]
    a = ((w @ flat) / w.sum(1, keepdims=True)).reshape(shape)
    b = (((1 - w) @ flat) / (1 - w).sum(1, keepdims=True)).reshape(shape)
    return np.array([np.sum(x * y, axis=(1, 2, 3)).mean() for x, y in zip(marginals(a), marginals(b))])


def permute_blocks(cells, rng):
    """Shuffle each condition's block cells; every block stays condition-balanced."""
    order = np.argsort(rng.random(cells.shape[:2]), axis=1)
    return cells[np.arange(len(cells))[:, None], order]


def gain_share(cells):
    """Descriptive share of block x time energy fitted by a per-unit, per-block gain."""
    X = cells.mean(0)
    _, inter = marginals(X)
    mean = X.mean(0)
    shape = mean - mean.mean(1, keepdims=True)
    gain = np.einsum('bjt,jt->bj', inter, shape) / np.maximum((shape * shape).sum(1), 1e-12)
    fit = gain[:, :, None] * shape[None]
    return float((fit ** 2).sum() / (inter ** 2).sum())


def exact_corr_p(x, y):
    """Pearson r and exact two-sided p over every ordering of y."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    perms = y[np.array(list(itertools.permutations(range(len(y)))))]
    xc, pc = x - x.mean(), perms - perms.mean(1, keepdims=True)
    null = (pc @ xc) / np.sqrt((xc * xc).sum() * (pc * pc).sum(1))
    r = corr(x, y)
    return r, float(np.mean(np.abs(null) >= abs(r) - 1e-12))


def remove_block_means(X, blocks, direction=None):
    """Subtract block means in every unit direction, or only along one unit vector.

    Trial-to-trial fluctuations are kept; only the slow block means are removed.
    """
    means = np.array([X[blocks == b].mean(0) for b in range(blocks.max() + 1)])[blocks]
    if direction is None:
        return X - means
    return X - np.outer(means @ direction, direction)


def shift_direction(X, blocks):
    d = X[np.isin(blocks, LATE)].mean(0) - X[np.isin(blocks, EARLY)].mean(0)
    return d / np.linalg.norm(d)


def readouts(X, Y):
    """Cross-area r of population means, and mean r over all unit pairs."""
    Xz, Yz = (X - X.mean(0)) / X.std(0), (Y - Y.mean(0)) / Y.std(0)
    return corr(X.mean(1), Y.mean(1)), float(np.mean(Xz.T @ Yz / len(X)))


def unit_vector(rng, n):
    v = rng.normal(size=n)
    return v / np.linalg.norm(v)


def offset_shape(name, Z, cidx, blocks, masks, rng):
    """B1 for one area. Z: trials x units x bins, z-scored."""
    cells = np.zeros((cidx.max() + 1, blocks.max() + 1) + Z.shape[1:])
    count = np.zeros(cells.shape[:2])
    np.add.at(cells, (cidx, blocks), Z)
    np.add.at(count, (cidx, blocks), 1)
    assert np.all(count > 0)
    cells /= count[:, :, None, None]
    size = cells[0].size
    observed = cv_energy(cells, masks) / size
    null = np.array([cv_energy(permute_blocks(cells, rng), masks) for _ in range(PERMUTATIONS)]) / size
    p = (1 + (null >= observed).sum(0)) / (1 + PERMUTATIONS)
    raw = [float(np.sum(m ** 2) / size) for m in marginals(cells.mean(0))]
    total = max(observed.sum(), 1e-12)
    offsets = marginals(cells.mean(0))[0][:, :, 0]  # blocks x units
    row = dict(area=name, n_units=Z.shape[1], cv_block_var=float(observed[0]), cv_block_x_time_var=float(observed[1]),
               shape_fraction=float(observed[1] / total) if observed.sum() > 0 else np.nan,
               p_block=float(p[0]), p_block_x_time=float(p[1]),
               null_block_p95=float(np.quantile(null[:, 0], .95)), null_block_x_time_p95=float(np.quantile(null[:, 1], .95)),
               raw_block_var=raw[0], raw_block_x_time_var=raw[1], gain_share_descriptive=gain_share(cells),
               late_minus_early_z=float(offsets[list(LATE)].mean() - offsets[list(EARLY)].mean()))
    return row, offsets


def leading_scores(offsets):
    _, _, vt = np.linalg.svd(offsets, full_matrices=False)
    v = vt[0] if vt[0].sum() >= 0 else -vt[0]
    return offsets @ v


def offset_removal(xr, yr, cidx, blocks, masks, rng):
    """B3: recenter, drift 1-D (direction from the other half) and random 1-D removal."""
    rows = []
    for k, mask in enumerate(masks):
        halves = [mask[cidx], ~mask[cidx]]
        out = {key: [np.empty_like(xr), np.empty_like(yr)] for key in ['recenter', 'drift']}
        rand_dirs = [(unit_vector(rng, xr.shape[1]), unit_vector(rng, yr.shape[1])) for _ in range(RANDOM_PER_PARTITION)]
        rand = [[np.empty_like(xr), np.empty_like(yr)] for _ in rand_dirs]
        for h, other in [(halves[0], halves[1]), (halves[1], halves[0])]:
            for a, X in enumerate([xr, yr]):
                u = shift_direction(X[other], blocks[other])
                out['recenter'][a][h] = remove_block_means(X[h], blocks[h])
                out['drift'][a][h] = remove_block_means(X[h], blocks[h], u)
                for (v, w), store in zip(rand_dirs, rand):
                    store[a][h] = remove_block_means(X[h], blocks[h], [v, w][a])
        row = dict(partition=k)
        for key in ['recenter', 'drift']:
            row[key + '_pop'], row[key + '_unit'] = readouts(*out[key])
        for i, store in enumerate(rand):
            row[f'random{i}_pop'], row[f'random{i}_unit'] = readouts(*store)
        rows.append(row)
    return rows


def summarize_removal(pair, rows, r_cond, extra):
    out = []
    for readout in ['pop', 'unit']:
        drift = np.array([r['drift_' + readout] for r in rows])
        recenter = np.array([r['recenter_' + readout] for r in rows])
        rand = np.array([[r[f'random{i}_{readout}'] for i in range(RANDOM_PER_PARTITION)] for r in rows])
        drop = r_cond[readout] - recenter.mean()
        sufficiency = (r_cond[readout] - drift.mean()) / drop
        p = (1 + np.sum(rand <= drift[:, None])) / (1 + rand.size)
        out.append(dict(pair=pair, readout={'pop': 'population_mean', 'unit': 'mean_unit_pair'}[readout],
                        r_condition=r_cond[readout], r_drift_1d=float(drift.mean()), r_recenter=float(recenter.mean()),
                        r_random_1d_mean=float(rand.mean()), r_random_1d_q025=float(np.quantile(rand, .025)),
                        r_random_1d_q975=float(np.quantile(rand, .975)), recenter_drop=float(drop),
                        sufficiency=float(sufficiency), interpretable=bool(drop >= MIN_RECENTER_DROP),
                        random_p=float(p), **extra))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b1, paths, b2, b3, checks, partition_rows, hashes = [], [], [], [], [], [], {}
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    for pi, (an, bn) in enumerate(PAIRS):
        sa, sb = load(an), load(bn)
        pair = an + '/' + bn
        hashes[an], hashes[bn] = sa['sha256'], sb['sha256']
        assert np.array_equal(sa['cond'], sb['cond'])
        g = raw_groups(sa)
        assert np.array_equal(g, raw_groups(sb))
        _, cidx_all = np.unique(sa['cond'], axis=0, return_inverse=True)
        cidx_all = cidx_all.ravel()
        ncond = cidx_all.max() + 1
        complete = [c for c in np.unique(g) if len(np.unique(cidx_all[g == c])) == ncond]
        assert len(complete) == 8, (pair, complete)
        keep = np.flatnonzero(np.isin(g, complete))
        blocks = np.searchsorted(complete, g[keep])
        cidx = cidx_all[keep]
        for s in [sa, sb]:
            assert np.all(s['ev'][118][keep] - .5 >= s['ev'][111][keep] - 1e-9)
            assert np.all(s['ev'][118][keep] + .5 <= s['ev'][112][keep] + 1e-9)
        ss = np.random.SeedSequence([SEED, pi]).spawn(3)
        rng_part, rng_perm, rng_rand = [np.random.default_rng(x) for x in ss]
        masks = matched_partitions(rng_part, ncond, PARTITIONS)

        # B1: offset versus shape, each area separately.
        offsets = {}
        for s in [sa, sb]:
            hz = binned(s, keep)
            stim = rates(s, 118, 0, .5)[keep]
            checks.append(dict(pair=pair, check=s['name'] + '_binned_vs_rates_max_abs_Hz',
                               value=float(np.max(np.abs(hz[:, :, 10:].mean(2) - stim)))))
            assert np.allclose(hz[:, :, 10:].mean(2), stim)
            mu = hz.mean(axis=(0, 2))
            sd = hz.std(axis=(0, 2))
            assert np.all(sd > 0)
            row, offsets[s['name']] = offset_shape(s['name'], (hz - mu[None, :, None]) / sd[None, :, None],
                                                   cidx, blocks, masks, rng_perm)
            change = hz[np.isin(blocks, LATE)].mean(0) - hz[np.isin(blocks, EARLY)].mean(0)
            row.update(pair=pair, late_minus_early_baseline_Hz=float(change[:, :10].mean()),
                       late_minus_early_stimulus_Hz=float(change[:, 10:].mean()))
            b1.append(row)
            print(json.dumps(row), flush=True)

        # B2: do the two areas follow the same path across blocks?
        pc, pv = offsets[an].mean(1), offsets[bn].mean(1)
        level_r, level_p = exact_corr_p(pc, pv)
        diff_r, diff_p = exact_corr_p(np.diff(pc), np.diff(pv))
        lead_r, lead_p = exact_corr_p(leading_scores(offsets[an]), leading_scores(offsets[bn]))
        b2.append(dict(pair=pair, n_blocks=len(pc), level_r=level_r, level_p=level_p, difference_r=diff_r,
                       difference_p=diff_p, leading_component_r=lead_r, leading_component_p=lead_p))
        print(json.dumps(b2[-1]), flush=True)
        for b, code in enumerate(complete):
            paths.append(dict(pair=pair, block=b + 1, raw_group=int(code), CIP_mean_z_offset=float(pc[b]),
                              V3A_mean_z_offset=float(pv[b])))

        # B3: remove slow block means, along the drift direction only or in all directions.
        x_all, y_all = rates(sa, 118, 0, .5), rates(sb, 118, 0, .5)
        idx = np.arange(len(g))
        base = np.column_stack([rates(s, 118, -.5, 0).mean(axis=1) for s in [sa, sb]])
        ref = {}
        for model, d in [('condition', design(sa['cond'], idx)), ('full_control', design(sa['cond'], idx, True, base))]:
            ref[model] = corr(residual(d, x_all).mean(1), residual(d, y_all).mean(1))
            checks.append(dict(pair=pair, check=f'all775_{model}_r', value=ref[model]))
        d = design(sa['cond'][keep], keep)
        xr, yr = residual(d, x_all[keep]), residual(d, y_all[keep])
        r_cond = dict(zip(['pop', 'unit'], readouts(xr, yr)))
        dummies = np.column_stack([d, np.eye(8)[blocks]])
        insample = readouts(residual(dummies, x_all[keep]), residual(dummies, y_all[keep]))
        removal = offset_removal(xr, yr, cidx, blocks, masks, rng_rand)
        partition_rows += [dict(pair=pair, **r) for r in removal]
        extra = dict(n_trials=len(keep), r_all775_condition=ref['condition'], r_all775_full_control=ref['full_control'])
        summary = summarize_removal(pair, removal, r_cond, extra)
        for row, value in zip(summary, insample):
            row['r_recenter_insample'] = value
        b3 += summary
        for row in summary:
            print(json.dumps(row), flush=True)

        ax = axes[0, pi]
        ax.plot(np.arange(1, 9), pc, marker='o', label=an)
        ax.plot(np.arange(1, 9), pv, marker='s', label=bn)
        ax.axhline(0, color='gray', lw=.8)
        ax.set(title=f'{pair}\nlevel r={level_r:.2f} (exact p={level_p:.2g}), diff r={diff_r:.2f}',
               xlabel='Complete export block', ylabel='Mean z offset (−500..+500 ms)')
        ax.legend(fontsize=8)

    for row in b1:
        row['shared_offset_prediction_met'] = bool(row['p_block'] < .05 and row['shape_fraction'] < SHAPE_LIMIT)
    for key in ['p_block', 'p_block_x_time']:
        for row, q in zip(b1, bh([r[key] for r in b1])):
            row[key.replace('p_', 'q_')] = float(q)
    for key in ['level_p', 'difference_p', 'leading_component_p']:
        for row, q in zip(b2, bh([r[key] for r in b2])):
            row[key.replace('_p', '_q')] = float(q)
    for readout in ['population_mean', 'mean_unit_pair']:
        rows = [r for r in b3 if r['readout'] == readout]
        for row, q in zip(rows, bh([r['random_p'] for r in rows])):
            row['random_q'] = float(q)
    for row in b3:
        row['shared_offset_prediction_met'] = bool(row['interpretable'] and row['sufficiency'] >= SUFFICIENCY_LIMIT
                                                   and row['random_p'] < .05)

    ax = axes[1, 0]
    names = [r['area'] for r in b1]
    pos = np.arange(len(b1))
    ax.bar(pos - .2, [r['cv_block_var'] for r in b1], .4, label='block offset')
    ax.bar(pos + .2, [r['cv_block_x_time_var'] for r in b1], .4, label='block × time')
    ax.scatter(pos - .2, [r['null_block_p95'] for r in b1], marker='_', s=200, color='k', label='null 95%')
    ax.scatter(pos + .2, [r['null_block_x_time_p95'] for r in b1], marker='_', s=200, color='k')
    ax.set_xticks(pos, names, rotation=45, fontsize=8)
    ax.set(title='B1: cross-validated variance (z²)', ylabel='Variance per unit×block×bin')
    ax.legend(fontsize=8)
    for ai, readout in enumerate(['population_mean', 'mean_unit_pair']):
        ax = axes[1, 1 + ai]
        rows = [r for r in b3 if r['readout'] == readout]
        pos = np.arange(len(rows))
        for k, (key, label) in enumerate([('r_condition', 'condition only'), ('r_drift_1d', 'drift 1-D removed'),
                                          ('r_random_1d_mean', 'random 1-D removed'), ('r_recenter', 'all block means removed')]):
            vals = [r[key] for r in rows]
            err = None
            if key == 'r_random_1d_mean':
                err = np.array([[r[key] - r['r_random_1d_q025'], r['r_random_1d_q975'] - r[key]] for r in rows]).T
            ax.bar(pos + (k - 1.5) * .2, vals, .2, yerr=err, label=label)
        if readout == 'population_mean':  # the published full-control r exists only for this readout
            ax.scatter(pos, [r['r_all775_full_control'] for r in rows], marker='*', color='k', zorder=3,
                       label='published full control')
        ax.set_xticks(pos, [r['pair'] for r in rows], fontsize=8)
        ax.axhline(0, color='gray', lw=.8)
        ax.set(title=f'B3: cross-area r ({readout.replace("_", " ")})', ylabel='Pearson r')
        ax.legend(fontsize=7)
    axes[1, 3].axis('off')
    axes[1, 3].text(0, 1, 'Exploratory; export order is not verified chronology.\n'
                    'B3 removes only slow block means;\ntrial-to-trial fluctuations are kept.\n'
                    'Bars average 200 matched condition halves.', va='top', fontsize=9)
    fig.suptitle('Plan B: is the slow component one shared offset?', fontsize=13)
    fig.savefig(OUT / 'summary.png', dpi=170)
    fig.savefig(OUT / 'summary.pdf')
    plt.close(fig)

    table(OUT / 'b1_offset_shape.csv', b1)
    table(OUT / 'b2_path_match.csv', b2)
    table(OUT / 'b2_block_paths.csv', paths)
    table(OUT / 'b3_offset_removal.csv', b3)
    table(OUT / 'b3_partitions.csv', partition_rows)
    table(OUT / 'checks.csv', checks)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        date='2026-10-21', plan='publication/analysis_plan.md, section "2026-10-21 plan B"', source_sha256=hashes,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seed=SEED, partitions=PARTITIONS,
        permutations=PERMUTATIONS, random_directions=PARTITIONS * RANDOM_PER_PARTITION,
        windows={'B1_B2': [-.5, .5], 'B1_bin_s': BIN, 'B3': [0, .5]},
        blocks='complete raw 220x export groups (8 per pair); incomplete final group excluded',
        thresholds=dict(shape_fraction=SHAPE_LIMIT, sufficiency=SUFFICIENCY_LIMIT, min_recenter_drop=MIN_RECENTER_DROP),
        limitations=['export order is not verified chronology', 'one animal, four recording pairs',
                     'level correlations of two trends can arise without a shared process',
                     'no analysis separates shared physiology from shared hardware or task history',
                     'post hoc: the motivating CIP_3/V3A_1 pattern was known before planning']), indent=2) + '\n')


if __name__ == '__main__':
    main()
