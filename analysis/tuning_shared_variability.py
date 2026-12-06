"""Exploratory, disjoint-trial tuning/shared-variability analysis.

Run with the project's scientific Python environment. No causal inference.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/hailab-matplotlib')
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paired_area_followup import ROOT, PAIRS, load, rates, bh
from publication_validation import covariates

OUT = ROOT / 'results' / 'tuning_shared_variability'
SEED, SPLITS, PERMUTATIONS = 20260928, 50, 9999


def split_quarters(groups, rng):
    """Each chronological block of four repeats contributes to all quarters."""
    allocation = np.full(len(groups), -1, int)
    for g in np.unique(groups):
        ids = np.flatnonzero(groups == g)
        for start in range(0, len(ids), 4):
            block = ids[start:start+4]
            allocation[block] = rng.permutation(4)[:len(block)]
    assert np.all(allocation >= 0)
    return allocation


def fit(y, groups, w, mask):
    """Fit condition intercepts and continuous nuisances on selected trials only."""
    yy, gg, ww = y[mask], groups[mask], w[mask]
    n = np.bincount(gg, minlength=groups.max()+1)
    assert np.all(n > 0)
    a = np.column_stack([yy, ww])
    means = np.zeros((len(n), a.shape[1]))
    np.add.at(means, gg, a)
    means /= n[:, None]
    centered = a - means[gg]
    cy, cw = centered[:, :y.shape[1]], centered[:, y.shape[1]:]
    beta = np.linalg.lstsq(cw, cy, rcond=None)[0]
    tuning = means[:, :y.shape[1]] - means[:, y.shape[1]:] @ beta
    return tuning, cy - cw @ beta


def cross_corr(x, y):
    x, y = x-x.mean(0), y-y.mean(0)
    den = np.linalg.norm(x, axis=0)[:, None]*np.linalg.norm(y, axis=0)[None, :]
    assert np.all(den > 1e-12), 'Constant unit: define exclusion before proceeding'
    return (x.T @ y)/den


def unit_matrix(m):
    m = m-m.mean()
    assert np.linalg.norm(m) > 1e-12
    return m/np.linalg.norm(m)


def label_null(signal, noise, rng, draws=PERMUTATIONS):
    """Whole-neuron relabeling: same mapping for every split and swap.

    Conditional exploratory reference under neuron-label exchangeability;
    not a trial bootstrap, independent-dyad test, or population-level inference.
    """
    a, b = signal.shape[1:]
    null = np.empty(draws)
    for k in range(draws):
        permuted = noise[:, rng.permutation(a), :][:, :, rng.permutation(b)]
        null[k] = np.einsum('kij,kij->', signal, permuted)/len(signal)
    return null


def table(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summaries, units, dyads, split_rows, hashes = [], [], [], [], {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for pair_index, (an, bn) in enumerate(PAIRS):
        a, b = load(an), load(bn)
        assert np.array_equal(a['cond'], b['cond'])
        assert np.allclose(a['ev'][118], b['ev'][118], atol=1e-9, rtol=0)
        hashes.update({an:a['sha256'], bn:b['sha256']})
        y = np.column_stack([rates(a, 118, 0, .5), rates(b, 118, 0, .5)])
        baseline = np.column_stack([rates(s, 118, -.2, 0).mean(1) for s in [a, b]])
        groups, w = covariates(a, baseline)
        assert np.all(np.isfinite(y)) and np.all(np.isfinite(w))
        na = len(a['labels']); pair = an+'/'+bn
        rng = np.random.default_rng(SEED+pair_index)
        signals, noises, reliabilities, allocations = [], [], [], []
        for rep in range(SPLITS):
            q = split_quarters(groups, rng); allocations.append(q)
            quarter = [fit(y, groups, w, q == j)[0] for j in range(4)]
            halves = [fit(y, groups, w, q < 2), fit(y, groups, w, q >= 2)]
            reliabilities.append(np.diag(cross_corr(halves[0][0], halves[1][0])))
            for first, second, noise_half in [(0, 1, 1), (2, 3, 0)]:
                # Different quarters for CIP and V3A tuning; reciprocal average.
                signal = (cross_corr(quarter[first][:, :na], quarter[second][:, na:])+
                          cross_corr(quarter[second][:, :na], quarter[first][:, na:]))/2
                res = halves[noise_half][1]
                noise = cross_corr(res[:, :na], res[:, na:])
                signals.append(signal); noises.append(noise)
                split_rows.append(dict(pair=pair, split=rep, noise_half=noise_half,
                                       association=float(np.sum(unit_matrix(signal)*unit_matrix(noise)))))
        signal, noise, reliability = map(np.asarray, [signals, noises, reliabilities])
        ss, nn = np.array([unit_matrix(m) for m in signal]), np.array([unit_matrix(m) for m in noise])
        associations = np.sum(ss*nn, axis=(1, 2)).reshape(SPLITS, 2).mean(1)
        observed = float(associations.mean())
        null = label_null(ss, nn, np.random.default_rng(SEED+100+pair_index))
        p = float((1+np.sum(abs(null) >= abs(observed)))/(len(null)+1))
        summaries.append(dict(pair=pair, n_trials=len(y), n_CIP=na, n_V3A=y.shape[1]-na,
                              n_dyads=na*(y.shape[1]-na), mean_association=observed,
                              split_p05=float(np.quantile(associations,.05)),
                              split_p95=float(np.quantile(associations,.95)),
                              positive_split_fraction=float(np.mean(associations>0)),
                              label_permutation_p=p,
                              median_CIP_reliability=float(np.median(reliability[:, :na])),
                              median_V3A_reliability=float(np.median(reliability[:, na:]))))
        for j, label in enumerate(a['labels']+b['labels']):
            units.append(dict(pair=pair, area='CIP' if j<na else 'V3A', unit=label,
                              median_split_half_reliability=float(np.median(reliability[:, j])),
                              split_p05=float(np.quantile(reliability[:,j],.05)),
                              split_p95=float(np.quantile(reliability[:,j],.95))))
        for i, la in enumerate(a['labels']):
            for j, lb in enumerate(b['labels']):
                dyads.append(dict(pair=pair, CIP_unit=la, V3A_unit=lb,
                                  mean_tuning_similarity=float(signal[:,i,j].mean()),
                                  mean_residual_correlation=float(noise[:,i,j].mean())))
        np.savez_compressed(OUT/(an+'_'+bn+'.npz'), signal=signal, noise=noise,
                            reliability=reliability, allocation=allocations, null=null)
        ax = axes.flat[pair_index]
        ax.hist(null, bins=35, color='#b8c8d5', label='Neuron-label reference')
        ax.axvline(observed, color='#b63b35', lw=2, label='Observed split-average')
        ax.set(title=f'{pair}: association = {observed:.3f}', xlabel='Tuning / residual-correlation association', ylabel='Relabelings')
        if pair_index == 0: ax.legend(fontsize=8)
        print(json.dumps(summaries[-1]), flush=True)
    for row, q in zip(summaries, bh([r['label_permutation_p'] for r in summaries])):
        row['label_permutation_BH_q'] = float(q)
    table(OUT/'summary.csv', summaries); table(OUT/'unit_reliability.csv', units)
    table(OUT/'dyad_descriptive.csv', dyads); table(OUT/'split_associations.csv', split_rows)
    fig.savefig(OUT/'summary.png', dpi=180); fig.savefig(OUT/'summary.pdf'); plt.close(fig)
    manifest = dict(seed=SEED, splits=SPLITS, permutations=PERMUTATIONS, source_sha256=hashes,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    numpy_version=np.__version__, window_seconds=[0,.5], event=118,
                    baseline_seconds=[-.2,0], controls='96 conditions, 10 piecewise-linear drift terms, 2 area population baselines',
                    estimand='Mean of 50 paired-split Pearson associations across within-recording dyads',
                    limitations=['Uncorrected attenuation of signed tuning correlations',
                                 'Disjoint trials need not be independent under residual temporal dependence',
                                 'Neuron-label exchangeability is an exploratory assumption',
                                 'One animal; possible repeated neurons across days; no pooled-dyad inference'])
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
