"""Publication-stage validation. See publication/analysis_plan.md for scope.

Run from any directory: python /path/to/analysis/publication_validation.py
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import csv
import json
import itertools
from pathlib import Path
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paired_area_followup import load, rates, corr, bh, PAIRS, ROOT

OUT = ROOT / "results" / "publication_validation"
SEED = 20260915


def save_table(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def covariates(s, baseline):
    _, groups = np.unique(s["cond"], axis=0, return_inverse=True)
    z = np.arange(len(groups))/(len(groups)-1)
    w = np.column_stack([z]+[np.maximum(z-k, 0) for k in np.arange(.1, 1, .1)]+[baseline])
    w = (w-w.mean(axis=0))/w.std(axis=0)
    return groups, w


def weighted_residual(y, groups, w, weights=None):
    """Weighted categorical partial-out, then continuous-covariate regression.

    Integer weights are equivalent to row replication in a pairs bootstrap.
    """
    if weights is None: weights = np.ones(len(y))
    weights = np.asarray(weights)
    g = groups.max()+1
    total = np.bincount(groups, weights=weights, minlength=g)
    a = np.column_stack([y, w])
    sums = np.zeros((g, a.shape[1]))
    np.add.at(sums, groups, weights[:, None]*a)
    means = np.divide(sums, total[:, None], out=np.zeros_like(sums), where=total[:, None]>0)
    centered = a-means[groups]
    cy, cw = centered[:, :y.shape[1]], centered[:, y.shape[1]:]
    root = np.sqrt(weights)[:, None]
    beta = np.linalg.lstsq(root*cw, root*cy, rcond=None)[0]
    return cy-cw@beta


def weighted_corr(x, y, weights):
    mx, my = np.average(x, weights=weights), np.average(y, weights=weights)
    x, y = x-mx, y-my
    return float(np.sum(weights*x*y)/np.sqrt(np.sum(weights*x*x)*np.sum(weights*y*y)))


def refit_bootstrap(y, groups, w, seed, draws=1000):
    rng = np.random.default_rng(seed)
    n, block = len(y), 25
    out = []
    for _ in range(draws):
        starts = rng.integers(n, size=int(np.ceil(n/block)))
        ids = ((starts[:, None]+np.arange(block)) % n).ravel()[:n]
        weights = np.bincount(ids, minlength=n)
        r = weighted_residual(y, groups, w, weights)
        out.append(weighted_corr(r[:, 0], r[:, 1], weights))
    return np.quantile(out, [.025, .975])


def wild_null(res, d, seed, draws=1999):
    """Block sign-flip sensitivity; errors need approximate block sign symmetry."""
    rng = np.random.default_rng(seed)
    n = len(res)
    u, singular, _ = np.linalg.svd(d, full_matrices=False)
    q = u[:, singular > singular[0]*max(d.shape)*np.finfo(float).eps]
    signs = rng.choice([-1, 1], size=(int(np.ceil(n/25)), draws))
    surrogate = res[:, 1, None]*signs[np.arange(n)//25]
    surrogate -= q@(q.T@surrogate)
    x = res[:, 0]-res[:, 0].mean()
    surrogate -= surrogate.mean(axis=0)
    null = (x@surrogate)/(np.linalg.norm(x)*np.linalg.norm(surrogate, axis=0))
    return float((1+np.count_nonzero(abs(null)>=abs(corr(res[:, 0], res[:, 1]))))/(draws+1))


def prediction_cv(y, d):
    """Training-only nuisance fitting and scalar cross-area regression."""
    n = len(y)
    fold_id = (np.arange(n)//25) % 5
    sse_base = np.zeros(2); sse_full = np.zeros(2)
    rows = []
    for fold in range(5):
        test = fold_id == fold
        blocked = np.convolve(test.astype(int), np.ones(11, int), mode="same") > 0
        train = ~blocked
        assert not np.any(train & test)
        assert np.all(d[train, :96].sum(axis=0)>0), "Condition absent from training fold"
        nuisance = np.linalg.lstsq(d[train], y[train], rcond=None)[0]
        tr = y[train]-d[train]@nuisance
        te = y[test]-d[test]@nuisance
        for source, target in [(0, 1), (1, 0)]:
            slope = np.dot(tr[:, source], tr[:, target])/np.dot(tr[:, source], tr[:, source])
            ebase = te[:, target]
            efull = ebase-slope*te[:, source]
            sb, sf = np.sum(ebase**2), np.sum(efull**2)
            sse_base[target] += sb; sse_full[target] += sf
            rows.append(dict(fold=fold, source="CIP" if source==0 else "V3A",
                             target="CIP" if target==0 else "V3A", n_train=int(train.sum()),
                             n_test=int(test.sum()), slope=float(slope),
                             relative_error_reduction=float(1-sf/sb)))
    return 1-sse_full/sse_base, rows


def qc(s):
    out = []
    for j, label in enumerate(s["labels"]):
        counts, intervals, unsorted, dup, outside = [], [], 0, 0, 0
        negative_singletons, valid_empty = 0, 0
        for i, row in enumerate(s["spikes"]):
            sp = row[j]
            counts.append(len(sp))
            unsorted += int(np.any(np.diff(sp)<0))
            good = sp[(sp >= s["ev"][111][i]) & (sp <= s["ev"][112][i])]
            negative_singletons += int(len(sp)==1 and sp[0]<s["ev"][111][i])
            valid_empty += int(len(good)==0)
            dd = np.diff(np.sort(good))
            dup += int(np.sum(dd==0))
            intervals.extend(dd.tolist())
            outside += int(np.sum((sp < s["ev"][111][i]) | (sp > s["ev"][112][i])))
        isi = np.asarray(intervals)
        out.append(dict(session=s["name"], unit=label, n_spikes=int(sum(counts)),
                        empty_trials=int(sum(v==0 for v in counts)), unsorted_trials=unsorted,
                        duplicate_timestamps=dup, spikes_outside_trial_events=outside,
                        negative_singleton_trials=negative_singletons, empty_in_bounds_trials=valid_empty,
                        n_within_trial_intervals=len(isi),
                        fraction_isi_lt_1ms=float(np.mean(isi<.001)),
                        fraction_isi_lt_2ms=float(np.mean(isi<.002))))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = {name:load(name) for pair in PAIRS for name in pair}
    quality, duplicates, rows, folds, phase_rows, qc_sensitivity = [], [], [], [], [], []
    for pair_idx, (a, b) in enumerate(PAIRS):
        sa, sb = sessions[a], sessions[b]
        quality.extend(qc(sa)); quality.extend(qc(sb))
        all_units = [(s, j) for s in [sa, sb] for j in range(len(s["labels"]))]
        for (s1, i), (s2, j) in itertools.combinations(all_units, 2):
            matched = [k for k,(t1,t2) in enumerate(zip(s1["spikes"],s2["spikes"]))
                       if np.array_equal(t1[i],t2[j]) and len(t1[i])>0]
            exact = len(matched)
            if exact:
                valid_exact = sum(np.any((s1["spikes"][k][i]>=s1["ev"][111][k]) &
                                        (s1["spikes"][k][i]<=s1["ev"][112][k])) for k in matched)
                duplicates.append(dict(session1=s1["name"], unit1=s1["labels"][i],
                                       session2=s2["name"], unit2=s2["labels"][j],
                                       identical_nonempty_trial_arrays=exact,
                                       arrays_with_any_in_bounds_spike=int(valid_exact),
                                       interpretation="out_of_bounds_only" if valid_exact==0 else "inspect"))
        y = np.column_stack([rates(s, 118, 0, .5).mean(axis=1) for s in [sa, sb]])
        baseline = np.column_stack([rates(s, 118, -.5, 0).mean(axis=1) for s in [sa, sb]])
        assert np.isfinite(y).all() and np.isfinite(baseline).all()
        groups, w = covariates(sa, baseline)
        d = np.column_stack([np.eye(groups.max()+1)[groups], w])
        res = weighted_residual(y, groups, w)
        direct = y-d@np.linalg.lstsq(d, y, rcond=None)[0]
        assert np.allclose(res, direct, atol=1e-8)
        ci = refit_bootstrap(y, groups, w, SEED+pair_idx)
        p = wild_null(res, d, SEED+100+pair_idx)
        gain, detail = prediction_cv(y, d)
        valid_trials = np.ones(len(y),bool)
        clean_y, clean_base, nclean = [], [], []
        for s in [sa,sb]:
            bad = np.array([[np.any((sp<s["ev"][111][k])|(sp>s["ev"][112][k]))
                            for sp in row] for k,row in enumerate(s["spikes"])])
            valid_trials &= ~np.any(bad,axis=1)
            keep = ~np.any(bad,axis=0)
            assert keep.any()
            nclean.append(int(keep.sum()))
            clean_y.append(rates(s,118,0,.5)[:,keep].mean(axis=1))
            clean_base.append(rates(s,118,-.5,0)[:,keep].mean(axis=1))
        clean_res = weighted_residual(y[valid_trials],groups[valid_trials],w[valid_trials])
        qc_sensitivity.append(dict(CIP=a,V3A=b,filter="drop_trials_with_any_out_of_bounds_value",
                                   n_trials=int(valid_trials.sum()),n_CIP_units=len(sa["labels"]),
                                   n_V3A_units=len(sb["labels"]),r=corr(clean_res[:,0],clean_res[:,1])))
        clean_groups, clean_w = covariates(sa,np.column_stack(clean_base))
        clean_res = weighted_residual(np.column_stack(clean_y),clean_groups,clean_w)
        qc_sensitivity.append(dict(CIP=a,V3A=b,filter="drop_units_with_any_out_of_bounds_value",
                                   n_trials=len(y),n_CIP_units=nclean[0],n_V3A_units=nclean[1],
                                   r=corr(clean_res[:,0],clean_res[:,1])))
        rows.append(dict(CIP=a, V3A=b, residual_r=corr(res[:, 0], res[:, 1]),
                         refit_ci_low=float(ci[0]), refit_ci_high=float(ci[1]), block_wild_p=p,
                         cv_error_reduction_predict_CIP=float(gain[0]),
                         cv_error_reduction_predict_V3A=float(gain[1])))
        for v in detail: folds.append(dict(CIP=a, V3A=b, **v))
        for label, anchor, width in [("stimulus", 118, .2), ("choice", 120, .1)]:
            delta = []
            for s in [sa, sb]:
                delta.append((rates(s, anchor, 0, width)-rates(s, anchor, -width, 0)).mean(axis=1))
            good = np.isfinite(delta[0]) & np.isfinite(delta[1])
            phase_rows.append(dict(CIP=a, V3A=b, event=label, n_trials=int(good.sum()),
                                   CIP_delta_hz=float(delta[0][good].mean()),
                                   V3A_delta_hz=float(delta[1][good].mean()),
                                   area_difference_hz=float((delta[0]-delta[1])[good].mean())))
        print(json.dumps(rows[-1]), flush=True)
    for row, q in zip(rows, bh([r["block_wild_p"] for r in rows])):
        row["block_wild_bh_q"] = float(q)
    save_table("unit_qc.csv", quality)
    save_table("primary_validation.csv", rows)
    save_table("prediction_folds.csv", folds)
    save_table("all_recording_phase_effects.csv", phase_rows)
    save_table("out_of_bounds_sensitivity.csv",qc_sensitivity)
    # Always write an explicit empty-table header when no duplicate is found.
    with (OUT / "duplicate_spike_trains.json").open("w") as f:
        json.dump(duplicates, f, indent=2)
    session_summary = []
    for event in ["stimulus", "choice"]:
        v = np.array([r["area_difference_hz"] for r in phase_rows if r["event"]==event])
        null = np.array([np.mean(v*np.array(signs)) for signs in itertools.product([-1, 1], repeat=len(v))])
        session_summary.append(dict(event=event, n_recording_pairs=len(v),
                                    equal_recording_mean_difference_hz=float(v.mean()),
                                    n_CIP_greater=int(sum(v>0)),
                                    exact_two_sided_signflip_p=float(np.mean(abs(null)>=abs(v.mean())-1e-12)),
                                    independence_confirmed=False))
    save_table("recording_level_phase_summary.csv", session_summary)

    plt.rcParams.update({"font.size": 10, "axes.spines.top":False, "axes.spines.right":False,
                         "svg.fonttype":"none", "pdf.fonttype":42})
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    labels = [a+" / "+b for a,b in PAIRS]
    r = np.array([x["residual_r"] for x in rows])
    low, high = np.array([x["refit_ci_low"] for x in rows]), np.array([x["refit_ci_high"] for x in rows])
    ax[0].errorbar(range(4), r, yerr=np.stack([r-low, high-r]), fmt="o", capsize=4)
    ax[0].set(title="A  Residual correlation", ylabel="r (refitted block-bootstrap 95% CI)")
    for key, title, offset in [("cv_error_reduction_predict_CIP","Predict CIP",-.12),
                               ("cv_error_reduction_predict_V3A","Predict V3A",.12)]:
        ax[1].bar(np.arange(4)+offset,[100*x[key] for x in rows],width=.24,label=title)
    ax[1].set(title="B  Internal held-out prediction", ylabel="Prediction error reduction (%)")
    ax[1].legend(fontsize=8)
    for event, marker in [("stimulus","o"),("choice","s")]:
        ax[2].plot(range(4),[x["area_difference_hz"] for x in phase_rows if x["event"]==event],
                   marker=marker, ls="none", label=event)
    ax[2].set(title="C  Recording-level phase contrast", ylabel="CIP change minus V3A change (Hz)")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.axhline(0,color="gray",lw=.8)
        a.set_xticks(range(4),labels,rotation=35,ha="right")
    for ext in ["png","svg","pdf"]:
        fig.savefig(OUT / ("validation_summary."+ext), dpi=220)
    plt.close(fig)
    manifest = dict(seed=SEED, bootstrap_draws=1000, block_wild_draws=1999, block_length=25,
                    numpy=np.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                    source_sha256={n:s["sha256"] for n,s in sessions.items()},
                    user_reported_animals=1, user_reported_prior_publication=False,
                    caveats=["One monkey per user; recording-date and unit independence not yet confirmed.",
                             "Internal validation after exploratory selection; no fresh confirmatory data.",
                             "Block-wild signs assume blockwise error sign symmetry and adequate nuisance fit.",
                             "Predictive direction is not causal direction.",
                             "ISI diagnostics cannot replace waveform isolation metrics."])
    (OUT / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Recording-level results",json.dumps(session_summary),flush=True)


if __name__ == "__main__":
    main()
