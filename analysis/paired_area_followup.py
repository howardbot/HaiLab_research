"""Reproducible exploratory analysis of metadata-matched CIP/V3A recordings.

Run: python analysis/paired_area_followup.py
Requires NumPy, SciPy, Matplotlib. No source files or prior results are changed.
User confirmed simultaneous acquisition on 2026-09-14.
"""
from pathlib import Path
import csv
import json
import os
import hashlib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paired_area_followup"
SEED = 20260914
PAIRS = [("CIP_1", "V3A_3"), ("CIP_2", "V3A_2"),
         ("CIP_3", "V3A_1"), ("CIP_4", "V3A_4")]


def event(tr, code):
    ids, times = np.atleast_1d(tr.EID), np.atleast_1d(tr.EventT)
    assert len(ids) == len(times)
    hit = times[ids == code]
    return float(np.min(hit)) if len(hit) else np.nan


def units(value):
    if isinstance(value, np.ndarray) and value.dtype == object:
        return [np.asarray(x, float).ravel() for x in value]
    a = np.asarray(value, float)
    if a.ndim == 2:
        return [a[:, i] for i in range(a.shape[1])]
    return [a.ravel()]


def load(name):
    path = ROOT / "data" / (name + ".mat")
    trials = np.atleast_1d(loadmat(path, squeeze_me=True, struct_as_record=False)["TInfo_new"])
    fields = sorted(f for f in trials[0]._fieldnames if f.startswith("UnitT_TT"))
    labels = [f.replace("UnitT_", "") + f"_u{i}" for f in fields
              for i in range(len(units(getattr(trials[0], f))))]
    spikes = []
    for tr in trials:
        row = [s for f in fields for s in units(getattr(tr, f))]
        assert len(row) == len(labels), "Unit layout changed across trials"
        assert all(np.all(np.isfinite(s)) for s in row)
        spikes.append(row)
    ev = {code: np.array([event(t, code) for t in trials])
          for code in [111, 112, 118, 120, 123, 130, 131, 140, 190, 191]}
    assert np.all(np.isfinite(ev[111])) and np.all(np.isfinite(ev[112]))
    return dict(name=name, trials=trials, spikes=spikes, labels=labels, ev=ev,
                cond=np.array([(float(t.slant), float(t.tilt), float(t.FixDistance)) for t in trials]),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def rates(s, anchor, lo, hi):
    """Half-open fixed windows; uncovered trials are NaN, never stretched."""
    start, end = s["ev"][anchor] + lo, s["ev"][anchor] + hi
    ok = (np.isfinite(start) & (start >= s["ev"][111] - 1e-9)
          & (end <= s["ev"][112] + 1e-9))
    r = np.full((len(start), len(s["labels"])), np.nan)
    for i in np.flatnonzero(ok):
        r[i] = [np.count_nonzero((sp >= start[i]) & (sp < end[i])) / (hi-lo)
                for sp in s["spikes"][i]]
    return r


def corr(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.corrcoef(x, y)[0, 1]) if min(x.std(), y.std()) > 1e-12 else np.nan


def design(cond, trial_idx, drift=False, extra=None):
    _, idx = np.unique(cond, axis=0, return_inverse=True)
    d = np.eye(idx.max()+1)[idx]
    if drift:
        # Piecewise linear trend with knots every 10% of the session.
        z = np.asarray(trial_idx) / 774.0
        d = np.column_stack([d, z] + [np.maximum(z-k, 0) for k in np.arange(.1, 1, .1)])
    if extra is not None:
        extra = np.asarray(extra)
        sd = extra.std(axis=0)
        extra = (extra[:, sd > 1e-12] - extra[:, sd > 1e-12].mean(axis=0)) / sd[sd > 1e-12]
        d = np.column_stack([d, extra])
    return d


def residual(d, x):
    return x - d @ np.linalg.lstsq(d, x, rcond=None)[0]


def block_ci(x, y=None, nboot=2000, block=25):
    """Conditional residual correlation / mean CI, circular moving-block bootstrap."""
    rng = np.random.default_rng(SEED)
    n = len(x)
    starts = rng.integers(0, n, size=(nboot, int(np.ceil(n/block))))
    ids = ((starts[:, :, None] + np.arange(block)) % n).reshape(nboot, -1)[:, :n]
    if y is None:
        vals = np.asarray(x)[ids].mean(axis=1)
    else:
        a, b = np.asarray(x)[ids], np.asarray(y)[ids]
        a, b = a-a.mean(axis=1, keepdims=True), b-b.mean(axis=1, keepdims=True)
        vals = (a*b).sum(axis=1) / np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
    return [float(v) for v in np.quantile(vals, [.025, .975])]


def shift_p(x, y):
    shifts = range(50, len(x)-49)
    null = np.array([corr(x, np.roll(y, k)) for k in shifts])
    return float((1+np.count_nonzero(abs(null) >= abs(corr(x, y))))/(1+len(null)))


def bh(ps):
    p = np.asarray(ps)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(q, 1)
    return out


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sessions = {n: load(n) for pair in PAIRS for n in pair}
    audits, summaries, modelrows, unitrows, phases, contrasts = [], [], [], [], [], []
    sensitivity, drift_series = [], {}
    residuals = {}
    for a, b in PAIRS:
        sa, sb = sessions[a], sessions[b]
        assert np.array_equal(sa["cond"], sb["cond"])
        matches = sum(np.array_equal(x.EventT, y.EventT) and np.array_equal(x.EID, y.EID)
                      for x, y in zip(sa["trials"], sb["trials"]))
        assert matches == len(sa["trials"]) == len(sb["trials"])
        _, reps = np.unique(sa["cond"], axis=0, return_counts=True)
        audits.append(dict(CIP=a, V3A=b, n_trials=matches, n_conditions=len(reps),
                           min_repeats=int(min(reps)), max_repeats=int(max(reps)),
                           simultaneous_acquisition="user_confirmed_2026-09-14"))
        x, y = rates(sa, 118, 0, .5), rates(sb, 118, 0, .5)
        assert np.all(np.isfinite(x)) and np.all(np.isfinite(y))
        baseline = np.column_stack([rates(s, 118, -.5, 0).mean(axis=1) for s in [sa, sb]])
        rt = sa["ev"][190]-sa["ev"][120]
        reward = np.isfinite(sa["ev"][140]).astype(float)
        assert np.all(np.isfinite(baseline)) and np.all(np.isfinite(rt))
        idx = np.arange(len(x))
        designs = {"condition": design(sa["cond"], idx),
                   "condition_drift": design(sa["cond"], idx, True),
                   "condition_drift_baseline": design(sa["cond"], idx, True, baseline),
                   "condition_drift_baseline_behavior": design(sa["cond"], idx, True,
                                                               np.column_stack([baseline, rt, reward]))}
        row = dict(CIP=a, V3A=b, n_trials=len(x), n_CIP_units=x.shape[1], n_V3A_units=y.shape[1],
                   raw_r=corr(x.mean(axis=1), y.mean(axis=1)))
        for model, d in designs.items():
            xr, yr = residual(d, x), residual(d, y)
            assert np.max(abs(d.T @ xr)) < 1e-5
            assert np.max(abs(d.T @ yr)) < 1e-5
            xp, yp = xr.mean(axis=1), yr.mean(axis=1)
            r = corr(xp, yp)
            row[model+"_r"] = r
            if model == "condition":
                drift_series[(a, b)] = (xp, yp)
            modelrows.append(dict(CIP=a, V3A=b, model=model, r=r,
                                  design_rank=int(np.linalg.matrix_rank(d)), n_trials=len(x)))
            if model == "condition_drift_baseline":
                ci = block_ci(xp, yp)
                row.update(ci_low=ci[0], ci_high=ci[1], circular_shift_p=shift_p(xp, yp))
                row["equal_unit_z_r"] = corr((xr/xr.std(axis=0)).mean(axis=1),
                                              (yr/yr.std(axis=0)).mean(axis=1))
                loo = [corr(np.delete(xr, i, axis=1).mean(axis=1), yp) for i in range(x.shape[1])]
                loo += [corr(xp, np.delete(yr, j, axis=1).mean(axis=1)) for j in range(y.shape[1])]
                row["leave_one_unit_out_min_r"], row["leave_one_unit_out_max_r"] = min(loo), max(loo)
                residuals[(a, b)] = (xp, yp)
                for i in range(x.shape[1]):
                    for j in range(y.shape[1]):
                        unitrows.append(dict(CIP=a, V3A=b, CIP_unit=sa["labels"][i],
                                             V3A_unit=sb["labels"][j], residual_r=corr(xr[:, i], yr[:, j])))
        for label, mask in [("first_half", idx < len(x)//2), ("second_half", idx >= len(x)//2)]:
            d = design(sa["cond"][mask], idx[mask], True, baseline[mask])
            row[label+"_r"] = corr(residual(d, x[mask]).mean(axis=1), residual(d, y[mask]).mean(axis=1))
        summaries.append(row)
        for block in [25, 50, 100]:
            # Alternative drift removal: trial-block fixed effects, not a smooth trend.
            d = np.column_stack([design(sa["cond"], idx, False, baseline),
                                 np.eye(idx.max()//block+1)[idx//block]])
            sensitivity.append(dict(CIP=a, V3A=b, control=f"condition_baseline_trial_blocks_{block}",
                                    r=corr(residual(d, x).mean(axis=1), residual(d, y).mean(axis=1))))
        print(json.dumps(row), flush=True)

    for row, q in zip(summaries, bh([s["circular_shift_p"] for s in summaries])):
        row["four_pairs_bh_q"] = float(q)

    windows = {"baseline_200ms": (118, -.2, 0), "early_stim_200ms": (118, 0, .2),
               "mid_stim_200ms": (118, .3, .5), "pre_choice_200ms": (120, -.2, 0),
               "pre_choice_100ms": (120, -.1, 0), "post_choice_100ms": (120, 0, .1),
               "post_choice_200ms": (120, 0, .2),
               "pre_saccade_100ms": (190, -.1, 0), "post_saccade_100ms": (190, 0, .1)}
    ph = {}
    phase_units, phase_checks = [], []
    for name, s in sessions.items():
        ph[name] = {}
        for label, (anchor, lo, hi) in windows.items():
            r = rates(s, anchor, lo, hi)
            good = np.all(np.isfinite(r), axis=1)
            pop = r.mean(axis=1)
            ph[name][label] = pop
            end = s["ev"][anchor] + hi
            reward_overlap = np.isfinite(s["ev"][140]) & (s["ev"][140] < end)
            ci = block_ci(pop[good])
            phases.append(dict(session=name, phase=label, n_trials=int(good.sum()),
                               mean_hz=float(pop[good].mean()), ci_low=ci[0], ci_high=ci[1],
                               n_trials_reward_before_window_end=int((good & reward_overlap).sum())))
        for pre, post in [("baseline_200ms", "early_stim_200ms"),
                          ("pre_choice_100ms", "post_choice_100ms"),
                          ("pre_saccade_100ms", "post_saccade_100ms")]:
            before, after = ph[name][pre], ph[name][post]
            good = np.isfinite(before) & np.isfinite(after)
            diff = after[good]-before[good]
            ci = block_ci(diff)
            contrasts.append(dict(session=name, contrast=post+" minus "+pre, n_trials=int(good.sum()),
                                  delta_hz=float(diff.mean()), ci_low=ci[0], ci_high=ci[1]))
            if name in ["CIP_2", "V3A_2"]:
                rpre, rpost = rates(s, *windows[pre]), rates(s, *windows[post])
                ud = (rpost[good]-rpre[good]).mean(axis=0)
                for label, delta in zip(s["labels"], ud):
                    phase_units.append(dict(session=name, unit=label, contrast=post+" minus "+pre,
                                            delta_hz=float(delta)))
                ids = np.arange(len(good))
                post_anchor, _, post_hi = windows[post]
                reward = s["ev"][140]
                subsets = {"first_half": ids < len(ids)//2, "second_half": ids >= len(ids)//2,
                           "no_reward_before_window_end": (~np.isfinite(reward)) |
                               (reward >= s["ev"][post_anchor]+post_hi),
                           "rewarded_trial": np.isfinite(reward), "unrewarded_trial": ~np.isfinite(reward)}
                for subset, mask in subsets.items():
                    use = good & mask
                    dv = (after-before)[use]
                    ci = block_ci(dv)
                    phase_checks.append(dict(session=name, contrast=post+" minus "+pre,
                                             subset=subset, n_trials=int(use.sum()), delta_hz=float(dv.mean()),
                                             ci_low=ci[0], ci_high=ci[1]))

    # Within matched CIP_2/V3A_2 trials: region-by-phase contrast, descriptive.
    for pre, post in [("baseline_200ms", "early_stim_200ms"),
                      ("pre_choice_100ms", "post_choice_100ms")]:
        da = ph["CIP_2"][post]-ph["CIP_2"][pre]
        db = ph["V3A_2"][post]-ph["V3A_2"][pre]
        good = np.isfinite(da) & np.isfinite(db)
        ci = block_ci((da-db)[good])
        contrasts.append(dict(session="CIP_2 minus V3A_2", contrast=post+" minus "+pre,
                              n_trials=int(good.sum()), delta_hz=float((da-db)[good].mean()),
                              ci_low=ci[0], ci_high=ci[1]))

    # Stimulus-conditioned phase differences for the focal pair.
    conditions = []
    for name in ["CIP_2", "V3A_2"]:
        s = sessions[name]
        for col, field in enumerate(["slant", "tilt", "FixDistance"]):
            for value in np.unique(s["cond"][:, col]):
                mask = s["cond"][:, col] == value
                for pre, post in [("baseline_200ms", "early_stim_200ms"),
                                  ("pre_choice_100ms", "post_choice_100ms")]:
                    diff = ph[name][post]-ph[name][pre]
                    good = mask & np.isfinite(diff)
                    conditions.append(dict(session=name, factor=field, value=float(value),
                                           contrast=post+" minus "+pre, n_trials=int(good.sum()),
                                           delta_hz=float(diff[good].mean())))
    write_csv("pair_audit.csv", audits)
    write_csv("population_correlations.csv", summaries)
    write_csv("correlation_models.csv", modelrows)
    write_csv("unit_pair_correlations_exploratory.csv", unitrows)
    write_csv("phase_rates.csv", phases)
    write_csv("phase_contrasts.csv", contrasts)
    write_csv("condition_phase_contrasts.csv", conditions)
    write_csv("focal_unit_phase_contrasts.csv", phase_units)
    write_csv("phase_sensitivity.csv", phase_checks)
    write_csv("drift_sensitivity.csv", sensitivity)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained", sharex=True)
    for ax, pair in zip(axes, [("CIP_3", "V3A_1"), ("CIP_1", "V3A_3")]):
        for name, values in zip(pair, drift_series[pair]):
            chunks = [values[i:i+25] for i in range(0, len(values), 25)]
            means = np.array([v.mean() for v in chunks]) / values.std()
            centers = [i+(len(v)-1)/2 for i, v in zip(range(0, len(values), 25), chunks)]
            ax.plot(centers, means, "o-", label=name)
        ax.axhline(0, color="gray", lw=.7)
        ax.set(title=" / ".join(pair), ylabel="Condition residual (SD units)\n25-trial block mean")
        ax.legend()
    axes[-1].set_xlabel("Trial index (zero-based)")
    fig.suptitle("Slow co-fluctuations remaining after stimulus-condition removal")
    fig.savefig(OUT / "trial_order_drift.png", dpi=180)
    plt.close(fig)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    labels = [a+" / "+b for a, b in PAIRS]
    for key, label in [("raw_r", "Raw"), ("condition_r", "Stimulus conditions"),
                       ("condition_drift_r", "+ session drift"),
                       ("condition_drift_baseline_r", "+ both-area baseline")]:
        ax[0].plot(range(4), [r[key] for r in summaries], "o-", label=label)
    ax[0].set(xticks=range(4), xticklabels=labels, ylabel="Population correlation (r)",
              title="Shared variability across matched recordings")
    ax[0].tick_params(axis="x", rotation=20)
    ax[0].axhline(0, color="gray", lw=.7)
    ax[0].legend(fontsize=8)
    xp, yp = residuals[("CIP_3", "V3A_1")]
    ax[1].scatter(xp, yp, s=10, alpha=.35)
    ax[1].set(xlabel="CIP_3 population residual (Hz)", ylabel="V3A_1 population residual (Hz)",
              title="CIP_3 / V3A_1 after condition, drift, baseline controls")
    fig.savefig(OUT / "shared_variability.png", dpi=180)
    plt.close(fig)

    psthrows = []
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for col, (anchor, lower, upper, title) in enumerate([
        (118, -.3, .8, "Stimulus onset (118)"),
        (120, -.3, .3, "Choice onset (120)"),
        (190, -.2, .25, "Actual saccade onset (190)")]):
        edges = np.arange(lower, upper+.00001, .02)
        for name, color in [("CIP_2", "#a44731"), ("V3A_2", "#2568a0")]:
            s = sessions[name]
            means, ns = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                r = rates(s, anchor, lo, hi)
                good = np.all(np.isfinite(r), axis=1)
                mean = float(r[good].mean()) if good.any() else np.nan
                means.append(mean); ns.append(int(good.sum()))
                psthrows.append(dict(session=name, anchor=anchor, start_s=float(lo), end_s=float(hi),
                                     n_trials=int(good.sum()), mean_hz=mean))
            centers = (edges[:-1]+edges[1:])/2
            axes[0, col].plot(centers, means, label=name, color=color)
            axes[1, col].plot(centers, ns, label=name, color=color)
        axes[0, col].set(title=title, ylabel="Mean firing rate (Hz / unit)")
        axes[1, col].set(xlabel="Time from event (s)", ylabel="Fully covered trials", ylim=(0, 800))
        for row in range(2): axes[row, col].axvline(0, color="gray", lw=.8, ls="--")
        axes[0, col].legend()
    fig.suptitle("CIP_2 / V3A_2: true event time, 20 ms bins; late bins use fewer trials", fontsize=13)
    fig.savefig(OUT / "event_aligned_activity.png", dpi=180)
    plt.close(fig)
    write_csv("event_aligned_psth.csv", psthrows)
    manifest = dict(seed=SEED, source_sha256={n:s["sha256"] for n,s in sessions.items()},
                    events={"118":"stimulus onset", "120":"choice onset", "190":"saccade onset"},
                    notes=["Exploratory; focal pairs selected after looking at the same data.",
                           "User confirmed simultaneous recording on 2026-09-14; exact metadata pairing independently verified.",
                           "95% moving-block bootstrap intervals use blocks of 25 trials, 2000 draws.",
                           "Correlation intervals condition on fitted residuals, do not refit nuisance models.",
                           "Circular-shift tests use offsets 50 through n-50; assume residual stationarity.",
                           "BH adjustment covers four primary condition+drift+baseline correlations only.",
                           "Behavior adjustment uses later reaction time/reward as sensitivity analysis, not causal control.",
                           "Fixed windows require complete coverage between trial-start and trial-end events.",
                           "No spike-time warping. No inference of connection direction or causality."])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print("PHASE CONTRASTS", json.dumps(contrasts), flush=True)


if __name__ == "__main__":
    main()
