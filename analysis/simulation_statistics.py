"""Descriptive spike/count checks for real versus simulated populations.

Counts have shape (trials, units, bins); count summaries use (trials, units).
Condition means can be fitted on training rows and reused without refitting on
test rows. Group/condition duplicates are averaged before treating groups as
repeats. None of these summaries supplies biological-replicate inference.
"""
import numpy as np


def _values(values, condition_ids, weights=None):
    x = np.asarray(values, float)
    c = np.asarray(condition_ids)
    if x.ndim != 2 or c.ndim != 1 or len(c) != len(x):
        raise ValueError("Expected trial-by-unit values and one condition ID per trial")
    w = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    if w.shape != (len(x),) or np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("Weights must be finite nonnegative row weights")
    if not np.all(np.isfinite(x)) or not np.any(w > 0):
        raise ValueError("Values must be finite and some row weight positive")
    return x, c, w


def window_counts(counts, bin_centers_s, start_s=0., end_s=.5):
    """Sum bins with centers in [start,end); callers must use aligned bin edges."""
    x, t = np.asarray(counts, float), np.asarray(bin_centers_s, float)
    if x.ndim != 3 or t.ndim != 1 or x.shape[2] != len(t):
        raise ValueError("Expected counts[trials,units,bins] and matching centers")
    if end_s <= start_s or np.any(x < 0) or not np.all(np.isfinite(x)):
        raise ValueError("Need a positive window and finite nonnegative counts")
    take = (t >= start_s) & (t < end_s)
    if not np.any(take):
        raise ValueError("Window contains no bins")
    return x[:, :, take].sum(2)


def collapse_group_condition_cells(values, condition_ids, group_ids, weights=None):
    """Return values,condition,group,weight for equal-weight group×condition cells.

    Supplied weights determine the within-cell average; output cells each have
    weight one. Thus two duplicate rows in one export group never become two
    independent repeats. Fractional counts after averaging are intentional.
    """
    x, c, w = _values(values, condition_ids, weights)
    g = np.asarray(group_ids)
    if g.shape != c.shape:
        raise ValueError("Need one group ID per row")
    out, cc, gg = [], [], []
    for group in np.unique(g):
        for condition in np.unique(c[g == group]):
            take = (g == group) & (c == condition) & (w > 0)
            if np.any(take):
                out.append(np.average(x[take], axis=0, weights=w[take]))
                cc.append(condition)
                gg.append(group)
    return np.asarray(out), np.asarray(cc), np.asarray(gg), np.ones(len(out))


def fit_condition_means(values, condition_ids, weights=None):
    """Fit condition-specific unit means on explicitly supplied (training) rows."""
    x, c, w = _values(values, condition_ids, weights)
    return {condition.item() if hasattr(condition, "item") else condition:
            np.average(x[(c == condition) & (w > 0)], axis=0,
                       weights=w[(c == condition) & (w > 0)])
            for condition in np.unique(c[w > 0])}


def condition_residuals(values, condition_ids, fitted):
    """Subtract supplied means; unseen conditions raise instead of using test data."""
    x, c, _ = _values(values, condition_ids)
    try:
        prediction = np.stack([fitted[k.item() if hasattr(k, "item") else k] for k in c])
    except KeyError as error:
        raise ValueError(f"Condition absent from fitted training means: {error}") from error
    if prediction.shape != x.shape or not np.all(np.isfinite(prediction)):
        raise ValueError("Fitted condition means have wrong shape or nonfinite values")
    return x - prediction


def condition_group_residuals(values, condition_ids, group_ids, weights=None):
    """Weighted additive condition+group residuals fitted on supplied rows only.

    This is descriptive within this subset, or suitable for a TRAIN-only fitting
    objective. It does not estimate effects for unseen held-out groups. Weighted
    least squares handles redundant dummy columns without choosing a reference.
    """
    x, c, w = _values(values, condition_ids, weights)
    g = np.asarray(group_ids)
    if g.shape != c.shape:
        raise ValueError("Need one group ID per row")
    _, ci = np.unique(c, return_inverse=True)
    _, gi = np.unique(g, return_inverse=True)
    design = np.column_stack([np.eye(ci.max() + 1)[ci], np.eye(gi.max() + 1)[gi]])
    root_w = np.sqrt(w[:, None])
    coefficients = np.linalg.lstsq(design * root_w, x * root_w, rcond=None)[0]
    return x - design @ coefficients


def _weighted_corr(x, y, w):
    xc = x - np.average(x, weights=w)
    yc = y - np.average(y, weights=w)
    denominator = np.sqrt(np.sum(w * xc * xc) * np.sum(w * yc * yc))
    return float(np.sum(w * xc * yc) / denominator) if denominator > 1e-14 else np.nan


def condition_adjusted_population_correlation(values, condition_ids, area,
                                              weights=None, condition_means=None,
                                              group_ids=None):
    """Condition-adjusted mean-population r and average cross-area unit-pair r.

    Passing condition_means prevents fitting on these rows. With None, this is a
    descriptive, in-sample condition centering, explicitly flagged in output.
    A training mean reused on simulation includes condition-mean model errors;
    use separately fitted simulated TRAIN means for a noise-only comparison.
    """
    x, c, w = _values(values, condition_ids, weights)
    if group_ids is not None:
        x, c, _, w = collapse_group_condition_cells(x, c, group_ids, w)
    a = np.asarray(area)
    labels = np.unique(a)
    if a.shape != (x.shape[1],) or len(labels) != 2:
        raise ValueError("Area must assign every unit to exactly two populations")
    fitted_here = condition_means is None
    if fitted_here:
        condition_means = fit_condition_means(x, c, w)
    r = condition_residuals(x, c, condition_means)
    left, right = r[:, a == labels[0]], r[:, a == labels[1]]
    pair_r = np.array([_weighted_corr(left[:, i], right[:, j], w)
                       for i in range(left.shape[1]) for j in range(right.shape[1])])
    return dict(population_r=_weighted_corr(left.mean(1), right.mean(1), w),
                mean_unit_pair_r=float(np.nanmean(pair_r)) if np.any(np.isfinite(pair_r)) else np.nan,
                n_rows=len(x), effective_n=float(w.sum() ** 2 / np.sum(w * w)),
                means_fitted_on_input=fitted_here)


def conditional_fano(values, condition_ids, weights=None, group_ids=None):
    """Per-unit pooled conditional Fano = mean_c(var_c)/mean_c(mean_c).

    Within-condition variance uses the unbiased weighted denominator W−sum(w²)/W.
    Conditions with fewer than two effective repeats are omitted. When group IDs
    are supplied, first average each group×condition cell and give cells equal
    weight. This does not remove slow group effects or correct low-repeat noise.
    """
    x, c, w = _values(values, condition_ids, weights)
    if np.any(x < 0):
        raise ValueError("Fano factors require nonnegative counts")
    if group_ids is not None:
        x, c, _, w = collapse_group_condition_cells(x, c, group_ids, w)
    means, variances, conditions, repeats = [], [], [], []
    for condition in np.unique(c[w > 0]):
        take = (c == condition) & (w > 0)
        wc, xc = w[take], x[take]
        denominator = wc.sum() - np.sum(wc * wc) / wc.sum()
        if denominator <= 1e-14:
            continue
        mu = np.average(xc, axis=0, weights=wc)
        means.append(mu)
        variances.append(np.sum(wc[:, None] * (xc - mu) ** 2, axis=0) / denominator)
        conditions.append(condition)
        repeats.append(wc.sum() ** 2 / np.sum(wc * wc))
    if not means:
        raise ValueError("No condition has two effective repeats")
    mean, var = np.mean(means, axis=0), np.mean(variances, axis=0)
    fano = np.divide(var, mean, out=np.full_like(mean, np.nan), where=mean > 0)
    return dict(fano=fano, mean_count=mean, conditional_variance=var,
                condition_means=np.asarray(means), condition_variances=np.asarray(variances),
                conditions=np.asarray(conditions), effective_repeats=np.asarray(repeats),
                n_conditions=len(conditions))


def isi_statistics(spikes, window=(0., .5), weights=None, refractory_s=.002,
                   thresholds_s=(.001, .002, .005, .01)):
    """Summarize ISIs formed inside each trial; never join trial boundaries.

    spikes[trial][unit] are spike times relative to the same anchor, in seconds.
    CV pools within-trial intervals per unit and thus still mixes firing-rate
    nonstationarity; mean_trial_cv additionally averages trial CVs (>=2 ISIs).
    Fractions strictly below each threshold tolerate 1e−12-s floating error.
    """
    ntrial = len(spikes)
    if not ntrial or not len(spikes[0]):
        raise ValueError("Need nonempty trial/unit spike arrays")
    nunit = len(spikes[0])
    w = np.ones(ntrial) if weights is None else np.asarray(weights, float)
    if w.shape != (ntrial,) or np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise ValueError("Invalid trial weights")
    lo, hi = window
    thresholds = np.asarray(thresholds_s, float)
    if hi <= lo or refractory_s < 0 or np.any(thresholds <= 0):
        raise ValueError("Invalid window or thresholds")
    intervals, iw, trial_cvs, trial_cvw = ([[] for _ in range(nunit)] for _ in range(4))
    for row, weight in zip(spikes, w):
        if len(row) != nunit:
            raise ValueError("Unit count differs across trials")
        for unit, times in enumerate(row):
            t = np.asarray(times, float).ravel()
            if not np.all(np.isfinite(t)) or np.any(np.diff(t) < 0):
                raise ValueError("Spike times must be finite and sorted per trial")
            dt = np.diff(t[(t >= lo) & (t < hi)])
            if weight > 0 and len(dt):
                intervals[unit].extend(dt)
                iw[unit].extend(np.full(len(dt), weight))
                if len(dt) >= 2 and dt.mean() > 0:
                    trial_cvs[unit].append(dt.std(ddof=1) / dt.mean())
                    trial_cvw[unit].append(weight)
    n = np.array([len(x) for x in intervals])
    mass = np.zeros(nunit)
    mean = np.full(nunit, np.nan)
    cv = np.full(nunit, np.nan)
    trialcv = np.full(nunit, np.nan)
    frac = np.full((nunit, len(thresholds)), np.nan)
    violations = np.zeros(nunit)
    for unit in range(nunit):
        if not n[unit]:
            continue
        dt, ww = np.asarray(intervals[unit]), np.asarray(iw[unit])
        mass[unit] = ww.sum()
        mean[unit] = np.average(dt, weights=ww)
        denominator = ww.sum() - np.sum(ww * ww) / ww.sum()
        if denominator > 0 and mean[unit] > 0:
            cv[unit] = np.sqrt(np.sum(ww * (dt - mean[unit]) ** 2) / denominator) / mean[unit]
        frac[unit] = [(ww * (dt < threshold - 1e-12)).sum() / ww.sum() for threshold in thresholds]
        violations[unit] = (ww * (dt < refractory_s - 1e-12)).sum()
        if trial_cvs[unit]:
            trialcv[unit] = np.average(trial_cvs[unit], weights=trial_cvw[unit])
    return dict(n_intervals=n, weighted_intervals=mass, mean_isi_s=mean, isi_cv=cv,
                mean_trial_cv=trialcv, thresholds_s=thresholds, fraction_below=frac,
                refractory_s=refractory_s, weighted_refractory_violations=violations,
                pooled_fraction_below=(np.nansum(frac * mass[:, None], axis=0) / mass.sum()
                                       if mass.sum() else np.full(len(thresholds), np.nan)))


def population_statistics(counts, condition_ids, area, bin_centers_s, weights=None,
                          condition_means=None, group_ids=None, spikes=None,
                          window=(0., .5), refractory_s=.002):
    """Convenience entry point for counts[trial,unit,bin] plus optional raw spikes."""
    totals = window_counts(counts, bin_centers_s, *window)
    result = dict(correlation=condition_adjusted_population_correlation(
        totals, condition_ids, area, weights, condition_means, group_ids),
        count_variability=conditional_fano(totals, condition_ids, weights, group_ids))
    if spikes is not None:
        result["isi"] = isi_statistics(spikes, window, weights, refractory_s)
    return result
