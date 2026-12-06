"""Held-out causal count forecasting for the recorded CIP and V3A units.

The fixed comparison scores 10 ms count distributions during the first 500 ms
after EID118. Each forecast can condition on the stimulus label and on spikes
strictly before its bin. Fit every neural preprocessing parameter and model on
the other six complete export groups. This is an observed-history forecast.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import gammaln

from paired_area_followup import PAIRS, ROOT, load


OUT = ROOT / "results" / "simulation_network" / "spike_forecast"
FOLDS = [(0, 4), (1, 5), (2, 6), (3, 7)]
BIN_S = .010
EDGES = np.arange(-10, 51) * BIN_S
N_HISTORY = 10
N_SCORE = 50
LAGS = [(0, 1), (1, 3), (3, 10)]
RIDGE = .01
PRIOR_TRIALS = 8.
RATE_FLOOR_HZ = .25
MODELS = {"stimulus": 0, "self": 3, "own_area": 6, "other_area": 9}
CALIBRATION_EDGES = np.array([0., .01, .025, .05, .1, .2, .35, .5, .75, 1.000001])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_counts(names):
    sessions = [load(name) for name in names]
    a, b = sessions
    if len(a["trials"]) != len(b["trials"]) or not np.array_equal(a["cond"], b["cond"]):
        raise ValueError("The recordings do not have aligned trial conditions")
    if any(not np.array_equal(a["ev"][code], b["ev"][code]) for code in [111, 112, 118]):
        raise ValueError("The recordings do not have matched event times")
    condition_values, condition = np.unique(a["cond"], axis=0, return_inverse=True)
    group = []
    for trial in a["trials"]:
        events = np.atleast_1d(trial.EID)
        marker = events[(events >= 2200) & (events < 2500)]
        if len(marker) != 1:
            raise ValueError("Expected one raw export-group marker per trial")
        group.append(int(marker[0]) - 2201)
    group = np.asarray(group)
    if len(condition_values) != 96:
        raise ValueError("Expected the 96 known stimulus conditions")
    include = group < 8
    group, condition = group[include], condition[include]
    row_ids = np.flatnonzero(include)
    weights = np.ones(len(group))
    for g in range(8):
        for c in range(96):
            cell = (group == g) & (condition == c)
            if not cell.any():
                raise ValueError(f"Condition {c} absent from export group {g}")
            weights[cell] = 1. / cell.sum()
    area, labels, counts = [], [], []
    for a, session in enumerate(sessions):
        onset = session["ev"][118][row_ids]
        if not (np.all(onset + EDGES[0] >= session["ev"][111][row_ids] - 1e-9)
                and np.all(onset + EDGES[-1] <= session["ev"][112][row_ids] + 1e-9)):
            raise ValueError("A trial does not cover the complete history and score windows")
        spikes = np.zeros((len(group), len(EDGES) - 1, len(session["labels"])), dtype=np.int16)
        for index, original_row in enumerate(row_ids):
            for unit, times in enumerate(session["spikes"][original_row]):
                relative = times - onset[index]
                bins = np.searchsorted(EDGES, relative, side="right") - 1
                bins = bins[(bins >= 0) & (bins < spikes.shape[1])]
                spikes[index, :, unit] = np.bincount(bins, minlength=spikes.shape[1])
        counts.append(spikes)
        area.extend([a] * len(session["labels"]))
        labels.extend(session["name"] + ":" + label for label in session["labels"])
    return dict(counts=np.concatenate(counts, axis=2), area=np.asarray(area), labels=labels,
                group=group, condition=condition, weights=weights, source_rows=row_ids,
                sources={session["name"]: session["sha256"] for session in sessions})


def causal_histories(counts, area):
    """Trial × score-bin × unit × feature. Each bin uses completed bins only."""
    counts = np.asarray(counts)
    score_bins = np.arange(N_HISTORY, N_HISTORY + N_SCORE)
    prefix = np.concatenate([np.zeros_like(counts[:, :1]), np.cumsum(counts, axis=1)], axis=1)
    recent = np.stack([prefix[:, score_bins - left] - prefix[:, score_bins - right]
                       for left, right in LAGS], axis=-1).astype(float)
    features = np.empty((*recent.shape[:-1], 9), dtype=float)
    features[..., :3] = recent
    for a in [0, 1]:
        own = area == a
        if own.sum() < 2 or (~own).sum() < 1:
            raise ValueError("Need at least two units in each area for leave-one-unit-out history")
        own_total = recent[:, :, own].sum(axis=2, keepdims=True)
        features[:, :, own, 3:6] = (own_total - recent[:, :, own]) / (own.sum() - 1)
        features[:, :, own, 6:9] = recent[:, :, ~own].mean(axis=2, keepdims=True)
    return features


def stimulus_offset(train_counts, train_conditions, train_weights):
    """Expected count by known stimulus condition, time bin and recorded unit."""
    baseline = np.einsum("r,rtu->tu", train_weights / train_weights.sum(), train_counts)
    baseline = gaussian_filter1d(baseline, sigma=1., axis=0, mode="nearest")
    baseline = np.maximum(baseline, RATE_FLOOR_HZ * BIN_S)
    scored_counts = train_counts[:, N_HISTORY:].sum(axis=1)
    mean_trial_count = np.einsum("r,ru->u", train_weights / train_weights.sum(), scored_counts)
    gains = []
    for condition in range(96):
        take = train_conditions == condition
        if not take.any():
            raise ValueError(f"Condition {condition} absent from training data")
        condition_sum = np.einsum("r,ru->u", train_weights[take], scored_counts[take])
        expected = mean_trial_count * train_weights[take].sum()
        prior = PRIOR_TRIALS * np.maximum(mean_trial_count, RATE_FLOOR_HZ * BIN_S * N_SCORE)
        gains.append((condition_sum + prior) / (expected + prior))
    return baseline[None, :, :] * np.asarray(gains)[:, None, :]


def standardize_training(training, test, weights):
    mean = np.average(training, axis=0, weights=weights)
    sd = np.sqrt(np.average((training - mean) ** 2, axis=0, weights=weights))
    sd = np.where(sd > 1e-10, sd, 1.)
    return (training - mean) / sd, (test - mean) / sd, mean, sd


def poisson_fit(x, y, offset, weights, initial=None):
    """Solve the small convex offset GLM by damped Newton iterations."""
    design = np.column_stack([np.ones(len(y)), x])
    weights = weights / weights.sum()
    penalty = np.r_[0., np.full(x.shape[1], RIDGE)]
    beta = np.zeros(design.shape[1]) if initial is None else initial.copy()

    def objective(coef, eta):
        if eta.max() > 500:
            return np.inf
        return float(weights @ (np.exp(eta) - y * eta) + .5 * (penalty * coef) @ coef)

    for iteration in range(30):
        eta = offset + design @ beta
        mu = np.exp(eta)
        gradient = design.T @ (weights * (mu - y)) + penalty * beta
        if np.max(abs(gradient)) < 1e-8:
            return beta, iteration
        hessian = design.T @ ((weights * mu)[:, None] * design) + np.diag(penalty)
        direction = -np.linalg.solve(hessian, gradient)
        before = objective(beta, eta)
        eta_direction = design @ direction
        descent = gradient @ direction
        for power in range(24):
            step = 2. ** (-power)
            proposed = beta + step * direction
            if objective(proposed, eta + step * eta_direction) <= before + 1e-4 * step * descent:
                beta = proposed
                break
        else:
            raise RuntimeError("Poisson fit failed its descent check")
    raise RuntimeError("Poisson fit failed to converge")


def heldout_metrics(y, eta, weights):
    mean = np.exp(eta)
    event = y > 0
    probability = -np.expm1(-mean)
    ll = y * eta - mean - gammaln(y + 1.)
    indices = np.searchsorted(CALIBRATION_EDGES, probability, side="right") - 1
    n_groups = len(CALIBRATION_EDGES) - 1
    bins = np.bincount(indices, weights=weights, minlength=n_groups)
    observed = np.bincount(indices, weights=weights * event, minlength=n_groups)
    predicted = np.bincount(indices, weights=weights * probability, minlength=n_groups)
    return dict(log_likelihood_nats=float(weights @ ll), observed_spikes=float(weights @ y),
                expected_spikes=float(weights @ mean), weighted_bins=float(weights.sum()),
                binary_brier_sum=float(weights @ ((event - probability) ** 2)),
                calibration_bins=bins, calibration_observed=observed, calibration_predicted=predicted)


def sum_metrics(items):
    return {key: sum(item[key] for item in items) for key in items[0]}


def summarize(metrics, baseline, previous):
    n = metrics["weighted_bins"]
    spikes = metrics["observed_spikes"]
    ll = metrics["log_likelihood_nats"]
    return {key: value for key, value in metrics.items() if np.ndim(value) == 0} | dict(
        ll_nats_per_bin=ll / n,
        bits_per_spike_vs_stimulus=(ll - baseline["log_likelihood_nats"]) / (spikes * np.log(2.)),
        bits_per_spike_vs_previous=(ll - previous["log_likelihood_nats"]) / (spikes * np.log(2.)),
        observed_over_expected=spikes / metrics["expected_spikes"],
        binary_brier=metrics["binary_brier_sum"] / n,
        binary_calibration_ece=float(np.abs(metrics["calibration_observed"] - metrics["calibration_predicted"]).sum() / n))


def evaluate_fold(data, histories, fold):
    test = np.isin(data["group"], FOLDS[fold])
    train = ~test
    if not (np.isclose(data["weights"][train].sum(), 576) and np.isclose(data["weights"][test].sum(), 192)):
        raise ValueError("Unexpected number of balanced training or test cells")
    counts = data["counts"][:, N_HISTORY:]
    offset = stimulus_offset(data["counts"][train], data["condition"][train], data["weights"][train])
    expected_histories = causal_histories(offset, data["area"])
    train_weights = np.repeat(data["weights"][train], N_SCORE)
    test_weights = np.repeat(data["weights"][test], N_SCORE)
    metrics, coefficients = {model: [] for model in MODELS}, []
    for unit, label in enumerate(data["labels"]):
        y_train = counts[train, :, unit].ravel()
        y_test = counts[test, :, unit].ravel()
        log_train = np.log(offset[data["condition"][train], N_HISTORY:, unit]).ravel()
        log_test = np.log(offset[data["condition"][test], N_HISTORY:, unit]).ravel()
        residual_history = histories[:, :, unit] - expected_histories[data["condition"], :, unit]
        x_train, x_test, feature_mean, feature_sd = standardize_training(
            residual_history[train].reshape(-1, 9), residual_history[test].reshape(-1, 9), train_weights)
        fit = np.array([0.])
        for model, n_features in MODELS.items():
            initial = np.pad(fit, (0, n_features + 1 - len(fit)))
            fit, iterations = poisson_fit(x_train[:, :n_features], y_train, log_train, train_weights, initial)
            log_mu = log_test + fit[0] + x_test[:, :n_features] @ fit[1:]
            metrics[model].append(heldout_metrics(y_test, log_mu, test_weights))
            coefficients.append(dict(unit=label, model=model, iterations=iterations, intercept=float(fit[0]),
                                     history_coefficients=fit[1:].tolist(),
                                     training_feature_mean=feature_mean[:n_features].tolist(),
                                     training_feature_sd=feature_sd[:n_features].tolist()))
    return metrics, coefficients, int(train.sum()), int(test.sum())


def check_history_boundaries():
    """A single spike can affect only later bins and never another trial."""
    counts = np.zeros((2, len(EDGES) - 1, 4))
    counts[0, N_HISTORY + 2, 0] = 1
    feature = causal_histories(counts, np.array([0, 0, 1, 1]))
    np.testing.assert_array_equal(feature[1], 0.)
    np.testing.assert_array_equal(feature[0, :3], 0.)
    np.testing.assert_array_equal(feature[0, 3, :, 0], [1., 0., 0., 0.])
    np.testing.assert_array_equal(feature[0, 3, :, 3], [0., 1., 0., 0.])
    np.testing.assert_array_equal(feature[0, 3, :, 6], [0., 0., .5, .5])
    np.testing.assert_array_equal(feature[0, 13:], 0.)


def write_table(path, rows):
    import csv

    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison_rows(context, metrics_by_model):
    baseline = metrics_by_model["stimulus"]
    previous = baseline
    rows = []
    for model, metrics in metrics_by_model.items():
        rows.append(dict(**context, model=model, **summarize(metrics, baseline, previous)))
        previous = metrics
    return rows


def calibration_rows(context, metrics_by_model):
    rows = []
    for model, metrics in metrics_by_model.items():
        for index, (left, right) in enumerate(zip(CALIBRATION_EDGES[:-1], CALIBRATION_EDGES[1:])):
            count = float(metrics["calibration_bins"][index])
            if count > 0:
                rows.append(dict(**context, model=model, lower_probability=float(left),
                                 upper_probability=min(float(right), 1.), weighted_bins=count,
                                 observed_event_rate=float(metrics["calibration_observed"][index] / count),
                                 mean_predicted_event_probability=float(metrics["calibration_predicted"][index] / count)))
    return rows


def figures(output, pooled, reliability):
    names = ["Self history", "Other units in same area", "Other area"]
    colors = ["#007eac", "#a56825", "#6c589c"]
    history_models = list(MODELS)[1:]
    areas = [row["file"] for row in pooled if row["level"] == "area" and row["model"] == "stimulus"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    x = np.arange(len(areas))
    for index, (model, label, color) in enumerate(zip(history_models, names, colors)):
        by_area = {row["file"]: row for row in pooled if row["level"] == "area" and row["model"] == model}
        axes[0].bar(x + (index - 1) * .25, [by_area[area]["bits_per_spike_vs_previous"] for area in areas],
                    width=.23, label=label, color=color)
    axes[0].set(xticks=x, xticklabels=areas, ylabel="Added held-out bits per spike", title="Increment at each model step")
    axes[0].tick_params(axis="x", labelrotation=40)
    axes[0].axhline(0, color="black", lw=.7)
    axes[0].legend(fontsize=8)
    for model, label, color in zip(MODELS, ["Stimulus", "Self", "Self + own area", "All histories"], ["#333333"] + colors):
        rows = [row for row in reliability if row["level"] == "all" and row["model"] == model]
        axes[1].plot([row["mean_predicted_event_probability"] for row in rows],
                     [row["observed_event_rate"] for row in rows], "o-", ms=3, label=label, color=color)
    axes[1].plot([0, 1], [0, 1], "--", color="gray", lw=.7)
    axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel="Forecast probability of any spike", ylabel="Observed fraction",
                title="Pooled event calibration")
    axes[1].legend(fontsize=8)
    fig.suptitle("10 ms conditional forecasts on held-out export groups")
    fig.savefig(output / "heldout_forecast.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    check_history_boundaries()
    unit_rows, area_rows, pair_rows, pooled, reliability = [], [], [], [], []
    all_metrics = {model: [] for model in MODELS}
    all_coefficients, source_hashes = [], {}
    for names in PAIRS:
        pair = "/".join(names)
        data = paired_counts(names)
        source_hashes.update(data["sources"])
        histories = causal_histories(data["counts"], data["area"])
        pair_metrics = {model: [] for model in MODELS}
        for fold, groups in enumerate(FOLDS):
            metrics, coefficients, n_train, n_test = evaluate_fold(data, histories, fold)
            common = dict(pair=pair, fold=fold, heldout_raw_groups=";".join(str(2201 + group) for group in groups),
                          n_training_rows=n_train, n_test_rows=n_test)
            all_coefficients.extend(dict(**common, **row) for row in coefficients)
            for index, unit in enumerate(data["labels"]):
                unit_rows.extend(comparison_rows(dict(**common, file=names[data["area"][index]], unit=unit),
                                                 {model: items[index] for model, items in metrics.items()}))
            for a, name in enumerate(names):
                area_metrics = {model: sum_metrics([items[index] for index in np.flatnonzero(data["area"] == a)])
                                for model, items in metrics.items()}
                area_rows.extend(comparison_rows(dict(**common, file=name), area_metrics))
                for model, metric in area_metrics.items():
                    pair_metrics[model].append((name, metric))
            fold_metrics = {model: sum_metrics(items) for model, items in metrics.items()}
            pair_rows.extend(comparison_rows(common, fold_metrics))
            print(json.dumps(dict(pair=pair, fold=fold,
                                  cross_area_bits_per_spike=pair_rows[-1]["bits_per_spike_vs_previous"])), flush=True)
        for name in names:
            context = dict(level="area", pair=pair, file=name)
            metrics = {model: sum_metrics([item for area, item in items if area == name])
                       for model, items in pair_metrics.items()}
            pooled.extend(comparison_rows(context, metrics))
            reliability.extend(calibration_rows(context, metrics))
        context = dict(level="pair", pair=pair, file="")
        metrics = {model: sum_metrics([item for _, item in items]) for model, items in pair_metrics.items()}
        pooled.extend(comparison_rows(context, metrics))
        reliability.extend(calibration_rows(context, metrics))
        for model, metric in metrics.items():
            all_metrics[model].append(metric)
    context = dict(level="all", pair="", file="")
    totals = {model: sum_metrics(items) for model, items in all_metrics.items()}
    pooled.extend(comparison_rows(context, totals))
    reliability.extend(calibration_rows(context, totals))
    write_table(output / "unit_folds.csv", unit_rows)
    write_table(output / "area_folds.csv", area_rows)
    write_table(output / "pair_folds.csv", pair_rows)
    write_table(output / "summary.csv", pooled)
    write_table(output / "calibration.csv", reliability)
    (output / "coefficients.json").write_text(json.dumps(all_coefficients, indent=2, allow_nan=False) + "\n")
    figures(output, pooled, reliability)
    manifest = dict(
        script_sha256=sha256(__file__), loader_sha256=sha256(ROOT / "analysis" / "paired_area_followup.py"),
        source_sha256=source_hashes, pairs=PAIRS, folds_raw=[[2201 + g for g in fold] for fold in FOLDS],
        models=dict(stimulus="training offset and unpenalized unit intercept",
                    self="stimulus plus three self-history count windows",
                    own_area="self plus mean preceding counts across same-area units excluding target",
                    other_area="own-area model plus mean preceding counts across the other area"),
        bin_width_s=BIN_S, scored_window_s=[0., .5], observed_history_window_s=[-.1, .5],
        anchor="EID118", history_windows_ms=[[-10, 0], [-30, -10], [-100, -30]],
        feature_processing="subtract training-only time/condition expected counts in each source window; standardize from training rows",
        offset="training-only PSTH in each 10ms bin Gaussian-smoothed at sigma10ms, rate floor0.25Hz; multiply by known condition gain shrunk toward1 using8prior trials",
        ridge="0.01/2 * sum(squared standardized-feature coefficients) added to mean training bin NLL; unit intercept unpenalized",
        train_test_design="six groups training, two held out; one score per complete group×condition cell using inverse multiplicity row weights; partial group2209 excluded",
        output_log_score="full Poisson log probability includes log(count!); bits/spike differences are weighted log-score differences divided by observed weighted spikes and log(2)",
        calibration="event probability1-exp(-mu), Brier/ECE weighted by scored bins; observed_over_expected uses full count means",
        aggregate="sum log likelihood/count/bin weights over units and folds, then calculate metrics; matched increments always compare same target bins",
        inputs_available_at_forecast="stimulus condition and time, and earlier spikes in same trial including 100ms prestimulus; no current/future spikes or other trial history",
        scope="conditional forecasts evaluated within same recordings; no circuit identification or autonomous rollout",
        limitations=["Known condition labels and observed earlier spikes are supplied at forecast time",
                     "Temporal and condition offsets are separable; remaining mean structure or unmodeled common input can contribute to history gain",
                     "Same-session export block validation, one animal, potential repeated units across days",
                     "Fold/unit scores share data; comparison is descriptive and no independence p-values are computed",
                     "Poisson count family and three fixed coarse history windows restrict interpretation"],
        checks=dict(earlier_and_current_bins_unaffected_by_future_spike=True, histories_restart_each_trial=True,
                    own_area_excludes_target=True, all_model_fits_converged=True),
        output_rows=dict(unit_folds=len(unit_rows), area_folds=len(area_rows), pair_folds=len(pair_rows),
                         summary=len(pooled), calibration=len(reliability)))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
