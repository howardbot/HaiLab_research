"""Test two causal trial summaries in the 10 ms CIP/V3A count forecast.

The original outer folds were already used in an exploratory residual screen.
This comparison holds out the same responses during estimation, and reports
fixed incremental models on the same bins and test trials.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from paired_area_followup import load, rates
import simulation_spike_forecast as forecast


OUT = forecast.ROOT / "results" / "simulation_network" / "state_forecast"
EARLY_BINS = 10
GATE_BIN = 20
WINDOWS = {"0_to_500ms": slice(None), "200_to_500ms": slice(GATE_BIN, None)}
MODELS = ["M3_original", "M4_prestimulus", "M5_prestimulus_and_early"]


def prestimulus_counts(names, data):
    values = []
    for name in names:
        session = load(name)
        if session["sha256"] != data["sources"][name]:
            raise ValueError("MAT file changed while preparing count histories")
        count = rates(session, 118, -.5, 0.)[data["source_rows"]] * .5
        if not np.all(np.isfinite(count)):
            raise ValueError("Every scored row must have the entire 500 ms prestimulus window")
        values.append(count)
    return np.column_stack(values)


def shrunk_condition_counts(values, train, conditions, weights):
    training = values[train]
    training_weights = weights[train]
    training_conditions = conditions[train]
    overall = np.average(training, axis=0, weights=training_weights)
    expected = np.empty((96, values.shape[1]))
    for condition in range(96):
        include = training_conditions == condition
        w = training_weights[include]
        observed = w @ training[include]
        expected[condition] = (observed + forecast.PRIOR_TRIALS * overall) / (w.sum() + forecast.PRIOR_TRIALS)
    return expected[conditions]


def state_features(counts, prestimulus, conditions, area, train, weights, offset):
    pre = prestimulus - shrunk_condition_counts(prestimulus, train, conditions, weights)
    pre_other_units = np.empty_like(pre)
    for population in np.unique(area):
        units = area == population
        pre_other_units[:, units] = (pre[:, units].sum(1, keepdims=True) - pre[:, units]) / (units.sum() - 1)
    early = counts[:, :EARLY_BINS].sum(axis=1) - offset[conditions, :EARLY_BINS].sum(axis=1)
    return np.stack([pre, pre_other_units, early], axis=-1)


def append_state_features(short_train, short_test, state_train, state_test, weights):
    # Estimate the early feature scale on training trial values. Then gate the
    # standardized column, so its direct contribution before 200 ms is zero.
    z_train, z_test, _, _ = forecast.standardize_training(state_train, state_test, weights)

    def combine(short, z):
        repeated = np.broadcast_to(z[:, None], (*short.shape[:2], z.shape[-1])).copy()
        repeated[:, :GATE_BIN, 2] = 0.
        return np.concatenate([short, repeated], axis=-1)

    return combine(short_train, z_train), combine(short_test, z_test)


def check_early_gate():
    short_train = np.zeros((3, forecast.N_SCORE, 9))
    short_test = short_train[:2]
    state_train = np.array([[1., 2., 3.], [2., 3., 5.], [4., 7., 8.]])
    state_test = np.zeros((2, 3))
    altered = state_test.copy()
    altered[:, 2] = 20.
    weights = np.ones(3)
    _, actual = append_state_features(short_train, short_test, state_train, state_test, weights)
    _, changed = append_state_features(short_train, short_test, state_train, altered, weights)
    np.testing.assert_array_equal(actual[:, :GATE_BIN], changed[:, :GATE_BIN])
    np.testing.assert_array_equal(actual[:, :GATE_BIN, -1], 0.)
    if np.any(actual[:, GATE_BIN:, -1] == changed[:, GATE_BIN:, -1]):
        raise AssertionError("The completed early count should affect eligible bins")


def fold_forecasts(data, histories, pre, old_coefficients, fold):
    test = np.isin(data["group"], forecast.FOLDS[fold])
    train = ~test
    weights = data["weights"]
    conditions = data["condition"]
    raw_counts = data["counts"]
    counts = raw_counts[:, forecast.N_HISTORY:]
    offset = forecast.stimulus_offset(raw_counts[train], conditions[train], weights[train])
    expected_histories = forecast.causal_histories(offset, data["area"])
    offset = offset[:, forecast.N_HISTORY:]
    states = state_features(counts, pre, conditions, data["area"], train, weights, offset)
    train_weights = np.repeat(weights[train], forecast.N_SCORE)
    scores = {window: {model: [] for model in MODELS} for window in WINDOWS}
    for unit, label in enumerate(data["labels"]):
        previous = old_coefficients[fold, label]
        beta = np.r_[previous["intercept"], previous["history_coefficients"]]
        deviations = histories[:, :, unit] - expected_histories[conditions, :, unit]
        short = (deviations - previous["training_feature_mean"]) / previous["training_feature_sd"]
        x_train, x_test = append_state_features(short[train], short[test], states[train, unit],
                                                 states[test, unit], weights[train])
        log_train = np.log(offset[conditions[train], :, unit])
        log_test = np.log(offset[conditions[test], :, unit])
        train_y = counts[train, :, unit].ravel()
        test_y = counts[test, :, unit]
        for model, n_features in zip(MODELS, [9, 11, 12]):
            if model != MODELS[0]:
                beta, _ = forecast.poisson_fit(x_train[:, :, :n_features].reshape(-1, n_features), train_y,
                                               log_train.ravel(), train_weights,
                                               initial=np.pad(beta, (0, n_features + 1 - len(beta))))
            log_mean = log_test + beta[0] + x_test[:, :, :n_features] @ beta[1:]
            for window, select in WINDOWS.items():
                y = test_y[:, select]
                metrics = forecast.heldout_metrics(y.ravel(), log_mean[:, select].ravel(),
                                                    np.repeat(weights[test], y.shape[1]))
                scores[window][model].append(metrics)
    return scores


def aggregate_units(scores, indices):
    return {model: forecast.sum_metrics([values[index] for index in indices]) for model, values in scores.items()}


def rows_for_models(context, models):
    rows = []
    baseline = previous = models[MODELS[0]]
    for model, metrics in models.items():
        if not (metrics["observed_spikes"] == baseline["observed_spikes"] and
                metrics["weighted_bins"] == baseline["weighted_bins"]):
            raise AssertionError("Model comparisons require identical scoring bins and denominators")
        row = forecast.summarize(metrics, baseline, previous)
        row["bits_per_spike_vs_M3"] = row.pop("bits_per_spike_vs_stimulus")
        rows.append(dict(**context, model=model, **row))
        previous = metrics
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    check_early_gate()
    manifest_path = forecast.OUT / "manifest.json"
    coefficient_path = forecast.OUT / "coefficients.json"
    old_results_path = forecast.OUT / "pair_folds.csv"
    original_manifest = json.loads(manifest_path.read_text())
    if forecast.sha256(forecast.__file__) != original_manifest["script_sha256"]:
        raise ValueError("The original forecast code differs from its saved benchmark")
    original_scores = {(row["pair"], int(row["fold"])): float(row["log_likelihood_nats"])
                       for row in csv.DictReader(old_results_path.read_text().splitlines()) if row["model"] == "other_area"}
    original_coefficients = [row for row in json.loads(coefficient_path.read_text()) if row["model"] == "other_area"]
    fold_rows, pooled_scores = [], {}
    max_replay_difference = 0.
    for names in forecast.PAIRS:
        pair = "/".join(names)
        data = forecast.paired_counts(names)
        for name, digest in data["sources"].items():
            if digest != original_manifest["source_sha256"][name]:
                raise ValueError("Source data differ from the original benchmark")
        coefficients = {(row["fold"], row["unit"]): row for row in original_coefficients if row["pair"] == pair}
        pre = prestimulus_counts(names, data)
        history = forecast.causal_histories(data["counts"], data["area"])
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations += [("area", name, np.flatnonzero(data["area"] == index)) for index, name in enumerate(names)]
        for fold in range(len(forecast.FOLDS)):
            scores = fold_forecasts(data, history, pre, coefficients, fold)
            for window, values in scores.items():
                for level, file, units in populations:
                    metrics = aggregate_units(values, units)
                    if level == "pair" and window == "0_to_500ms":
                        actual = metrics[MODELS[0]]["log_likelihood_nats"]
                        difference = abs(actual - original_scores[pair, fold])
                        max_replay_difference = max(max_replay_difference, difference)
                        np.testing.assert_allclose(actual, original_scores[pair, fold], atol=1e-8, rtol=0.)
                    key = (level, pair, file, window)
                    pooled_scores.setdefault(key, []).append(metrics)
                    fold_rows.extend(rows_for_models(dict(level=level, pair=pair, file=file, window=window, fold=fold), metrics))
        print(json.dumps(dict(pair=pair, folds_completed=len(forecast.FOLDS))), flush=True)
    for window in WINDOWS:
        pooled_scores["all", "", "", window] = [model_scores for (level, _, _, select), folds in pooled_scores.items()
                                                   if level == "pair" and select == window for model_scores in folds]
    pooled = []
    for (level, pair, file, window), folds in pooled_scores.items():
        metrics = {model: forecast.sum_metrics([fold[model] for fold in folds]) for model in MODELS}
        pooled.extend(rows_for_models(dict(level=level, pair=pair, file=file, window=window), metrics))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    forecast.write_table(args.output_dir / "summary.csv", pooled)
    forecast.write_table(args.output_dir / "fold_metrics.csv", fold_rows)
    manifest = dict(
        script_sha256=forecast.sha256(__file__), original_manifest_sha256=forecast.sha256(manifest_path),
        original_coefficients_sha256=forecast.sha256(coefficient_path), original_fold_scores_sha256=forecast.sha256(old_results_path),
        source_sha256=original_manifest["source_sha256"], folds_raw=original_manifest["folds_raw"],
        bin_width_s=forecast.BIN_S, ridge=forecast.RIDGE, score_windows_s=[[0., .5], [.2, .5]],
        models={MODELS[0]: "Replay saved all short-history coefficients and training transforms",
                MODELS[1]: "M3 feature set plus self and leave-target-out own-area counts from [-.5,0) s",
                MODELS[2]: "M4 feature set plus self counts from [0,.1) s, gated until .2 s"},
        conditioning="Prestimulus counts subtract training condition means shrunk toward a grand mean with eight trial-equivalents. Early counts subtract the training-only condition/PSTH offset integral.",
        gating="Fit the early feature mean and SD on training trial values, then set the standardized feature to exactly zero before200ms. M5 refits shared coefficients, so its total earlier predictions may differ from M4.",
        scoring="Full Poisson log score, pooled differences divided by weighted spikes in the same scoring window and ln(2). Each fit uses all training bins0–500ms.",
        test_design="Same16 pair folds and inverse cell multiplicity row weights as original; exploratory fixed follow-up after inspecting prior residuals on these folds.",
        checks=dict(max_absolute_original_replay_difference_nats=max_replay_difference,
                    early_feature_has_no_direct_pre_gate_effect=True, identical_model_denominators_per_window=True),
        rows=dict(summary=len(pooled), fold_metrics=len(fold_rows)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
