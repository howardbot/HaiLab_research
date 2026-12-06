"""Compare native 5 ms CIP/V3A forecasts with M5 scored at the same resolution."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from paired_area_followup import load, rates
import simulation_spike_forecast as coarse
import simulation_state_forecast as state


OUT = coarse.ROOT / "results" / "simulation_network" / "fine_forecast"
BIN_S = .005
HISTORY_BINS = 20
SCORE_BINS = 100
GATE_BIN = 40
EDGES = np.arange(-HISTORY_BINS, SCORE_BINS + 1) * BIN_S
LAG_BINS = [(2 * left, 2 * right) for left, right in coarse.LAGS]
WINDOWS = {"0_to_500ms": slice(None), "200_to_500ms": slice(GATE_BIN, None),
           "first_halves": slice(0, None, 2), "second_halves": slice(1, None, 2)}
MODELS = ["M5_10ms_split", "M5_native_5ms"]


def fine_recordings(names, data):
    counts, prestimulus = [], []
    rows = data["source_rows"]
    for name in names:
        session = load(name)
        if session["sha256"] != data["sources"][name]:
            raise ValueError("MAT file changed during preparation")
        n_units = len(session["labels"])
        array = np.zeros((len(rows), len(EDGES) - 1, n_units), dtype=np.int16)
        for index, row in enumerate(rows):
            onset = session["ev"][118][row]
            for unit, times in enumerate(session["spikes"][row]):
                bins = np.searchsorted(EDGES, times - onset, side="right") - 1
                valid = (bins >= 0) & (bins < array.shape[1])
                array[index, :, unit] = np.bincount(bins[valid], minlength=array.shape[1])
        pre = rates(session, 118, -.5, 0.)[rows] * .5
        if not np.all(np.isfinite(pre)):
            raise ValueError("A scored trial does not cover the full prestimulus window")
        counts.append(array)
        prestimulus.append(pre)
    fine = np.concatenate(counts, axis=2)
    np.testing.assert_array_equal(fine.reshape(len(rows), 60, 2, -1).sum(2), data["counts"])
    return fine, np.column_stack(prestimulus)


def fine_histories(counts, area):
    bins = np.arange(HISTORY_BINS, HISTORY_BINS + SCORE_BINS)
    prefix = np.concatenate([np.zeros_like(counts[:, :1]), np.cumsum(counts, axis=1)], axis=1)
    own_unit = np.stack([prefix[:, bins - left] - prefix[:, bins - right] for left, right in LAG_BINS], axis=-1)
    result = np.empty((*own_unit.shape[:-1], 9), dtype=float)
    result[..., :3] = own_unit
    for population in np.unique(area):
        own = area == population
        same_area = own_unit[:, :, own]
        result[:, :, own, 3:6] = (same_area.sum(axis=2, keepdims=True) - same_area) / (own.sum() - 1)
        result[:, :, own, 6:9] = own_unit[:, :, ~own].mean(axis=2, keepdims=True)
    return result


def fine_offset(counts, conditions, weights):
    average = np.einsum("r,rtu->tu", weights / weights.sum(), counts)
    average = gaussian_filter1d(average, sigma=.010 / BIN_S, axis=0, mode="nearest")
    average = np.maximum(average, coarse.RATE_FLOOR_HZ * BIN_S)
    totals = counts[:, HISTORY_BINS:].sum(axis=1)
    mean_trial = np.average(totals, axis=0, weights=weights)
    prior = coarse.PRIOR_TRIALS * np.maximum(mean_trial, coarse.RATE_FLOOR_HZ * .5)
    gain = []
    for condition in range(96):
        take = conditions == condition
        if not take.any():
            raise ValueError("A stimulus condition is missing from training")
        w = weights[take]
        gain.append((w @ totals[take] + prior) / (w.sum() * mean_trial + prior))
    return average[None] * np.asarray(gain)[:, None]


def native_features(history, state_values):
    repeated = np.broadcast_to(state_values[:, None], (*history.shape[:2], 3)).copy()
    repeated[:, :GATE_BIN, 2] = 0.
    return np.concatenate([history, repeated], axis=-1)


def checks():
    counts = np.zeros((2, HISTORY_BINS + SCORE_BINS, 4))
    counts[0, HISTORY_BINS + 4, 0] = 1
    history = fine_histories(counts, np.array([0, 0, 1, 1]))
    np.testing.assert_array_equal(history[1], 0.)
    np.testing.assert_array_equal(history[0, :5], 0.)
    np.testing.assert_array_equal(history[0, 5, :, 0], [1., 0., 0., 0.])
    np.testing.assert_array_equal(history[0, 5, :, 3], [0., 1., 0., 0.])
    np.testing.assert_array_equal(history[0, 5, :, 6], [0., 0., .5, .5])
    states = np.ones((2, 3))
    extended = native_features(history[:, :, 0], states)
    np.testing.assert_array_equal(extended[:, :GATE_BIN, -1], 0.)
    np.testing.assert_array_equal(extended[:, GATE_BIN:, -1], 1.)


def old_m5_eta(train_x, test_x, train_y, train_offset, test_offset, train_weights, beta):
    for width in [11, 12]:
        beta, _ = coarse.poisson_fit(train_x[:, :, :width].reshape(-1, width), train_y.ravel(),
                                     train_offset.ravel(), train_weights,
                                     initial=np.pad(beta, (0, width + 1 - len(beta))))
    return test_offset + beta[0] + test_x @ beta[1:]


def fine_metrics(y, eta, weights):
    metrics = coarse.heldout_metrics(y, eta, weights)
    mean = np.exp(eta)
    expected_multi = -np.expm1(-mean) - mean * np.exp(-mean)
    metrics.update(observed_multispike_bins=float(weights @ (y >= 2)),
                   expected_multispike_bins=float(weights @ expected_multi))
    return metrics


def evaluate_fold(data, fine, pre, short10, short5, old, fold):
    conditions, area, weights = data["condition"], data["area"], data["weights"]
    test = np.isin(data["group"], coarse.FOLDS[fold])
    train = ~test
    np.testing.assert_allclose([weights[train].sum(), weights[test].sum()], [576., 192.], rtol=0., atol=1e-12)
    condition_train, condition_test = conditions[train], conditions[test]
    old_counts = data["counts"][:, coarse.N_HISTORY:]
    fine_counts = fine[:, HISTORY_BINS:]
    off10 = coarse.stimulus_offset(data["counts"][train], condition_train, weights[train])
    off5 = fine_offset(fine[train], condition_train, weights[train])
    expect10 = coarse.causal_histories(off10, area)
    expect5 = fine_histories(off5, area)
    off10 = off10[:, coarse.N_HISTORY:]
    off5 = off5[:, HISTORY_BINS:]
    half_shape = off5.reshape(96, coarse.N_SCORE, 2, len(area))
    proportions = half_shape / half_shape.sum(axis=2, keepdims=True)
    state10 = state.state_features(old_counts, pre, conditions, area, train, weights, off10)
    state5 = state.state_features(old_counts, pre, conditions, area, train, weights, half_shape.sum(axis=2))
    weight10 = np.repeat(weights[train], coarse.N_SCORE)
    weight5 = np.repeat(weights[train], SCORE_BINS)
    scores = {window: {model: [] for model in MODELS} for window in WINDOWS}
    replay = {window: [] for window in state.WINDOWS}
    for unit, label in enumerate(data["labels"]):
        saved = old[fold, label]
        old_beta = np.r_[saved["intercept"], saved["history_coefficients"]]
        residual10 = short10[:, :, unit] - expect10[conditions, :, unit]
        z10 = (residual10 - saved["training_feature_mean"]) / saved["training_feature_sd"]
        train10, test10 = state.append_state_features(z10[train], z10[test], state10[train, unit], state10[test, unit], weights[train])
        log10 = old_m5_eta(train10, test10, old_counts[train, :, unit], np.log(off10[condition_train, :, unit]),
                           np.log(off10[condition_test, :, unit]), weight10, old_beta)
        for window, select in state.WINDOWS.items():
            y10 = old_counts[test, :, unit][:, select]
            replay[window].append(coarse.heldout_metrics(y10.ravel(), log10[:, select].ravel(), np.repeat(weights[test], y10.shape[1])))
        split_mean = np.exp(log10)[..., None] * proportions[condition_test, :, :, unit]
        np.testing.assert_allclose(split_mean.sum(axis=2), np.exp(log10), rtol=1e-14, atol=1e-14)
        split_log = log10.repeat(2, axis=1) + np.log(proportions[condition_test, :, :, unit].reshape(-1, SCORE_BINS))
        residual5 = short5[:, :, unit] - expect5[conditions, :, unit]
        z_train, z_test, _, _ = coarse.standardize_training(residual5[train].reshape(-1, 9),
                                                              residual5[test].reshape(-1, 9), weight5)
        st_train, st_test, _, _ = coarse.standardize_training(state5[train, unit], state5[test, unit], weights[train])
        train5 = native_features(z_train.reshape(-1, SCORE_BINS, 9), st_train)
        test5 = native_features(z_test.reshape(-1, SCORE_BINS, 9), st_test)
        # Fitting on sqrt(2) * features using the original solver's ridge .01
        # is equivalent to ridge .005 on the unscaled feature coefficients.
        # This preserves the penalty per second of scored exposure.
        scale = np.sqrt(coarse.BIN_S / BIN_S)
        beta, _ = coarse.poisson_fit((scale * train5).reshape(-1, 12), fine_counts[train, :, unit].ravel(),
                                     np.log(off5[condition_train, :, unit]).ravel(), weight5)
        log5 = np.log(off5[condition_test, :, unit]) + beta[0] + (scale * test5) @ beta[1:]
        for window, select in WINDOWS.items():
            y = fine_counts[test, :, unit][:, select]
            w = np.repeat(weights[test], y.shape[1])
            for model, eta in zip(MODELS, [split_log, log5]):
                scores[window][model].append(fine_metrics(y.ravel(), eta[:, select].ravel(), w))
    return scores, replay


def rows_for_models(context, models):
    base = models[MODELS[0]]
    rows = []
    for model, metrics in models.items():
        if any(metrics[key] != base[key] for key in ["observed_spikes", "weighted_bins", "observed_multispike_bins"]):
            raise AssertionError("Models must be scored on identical observed counts and weights")
        row = coarse.summarize(metrics, base, base)
        row["bits_per_spike_vs_split10"] = row.pop("bits_per_spike_vs_stimulus")
        row.pop("bits_per_spike_vs_previous")
        row["observed_multispike_fraction"] = metrics["observed_multispike_bins"] / metrics["weighted_bins"]
        row["expected_multispike_fraction"] = metrics["expected_multispike_bins"] / metrics["weighted_bins"]
        rows.append(dict(**context, model=model, **row))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    checks()
    source_files = [Path(coarse.__file__), Path(state.__file__), coarse.OUT / "manifest.json",
                    coarse.OUT / "coefficients.json", state.OUT / "manifest.json", state.OUT / "fold_metrics.csv",
                    state.OUT / "summary.csv"]
    hashes = {str(path): coarse.sha256(path) for path in source_files}
    coarse_manifest = json.loads((coarse.OUT / "manifest.json").read_text())
    state_manifest = json.loads((state.OUT / "manifest.json").read_text())
    if (coarse_manifest["script_sha256"] != hashes[str(Path(coarse.__file__))] or
            state_manifest["script_sha256"] != hashes[str(Path(state.__file__))] or
            state_manifest["original_manifest_sha256"] != hashes[str(coarse.OUT / "manifest.json")] or
            state_manifest["original_coefficients_sha256"] != hashes[str(coarse.OUT / "coefficients.json")]):
        raise ValueError("Saved input manifests and current source files disagree")
    old_coefficients = json.loads((coarse.OUT / "coefficients.json").read_text())
    with (state.OUT / "fold_metrics.csv").open() as stream:
        original_scores = {(r["pair"], int(r["fold"]), r["window"]): r for r in csv.DictReader(stream)
                           if r["level"] == "pair" and r["model"] == state.MODELS[-1]}
    with (state.OUT / "summary.csv").open() as stream:
        original_pooled = {r["window"]: r for r in csv.DictReader(stream)
                           if r["level"] == "all" and r["model"] == state.MODELS[-1]}
    pooled, fold_rows, original_replay = {}, [], []
    pooled_replay = {window: [] for window in state.WINDOWS}
    max_old_difference = 0.
    for names in coarse.PAIRS:
        pair = "/".join(names)
        data = coarse.paired_counts(names)
        if any(coarse_manifest["source_sha256"][name] != digest for name, digest in data["sources"].items()):
            raise ValueError("MAT files differ from original forecast")
        fine, pre = fine_recordings(names, data)
        history10 = coarse.causal_histories(data["counts"], data["area"])
        history5 = fine_histories(fine, data["area"])
        old = {(r["fold"], r["unit"]): r for r in old_coefficients if r["model"] == "other_area" and r["pair"] == pair}
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations += [("area", name, np.flatnonzero(data["area"] == a)) for a, name in enumerate(names)]
        for fold in range(len(coarse.FOLDS)):
            scores, replay = evaluate_fold(data, fine, pre, history10, history5, old, fold)
            for window, values in replay.items():
                actual = coarse.sum_metrics(values)
                old_row = original_scores[pair, fold, window]
                difference = abs(actual["log_likelihood_nats"] - float(old_row["log_likelihood_nats"]))
                max_old_difference = max(max_old_difference, difference)
                np.testing.assert_allclose(difference, 0., rtol=0., atol=1e-8)
                assert actual["observed_spikes"] == float(old_row["observed_spikes"])
                pooled_replay[window].append(actual)
                original_replay.append(dict(pair=pair, fold=fold, window=window, abs_score_difference_nats=difference,
                                            observed_spikes=actual["observed_spikes"]))
            for window, models in scores.items():
                for level, file, units in populations:
                    metrics = state.aggregate_units(models, units)
                    key = (level, pair, file, window)
                    pooled.setdefault(key, []).append(metrics)
                    fold_rows.extend(rows_for_models(dict(level=level, pair=pair, file=file, window=window, fold=fold), metrics))
        print(json.dumps(dict(pair=pair, folds_completed=len(coarse.FOLDS))), flush=True)
    for window, metrics in pooled_replay.items():
        actual = coarse.sum_metrics(metrics)
        reference = original_pooled[window]
        difference = abs(actual["log_likelihood_nats"] - float(reference["log_likelihood_nats"]))
        if difference != 0. or actual["observed_spikes"] != float(reference["observed_spikes"]):
            raise AssertionError("The pooled 10ms M5 benchmark did not replay exactly")
        original_replay.append(dict(pair="all", fold="", window=window, abs_score_difference_nats=difference,
                                    observed_spikes=actual["observed_spikes"]))
    for window in WINDOWS:
        pooled["all", "", "", window] = [score for (level, _, _, local_window), rows in pooled.items()
                                             if level == "pair" and local_window == window for score in rows]
    summary = []
    for (level, pair, file, window), rows in pooled.items():
        totals = {model: coarse.sum_metrics([row[model] for row in rows]) for model in MODELS}
        summary.extend(rows_for_models(dict(level=level, pair=pair, file=file, window=window), totals))
    for path in source_files:
        if coarse.sha256(path) != hashes[str(path)]:
            raise RuntimeError("An input file changed during the run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coarse.write_table(args.output_dir / "summary.csv", summary)
    coarse.write_table(args.output_dir / "fold_metrics.csv", fold_rows)
    coarse.write_table(args.output_dir / "replay_checks.csv", original_replay)
    manifest = dict(script_sha256=coarse.sha256(__file__), input_sha256=hashes,
                    mat_sha256=coarse_manifest["source_sha256"], folds_raw=coarse_manifest["folds_raw"],
                    bin_width_s=BIN_S, score_windows={"primary_s": [0., .5], "late_s": [.2, .5],
                                                     "half_contrasts": "first/second 5ms in every original 10ms bin, 0–500ms"},
                    baseline="Reconstruct training-only 10ms M5 and divide each forecast mean into its two halves using train-only 5ms PSTH proportions. Neither half observes spikes from its 10ms bin.",
                    native="Native Poisson GLM updated every 5ms with the same physical history lags and three causal state features. Same 10ms smoothing, eight prior trials, 0.25Hz floor, and ridge per second; effective ridge0.005 per5ms-bin objective.",
                    score="Both models score the identical observed 5ms spike counts, with full Poisson log mass and the weighted spike denominator from that window. Calibration includes observed and expected bins with at least two spikes.",
                    scope="Exploratory follow-up with observed past spikes, same 16 export-group folds and one animal. The native model changes fine timing, fit and update frequency, so the half-window comparisons do not isolate any one mechanism.",
                    checks=dict(original_10ms_M5_scores_max_difference_nats=max_old_difference,
                                pooled_10ms_M5_score_and_spike_denominator_exact=True,
                                fine_counts_sum_to_original_10ms_counts=True, split_means_sum_to_original_10ms_means=True,
                                common_scored_counts_and_weights=True, synthetic_causal_history_and_early_gate_passed=True),
                    rows=dict(summary=len(summary), fold_metrics=len(fold_rows), replay_checks=len(original_replay)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
