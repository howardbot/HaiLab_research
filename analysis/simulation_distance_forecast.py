"""Test training-only distance-conditioned shapes on exact-clock forecasts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from paired_area_followup import load
import simulation_exact_clock_forecast as clock
import simulation_millisecond_calibration as calibration
import simulation_millisecond_forecast as ms
import simulation_spike_forecast as coarse
import simulation_state_forecast as state


OUT = coarse.ROOT / "results" / "simulation_network" / "distance_forecast"
SHAPE_PRIOR_TRIALS = 64.
SHAPE_SIGMA_S = .010
MODELS = ["generic_shape_exact_age", "distance_shape_exact_age"]
DISTANCE_LABELS = ["all", "-1", "0", "1"]


def distance_offset(training_counts, training_conditions, training_weights, distance_for_condition, base):
    """Change post-onset shape while preserving each condition's offset count."""
    post = training_counts[:, ms.PRE_BINS:]
    pooled = base[:, ms.PRE_BINS:].mean(axis=0)
    profiles = []
    for distance in range(3):
        include = distance_for_condition[training_conditions] == distance
        if not include.any():
            raise ValueError("An exported distance category is absent from training")
        total = np.einsum("r,rtu->tu", training_weights[include], post[include])
        smoothed = gaussian_filter1d(total, sigma=SHAPE_SIGMA_S / ms.BIN_S, axis=0, mode="nearest")
        shrunk = smoothed + SHAPE_PRIOR_TRIALS * pooled
        profiles.append(shrunk / shrunk.sum(axis=0, keepdims=True))
    profiles = np.asarray(profiles)
    modified = base.copy()
    counts_by_condition = base[:, ms.PRE_BINS:].sum(axis=1)
    modified[:, ms.PRE_BINS:] = profiles[distance_for_condition] * counts_by_condition[:, None]
    np.testing.assert_array_equal(modified[:, :ms.PRE_BINS], base[:, :ms.PRE_BINS])
    np.testing.assert_allclose(modified[:, ms.PRE_BINS:].sum(axis=1), counts_by_condition,
                               rtol=1e-13, atol=1e-13)
    if not np.all(modified > 0):
        raise AssertionError("Every forecast offset must be strictly positive")
    return modified


def check_shape_constraints():
    rng = np.random.default_rng(13)
    conditions = np.tile(np.arange(96), 2)
    weights = np.ones(len(conditions))
    counts = rng.poisson(.02, (len(conditions), 600, 2))
    distance = np.arange(96) % 3
    base = ms.offset_1ms(counts, conditions, weights)
    alternate = distance_offset(counts, conditions, weights, distance, base)
    np.testing.assert_array_equal(alternate[:, :100], base[:, :100])
    np.testing.assert_allclose(alternate[:, 100:].sum(1), base[:, 100:].sum(1), rtol=1e-13)
    altered = counts.copy()
    altered[distance[conditions] == 2, 120:150] += 3
    updated = distance_offset(altered, conditions, weights, distance, base)
    np.testing.assert_array_equal(updated[distance != 2], alternate[distance != 2])


def model_predictions(data, counts, ages, pre, prefix, fold, offset, model):
    area, conditions, weights = [data[key] for key in ["area", "condition", "weights"]]
    test = np.isin(data["group"], coarse.FOLDS[fold])
    train = ~test
    expected_history = ms.count_prefix(offset, area)
    offset = offset[:, ms.PRE_BINS:]
    y = counts[:, ms.PRE_BINS:]
    y10 = y.reshape(len(y), coarse.N_SCORE, 10, len(area)).sum(axis=2)
    states = state.state_features(y10, pre, conditions, area, train, weights,
                                  offset.reshape(96, coarse.N_SCORE, 10, len(area)).sum(axis=2))
    training_weights = np.repeat(weights[train], ms.POST_BINS)
    scale = np.sqrt(coarse.BIN_S / ms.BIN_S)
    predictions = [None] * len(area)
    fits = []
    for population in [0, 1]:
        units = np.flatnonzero(area == population)
        training_log_means = np.empty((len(units), len(training_weights)))
        training_poisson_mass = np.empty_like(training_log_means)
        training_adjacent_mass = np.empty_like(training_log_means)
        testing_log_means = []
        for local, unit in enumerate(units):
            histories = ms.unit_histories(prefix, area, unit)
            histories -= ms.unit_histories(expected_history, area, unit)[conditions]
            short_train, short_test, _, _ = coarse.standardize_training(
                histories[train].reshape(-1, 11), histories[test].reshape(-1, 11), training_weights)
            del histories
            state_train, state_test, _, _ = coarse.standardize_training(
                states[train, unit], states[test, unit], weights[train])
            train_x = ms.make_1ms_design(short_train.reshape(-1, ms.POST_BINS, 11), state_train)
            test_x = ms.make_1ms_design(short_test.reshape(-1, ms.POST_BINS, 11), state_test)
            del short_train, short_test
            train_x *= scale
            test_x *= scale
            train_y = y[train, :, unit].ravel()
            train_log_offset = np.log(offset[conditions[train], :, unit]).ravel()
            test_log_offset = np.log(offset[conditions[test], :, unit])
            warm, _ = coarse.poisson_fit(train_x[..., :12].reshape(-1, 12), train_y,
                                         train_log_offset, training_weights)
            beta, _ = coarse.poisson_fit(train_x.reshape(-1, 14), train_y, train_log_offset,
                                         training_weights, initial=np.pad(warm, (0, 2)))
            log_mean = train_log_offset + beta[0] + train_x.reshape(-1, 14) @ beta[1:]
            training_log_means[local] = log_mean
            log_poisson, adjacent = calibration.component_log_mass(train_y, np.exp(log_mean), log_mean)
            training_poisson_mass[local] = np.exp(log_poisson)
            training_adjacent_mass[local] = adjacent
            testing_log_means.append(test_log_offset + beta[0] + test_x @ beta[1:])
        rho = calibration.fit_tail_weight(training_poisson_mass, training_adjacent_mass, training_weights)
        del training_poisson_mass, training_adjacent_mass, train_x, test_x
        fits.append(dict(model=model, population=population, poisson_mixture_weight=rho))
        for local, unit in enumerate(units):
            train_logit = clock.calibrated_logit(training_log_means[local], rho)
            test_logit = clock.calibrated_logit(testing_log_means[local], rho)
            predictions[unit] = clock.age_prediction(
                ages[:, :, unit], train, test, True, y[train, :, unit].ravel(),
                train_logit, test_logit, training_weights)
    return predictions, fits


def fold_statistics(data, counts, models, fold, condition_distance):
    test = np.isin(data["group"], coarse.FOLDS[fold])
    observed = counts[test, ms.PRE_BINS:]
    testing_weights = data["weights"][test]
    distances = condition_distance[data["condition"][test]]
    scores = {}
    for window, bins in clock.WINDOWS.items():
        for distance in DISTANCE_LABELS:
            include = np.ones(len(observed), dtype=bool) if distance == "all" else distances == float(distance)
            scores[window, distance] = {model: [] for model in MODELS}
            y = observed[include][:, bins]
            w = np.repeat(testing_weights[include], y.shape[1])
            for model, predictions in models.items():
                for unit, eta in enumerate(predictions):
                    result = clock.occupancy_metrics(y[:, :, unit].ravel(), eta[include][:, bins].ravel(), w)
                    scores[window, distance][model].append(result)
    return scores


def comparison_rows(context, values):
    baseline = values[MODELS[0]]
    rows = []
    for model, metric in values.items():
        for key in ["observed_spikes", "weighted_bins"]:
            if metric[key] != baseline[key]:
                raise AssertionError("Distance shapes must use identical exact-bin outcomes and weights")
        row = coarse.summarize(metric, baseline, baseline)
        row["bits_per_spike_vs_generic_shape"] = row.pop("bits_per_spike_vs_stimulus")
        row.pop("bits_per_spike_vs_previous")
        row.update(occupied_fraction_observed=metric["observed_spikes"] / metric["weighted_bins"],
                   occupied_fraction_predicted=metric["expected_spikes"] / metric["weighted_bins"])
        rows.append(dict(**context, model=model, **row))
    return rows


def replay_check(reference, actual, context):
    difference = abs(actual["log_likelihood_nats"] - float(reference["log_likelihood_nats"]))
    if difference != 0.:
        raise AssertionError("The saved exact-age forecast did not replay exactly")
    for key in ["observed_spikes", "weighted_bins"]:
        if actual[key] != float(reference[key]):
            raise AssertionError("The saved exact-age outcome weights differ")
    return dict(**context, absolute_score_difference_nats=difference,
                observed_spikes=actual["observed_spikes"], weighted_bins=actual["weighted_bins"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    check_shape_constraints()
    clock.check_clock()
    sources = [Path(module.__file__) for module in [clock, ms, calibration, coarse, state]]
    sources.extend(clock.OUT / filename for filename in ["manifest.json", "fold_metrics.csv", "summary.csv"])
    hashes = {str(path): coarse.sha256(path) for path in sources}
    old_manifest = json.loads((clock.OUT / "manifest.json").read_text())
    if hashes[str(Path(clock.__file__))] != old_manifest["script_sha256"]:
        raise ValueError("The saved exact-clock forecast and current source disagree")
    for module in [ms, calibration, coarse, state]:
        path = str(Path(module.__file__))
        if hashes[path] != old_manifest["dependency_sha256"][path]:
            raise ValueError("An exact-clock forecast dependency differs from the saved run")
    with (clock.OUT / "fold_metrics.csv").open() as stream:
        old_folds = {(row["pair"], int(row["fold"]), row["window"]): row for row in csv.DictReader(stream)
                     if row["level"] == "pair" and row["model"] == "exact_age_bernoulli"}
    with (clock.OUT / "summary.csv").open() as stream:
        old_summary = {row["window"]: row for row in csv.DictReader(stream)
                       if row["level"] == "all" and row["model"] == "exact_age_bernoulli"}
    pooled, folds, fits, checks = {}, [], [], []
    max_tick_error = 0.
    for names in coarse.PAIRS:
        pair = "/".join(names)
        data = coarse.paired_counts(names)
        if any(old_manifest["mat_sha256"][name] != digest for name, digest in data["sources"].items()):
            raise ValueError("MAT files differ from the original exact-clock forecast")
        counts, ages, pre, tick_error = clock.exact_recordings(names, data)
        max_tick_error = max(max_tick_error, tick_error)
        prefix = ms.count_prefix(counts, data["area"])
        condition_values = np.unique(load(names[0])["cond"], axis=0)
        distance_values, distance_ids = np.unique(condition_values[:, 2], return_inverse=True)
        if not np.array_equal(distance_values, [-1., 0., 1.]):
            raise ValueError("Expected the exported FixDistance categories -1,0,1")
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations.extend(("area", name, np.flatnonzero(data["area"] == a)) for a, name in enumerate(names))
        for fold in range(len(coarse.FOLDS)):
            test = np.isin(data["group"], coarse.FOLDS[fold])
            train = ~test
            np.testing.assert_array_equal([data["weights"][train].sum(), data["weights"][test].sum()], [576., 192.])
            generic = ms.offset_1ms(counts[train], data["condition"][train], data["weights"][train])
            by_distance = distance_offset(counts[train], data["condition"][train], data["weights"][train],
                                          distance_ids, generic)
            predictions = {}
            for model, offset in zip(MODELS, [generic, by_distance]):
                predictions[model], fit = model_predictions(data, counts, ages, pre, prefix, fold, offset, model)
                fits.extend(dict(pair=pair, fold=fold, file=names[row["population"]], **row) for row in fit)
            scores = fold_statistics(data, counts, predictions, fold, condition_values[:, 2])
            for (window, distance), models in scores.items():
                for level, file, units in populations:
                    totals = state.aggregate_units(models, units)
                    key = (level, pair, file, window, distance)
                    pooled.setdefault(key, []).append(totals)
                    folds.extend(comparison_rows(dict(level=level, pair=pair, file=file, fold=fold,
                                                       window=window, distance=distance), totals))
                    if level == "pair" and distance == "all":
                        checks.append(replay_check(old_folds[pair, fold, window], totals[MODELS[0]],
                                                   dict(pair=pair, fold=fold, window=window)))
            print(json.dumps(dict(pair=pair, fold=fold, full_gain_bits_per_spike=next(
                row["bits_per_spike_vs_generic_shape"] for row in reversed(folds)
                if row["level"] == "pair" and row["window"] == "0_to_500ms" and row["distance"] == "all"
                and row["model"] == MODELS[-1]))), flush=True)
        del predictions, counts, ages, prefix
    for window in clock.WINDOWS:
        for distance in DISTANCE_LABELS:
            pooled["all", "", "", window, distance] = [row for (level, _, _, view, d), rows in pooled.items()
                                                           if level == "pair" and view == window and d == distance for row in rows]
    summary = []
    for (level, pair, file, window, distance), rows in pooled.items():
        totals = {model: coarse.sum_metrics([row[model] for row in rows]) for model in MODELS}
        summary.extend(comparison_rows(dict(level=level, pair=pair, file=file, window=window, distance=distance), totals))
        if level == "all" and distance == "all":
            checks.append(replay_check(old_summary[window], totals[MODELS[0]], dict(pair="all", fold="", window=window)))
    for path in sources:
        if hashes[str(path)] != coarse.sha256(path):
            raise RuntimeError("An input script or saved benchmark changed during the run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coarse.write_table(args.output_dir / "summary.csv", summary)
    coarse.write_table(args.output_dir / "fold_metrics.csv", folds)
    coarse.write_table(args.output_dir / "tail_fits.csv", fits)
    coarse.write_table(args.output_dir / "replay_checks.csv", checks)
    manifest = dict(script_sha256=coarse.sha256(__file__), input_sha256=hashes,
                    mat_sha256=old_manifest["mat_sha256"], folds_raw=old_manifest["folds_raw"],
                    bin_width_s=ms.BIN_S, tick_hz=clock.TICK_HZ, max_clock_residual_ticks=max_tick_error,
                    condition_category="FixDistance -1,0,1 as exported; no conversion to physical units",
                    distance_shape="Weighted training spike profiles by distance, Gaussian sigma10ms, plus64training-trial-equivalent pooled profiles. Normalize each unit profile over0–500ms and multiply by each condition's original expected total.",
                    shape_prior_trials=SHAPE_PRIOR_TRIALS, shape_smoothing_sigma_s=SHAPE_SIGMA_S,
                    preserved="Identical exact outcomes, fold weights, prestimulus offsets, and percondition0–500ms offset totals. History centering, gains, mixture and exact-age correction are refitted on the six training groups for each arm.",
                    fitting="The fixed existing Poisson fast-self mean fit and perarea mixture followed by four exact-age ramps in a Bernoulli logit model; all parameters and scales use only outer-training rows.",
                    score="Bernoulli log mass, occupancy/Brier/ECE on the same exact1ms test outcomes. Report full0–500ms and late200–500ms, both pooled and separately for each distance category.",
                    scope="Exploratory fixed follow-up. The motivating shape screen used only inner splits of outer-training groups. Data and old outer folds had been explored previously. Uses observed preceding spikes and known stimulus labels.",
                    checks=dict(baseline_fold_and_pooled_log_scores_replay_exactly=True, prior_offsets_and_count_totals_preserved=True,
                                exact_clock_and_binary_outcomes=True, matched_outcomes_and_weights=True),
                    rows=dict(summary=len(summary), fold_metrics=len(folds), replay_checks=len(checks), tail_fits=len(fits)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
