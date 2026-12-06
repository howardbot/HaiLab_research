"""Exact 1 ms forecasts using information available at visual stimulus onset."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logit

from paired_area_followup import load
import simulation_distance_forecast as distance
import simulation_exact_clock_forecast as clock
import simulation_millisecond_calibration as calibration
import simulation_millisecond_forecast as ms
import simulation_spike_forecast as coarse
import simulation_state_forecast as state


OUT = coarse.ROOT / "results" / "simulation_network" / "prestimulus_forecast"
MODELS = ["stimulus_distance", "plus_self_prestimulus", "plus_own_area_prestimulus"]
DISTRIBUTIONS = ["poisson_occupancy", "calibrated_occupancy"]
RIDGE_PER_BIN = .001


def onset_features(prestimulus, conditions, area, train, weights):
    residual = prestimulus - state.shrunk_condition_counts(prestimulus, train, conditions, weights)
    own_area = np.empty_like(residual)
    for population in [0, 1]:
        units = area == population
        if units.sum() < 2:
            raise ValueError("Own-area state requires a second recorded unit")
        own_area[:, units] = (residual[:, units].sum(axis=1, keepdims=True) - residual[:, units]) / (units.sum() - 1)
    return np.stack([residual, own_area], axis=-1)


def fit_onset_gain(counts, offset, conditions, features, train, weights, unit):
    """All fitted coefficients use trial totals on training rows only.

    The two state regressors are constant over the scored 500 bins. Summing
    counts and offset means within a trial is the exact sufficient-statistic
    reduction of that Poisson objective. The penalty is rescaled accordingly.
    """
    test = ~train
    x_train, x_test, mean, sd = coarse.standardize_training(
        features[train, unit], features[test, unit], weights[train])
    y_train = counts[train, ms.PRE_BINS:, unit].sum(axis=1)
    base_train = offset[conditions[train], ms.PRE_BINS:, unit].sum(axis=1)
    scale = np.sqrt(coarse.RIDGE / (RIDGE_PER_BIN * ms.POST_BINS))
    x_train *= scale
    x_test *= scale
    beta = None
    output = []
    for n_features, model in enumerate(MODELS):
        initial = None if beta is None else np.pad(beta, (0, 1))
        beta, iterations = coarse.poisson_fit(x_train[:, :n_features], y_train,
                                              np.log(base_train), weights[train], initial=initial)
        gain_train = beta[0] + x_train[:, :n_features] @ beta[1:]
        gain_test = beta[0] + x_test[:, :n_features] @ beta[1:]
        output.append(dict(model=model, train_log_gain=gain_train, test_log_gain=gain_test,
                           intercept=float(beta[0]), standardized_coefficients=(scale * beta[1:]).tolist(),
                           feature_training_mean=mean[:n_features].tolist(), feature_training_sd=sd[:n_features].tolist(),
                           iterations=iterations))
    return output


def check_no_poststimulus_inputs():
    rng = np.random.default_rng(81)
    conditions = np.tile(np.arange(96), 2)
    train = np.arange(len(conditions)) < 96
    weights = np.ones(len(conditions))
    area = np.array([0, 0, 1, 1])
    pre = rng.poisson(6., (len(conditions), len(area))).astype(float)
    counts = rng.poisson(.02, (len(conditions), 600, len(area)))
    altered = counts.copy()
    altered[~train, ms.PRE_BINS:] += 20
    offset = np.full((96, 600, len(area)), .02)
    features = onset_features(pre, conditions, area, train, weights)
    first = fit_onset_gain(counts, offset, conditions, features, train, weights, 0)
    changed = fit_onset_gain(altered, offset, conditions, features, train, weights, 0)
    for original, perturbed in zip(first, changed):
        np.testing.assert_array_equal(original["test_log_gain"], perturbed["test_log_gain"])
        np.testing.assert_array_equal(original["train_log_gain"], perturbed["train_log_gain"])
    pre[:, 1] += np.arange(len(pre)) * .07
    changed_pre = onset_features(pre, conditions, area, train, weights)
    np.testing.assert_array_equal(features[:, 0, 0], changed_pre[:, 0, 0])


def check_aggregate_penalty():
    rng = np.random.default_rng(28)
    n_trials = 24
    features = rng.normal(size=(n_trials, 2))
    log_offset = rng.normal(-3., .4, (n_trials, ms.POST_BINS))
    counts = rng.poisson(np.exp(log_offset + features[:, :1] * .12))
    weights = rng.uniform(.5, 1.5, n_trials)
    full_scale = np.sqrt(coarse.RIDGE / RIDGE_PER_BIN)
    full, _ = coarse.poisson_fit(np.repeat(features * full_scale, ms.POST_BINS, axis=0),
                                 counts.ravel(), log_offset.ravel(), np.repeat(weights, ms.POST_BINS))
    aggregate_scale = np.sqrt(coarse.RIDGE / (RIDGE_PER_BIN * ms.POST_BINS))
    aggregate, _ = coarse.poisson_fit(features * aggregate_scale, counts.sum(axis=1),
                                      np.log(np.exp(log_offset).sum(axis=1)), weights)
    np.testing.assert_allclose(np.r_[full[0], full_scale * full[1:]],
                               np.r_[aggregate[0], aggregate_scale * aggregate[1:]], atol=1e-6, rtol=1e-5)


def fold_scores(data, counts, pre, offset, fold):
    area, conditions, weights = [data[key] for key in ["area", "condition", "weights"]]
    test = np.isin(data["group"], coarse.FOLDS[fold])
    train = ~test
    features = onset_features(pre, conditions, area, train, weights)
    scored = counts[:, ms.PRE_BINS:]
    train_weights = np.repeat(weights[train], ms.POST_BINS)
    scores = {(window, distribution): {model: [None] * len(area) for model in MODELS}
              for window in clock.WINDOWS for distribution in DISTRIBUTIONS}
    fits, coefficient_rows = [], []
    for population in [0, 1]:
        units = np.flatnonzero(area == population)
        training_means = {model: [] for model in MODELS}
        testing_means = {model: [] for model in MODELS}
        for unit in units:
            values = fit_onset_gain(counts, offset, conditions, features, train, weights, unit)
            for value in values:
                model = value["model"]
                train_mean = np.log(offset[conditions[train], ms.PRE_BINS:, unit]) + value.pop("train_log_gain")[:, None]
                test_mean = np.log(offset[conditions[test], ms.PRE_BINS:, unit]) + value.pop("test_log_gain")[:, None]
                training_means[model].append(train_mean.ravel())
                testing_means[model].append(test_mean)
                coefficient_rows.append(dict(unit=data["labels"][unit], **value))
        for model in MODELS:
            likelihood_poisson = np.empty((len(units), len(train_weights)))
            likelihood_adjacent = np.empty_like(likelihood_poisson)
            for local, unit in enumerate(units):
                log_mean = training_means[model][local]
                log_p, adjacent = calibration.component_log_mass(scored[train, :, unit].ravel(), np.exp(log_mean), log_mean)
                likelihood_poisson[local] = np.exp(log_p)
                likelihood_adjacent[local] = adjacent
            rho = calibration.fit_tail_weight(likelihood_poisson, likelihood_adjacent, train_weights)
            fits.append(dict(model=model, population=population, poisson_mixture_weight=rho))
            del likelihood_poisson, likelihood_adjacent
            for local, unit in enumerate(units):
                log_mean = testing_means[model][local]
                mean = np.exp(log_mean)
                poisson_probability = -np.expm1(-mean)
                logits = [logit(np.clip(poisson_probability, 1e-12, 1. - 1e-12)),
                          clock.calibrated_logit(log_mean, rho)]
                for window, choose in clock.WINDOWS.items():
                    y = scored[test, :, unit][:, choose]
                    test_weights = np.repeat(weights[test], y.shape[1])
                    count_total = float(test_weights @ mean[:, choose].ravel())
                    for distribution, eta in zip(DISTRIBUTIONS, logits):
                        values = clock.occupancy_metrics(y.ravel(), eta[:, choose].ravel(), test_weights)
                        values["poisson_mean_count_total"] = count_total
                        scores[window, distribution][model][unit] = values
    return scores, fits, coefficient_rows


def result_rows(context, models):
    baseline = previous = models[MODELS[0]]
    rows = []
    for model, values in models.items():
        if any(values[key] != baseline[key] for key in ["observed_spikes", "weighted_bins"]):
            raise AssertionError("Models must score identical outcomes and weights")
        row = coarse.summarize(values, baseline, previous)
        row["bits_per_spike_vs_stimulus_distance"] = row.pop("bits_per_spike_vs_stimulus")
        row.update(occupied_fraction_observed=values["observed_spikes"] / values["weighted_bins"],
                   occupied_fraction_predicted=values["expected_spikes"] / values["weighted_bins"])
        rows.append(dict(**context, model=model, **row))
        previous = values
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    check_no_poststimulus_inputs()
    check_aggregate_penalty()
    clock.check_clock()
    source_paths = [Path(module.__file__) for module in [distance, clock, ms, calibration, coarse, state]]
    hashes = {str(path): coarse.sha256(path) for path in source_paths}
    pooled, folds, fits, coefficients, mat_hashes = {}, [], [], [], {}
    for names in coarse.PAIRS:
        pair = "/".join(names)
        data = coarse.paired_counts(names)
        counts, _, pre, _ = clock.exact_recordings(names, data)
        mat_hashes.update(data["sources"])
        conditions = np.unique(load(names[0])["cond"], axis=0)
        values, ids = np.unique(conditions[:, 2], return_inverse=True)
        np.testing.assert_array_equal(values, [-1., 0., 1.])
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations.extend(("area", name, np.flatnonzero(data["area"] == a)) for a, name in enumerate(names))
        for fold in range(len(coarse.FOLDS)):
            train = ~np.isin(data["group"], coarse.FOLDS[fold])
            np.testing.assert_array_equal([data["weights"][train].sum(), data["weights"][~train].sum()], [576., 192.])
            generic = ms.offset_1ms(counts[train], data["condition"][train], data["weights"][train])
            offset = distance.distance_offset(counts[train], data["condition"][train], data["weights"][train], ids, generic)
            scores, tail_fit, coefficient = fold_scores(data, counts, pre, offset, fold)
            fits.extend(dict(pair=pair, fold=fold, file=names[row["population"]], **row) for row in tail_fit)
            coefficients.extend(dict(pair=pair, fold=fold, **row) for row in coefficient)
            for (window, distribution), models in scores.items():
                for level, file, units in populations:
                    totals = state.aggregate_units(models, units)
                    pooled.setdefault((level, pair, file, window, distribution), []).append(totals)
                    folds.extend(result_rows(dict(level=level, pair=pair, file=file, fold=fold,
                                                   window=window, distribution=distribution), totals))
            print(json.dumps(dict(pair=pair, fold=fold)), flush=True)
    for window in clock.WINDOWS:
        for distribution in DISTRIBUTIONS:
            pooled["all", "", "", window, distribution] = [row for (level, _, _, view, dist), rows in pooled.items()
                                                              if level == "pair" and view == window and dist == distribution for row in rows]
    summary = []
    for (level, pair, file, window, distribution), rows in pooled.items():
        totals = {model: coarse.sum_metrics([row[model] for row in rows]) for model in MODELS}
        summary.extend(result_rows(dict(level=level, pair=pair, file=file, window=window, distribution=distribution), totals))
    for path in source_paths:
        if hashes[str(path)] != coarse.sha256(path):
            raise RuntimeError("A source dependency changed during the run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coarse.write_table(args.output_dir / "summary.csv", summary)
    coarse.write_table(args.output_dir / "fold_metrics.csv", folds)
    coarse.write_table(args.output_dir / "tail_fits.csv", fits)
    (args.output_dir / "coefficients.json").write_text(json.dumps(coefficients, indent=2, allow_nan=False) + "\n")
    manifest = dict(script_sha256=coarse.sha256(__file__), dependency_sha256=hashes, mat_sha256=mat_hashes,
                    folds_raw=[[2201 + group for group in fold] for fold in coarse.FOLDS],
                    tick_hz=clock.TICK_HZ, bin_width_s=ms.BIN_S, score_windows_s=[[0., .5], [.2, .5]],
                    baseline="Stimulus time/condition plus the fixed training-only distance shape, and an unpenalized intercept per recorded unit",
                    self="Add the self spike count over[-500,0)ms, after subtracting a training condition mean shrunk by8trials, then training-only standardization",
                    own="Add the mean of identically centered prestimulus counts for the same-area units excluding the target",
                    forecast_inputs="All trial-specific spike inputs end strictly before EID118. Known stimulus time and condition determine the subsequent temporal offset. No observed post-onset spike history, early response summary or elapsed-spike-age feature is supplied.",
                    fit="Poisson mean GLM with state regressors constant across0–500ms, reduced exactly to per-trial sufficient statistics. Ridge0.001 on the mean1ms-bin objective, with the aggregate likelihood penalty rescaled by500. Per-area mixture calibration fitted using training count probabilities and Beta(1.5,1.5) prior.",
                    score="Both distributions scored as Bernoulli occupancy using1-exp(-mu) for Poisson and calibrated mixture occupancy. poisson_mean_count_total separately records the full count mean; expected_spikes in the binary score is the expected occupied-bin count.",
                    scope="Exploratory forecast probabilities available at stimulus onset, same previously explored export-group folds from one animal. This benchmark does not generate a spike sequence.",
                    checks=dict(exact_clock_binary_outcomes=True, matched_outcomes_and_weights=True,
                                changing_test_poststimulus_counts_leaves_forecasts_unchanged=True,
                                sufficient_statistic_penalty_matches_expanded_bin_fit=True,
                                self_feature_excludes_other_units=True),
                    rows=dict(summary=len(summary), fold_metrics=len(folds), coefficients=len(coefficients), tail_fits=len(fits)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
