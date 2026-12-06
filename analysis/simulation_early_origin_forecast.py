"""Fixed 100 ms-origin forecasts of exact-grid occupancy over 200--500 ms."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from paired_area_followup import load
import simulation_distance_forecast as distance
import simulation_exact_clock_forecast as clock
import simulation_millisecond_calibration as calibration
import simulation_millisecond_forecast as ms
import simulation_prestimulus_forecast as onset
import simulation_prestimulus_nonlinearity as numerical
import simulation_spike_forecast as coarse
import simulation_state_forecast as state


OUT = coarse.ROOT / "results" / "simulation_network" / "early_origin_forecast"
EARLY = slice(ms.PRE_BINS, ms.PRE_BINS + 100)
FUTURE = slice(ms.PRE_BINS + 200, ms.PRE_BINS + 500)
N_FUTURE = 300
WINDOW = "200_to_500ms"
BASELINE = "old_onset_pre"
MODELS = [BASELINE, "future_pre", "plus_early_self", "plus_early_own_area"]
NEW_MODELS = MODELS[1:]
RIDGE_PER_BIN = onset.RIDGE_PER_BIN


def origin_features(counts, pre, conditions, area, train, weights):
    """Every trial-specific statistic is measurable before the 100 ms origin."""
    previous = onset.onset_features(pre, conditions, area, train, weights)
    early = onset.onset_features(counts[:, EARLY].sum(axis=1), conditions, area, train, weights)
    return np.concatenate([previous, early], axis=-1)


def fit_future_gain(counts, offset, conditions, features, train, weights, unit):
    """Exact reduction of a 300-bin mean Poisson objective to trial totals."""
    x_train, x_test, mean, sd = coarse.standardize_training(
        features[train, unit], features[~train, unit], weights[train])
    scale = np.sqrt(coarse.RIDGE / (RIDGE_PER_BIN * N_FUTURE))
    x_train *= scale
    x_test *= scale
    target = counts[train, FUTURE, unit].sum(axis=1)
    log_offset = np.log(offset[conditions[train], FUTURE, unit].sum(axis=1))
    beta = None
    fitted = []
    for n_features, model in zip([2, 3, 4], NEW_MODELS):
        initial = None if beta is None else np.pad(beta, (0, 1))
        fallback = False
        try:
            beta, iterations = coarse.poisson_fit(x_train[:, :n_features], target, log_offset,
                                                   weights[train], initial=initial)
        except RuntimeError:
            beta = numerical.numerical_poisson_fit(x_train[:, :n_features], target, log_offset, weights[train])
            iterations = -1
            fallback = True
        fitted.append(dict(model=model, train_log_gain=beta[0] + x_train[:, :n_features] @ beta[1:],
                           test_log_gain=beta[0] + x_test[:, :n_features] @ beta[1:],
                           intercept=float(beta[0]), standardized_coefficients=(scale * beta[1:]).tolist(),
                           feature_training_mean=mean[:n_features].tolist(),
                           feature_training_sd=sd[:n_features].tolist(), iterations=iterations,
                           numerical_fallback=fallback))
    return fitted


def future_scores(data, counts, pre, offset, train):
    area, conditions, weights = [data[key] for key in ["area", "condition", "weights"]]
    features = origin_features(counts, pre, conditions, area, train, weights)
    scored = counts[:, FUTURE]
    train_weights = np.repeat(weights[train], N_FUTURE)
    scores = {model: [None] * len(area) for model in NEW_MODELS}
    tails, coefficients = [], []
    for population in [0, 1]:
        units = np.flatnonzero(area == population)
        train_mean = {model: [] for model in NEW_MODELS}
        test_mean = {model: [] for model in NEW_MODELS}
        for unit in units:
            for value in fit_future_gain(counts, offset, conditions, features, train, weights, unit):
                model = value["model"]
                train_mean[model].append(np.log(offset[conditions[train], FUTURE, unit])
                                         + value.pop("train_log_gain")[:, None])
                test_mean[model].append(np.log(offset[conditions[~train], FUTURE, unit])
                                        + value.pop("test_log_gain")[:, None])
                coefficients.append(dict(unit=data["labels"][unit], **value))
        for model in NEW_MODELS:
            poisson_mass = np.empty((len(units), len(train_weights)))
            adjacent_mass = np.empty_like(poisson_mass)
            for local, unit in enumerate(units):
                log_mean = train_mean[model][local].ravel()
                log_poisson, adjacent = calibration.component_log_mass(
                    scored[train, :, unit].ravel(), np.exp(log_mean), log_mean)
                poisson_mass[local] = np.exp(log_poisson)
                adjacent_mass[local] = adjacent
            rho = calibration.fit_tail_weight(poisson_mass, adjacent_mass, train_weights)
            tails.append(dict(model=model, population=population, poisson_mixture_weight=rho))
            del poisson_mass, adjacent_mass
            for local, unit in enumerate(units):
                log_mean = test_mean[model][local]
                test_weights = np.repeat(weights[~train], N_FUTURE)
                values = clock.occupancy_metrics(scored[~train, :, unit].ravel(),
                                                 clock.calibrated_logit(log_mean, rho).ravel(), test_weights)
                values["poisson_mean_count_total"] = float(test_weights @ np.exp(log_mean).ravel())
                scores[model][unit] = values
    return scores, tails, coefficients


def result_rows(context, models):
    baseline = previous = models[BASELINE]
    future_control = models[NEW_MODELS[0]]
    rows = []
    for model in MODELS:
        values = models[model]
        if any(values[key] != baseline[key] for key in ["observed_spikes", "weighted_bins"]):
            raise AssertionError("All origin forecasts must score identical exact outcomes and weights")
        row = coarse.summarize(values, baseline, previous)
        row["bits_per_spike_vs_old_onset"] = row.pop("bits_per_spike_vs_stimulus")
        row["bits_per_spike_vs_future_pre"] = (
            values["log_likelihood_nats"] - future_control["log_likelihood_nats"]
        ) / (values["observed_spikes"] * np.log(2.))
        row.update(occupied_fraction_observed=values["observed_spikes"] / values["weighted_bins"],
                   occupied_fraction_predicted=values["expected_spikes"] / values["weighted_bins"])
        rows.append(dict(**context, model=model, **row))
        previous = values
    return rows


def check_origin_causality():
    rng = np.random.default_rng(821)
    conditions = np.tile(np.arange(12), 4)
    train = np.arange(len(conditions)) < 36
    area = np.array([0, 0, 1, 1])
    weights = rng.uniform(.5, 1.5, len(conditions))
    counts = rng.poisson(.02, (len(conditions), 600, len(area)))
    pre = rng.poisson(8., (len(conditions), len(area))).astype(float)
    offset = np.full((12, 600, len(area)), .02)
    original = origin_features(counts, pre, conditions, area, train, weights)
    changed = counts.copy()
    changed[:, ms.PRE_BINS + 100:] += 40
    np.testing.assert_array_equal(original, origin_features(changed, pre, conditions, area, train, weights))
    changed = counts.copy()
    changed[~train, ms.PRE_BINS + 100:] += 40
    first = fit_future_gain(counts, offset, conditions, original, train, weights, 0)
    second = fit_future_gain(changed, offset, conditions, original, train, weights, 0)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a["test_log_gain"], b["test_log_gain"])
        np.testing.assert_array_equal(a["train_log_gain"], b["train_log_gain"])
    changed[:, EARLY, 1] += 4
    perturbed = origin_features(changed, pre, conditions, area, train, weights)
    np.testing.assert_array_equal(original[:, 0, 2], perturbed[:, 0, 2])
    assert np.any(original[:, 0, 3] != perturbed[:, 0, 3])


def check_aggregate_penalty():
    rng = np.random.default_rng(928)
    features = rng.normal(size=(24, 4))
    log_offset = rng.normal(-3., .4, (24, N_FUTURE))
    counts = rng.poisson(np.exp(log_offset + features[:, :1] * .12))
    weights = rng.uniform(.5, 1.5, 24)
    full_scale = np.sqrt(coarse.RIDGE / RIDGE_PER_BIN)
    full, _ = coarse.poisson_fit(np.repeat(features * full_scale, N_FUTURE, axis=0),
                                 counts.ravel(), log_offset.ravel(), np.repeat(weights, N_FUTURE))
    aggregate_scale = np.sqrt(coarse.RIDGE / (RIDGE_PER_BIN * N_FUTURE))
    aggregate, _ = coarse.poisson_fit(features * aggregate_scale, counts.sum(axis=1),
                                      np.log(np.exp(log_offset).sum(axis=1)), weights)
    np.testing.assert_allclose(np.r_[full[0], full_scale * full[1:]],
                               np.r_[aggregate[0], aggregate_scale * aggregate[1:]], atol=1e-6, rtol=1e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    check_origin_causality()
    check_aggregate_penalty()
    clock.check_clock()
    modules = [onset, numerical, distance, clock, ms, calibration, coarse, state]
    sources = [Path(module.__file__) for module in modules]
    sources.extend(onset.OUT / name for name in ["manifest.json", "summary.csv", "fold_metrics.csv"])
    hashes = {str(path): coarse.sha256(path) for path in sources}
    original_manifest = json.loads((onset.OUT / "manifest.json").read_text())
    if original_manifest["script_sha256"] != hashes[str(Path(onset.__file__))]:
        raise ValueError("Onset source changed since its saved baseline")
    for module in [distance, clock, ms, calibration, coarse, state]:
        path = str(Path(module.__file__))
        if hashes[path] != original_manifest["dependency_sha256"][path]:
            raise ValueError("A saved onset dependency changed")
    with (onset.OUT / "fold_metrics.csv").open() as stream:
        old_folds = {(r["pair"], int(r["fold"])): r for r in csv.DictReader(stream)
                     if r["level"] == "pair" and r["window"] == WINDOW
                     and r["model"] == onset.MODELS[-1] and r["distribution"] == "calibrated_occupancy"}
    with (onset.OUT / "summary.csv").open() as stream:
        old_summary = next(r for r in csv.DictReader(stream) if r["level"] == "all"
                           and r["window"] == WINDOW and r["model"] == onset.MODELS[-1]
                           and r["distribution"] == "calibrated_occupancy")
    pooled, folds, replay, fits, coefficients, mat_hashes = {}, [], [], [], [], {}
    for names in coarse.PAIRS:
        pair = "/".join(names)
        data = coarse.paired_counts(names)
        counts, _, pre, _ = clock.exact_recordings(names, data)
        assert counts[:, FUTURE].max() <= 1
        mat_hashes.update(data["sources"])
        if any(original_manifest["mat_sha256"][name] != digest for name, digest in data["sources"].items()):
            raise ValueError("MAT file differs from saved onset baseline")
        condition_values = np.unique(load(names[0])["cond"], axis=0)
        values, distance_ids = np.unique(condition_values[:, 2], return_inverse=True)
        np.testing.assert_array_equal(values, [-1., 0., 1.])
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations.extend(("area", name, np.flatnonzero(data["area"] == a)) for a, name in enumerate(names))
        for fold, test_groups in enumerate(coarse.FOLDS):
            train = ~np.isin(data["group"], test_groups)
            np.testing.assert_array_equal([data["weights"][train].sum(), data["weights"][~train].sum()], [576., 192.])
            generic = ms.offset_1ms(counts[train], data["condition"][train], data["weights"][train])
            offset = distance.distance_offset(counts[train], data["condition"][train], data["weights"][train], distance_ids, generic)
            old_scores, old_tails = numerical.fit_and_score(counts, pre, data["condition"], data["weights"],
                                                            data["area"], train, offset, numerical.ARMS[0])
            scores, tails, coefficient = future_scores(data, counts, pre, offset, train)
            scores = {BASELINE: old_scores[WINDOW], **scores}
            fits.extend(dict(pair=pair, fold=fold, file=names[row["population"]], **row) for row in tails)
            fits.extend(dict(pair=pair, fold=fold, file=names[row["population"]], model=BASELINE,
                              population=row["population"], poisson_mixture_weight=row["poisson_mixture_weight"])
                        for row in old_tails)
            coefficients.extend(dict(pair=pair, fold=fold, **row) for row in coefficient)
            for level, file, units in populations:
                totals = {model: coarse.sum_metrics([scores[model][unit] for unit in units]) for model in MODELS}
                pooled.setdefault((level, pair, file), []).append(totals)
                folds.extend(result_rows(dict(level=level, pair=pair, file=file, fold=fold, window=WINDOW), totals))
                if level == "pair":
                    replay.append(distance.replay_check(old_folds[pair, fold], totals[BASELINE], dict(pair=pair, fold=fold)))
            print(json.dumps(dict(pair=pair, fold=fold)), flush=True)
    pooled["all", "", ""] = [row for (level, _, _), rows in pooled.items() if level == "pair" for row in rows]
    summary = []
    for (level, pair, file), rows in pooled.items():
        totals = {model: coarse.sum_metrics([row[model] for row in rows]) for model in MODELS}
        summary.extend(result_rows(dict(level=level, pair=pair, file=file, window=WINDOW), totals))
        if level == "all":
            replay.append(distance.replay_check(old_summary, totals[BASELINE], dict(pair="all", fold="")))
    for path in sources:
        if hashes[str(path)] != coarse.sha256(path):
            raise RuntimeError("An input source or baseline output changed during the run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("summary.csv", summary), ("fold_metrics.csv", folds), ("tail_fits.csv", fits),
                       ("replay_checks.csv", replay)]:
        coarse.write_table(args.output_dir / name, rows)
    (args.output_dir / "coefficients.json").write_text(json.dumps(coefficients, indent=2, allow_nan=False) + "\n")
    manifest = dict(script_sha256=coarse.sha256(__file__), dependency_sha256=hashes, mat_sha256=mat_hashes,
                    folds_raw=original_manifest["folds_raw"], tick_hz=clock.TICK_HZ, bin_width_s=ms.BIN_S,
                    origin_s=.1, input_windows_s=[[-.5, 0.], [0., .1]], score_window_s=[.2, .5],
                    models=MODELS, baseline="Exact saved old onset linear self+own PRE model fitted/calibrated over0–500ms",
                    future_control="Same PRE states, refit/calibrated using200–500ms training outcomes only",
                    early_features="Completed0–100ms self count then leave-target-out same-area mean count, each minus training condition means shrunk by8trials; training-only coordinate standardization",
                    fit="The shared known-stimulus/distance offset is learned from full0–500ms training responses and held fixed across arms. Only the new state coefficients, intercepts and mixture calibration are fitted using200–500ms training responses. Static state regressors reduce exactly to per-trial Poisson totals with ridge0.001 per mean1msbin (aggregate factor300). Numerical fallback solves the same convex objective; fit rows record any use.",
                    forecast="All trial-specific observations end strictly before100ms. No observed spikes from100ms onward, elapsed-spike age, or sliding post-origin history enter predictions. The100–200ms interval is an unscored forecast gap.",
                    score="Held-out exact1ms Bernoulli occupancy log score/Brier/calibration. expected_spikes means expected occupied bins; poisson_mean_count_total separately reports count expectation.",
                    scope="Exploratory conditional forecast on previously explored folds from one animal; future probabilities frozen at100ms. Condition centering does not remove export-group effects, so gains may include slow state signals. This score benchmark does not generate a spike sequence.",
                    checks=dict(exact_binary_outcomes=True, baseline_replay_exact=True, matched_outcomes_and_weights=True,
                                changing_post_origin_test_spikes_leaves_predictions_unchanged=True,
                                no_post_origin_features=True, future_300bin_penalty_matches_expanded_fit=True),
                    numerical_fallback_fits=sum(r["numerical_fallback"] for r in coefficients),
                    rows=dict(summary=len(summary), fold_metrics=len(folds), tail_fits=len(fits),
                              coefficients=len(coefficients), replay_checks=len(replay)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
