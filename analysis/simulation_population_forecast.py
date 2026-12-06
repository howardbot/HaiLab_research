"""Fixed observed-history population ablations on exact 1 ms CIP/V3A outcomes."""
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
import simulation_spike_forecast as coarse
import simulation_state_forecast as state


OUT = coarse.ROOT / "results" / "simulation_network" / "population_forecast"
FEATURES = {
    "self_only": [0, 1, 2, 9, 11, 12, 13],
    "self_and_own_area": [0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13],
    "self_own_other_area": list(range(14)),
}
MODELS = list(FEATURES)


def check_ablation_features():
    # The full design stores self, own-area, other-area, state and fast self
    # columns in that order. Encode them distinctly to check what remains.
    encoded = np.arange(14)
    self_only = encoded[FEATURES["self_only"]]
    own = encoded[FEATURES["self_and_own_area"]]
    np.testing.assert_array_equal(self_only, [0, 1, 2, 9, 11, 12, 13])
    np.testing.assert_array_equal(np.setdiff1d(own, self_only), [3, 4, 5, 10])
    np.testing.assert_array_equal(np.setdiff1d(encoded, own), [6, 7, 8])
    assert 10 not in FEATURES["self_only"]
    ms.check_boundaries()


def fold_predictions(data, counts, ages, pre, prefix, fold, offset):
    area, conditions, weights = [data[key] for key in ["area", "condition", "weights"]]
    test = np.isin(data["group"], coarse.FOLDS[fold])
    train = ~test
    expected = ms.count_prefix(offset, area)
    offset = offset[:, ms.PRE_BINS:]
    y = counts[:, ms.PRE_BINS:]
    y10 = y.reshape(len(y), coarse.N_SCORE, 10, len(area)).sum(axis=2)
    states = state.state_features(y10, pre, conditions, area, train, weights,
                                  offset.reshape(96, coarse.N_SCORE, 10, len(area)).sum(axis=2))
    train_weights = np.repeat(weights[train], ms.POST_BINS)
    scale = np.sqrt(coarse.BIN_S / ms.BIN_S)
    predictions = {model: [None] * len(area) for model in MODELS}
    fits = []
    for population in [0, 1]:
        units = np.flatnonzero(area == population)
        training_means = {model: np.empty((len(units), len(train_weights))) for model in MODELS}
        testing_means = {model: [] for model in MODELS}
        for local, unit in enumerate(units):
            history = ms.unit_histories(prefix, area, unit)
            history -= ms.unit_histories(expected, area, unit)[conditions]
            tr, te, _, _ = coarse.standardize_training(history[train].reshape(-1, 11),
                                                        history[test].reshape(-1, 11), train_weights)
            del history
            tr_state, te_state, _, _ = coarse.standardize_training(states[train, unit], states[test, unit], weights[train])
            train_x = ms.make_1ms_design(tr.reshape(-1, ms.POST_BINS, 11), tr_state)
            test_x = ms.make_1ms_design(te.reshape(-1, ms.POST_BINS, 11), te_state)
            del tr, te
            train_x *= scale
            test_x *= scale
            train_y = y[train, :, unit].ravel()
            train_log_offset = np.log(offset[conditions[train], :, unit]).ravel()
            test_log_offset = np.log(offset[conditions[test], :, unit])
            for model, columns in FEATURES.items():
                if model == MODELS[-1]:
                    arm_train, arm_test = train_x, test_x
                    warm_train = train_x[..., :12].reshape(-1, 12)
                else:
                    arm_train = train_x[..., columns]
                    arm_test = test_x[..., columns]
                    warm_train = arm_train[..., :-2].reshape(-1, len(columns) - 2)
                warm, _ = coarse.poisson_fit(warm_train, train_y, train_log_offset, train_weights)
                beta, _ = coarse.poisson_fit(arm_train.reshape(-1, len(columns)), train_y,
                                             train_log_offset, train_weights, initial=np.pad(warm, (0, 2)))
                training_means[model][local] = train_log_offset + beta[0] + arm_train.reshape(-1, len(columns)) @ beta[1:]
                testing_means[model].append(test_log_offset + beta[0] + arm_test @ beta[1:])
        del train_x, test_x, arm_train, arm_test, warm_train
        for model in MODELS:
            poisson_mass = np.empty_like(training_means[model])
            adjacent_mass = np.empty_like(poisson_mass)
            for local, unit in enumerate(units):
                train_y = y[train, :, unit].ravel()
                log_mean = training_means[model][local]
                log_poisson, adjacent = calibration.component_log_mass(train_y, np.exp(log_mean), log_mean)
                poisson_mass[local] = np.exp(log_poisson)
                adjacent_mass[local] = adjacent
            rho = calibration.fit_tail_weight(poisson_mass, adjacent_mass, train_weights)
            del poisson_mass, adjacent_mass
            fits.append(dict(model=model, population=population, poisson_mixture_weight=rho))
            for local, unit in enumerate(units):
                train_logit = clock.calibrated_logit(training_means[model][local], rho)
                test_logit = clock.calibrated_logit(testing_means[model][local], rho)
                predictions[model][unit] = clock.age_prediction(ages[:, :, unit], train, test, True,
                                                               y[train, :, unit].ravel(), train_logit,
                                                               test_logit, train_weights)
    return predictions, fits


def score_predictions(data, counts, predictions, fold, condition_distance):
    test = np.isin(data["group"], coarse.FOLDS[fold])
    observed = counts[test, ms.PRE_BINS:]
    weights = data["weights"][test]
    distances = condition_distance[data["condition"][test]]
    scores = {}
    for window, bins in clock.WINDOWS.items():
        for label in distance.DISTANCE_LABELS:
            select = np.ones(len(observed), dtype=bool) if label == "all" else distances == float(label)
            actual = observed[select][:, bins]
            w = np.repeat(weights[select], actual.shape[1])
            models = {}
            for model in MODELS:
                models[model] = [clock.occupancy_metrics(actual[:, :, unit].ravel(), eta[select][:, bins].ravel(), w)
                                 for unit, eta in enumerate(predictions[model])]
            scores[window, label] = models
    return scores


def comparison_rows(context, models):
    baseline = previous = models[MODELS[0]]
    rows = []
    for model, metric in models.items():
        if any(metric[key] != baseline[key] for key in ["observed_spikes", "weighted_bins"]):
            raise AssertionError("Population ablations require identical outcomes and weights")
        row = coarse.summarize(metric, baseline, previous)
        row["bits_per_spike_vs_self_only"] = row.pop("bits_per_spike_vs_stimulus")
        row.update(occupied_fraction_observed=metric["observed_spikes"] / metric["weighted_bins"],
                   occupied_fraction_predicted=metric["expected_spikes"] / metric["weighted_bins"])
        rows.append(dict(**context, model=model, **row))
        previous = metric
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    check_ablation_features()
    clock.check_clock()
    calibration.check_distribution()
    source_paths = [Path(module.__file__) for module in [distance, clock, ms, calibration, coarse, state]]
    source_paths.extend(distance.OUT / name for name in ["manifest.json", "fold_metrics.csv", "summary.csv"])
    hashes = {str(path): coarse.sha256(path) for path in source_paths}
    old_manifest = json.loads((distance.OUT / "manifest.json").read_text())
    if hashes[str(Path(distance.__file__))] != old_manifest["script_sha256"]:
        raise ValueError("Distance forecast source differs from its saved run")
    for module in [clock, ms, calibration, coarse, state]:
        path = str(Path(module.__file__))
        if hashes[path] != old_manifest["input_sha256"][path]:
            raise ValueError("A distance forecast dependency differs from the saved run")
    with (distance.OUT / "fold_metrics.csv").open() as stream:
        old_folds = {(row["pair"], int(row["fold"]), row["window"], row["distance"]): row for row in csv.DictReader(stream)
                     if row["level"] == "pair" and row["model"] == distance.MODELS[-1]}
    with (distance.OUT / "summary.csv").open() as stream:
        old_summary = {(row["window"], row["distance"]): row for row in csv.DictReader(stream)
                       if row["level"] == "all" and row["model"] == distance.MODELS[-1]}
    pooled, fold_rows, replay, fit_rows = {}, [], [], []
    for names in coarse.PAIRS:
        pair = "/".join(names)
        data = coarse.paired_counts(names)
        if any(old_manifest["mat_sha256"][name] != digest for name, digest in data["sources"].items()):
            raise ValueError("MAT files differ from the saved distance forecast")
        counts, ages, pre, _ = clock.exact_recordings(names, data)
        prefix = ms.count_prefix(counts, data["area"])
        condition_values = np.unique(load(names[0])["cond"], axis=0)
        values, ids = np.unique(condition_values[:, 2], return_inverse=True)
        np.testing.assert_array_equal(values, [-1., 0., 1.])
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations.extend(("area", name, np.flatnonzero(data["area"] == a)) for a, name in enumerate(names))
        for fold in range(len(coarse.FOLDS)):
            test = np.isin(data["group"], coarse.FOLDS[fold])
            train = ~test
            np.testing.assert_array_equal([data["weights"][train].sum(), data["weights"][test].sum()], [576., 192.])
            base = ms.offset_1ms(counts[train], data["condition"][train], data["weights"][train])
            offset = distance.distance_offset(counts[train], data["condition"][train], data["weights"][train], ids, base)
            predictions, fits = fold_predictions(data, counts, ages, pre, prefix, fold, offset)
            fit_rows.extend(dict(pair=pair, file=names[row["population"]], fold=fold, **row) for row in fits)
            scores = score_predictions(data, counts, predictions, fold, condition_values[:, 2])
            for (window, label), models in scores.items():
                for level, file, units in populations:
                    totals = state.aggregate_units(models, units)
                    pooled.setdefault((level, pair, file, window, label), []).append(totals)
                    fold_rows.extend(comparison_rows(dict(level=level, pair=pair, file=file, fold=fold,
                                                          window=window, distance=label), totals))
                    if level == "pair":
                        replay.append(distance.replay_check(old_folds[pair, fold, window, label], totals[MODELS[-1]],
                                                             dict(pair=pair, fold=fold, window=window, distance=label)))
            full = [row for row in fold_rows if row["pair"] == pair and row["fold"] == fold and row["level"] == "pair"
                    and row["window"] == "0_to_500ms" and row["distance"] == "all"]
            print(json.dumps(dict(pair=pair, fold=fold, incremental_bits_per_spike=[row["bits_per_spike_vs_previous"] for row in full])), flush=True)
        del prefix, counts, ages, predictions
    for window in clock.WINDOWS:
        for label in distance.DISTANCE_LABELS:
            pooled["all", "", "", window, label] = [row for (level, _, _, view, d), rows in pooled.items()
                                                        if level == "pair" and view == window and d == label for row in rows]
    summary = []
    for (level, pair, file, window, label), rows in pooled.items():
        totals = {model: coarse.sum_metrics([row[model] for row in rows]) for model in MODELS}
        summary.extend(comparison_rows(dict(level=level, pair=pair, file=file, window=window, distance=label), totals))
        if level == "all":
            replay.append(distance.replay_check(old_summary[window, label], totals[MODELS[-1]],
                                                 dict(pair="all", fold="", window=window, distance=label)))
    for path in source_paths:
        if hashes[str(path)] != coarse.sha256(path):
            raise RuntimeError("An input source or saved benchmark changed during the run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coarse.write_table(args.output_dir / "summary.csv", summary)
    coarse.write_table(args.output_dir / "fold_metrics.csv", fold_rows)
    coarse.write_table(args.output_dir / "replay_checks.csv", replay)
    coarse.write_table(args.output_dir / "tail_fits.csv", fit_rows)
    manifest = dict(script_sha256=coarse.sha256(__file__), input_sha256=hashes,
                    mat_sha256=old_manifest["mat_sha256"], folds_raw=old_manifest["folds_raw"],
                    bin_width_s=ms.BIN_S, tick_hz=clock.TICK_HZ, feature_columns=FEATURES,
                    self_only="Three causal self-count windows[-10,0),[-30,-10),[-100,-30)ms, fast self1ms/2ms lags, self pre500ms, self early0–100ms activated at200ms. No population history or population state column.",
                    own_area="Adds mean same-area histories excluding the target plus mean same-area pre500ms state excluding the target",
                    other_area="Adds only the three other-area preceding-count windows to the own-area model",
                    common="Same distance-shaped stimulus offset, exact1ms binary outcomes, row weights, training-only standardization, fixed ridge. Refit each arm's Poisson coefficients, perarea mixture weight and exact-age Bernoulli correction on six training groups.",
                    score="Bernoulli log probability; compare population increments on the same outcomes using weighted observed spike denominators. Report full0–500ms and late200–500ms and all exported distance categories.",
                    scope="Exploratory conditional prediction with observed preceding spikes. Added population histories can reflect omitted stimulus structure or shared states. One animal, overlapping training folds, and the dataset has been explored in earlier analyses.",
                    checks=dict(full_distance_model_replay_exact=True, matched_exact_outcomes_and_weights=True,
                                self_control_excludes_all_population_feature_columns=True,
                                histories_exclude_current_and_future_bins=True),
                    rows=dict(summary=len(summary), fold_metrics=len(fold_rows), replay_checks=len(replay), tail_fits=len(fit_rows)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
