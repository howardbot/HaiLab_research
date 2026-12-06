"""Fixed linear/log prestimulus forecasts with training-only inner selection."""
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
import simulation_spike_forecast as coarse
import simulation_state_forecast as state


OUT = coarse.ROOT / "results" / "simulation_network" / "prestimulus_nonlinearity"
ARMS = ["linear_pre", "log_pre"]
MODELS = [*ARMS, "inner_selected"]


def numerical_poisson_fit(x, y, offset, weights):
    """Same convex objective with a decrement guard for roundoff at optimum."""
    design = np.column_stack([np.ones(len(y)), x])
    weights = weights / weights.sum()
    penalty = np.r_[0., np.full(x.shape[1], coarse.RIDGE)]
    beta = np.zeros(design.shape[1])
    beta[0] = np.log((weights @ y) / (weights @ np.exp(offset)))
    for _ in range(40):
        eta = offset + design @ beta
        mu = np.exp(eta)
        gradient = design.T @ (weights * (mu - y)) + penalty * beta
        hessian = design.T @ ((weights * mu)[:, None] * design) + np.diag(penalty)
        direction = -np.linalg.solve(hessian, gradient)
        decrement = float(-gradient @ direction)
        if np.max(abs(gradient)) < 1e-8 or decrement < 1e-16:
            return beta
        objective = float(weights @ (mu - y * eta) + .5 * (penalty * beta) @ beta)
        shift = design @ direction
        for power in range(24):
            step = 2. ** (-power)
            proposed = beta + step * direction
            updated_eta = eta + step * shift
            updated = float(weights @ (np.exp(updated_eta) - y * updated_eta)
                            + .5 * (penalty * proposed) @ proposed)
            if updated <= objective - 1e-4 * step * decrement:
                beta = proposed
                break
        else:
            if decrement < 1e-12:
                return beta
            raise RuntimeError("Log-pre numerical fit failed its descent check")
    raise RuntimeError("Log-pre numerical fit did not converge")


def fallback_log_gain(counts, offset, conditions, features, train, weights, unit):
    test = ~train
    tr, te, _, _ = coarse.standardize_training(features[train, unit], features[test, unit], weights[train])
    scale = np.sqrt(coarse.RIDGE / (onset.RIDGE_PER_BIN * ms.POST_BINS))
    beta = numerical_poisson_fit(tr * scale, counts[train, ms.PRE_BINS:, unit].sum(axis=1),
                                 np.log(offset[conditions[train], ms.PRE_BINS:, unit].sum(axis=1)), weights[train])
    return dict(train_log_gain=beta[0] + scale * tr @ beta[1:],
                test_log_gain=beta[0] + scale * te @ beta[1:])


def fit_and_score(counts, pre, conditions, weights, area, train, offset, arm):
    test = ~train
    transformed = pre if arm == ARMS[0] else np.log1p(pre)
    features = onset.onset_features(transformed, conditions, area, train, weights)
    y = counts[:, ms.PRE_BINS:]
    train_weights = np.repeat(weights[train], ms.POST_BINS)
    scores = {window: [None] * len(area) for window in clock.WINDOWS}
    tails = []
    for population in [0, 1]:
        units = np.flatnonzero(area == population)
        train_mean, test_mean = [], []
        numerical_fallbacks = []
        for unit in units:
            try:
                fitted = onset.fit_onset_gain(counts, offset, conditions, features, train, weights, unit)[-1]
            except RuntimeError:
                if arm != ARMS[1]:
                    raise
                fitted = fallback_log_gain(counts, offset, conditions, features, train, weights, unit)
                numerical_fallbacks.append(int(unit))
            train_mean.append(np.log(offset[conditions[train], ms.PRE_BINS:, unit])
                              + fitted["train_log_gain"][:, None])
            test_mean.append(np.log(offset[conditions[test], ms.PRE_BINS:, unit])
                             + fitted["test_log_gain"][:, None])
        likelihood_poisson = np.empty((len(units), len(train_weights)))
        likelihood_adjacent = np.empty_like(likelihood_poisson)
        for local, unit in enumerate(units):
            log_mean = train_mean[local].ravel()
            log_poisson, adjacent = calibration.component_log_mass(y[train, :, unit].ravel(), np.exp(log_mean), log_mean)
            likelihood_poisson[local] = np.exp(log_poisson)
            likelihood_adjacent[local] = adjacent
        rho = calibration.fit_tail_weight(likelihood_poisson, likelihood_adjacent, train_weights)
        del likelihood_poisson, likelihood_adjacent
        tails.append(dict(population=population, arm=arm, poisson_mixture_weight=rho,
                           numerical_fit_fallbacks=len(numerical_fallbacks),
                           fallback_unit_indices=";".join(map(str, numerical_fallbacks))))
        for local, unit in enumerate(units):
            eta = clock.calibrated_logit(test_mean[local], rho)
            count_mean = np.exp(test_mean[local])
            for window, select in clock.WINDOWS.items():
                observed = y[test, :, unit][:, select]
                test_weights = np.repeat(weights[test], observed.shape[1])
                result = clock.occupancy_metrics(observed.ravel(), eta[:, select].ravel(), test_weights)
                result["poisson_mean_count_total"] = float(test_weights @ count_mean[:, select].ravel())
                scores[window][unit] = result
    return scores, tails


def build_offset(counts, conditions, weights, train, distance_ids):
    generic = ms.offset_1ms(counts[train], conditions[train], weights[train])
    return distance.distance_offset(counts[train], conditions[train], weights[train], distance_ids, generic)


def choose_inner(linear, logarithmic):
    keys = ["observed_spikes", "weighted_bins"]
    if any(linear[key] != logarithmic[key] for key in keys):
        raise AssertionError("Inner candidates must use identical validation outcomes")
    gain = (logarithmic["log_likelihood_nats"] - linear["log_likelihood_nats"]) / (linear["observed_spikes"] * np.log(2.))
    winner = ARMS[1] if gain > 0. else ARMS[0]
    return winner, gain


def output_rows(context, models):
    baseline = models[ARMS[0]]
    rows = []
    for model, metric in models.items():
        if any(metric[key] != baseline[key] for key in ["observed_spikes", "weighted_bins"]):
            raise AssertionError("Outer model comparisons require identical exact-bin outcomes")
        row = coarse.summarize(metric, baseline, baseline)
        row["bits_per_spike_vs_linear_pre"] = row.pop("bits_per_spike_vs_stimulus")
        row.pop("bits_per_spike_vs_previous")
        row.update(occupied_fraction_observed=metric["observed_spikes"] / metric["weighted_bins"],
                   occupied_fraction_predicted=metric["expected_spikes"] / metric["weighted_bins"])
        rows.append(dict(**context, model=model, **row))
    return rows


def check_selection_inputs():
    first = dict(log_likelihood_nats=-10., observed_spikes=5., weighted_bins=200.)
    tie = first.copy()
    assert choose_inner(first, tie)[0] == ARMS[0]
    better = dict(first, log_likelihood_nats=-9.)
    assert choose_inner(first, better)[0] == ARMS[1]
    onset.check_no_poststimulus_inputs()
    onset.check_aggregate_penalty()
    rng = np.random.default_rng(901)
    x = rng.normal(size=(200, 2))
    offset = np.full(200, np.log(12.))
    y = rng.poisson(np.exp(offset + x @ [.1, -.2]))
    weights = rng.uniform(.5, 1.5, 200)
    reference, _ = coarse.poisson_fit(x, y, offset, weights)
    np.testing.assert_allclose(numerical_poisson_fit(x, y, offset, weights), reference, atol=1e-6, rtol=1e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    check_selection_inputs()
    source_paths = [Path(module.__file__) for module in [onset, distance, clock, ms, calibration, coarse, state]]
    source_paths.extend(onset.OUT / name for name in ["manifest.json", "summary.csv", "fold_metrics.csv"])
    hashes = {str(path): coarse.sha256(path) for path in source_paths}
    reference_manifest = json.loads((onset.OUT / "manifest.json").read_text())
    if hashes[str(Path(onset.__file__))] != reference_manifest["script_sha256"]:
        raise ValueError("Prestimulus source differs from its saved run")
    for module in [distance, clock, ms, calibration, coarse, state]:
        path = str(Path(module.__file__))
        if hashes[path] != reference_manifest["dependency_sha256"][path]:
            raise ValueError("A prestimulus forecast dependency differs from the saved run")
    with (onset.OUT / "fold_metrics.csv").open() as stream:
        old_folds = {(r["pair"], int(r["fold"]), r["window"]): r for r in csv.DictReader(stream)
                     if r["level"] == "pair" and r["model"] == onset.MODELS[-1]
                     and r["distribution"] == "calibrated_occupancy"}
    with (onset.OUT / "summary.csv").open() as stream:
        old_summary = {r["window"]: r for r in csv.DictReader(stream)
                       if r["level"] == "all" and r["model"] == onset.MODELS[-1]
                       and r["distribution"] == "calibrated_occupancy"}
    pooled, folds, selections, replay, tail_rows = {}, [], [], [], []
    for names in coarse.PAIRS:
        pair = "/".join(names)
        data = coarse.paired_counts(names)
        counts, _, pre, _ = clock.exact_recordings(names, data)
        if any(reference_manifest["mat_sha256"][name] != digest for name, digest in data["sources"].items()):
            raise ValueError("MAT files differ from the original prestimulus forecast")
        condition_values = np.unique(load(names[0])["cond"], axis=0)
        values, distance_ids = np.unique(condition_values[:, 2], return_inverse=True)
        np.testing.assert_array_equal(values, [-1., 0., 1.])
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations.extend(("area", name, np.flatnonzero(data["area"] == a)) for a, name in enumerate(names))
        for fold, test_groups in enumerate(coarse.FOLDS):
            available = np.array([g for g in range(8) if g not in test_groups])
            validation_groups = available[[1, 4]]
            inner_groups = available[~np.isin(available, validation_groups)]
            outer_train = np.isin(data["group"], available)
            # Inner data contain only the six outer-training groups. Outer-test
            # responses and prestimulus values are absent from the selection.
            inner_counts, inner_pre = counts[outer_train], pre[outer_train]
            inner_conditions = data["condition"][outer_train]
            inner_weights = data["weights"][outer_train]
            inner_train = np.isin(data["group"][outer_train], inner_groups)
            inner_offset = build_offset(inner_counts, inner_conditions, inner_weights, inner_train, distance_ids)
            validation = {}
            for arm in ARMS:
                score, tails = fit_and_score(inner_counts, inner_pre, inner_conditions, inner_weights,
                                             data["area"], inner_train, inner_offset, arm)
                validation[arm] = coarse.sum_metrics(score["0_to_500ms"])
                tail_rows.extend(dict(pair=pair, fold=fold, stage="inner", file=names[r["population"]], **r) for r in tails)
            winner, inner_gain = choose_inner(validation[ARMS[0]], validation[ARMS[1]])
            selections.append(dict(pair=pair, fold=fold, selected_arm=winner,
                                    inner_log_gain_bits_per_spike=inner_gain,
                                    inner_linear_log_likelihood_nats=validation[ARMS[0]]["log_likelihood_nats"],
                                    inner_log_log_likelihood_nats=validation[ARMS[1]]["log_likelihood_nats"],
                                    inner_validation_spikes=validation[ARMS[0]]["observed_spikes"],
                                    inner_training_groups=";".join(map(str, inner_groups)),
                                    inner_validation_groups=";".join(map(str, validation_groups))))
            offset = build_offset(counts, data["condition"], data["weights"], outer_train, distance_ids)
            predictions = {}
            for arm in ARMS:
                predictions[arm], tails = fit_and_score(counts, pre, data["condition"], data["weights"],
                                                        data["area"], outer_train, offset, arm)
                tail_rows.extend(dict(pair=pair, fold=fold, stage="outer_refit", file=names[r["population"]], **r) for r in tails)
            predictions[MODELS[-1]] = predictions[winner]
            for window in clock.WINDOWS:
                for level, file, units in populations:
                    totals = {model: coarse.sum_metrics([predictions[model][window][u] for u in units]) for model in MODELS}
                    pooled.setdefault((level, pair, file, window), []).append(totals)
                    folds.extend(output_rows(dict(level=level, pair=pair, file=file, fold=fold, window=window), totals))
                    if level == "pair":
                        replay.append(distance.replay_check(old_folds[pair, fold, window], totals[ARMS[0]],
                                                             dict(pair=pair, fold=fold, window=window)))
            print(json.dumps(dict(pair=pair, fold=fold, selected_arm=winner, inner_log_gain=inner_gain)), flush=True)
    for window in clock.WINDOWS:
        pooled["all", "", "", window] = [row for (level, _, _, view), rows in pooled.items()
                                             if level == "pair" and view == window for row in rows]
    summary = []
    for (level, pair, file, window), rows in pooled.items():
        totals = {model: coarse.sum_metrics([row[model] for row in rows]) for model in MODELS}
        summary.extend(output_rows(dict(level=level, pair=pair, file=file, window=window), totals))
        if level == "all":
            replay.append(distance.replay_check(old_summary[window], totals[ARMS[0]], dict(pair="all", fold="", window=window)))
    for path in source_paths:
        if hashes[str(path)] != coarse.sha256(path):
            raise RuntimeError("An input source or saved forecast changed during the run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coarse.write_table(args.output_dir / "summary.csv", summary)
    coarse.write_table(args.output_dir / "fold_metrics.csv", folds)
    coarse.write_table(args.output_dir / "selection.csv", selections)
    coarse.write_table(args.output_dir / "replay_checks.csv", replay)
    coarse.write_table(args.output_dir / "tail_fits.csv", tail_rows)
    manifest = dict(script_sha256=coarse.sha256(__file__), input_sha256=hashes,
                    mat_sha256=reference_manifest["mat_sha256"], folds_raw=reference_manifest["folds_raw"],
                    bin_width_s=ms.BIN_S, score_windows_s=[[0., .5], [.2, .5]],
                    linear_arm="Exact replay of the prior two-state onset-available forecast",
                    log_arm="Apply log1p to each recorded unit's raw pre500ms count before training condition centering and standardization; use self and leave-target-out mean same-area transformed states",
                    shared="Same training distance shape, count-normalized offsets, ridge per1ms bin, Poisson sufficient-statistic fit and perarea mixture/Beta prior. No observed post-onset inputs.",
                    optimizer="Historical solver retained for exact linear replay. Log-pre fits that hit its convergence guard use the identical convex objective with Newton decrement stopping below1e-16, or below1e-12 if line search stalls at roundoff. Fallback units recorded in tail_fits.csv.",
                    selection="Within each outer fold, select by larger calibrated binary0–500ms log likelihood on sorted available groups at indices1,4; fit on the other4. A tie retains linear. Outer-test rows are removed before inner data preparation. Refit both fixed arms on all6outer-training groups and report fixed and chosen outputs.",
                    scope="Exploratory follow-up after the inner shape screen and previous analyses of this dataset. Predictions use known stimulus and observed pre-onset spikes from the same trial. The selected arm has no outer-test tuning.",
                    checks=dict(linear_baseline_fold_and_pooled_replay_exact=True, inner_selection_excludes_outer_test_data=True,
                                fixed_and_selected_models_use_same_exact_outcomes=True, onset_only_inputs=True,
                                sufficient_statistic_penalty_checked=True),
                    rows=dict(summary=len(summary), fold_metrics=len(folds), selection=len(selections), replay_checks=len(replay), tail_fits=len(tail_rows)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
