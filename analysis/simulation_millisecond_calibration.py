"""Calibrate the 1 ms count distribution while keeping every predicted mean fixed."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln

import simulation_fine_forecast as fine
import simulation_millisecond_forecast as ms
import simulation_spike_forecast as coarse
import simulation_state_forecast as state


OUT = coarse.ROOT / "results" / "simulation_network" / "millisecond_calibration"
REFERENCE = "M5_native_1ms_fast_self"
MODELS = ["poisson_fast_self", "calibrated_fast_self"]
PRIOR_SHAPE = 1.5


def component_log_mass(count, mean, log_mean):
    poisson = count * log_mean - mean - gammaln(count + 1.)
    floor = np.floor(mean)
    fraction = mean - floor
    adjacent = np.where(count == floor, 1. - fraction, np.where(count == floor + 1., fraction, 0.))
    return poisson, adjacent


def fit_tail_weight(train_poisson, train_adjacent, train_weights):
    """Posterior mode of an area-wide mixing weight, using training counts only."""
    poisson = np.asarray(train_poisson)
    adjacent = np.asarray(train_adjacent)
    difference = poisson - adjacent
    prior = PRIOR_SHAPE - 1.

    def derivative(rho):
        mixed = (1. - rho) * adjacent + rho * poisson
        likelihood = np.sum((difference / mixed) @ train_weights)
        return likelihood + prior / rho - prior / (1. - rho)

    return float(brentq(derivative, 1e-12, 1. - 1e-12, xtol=1e-13))


def distribution_statistics(count, log_mean, rho):
    mean = np.exp(log_mean)
    log_poisson, adjacent = component_log_mass(count, mean, log_mean)
    with np.errstate(divide="ignore"):
        log_mass = np.logaddexp(np.log1p(-rho) + np.log(adjacent), np.log(rho) + log_poisson)
    poisson_occupied = -np.expm1(-mean)
    poisson_multiple = poisson_occupied - mean * np.exp(-mean)
    occupied = (1. - rho) * np.minimum(mean, 1.) + rho * poisson_occupied
    multiple = (1. - rho) * np.clip(mean - 1., 0., 1.) + rho * poisson_multiple
    return log_mass, occupied, multiple


def check_distribution():
    means = np.array([.02, .2, .9, 1., 1.25, 2.35])
    count = np.arange(60)[:, None]
    log_mass, occupied, multiple = distribution_statistics(count, np.log(means), .001)
    mass = np.exp(log_mass)
    np.testing.assert_allclose(mass.sum(0), 1., atol=1e-13)
    np.testing.assert_allclose((mass * count).sum(0), means, atol=1e-13)
    np.testing.assert_allclose(mass[1:].sum(0), occupied, atol=1e-13)
    np.testing.assert_allclose(mass[2:].sum(0), multiple, atol=1e-13)
    assert np.isfinite(log_mass[2, 0])
    train_count = np.r_[np.zeros(980), np.ones(20)]
    train_mean = np.full(1000, .02)
    log_poisson, adjacent = component_log_mass(train_count, train_mean, np.log(train_mean))
    tail = fit_tail_weight([np.exp(log_poisson)], [adjacent], np.ones(1000))
    assert 0. < tail < 1.


def calibrated_metrics(count, log_mean, weights, rho, base):
    log_mass, occupied, multiple = distribution_statistics(count, log_mean, rho)
    event = count > 0
    category = np.searchsorted(coarse.CALIBRATION_EDGES, occupied, side="right") - 1
    bins = len(coarse.CALIBRATION_EDGES) - 1
    return dict(base, log_likelihood_nats=float(weights @ log_mass),
                binary_brier_sum=float(weights @ ((event - occupied) ** 2)),
                calibration_bins=np.bincount(category, weights=weights, minlength=bins),
                calibration_observed=np.bincount(category, weights=weights * event, minlength=bins),
                calibration_predicted=np.bincount(category, weights=weights * occupied, minlength=bins),
                occupied_expected=float(weights @ occupied), expected_multispike_bins=float(weights @ multiple))


def fit_and_evaluate_fold(data, counts, pre, prefix, fold):
    area, conditions, weights = [data[key] for key in ["area", "condition", "weights"]]
    test = np.isin(data["group"], coarse.FOLDS[fold])
    train = ~test
    np.testing.assert_array_equal([weights[train].sum(), weights[test].sum()], [576., 192.])
    offset = ms.offset_1ms(counts[train], conditions[train], weights[train])
    expected = ms.count_prefix(offset, area)
    offset = offset[:, ms.PRE_BINS:]
    y = counts[:, ms.PRE_BINS:]
    y10 = data["counts"][:, coarse.N_HISTORY:]
    states = state.state_features(y10, pre, conditions, area, train, weights,
                                  offset.reshape(96, coarse.N_SCORE, 10, len(area)).sum(2))
    train_weights = np.repeat(weights[train], ms.POST_BINS)
    scale = np.sqrt(coarse.BIN_S / ms.BIN_S)
    scores = {window: {model: [None] * len(area) for model in MODELS} for window in ms.WINDOWS}
    fit_rows = []
    for population in [0, 1]:
        units = np.flatnonzero(area == population)
        training_poisson = np.empty((len(units), len(train_weights)))
        training_adjacent = np.empty_like(training_poisson)
        observed_training_multi = 0.
        test_predictions = []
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
            train_log_offset = np.log(offset[conditions[train], :, unit]).ravel()
            test_log_offset = np.log(offset[conditions[test], :, unit])
            train_y = y[train, :, unit].ravel()
            warm, _ = coarse.poisson_fit(train_x[..., :12].reshape(-1, 12), train_y,
                                         train_log_offset, train_weights)
            beta, _ = coarse.poisson_fit(train_x.reshape(-1, 14), train_y, train_log_offset, train_weights,
                                         initial=np.pad(warm, (0, 2)))
            log_train_mean = train_log_offset + beta[0] + train_x.reshape(-1, 14) @ beta[1:]
            log_poisson, adjacent = component_log_mass(train_y, np.exp(log_train_mean), log_train_mean)
            training_poisson[local] = np.exp(log_poisson)
            training_adjacent[local] = adjacent
            observed_training_multi += train_weights @ (train_y >= 2)
            test_predictions.append(test_log_offset + beta[0] + test_x @ beta[1:])
        rho = fit_tail_weight(training_poisson, training_adjacent, train_weights)
        del training_poisson, training_adjacent
        test_means_above_one = 0.
        max_test_mean = 0.
        for unit, prediction in zip(units, test_predictions):
            test_counts = y[test, :, unit]
            test_means_above_one += np.einsum("r,rt->", weights[test], prediction > 0.)
            max_test_mean = max(max_test_mean, np.exp(prediction.max()))
            for window, select in ms.WINDOWS.items():
                observed = test_counts[:, select]
                w = np.repeat(weights[test], observed.shape[1])
                actual = observed.ravel()
                log_mean = prediction[:, select].ravel()
                base = ms.metrics(actual, log_mean, w)
                scores[window][MODELS[0]][unit] = base
                scores[window][MODELS[1]][unit] = calibrated_metrics(actual, log_mean, w, rho, base)
        fit_rows.append(dict(population=population, poisson_mixture_weight=rho,
                             weighted_training_multi_bins=float(observed_training_multi),
                             weighted_training_bins=float(len(units) * train_weights.sum()),
                             weighted_test_means_above_one=float(test_means_above_one),
                             maximum_test_bin_mean=float(max_test_mean)))
    return scores, fit_rows


def rows_for_models(context, values):
    base = values[MODELS[0]]
    rows = []
    for model, metrics in values.items():
        for key in ["weighted_bins", "observed_spikes", "expected_spikes", "observed_multispike_bins", "occupied_observed"]:
            if metrics[key] != base[key]:
                raise AssertionError("Calibration must preserve score denominators and forecast means")
        row = coarse.summarize(metrics, base, base)
        row["bits_per_spike_vs_poisson"] = row.pop("bits_per_spike_vs_stimulus")
        row.pop("bits_per_spike_vs_previous")
        n = metrics["weighted_bins"]
        row.update(occupied_fraction_observed=metrics["occupied_observed"] / n,
                   occupied_fraction_predicted=metrics["occupied_expected"] / n,
                   multispike_fraction_observed=metrics["observed_multispike_bins"] / n,
                   multispike_fraction_predicted=metrics["expected_multispike_bins"] / n)
        rows.append(dict(**context, model=model, **row))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    check_distribution()
    ms.check_boundaries()
    source_files = [Path(module.__file__) for module in [ms, coarse, fine, state]]
    source_files.extend(ms.OUT / filename for filename in ["manifest.json", "fold_metrics.csv", "summary.csv"])
    hashes = {str(path): coarse.sha256(path) for path in source_files}
    original = json.loads((ms.OUT / "manifest.json").read_text())
    if hashes[str(Path(ms.__file__))] != original["script_sha256"]:
        raise ValueError("The original 1 ms source differs from the saved run")
    for module in [coarse, fine, state]:
        path = str(Path(module.__file__))
        if hashes[path] != original["input_sha256"][path]:
            raise ValueError("An original 1 ms dependency differs from the saved run")
    with (ms.OUT / "fold_metrics.csv").open() as stream:
        old_folds = {(r["pair"], int(r["fold"]), r["window"]): r for r in csv.DictReader(stream)
                     if r["level"] == "pair" and r["model"] == REFERENCE}
    with (ms.OUT / "summary.csv").open() as stream:
        old_summary = {r["window"]: r for r in csv.DictReader(stream) if r["level"] == "all" and r["model"] == REFERENCE}
    pooled, fold_rows, replay_rows, fit_rows = {}, [], [], []
    for names in coarse.PAIRS:
        pair = "/".join(names)
        data = coarse.paired_counts(names)
        if any(original["mat_sha256"][name] != digest for name, digest in data["sources"].items()):
            raise ValueError("MAT files differ from the original run")
        counts5, pre = fine.fine_recordings(names, data)
        counts = ms.read_counts(names, data, counts5)
        prefix = ms.count_prefix(counts, data["area"])
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations.extend(("area", name, np.flatnonzero(data["area"] == a)) for a, name in enumerate(names))
        for fold in range(len(coarse.FOLDS)):
            scores, fits = fit_and_evaluate_fold(data, counts, pre, prefix, fold)
            fit_rows.extend(dict(pair=pair, fold=fold, file=names[fit["population"]], **fit) for fit in fits)
            for window, models in scores.items():
                for level, file, units in populations:
                    combined = state.aggregate_units(models, units)
                    pooled.setdefault((level, pair, file, window), []).append(combined)
                    fold_rows.extend(rows_for_models(dict(level=level, pair=pair, file=file, fold=fold, window=window), combined))
                    if level == "pair":
                        replay_rows.append(ms.check_replay(old_folds[pair, fold, window], combined[MODELS[0]],
                                                           dict(pair=pair, fold=fold, window=window)))
            print(json.dumps(dict(pair=pair, fold=fold, poisson_weights=[fit["poisson_mixture_weight"] for fit in fits])), flush=True)
    for window in ms.WINDOWS:
        pooled["all", "", "", window] = [row for (level, _, _, view), rows in pooled.items()
                                             if level == "pair" and view == window for row in rows]
    summary = []
    for (level, pair, file, window), rows in pooled.items():
        totals = {model: coarse.sum_metrics([row[model] for row in rows]) for model in MODELS}
        summary.extend(rows_for_models(dict(level=level, pair=pair, file=file, window=window), totals))
        if level == "all":
            replay_rows.append(ms.check_replay(old_summary[window], totals[MODELS[0]], dict(pair="all", fold="", window=window)))
    if any(row["abs_score_difference_nats"] != 0. for row in replay_rows):
        raise AssertionError("The saved 1 ms baseline did not replay exactly")
    for path in source_files:
        if hashes[str(path)] != coarse.sha256(path):
            raise RuntimeError("An input file changed during the run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coarse.write_table(args.output_dir / "summary.csv", summary)
    coarse.write_table(args.output_dir / "fold_metrics.csv", fold_rows)
    coarse.write_table(args.output_dir / "calibration_fits.csv", fit_rows)
    coarse.write_table(args.output_dir / "replay_checks.csv", replay_rows)
    manifest = dict(script_sha256=coarse.sha256(__file__), input_sha256=hashes, mat_sha256=original["mat_sha256"],
                    folds_raw=original["folds_raw"], bin_width_s=ms.BIN_S,
                    baseline="Exact replay of the 1 ms Poisson fast-self forecast, including each fitted conditional mean",
                    calibrated_distribution="(1-rho)*Adjacent(mu)+rho*Poisson(mu), where Adjacent puts probability on floor(mu) and ceil(mu) and preserves mu; Bernoulli for mu<=1",
                    tail_fit="One rho per area and fold. Maximize weighted training count log likelihood plus log Beta(1.5,1.5) prior. Conditional means used in calibration are fitted on those same training rows; no held-out calibration or parameter selection.",
                    calibration_views=list(ms.WINDOWS),
                    score="Paired full count log probability on identical legacy 1 ms held-out counts, including the one observed double. Weighted spikes normalize log-score gains. Occupancy is P(Y>=1), multiple spikes P(Y>=2).",
                    count_convention="Replay the legacy floating-edge bin assignment exactly. Its single double bin contains timestamps at adjacent integer millisecond boundaries; the independent exact 30 kHz tick audit assigned them to separate bins. The retained tail scores the legacy outcome.",
                    scope="Exploratory follow-up on the existing folds. Forecast uses known stimulus and observed preceding spikes. This change adjusts count probabilities without changing predicted means or their timing.",
                    checks=dict(replay_all_1ms_baseline_fold_and_pooled_scores_exact=True,
                                probability_mass_and_mean_preserved=True, finite_tail_mass_for_observed_double=True,
                                matched_weights_bins_and_outcomes=True),
                    rows=dict(summary=len(summary), fold_metrics=len(fold_rows), calibration_fits=len(fit_rows), replay_checks=len(replay_rows)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
