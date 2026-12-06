"""Compare coarse and exact previous-spike ages on the same 30 kHz clock."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from paired_area_followup import load
import simulation_millisecond_calibration as calibration
import simulation_millisecond_forecast as ms
import simulation_spike_forecast as coarse
import simulation_state_forecast as state


OUT = coarse.ROOT / "results" / "simulation_network" / "exact_clock_forecast"
TICK_HZ = 30000
TICKS_PER_BIN = 30
AGE_KNOTS_MS = np.array([2., 4., 8., 20.])
MAX_AGE = int(TICKS_PER_BIN * AGE_KNOTS_MS[-1])
AGE_RIDGE = .001
MODELS = ["exact_grid_fast_self_mixture", "coarse_age_bernoulli", "exact_age_bernoulli"]
WINDOWS = {"0_to_500ms": slice(None), "200_to_500ms": slice(200, None)}
TICK_EDGES = np.arange(-ms.PRE_BINS, ms.POST_BINS + 1) * TICKS_PER_BIN


def grid_for_unit(ticks):
    boundaries = np.searchsorted(ticks, TICK_EDGES, side="left")
    counts = np.diff(boundaries)
    latest = boundaries[ms.PRE_BINS:-1] - 1
    seen = latest >= 0
    ages = np.full(ms.POST_BINS, MAX_AGE, dtype=np.int16)
    elapsed = TICK_EDGES[ms.PRE_BINS:-1][seen] - ticks[latest[seen]]
    if np.any(elapsed <= 0):
        raise AssertionError("The age state may use only strictly preceding spikes")
    ages[seen] = np.minimum(elapsed, MAX_AGE)
    prestimulus = boundaries[ms.PRE_BINS] - np.searchsorted(ticks, -500 * TICKS_PER_BIN, side="left")
    return counts, ages, prestimulus


def exact_recordings(names, data):
    count_arrays, age_arrays, prestimulus_arrays = [], [], []
    rows = data["source_rows"]
    max_tick_error = 0.
    for name in names:
        session = load(name)
        if session["sha256"] != data["sources"][name]:
            raise ValueError("MAT file changed during preparation")
        onsets = session["ev"][118][rows]
        if not (np.all(onsets - .5 >= session["ev"][111][rows] - 1e-9)
                and np.all(onsets + .5 <= session["ev"][112][rows] + 1e-9)):
            raise ValueError("The score or prestimulus window is incomplete")
        units = len(session["labels"])
        counts = np.empty((len(rows), ms.PRE_BINS + ms.POST_BINS, units), dtype=np.int16)
        ages = np.empty((len(rows), ms.POST_BINS, units), dtype=np.int16)
        prestimulus = np.empty((len(rows), units))
        for index, row in enumerate(rows):
            for unit, spikes in enumerate(session["spikes"][row]):
                relative = (spikes - onsets[index]) * TICK_HZ
                rounded = np.rint(relative)
                max_tick_error = max(max_tick_error, np.max(abs(relative - rounded), initial=0.))
                ticks = np.sort(rounded.astype(np.int64))
                counts[index, :, unit], ages[index, :, unit], prestimulus[index, unit] = grid_for_unit(ticks)
        if max_tick_error > 1e-4 or np.max(counts[:, ms.PRE_BINS:]) > 1:
            raise ValueError("Expected 30 kHz timestamps and binary scored outcomes")
        count_arrays.append(counts)
        age_arrays.append(ages)
        prestimulus_arrays.append(prestimulus)
    return (np.concatenate(count_arrays, axis=2), np.concatenate(age_arrays, axis=2),
            np.column_stack(prestimulus_arrays), float(max_tick_error))


def age_ramps(ticks, exact):
    age = ticks.astype(float) / TICKS_PER_BIN
    if not exact:
        age = np.ceil(age)
    return np.maximum(0., 1. - age[..., None] / AGE_KNOTS_MS)


def check_clock():
    counts, ages, pre = grid_for_unit(np.array([-15000, -1, 0, 30, 89, 15000]))
    np.testing.assert_array_equal(counts[ms.PRE_BINS:ms.PRE_BINS + 5], [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(ages[:5], [1, 30, 30, 1, 31])
    assert pre == 2
    assert np.sum(counts[ms.PRE_BINS:]) == 3
    np.testing.assert_array_equal(grid_for_unit(np.array([], dtype=np.int64))[1], MAX_AGE)
    np.testing.assert_allclose(age_ramps(np.array([1]), exact=False), age_ramps(np.array([30]), exact=True))
    assert np.any(age_ramps(np.array([1]), exact=True) != age_ramps(np.array([1]), exact=False))


def bernoulli_fit(x, y, offset, weights):
    design = np.column_stack([np.ones(len(y)), x])
    w = weights / weights.sum()
    penalty = np.r_[0., np.full(x.shape[1], AGE_RIDGE)]
    beta = np.zeros(design.shape[1])

    def objective(candidate, eta):
        return float(w @ (np.logaddexp(0., eta) - y * eta) + .5 * (penalty * candidate) @ candidate)

    for _ in range(30):
        eta = offset + design @ beta
        p = expit(eta)
        gradient = design.T @ (w * (p - y)) + penalty * beta
        if np.max(abs(gradient)) < 1e-8:
            return beta
        hessian = design.T @ ((w * p * (1. - p))[:, None] * design) + np.diag(penalty)
        direction = -np.linalg.solve(hessian, gradient)
        before = objective(beta, eta)
        shift = design @ direction
        descent = gradient @ direction
        for power in range(24):
            step = 2. ** (-power)
            candidate = beta + step * direction
            if objective(candidate, eta + step * shift) <= before + 1e-4 * step * descent:
                beta = candidate
                break
        else:
            raise RuntimeError("Bernoulli fit failed its descent check")
    raise RuntimeError("Bernoulli fit failed to converge")


def calibrated_logit(log_mean, rho):
    mean = np.exp(log_mean)
    p = (1. - rho) * np.minimum(mean, 1.) + rho * (-np.expm1(-mean))
    return logit(np.clip(p, 1e-12, 1. - 1e-12))


def age_prediction(ages, train, test, exact, y_train, train_logit, test_logit, train_weights):
    train_age = age_ramps(ages[train], exact).reshape(-1, len(AGE_KNOTS_MS))
    test_age = age_ramps(ages[test], exact)
    mean = np.average(train_age, axis=0, weights=train_weights)
    variance = np.average((train_age - mean) ** 2, axis=0, weights=train_weights)
    sd = np.where(variance > 1e-20, np.sqrt(variance), 1.)
    train_age /= sd
    test_age /= sd
    beta = bernoulli_fit(train_age, y_train, train_logit, train_weights)
    return test_logit + beta[0] + test_age @ beta[1:]


def occupancy_metrics(y, log_odds, weights):
    p = expit(log_odds)
    ll = y * log_odds - np.logaddexp(0., log_odds)
    indices = np.searchsorted(coarse.CALIBRATION_EDGES, p, side="right") - 1
    length = len(coarse.CALIBRATION_EDGES) - 1
    return dict(log_likelihood_nats=float(weights @ ll), observed_spikes=float(weights @ y),
                expected_spikes=float(weights @ p), weighted_bins=float(weights.sum()),
                binary_brier_sum=float(weights @ ((y - p) ** 2)),
                calibration_bins=np.bincount(indices, weights=weights, minlength=length),
                calibration_observed=np.bincount(indices, weights=weights * y, minlength=length),
                calibration_predicted=np.bincount(indices, weights=weights * p, minlength=length))


def fold_predictions(data, counts, ages, pre, prefix, fold):
    area, conditions, weights = [data[key] for key in ["area", "condition", "weights"]]
    test = np.isin(data["group"], coarse.FOLDS[fold])
    train = ~test
    np.testing.assert_array_equal([weights[train].sum(), weights[test].sum()], [576., 192.])
    offset = ms.offset_1ms(counts[train], conditions[train], weights[train])
    expected = ms.count_prefix(offset, area)
    offset = offset[:, ms.PRE_BINS:]
    y = counts[:, ms.PRE_BINS:]
    y10 = y.reshape(len(y), coarse.N_SCORE, 10, len(area)).sum(2)
    states = state.state_features(y10, pre, conditions, area, train, weights,
                                  offset.reshape(96, coarse.N_SCORE, 10, len(area)).sum(2))
    train_weights = np.repeat(weights[train], ms.POST_BINS)
    scale = np.sqrt(coarse.BIN_S / ms.BIN_S)
    scores = {window: {model: [None] * len(area) for model in MODELS} for window in WINDOWS}
    tail_fits = []
    for population in [0, 1]:
        units = np.flatnonzero(area == population)
        log_means_train = np.empty((len(units), len(train_weights)))
        likelihood_poisson = np.empty_like(log_means_train)
        likelihood_adjacent = np.empty_like(log_means_train)
        log_means_test = []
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
            warm, _ = coarse.poisson_fit(train_x[..., :12].reshape(-1, 12), train_y, train_log_offset, train_weights)
            beta, _ = coarse.poisson_fit(train_x.reshape(-1, 14), train_y, train_log_offset,
                                         train_weights, initial=np.pad(warm, (0, 2)))
            log_mean = train_log_offset + beta[0] + train_x.reshape(-1, 14) @ beta[1:]
            log_means_train[local] = log_mean
            log_poisson, adjacent = calibration.component_log_mass(train_y, np.exp(log_mean), log_mean)
            likelihood_poisson[local] = np.exp(log_poisson)
            likelihood_adjacent[local] = adjacent
            log_means_test.append(test_log_offset + beta[0] + test_x @ beta[1:])
        rho = calibration.fit_tail_weight(likelihood_poisson, likelihood_adjacent, train_weights)
        del likelihood_poisson, likelihood_adjacent, train_x, test_x
        tail_fits.append(dict(population=population, poisson_mixture_weight=rho))
        for local, unit in enumerate(units):
            train_logit = calibrated_logit(log_means_train[local], rho)
            test_logit = calibrated_logit(log_means_test[local], rho)
            train_y = y[train, :, unit].ravel()
            prediction = [test_logit]
            for exact in [False, True]:
                prediction.append(age_prediction(ages[:, :, unit], train, test, exact, train_y,
                                                 train_logit, test_logit, train_weights))
            for window, select in WINDOWS.items():
                actual = y[test, :, unit][:, select]
                w = np.repeat(weights[test], actual.shape[1])
                for model, eta in zip(MODELS, prediction):
                    scores[window][model][unit] = occupancy_metrics(actual.ravel(), eta[:, select].ravel(), w)
    return scores, tail_fits


def result_rows(context, values):
    base = previous = values[MODELS[0]]
    rows = []
    for model, metric in values.items():
        if any(metric[key] != base[key] for key in ["weighted_bins", "observed_spikes"]):
            raise AssertionError("Models must use identical exact-grid outcomes and weights")
        row = coarse.summarize(metric, base, previous)
        row["bits_per_spike_vs_exact_grid_mixture"] = row.pop("bits_per_spike_vs_stimulus")
        row.update(occupied_fraction_observed=metric["observed_spikes"] / metric["weighted_bins"],
                   occupied_fraction_predicted=metric["expected_spikes"] / metric["weighted_bins"])
        rows.append(dict(**context, model=model, **row))
        previous = metric
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    check_clock()
    ms.check_boundaries()
    calibration.check_distribution()
    source_files = [Path(module.__file__) for module in [coarse, ms, calibration, state]]
    hashes = {str(path): coarse.sha256(path) for path in source_files}
    pooled, folds, tails = {}, [], []
    max_tick_error, sources = 0., {}
    for names in coarse.PAIRS:
        pair = "/".join(names)
        data = coarse.paired_counts(names)
        counts, ages, pre, tick_error = exact_recordings(names, data)
        max_tick_error = max(max_tick_error, tick_error)
        sources.update(data["sources"])
        prefix = ms.count_prefix(counts, data["area"])
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations.extend(("area", name, np.flatnonzero(data["area"] == a)) for a, name in enumerate(names))
        for fold in range(len(coarse.FOLDS)):
            scores, fits = fold_predictions(data, counts, ages, pre, prefix, fold)
            tails.extend(dict(pair=pair, file=names[fit["population"]], fold=fold, **fit) for fit in fits)
            for window, models in scores.items():
                for level, file, units in populations:
                    totals = state.aggregate_units(models, units)
                    pooled.setdefault((level, pair, file, window), []).append(totals)
                    folds.extend(result_rows(dict(level=level, pair=pair, file=file, fold=fold, window=window), totals))
            print(json.dumps(dict(pair=pair, fold=fold, exact_vs_coarse_bits_per_spike=next(
                row["bits_per_spike_vs_previous"] for row in reversed(folds) if row["level"] == "pair"
                and row["window"] == "0_to_500ms" and row["model"] == MODELS[-1]))), flush=True)
    for window in WINDOWS:
        pooled["all", "", "", window] = [metric for (level, _, _, view), rows in pooled.items()
                                             if level == "pair" and view == window for metric in rows]
    summary = []
    for (level, pair, file, window), rows in pooled.items():
        totals = {model: coarse.sum_metrics([row[model] for row in rows]) for model in MODELS}
        summary.extend(result_rows(dict(level=level, pair=pair, file=file, window=window), totals))
    for path in source_files:
        if hashes[str(path)] != coarse.sha256(path):
            raise RuntimeError("An input script changed during the run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coarse.write_table(args.output_dir / "summary.csv", summary)
    coarse.write_table(args.output_dir / "fold_metrics.csv", folds)
    coarse.write_table(args.output_dir / "tail_fits.csv", tails)
    manifest = dict(script_sha256=coarse.sha256(__file__), dependency_sha256=hashes, mat_sha256=sources,
                    tick_hz=TICK_HZ, ticks_per_bin=TICKS_PER_BIN, maximum_clock_residual_ticks=max_tick_error,
                    folds_raw=[[2201 + g for g in fold] for fold in coarse.FOLDS], windows_s=[[0., .5], [.2, .5]],
                    baseline="Refit the fast-self Poisson means and per-area calibrated mixture using only exact-grid training outcomes, then evaluate the mixture's occupancy probability",
                    alternatives="Unpenalized intercept and four identical age ramps added to the fitted mixture log odds. Coarse age rounds actual elapsed time up to its occupied prior bin age. Exact age uses 30kHz ticks. Both use only prior spikes in the same trial.",
                    age_ramp_knots_ms=AGE_KNOTS_MS.tolist(), age_ridge=AGE_RIDGE,
                    age_scaling="Divide by weighted training SD without centering. Age at least20ms and no previous spike both have zero raw ramp values.",
                    score="Bernoulli log mass for occupancy in the same binary exact 1ms bins, evaluated on inverse cell-multiplicity weights. Scores do not compare legacy floating-bin outcomes.",
                    scope="Exploratory within-recording conditional forecast, supplied observed preceding spikes and stimulus. Age associations characterize recorded timestamps, including possible sorting or acquisition effects.",
                    checks=dict(tick_grid_verified=True, scored_bins_binary=True, strict_prior_spike_and_half_open_boundaries=True,
                                identical_outcomes_weights_and_age_basis_size=True),
                    rows=dict(summary=len(summary), fold_metrics=len(folds), tail_fits=len(tails)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
