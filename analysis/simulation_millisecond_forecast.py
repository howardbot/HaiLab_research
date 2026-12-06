"""Held-out 1 ms count forecasts against the saved native 5 ms M5 benchmark."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from paired_area_followup import load
import simulation_fine_forecast as fine
import simulation_spike_forecast as coarse
import simulation_state_forecast as state


OUT = coarse.ROOT / "results" / "simulation_network" / "millisecond_forecast"
BIN_S = .001
PRE_BINS, POST_BINS = 100, 500
GATE = 200
FACTOR = 5
EDGES = np.arange(-PRE_BINS, POST_BINS + 1) * BIN_S
# Preserve the exact stored floating-point boundaries of the 5 ms benchmark.
EDGES[::FACTOR] = fine.EDGES
LAGS = [(0, 10), (10, 30), (30, 100)]
SHORT_SELF_LAGS = [(0, 1), (1, 2)]
WINDOWS = {"0_to_500ms": slice(None), "200_to_500ms": slice(GATE, None),
           "first_ms_in_5ms": slice(0, None, FACTOR), "later_ms_in_5ms": np.arange(POST_BINS) % FACTOR != 0}
MODELS = ["M5_5ms_split", "M5_native_1ms", "M5_native_1ms_fast_self"]


def read_counts(names, data, counts5):
    arrays = []
    rows = data["source_rows"]
    for name in names:
        session = load(name)
        if session["sha256"] != data["sources"][name]:
            raise ValueError("MAT file changed during preparation")
        array = np.zeros((len(rows), PRE_BINS + POST_BINS, len(session["labels"])), dtype=np.int16)
        for index, row in enumerate(rows):
            onset = session["ev"][118][row]
            for unit, times in enumerate(session["spikes"][row]):
                bins = np.searchsorted(EDGES, times - onset, side="right") - 1
                valid = (bins >= 0) & (bins < array.shape[1])
                array[index, :, unit] = np.bincount(bins[valid], minlength=array.shape[1])
        arrays.append(array)
    counts = np.concatenate(arrays, axis=2)
    np.testing.assert_array_equal(counts.reshape(len(rows), -1, FACTOR, counts.shape[-1]).sum(2), counts5)
    return counts


def count_prefix(counts, area):
    dtype = np.int32 if np.issubdtype(counts.dtype, np.integer) else np.float64
    units = np.zeros((counts.shape[0], counts.shape[1] + 1, counts.shape[2]), dtype=dtype)
    np.cumsum(counts, axis=1, dtype=dtype, out=units[:, 1:])
    return units, [units[:, :, area == label].sum(axis=2, dtype=dtype) for label in [0, 1]]


def unit_histories(prefix, area, unit):
    """Compute one unit's causal design without retaining a four-dimensional array."""
    units, population = prefix
    label = area[unit]
    n_own = np.count_nonzero(area == label)
    n_other = len(area) - n_own
    starts = np.arange(PRE_BINS, PRE_BINS + POST_BINS)
    own_unit = units[:, :, unit]
    values = np.empty((len(units), POST_BINS, 11), dtype=float)
    for index, (left, right) in enumerate(LAGS):
        first, last = starts - right, starts - left
        own = own_unit[:, last] - own_unit[:, first]
        values[..., index] = own
        values[..., 3 + index] = (population[label][:, last] - population[label][:, first] - own) / (n_own - 1)
        values[..., 6 + index] = (population[1 - label][:, last] - population[1 - label][:, first]) / n_other
    for index, (left, right) in enumerate(SHORT_SELF_LAGS):
        values[..., 9 + index] = own_unit[:, starts - left] - own_unit[:, starts - right]
    return values


def offset_1ms(counts, conditions, weights):
    mean = np.einsum("r,rtu->tu", weights / weights.sum(), counts)
    mean = np.maximum(gaussian_filter1d(mean, sigma=.010 / BIN_S, axis=0, mode="nearest"),
                      coarse.RATE_FLOOR_HZ * BIN_S)
    totals = counts[:, PRE_BINS:].sum(axis=1)
    mean_trial = np.average(totals, axis=0, weights=weights)
    prior = coarse.PRIOR_TRIALS * np.maximum(mean_trial, coarse.RATE_FLOOR_HZ * .5)
    gains = []
    for condition in range(96):
        choose = conditions == condition
        if not choose.any():
            raise ValueError("A condition is missing from training")
        w = weights[choose]
        gains.append((w @ totals[choose] + prior) / (w.sum() * mean_trial + prior))
    return mean[None] * np.asarray(gains)[:, None]


def make_1ms_design(histories, states):
    design = np.empty((*histories.shape[:2], 14))
    design[..., :9] = histories[..., :9]
    design[..., 9:12] = states[:, None]
    design[:, :GATE, 11] = 0.
    design[..., 12:] = histories[..., 9:]
    return design


def check_boundaries():
    counts = np.zeros((2, PRE_BINS + POST_BINS, 4), dtype=np.int16)
    counts[0, PRE_BINS + 4, 0] = 1
    area = np.array([0, 0, 1, 1])
    prefix = count_prefix(counts, area)
    target = unit_histories(prefix, area, 0)
    peer = unit_histories(prefix, area, 1)
    other = unit_histories(prefix, area, 2)
    np.testing.assert_array_equal(target[1], 0.)
    np.testing.assert_array_equal(target[0, :5], 0.)
    np.testing.assert_array_equal(target[0, 5:8, 9:], [[1., 0.], [0., 1.], [0., 0.]])
    np.testing.assert_array_equal(peer[0, 5, 3:6], [1., 0., 0.])
    np.testing.assert_array_equal(other[0, 5, 6:9], [.5, 0., 0.])
    design = make_1ms_design(target, np.ones((2, 3)))
    np.testing.assert_array_equal(design[:, :GATE, 11], 0.)
    np.testing.assert_array_equal(design[:, GATE:, 11], 1.)


def saved_5ms_eta(short, expected, states, off, counts, conditions, weights, train, test, unit):
    """Replay the original 5 ms recipe, including its fixed ridge rescaling."""
    train_w = np.repeat(weights[train], fine.SCORE_BINS)
    residual = short[:, :, unit] - expected[conditions, :, unit]
    tr, te, _, _ = coarse.standardize_training(residual[train].reshape(-1, 9), residual[test].reshape(-1, 9), train_w)
    st, se, _, _ = coarse.standardize_training(states[train, unit], states[test, unit], weights[train])
    train_x = fine.native_features(tr.reshape(-1, fine.SCORE_BINS, 9), st)
    test_x = fine.native_features(te.reshape(-1, fine.SCORE_BINS, 9), se)
    scale = np.sqrt(coarse.BIN_S / fine.BIN_S)
    beta, _ = coarse.poisson_fit((scale * train_x).reshape(-1, 12), counts[train, :, unit].ravel(),
                                 np.log(off[conditions[train], :, unit]).ravel(), train_w)
    return np.log(off[conditions[test], :, unit]) + beta[0] + (scale * test_x) @ beta[1:]


def metrics(y, log_mean, weights):
    output = fine.fine_metrics(y, log_mean, weights)
    output["occupied_observed"] = float(output["calibration_observed"].sum())
    output["occupied_expected"] = float(output["calibration_predicted"].sum())
    return output


def evaluate(data, counts1, counts5, pre, prefix1, history5, fold):
    conditions, area, weights = [data[key] for key in ["condition", "area", "weights"]]
    test = np.isin(data["group"], coarse.FOLDS[fold])
    train = ~test
    np.testing.assert_array_equal([weights[train].sum(), weights[test].sum()], [576., 192.])
    offset5 = fine.fine_offset(counts5[train], conditions[train], weights[train])
    offset1 = offset_1ms(counts1[train], conditions[train], weights[train])
    expected5 = fine.fine_histories(offset5, area)
    expected1 = count_prefix(offset1, area)
    offset5 = offset5[:, fine.HISTORY_BINS:]
    offset1 = offset1[:, PRE_BINS:]
    y5 = counts5[:, fine.HISTORY_BINS:]
    y1 = counts1[:, PRE_BINS:]
    y10 = data["counts"][:, coarse.N_HISTORY:]
    state5 = state.state_features(y10, pre, conditions, area, train, weights,
                                  offset5.reshape(96, coarse.N_SCORE, 2, len(area)).sum(2))
    state1 = state.state_features(y10, pre, conditions, area, train, weights,
                                  offset1.reshape(96, coarse.N_SCORE, 10, len(area)).sum(2))
    shape = offset1.reshape(96, fine.SCORE_BINS, FACTOR, len(area))
    fractions = shape / shape.sum(axis=2, keepdims=True)
    train_weights = np.repeat(weights[train], POST_BINS)
    scores = {window: {model: [] for model in MODELS} for window in WINDOWS}
    replay = {window: [] for window in fine.WINDOWS}
    scale = np.sqrt(coarse.BIN_S / BIN_S)
    for unit in range(len(area)):
        log5 = saved_5ms_eta(history5, expected5, state5, offset5, y5, conditions, weights, train, test, unit)
        for window, select in fine.WINDOWS.items():
            actual = y5[test, :, unit][:, select]
            replay[window].append(fine.fine_metrics(actual.ravel(), log5[:, select].ravel(), np.repeat(weights[test], actual.shape[1])))
        proportion = fractions[conditions[test], :, :, unit]
        np.testing.assert_allclose((np.exp(log5)[..., None] * proportion).sum(2), np.exp(log5), rtol=1e-14, atol=1e-14)
        split = log5.repeat(FACTOR, axis=1) + np.log(proportion.reshape(-1, POST_BINS))
        history = unit_histories(prefix1, area, unit)
        expected = unit_histories(expected1, area, unit)
        history -= expected[conditions]
        train_short, test_short, _, _ = coarse.standardize_training(history[train].reshape(-1, 11),
                                                                    history[test].reshape(-1, 11), train_weights)
        del history
        train_state, test_state, _, _ = coarse.standardize_training(state1[train, unit], state1[test, unit], weights[train])
        train_x = make_1ms_design(train_short.reshape(-1, POST_BINS, 11), train_state)
        test_x = make_1ms_design(test_short.reshape(-1, POST_BINS, 11), test_state)
        del train_short, test_short
        train_x *= scale
        test_x *= scale
        train_log_offset = np.log(offset1[conditions[train], :, unit]).ravel()
        test_log_offset = np.log(offset1[conditions[test], :, unit])
        train_y = y1[train, :, unit].ravel()
        test_y = y1[test, :, unit]
        log_predictions = [split]
        beta = None
        for width in [12, 14]:
            initial = None if beta is None else np.pad(beta, (0, width + 1 - len(beta)))
            beta, _ = coarse.poisson_fit(train_x[..., :width].reshape(-1, width), train_y, train_log_offset,
                                         train_weights, initial=initial)
            log_predictions.append(test_log_offset + beta[0] + test_x[..., :width] @ beta[1:])
        for window, select in WINDOWS.items():
            actual = test_y[:, select]
            w = np.repeat(weights[test], actual.shape[1])
            for model, prediction in zip(MODELS, log_predictions):
                scores[window][model].append(metrics(actual.ravel(), prediction[:, select].ravel(), w))
    return scores, replay


def rows_for_models(context, models):
    baseline = previous = models[MODELS[0]]
    rows = []
    for model, values in models.items():
        common = ["observed_spikes", "weighted_bins", "observed_multispike_bins", "occupied_observed"]
        if any(values[key] != baseline[key] for key in common):
            raise AssertionError("Model comparisons must score the same counts and weights")
        row = coarse.summarize(values, baseline, previous)
        row["bits_per_spike_vs_split5"] = row.pop("bits_per_spike_vs_stimulus")
        n = values["weighted_bins"]
        row.update(occupied_fraction_observed=values["occupied_observed"] / n,
                   occupied_fraction_predicted=values["occupied_expected"] / n,
                   multispike_fraction_observed=values["observed_multispike_bins"] / n,
                   multispike_fraction_predicted=values["expected_multispike_bins"] / n)
        rows.append(dict(**context, model=model, **row))
        previous = values
    return rows


def check_replay(reference, actual, context):
    difference = abs(actual["log_likelihood_nats"] - float(reference["log_likelihood_nats"]))
    np.testing.assert_allclose(difference, 0., atol=1e-8, rtol=0.)
    for key in ["observed_spikes", "weighted_bins"]:
        if actual[key] != float(reference[key]):
            raise AssertionError(f"Original 5 ms {key} differs in replay")
    return dict(**context, abs_score_difference_nats=difference, observed_spikes=actual["observed_spikes"],
                weighted_bins=actual["weighted_bins"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    check_boundaries()
    source_files = [Path(coarse.__file__), Path(state.__file__), Path(fine.__file__), fine.OUT / "manifest.json",
                    fine.OUT / "fold_metrics.csv", fine.OUT / "summary.csv"]
    hashes = {str(path): coarse.sha256(path) for path in source_files}
    original = json.loads((fine.OUT / "manifest.json").read_text())
    if hashes[str(Path(fine.__file__))] != original["script_sha256"]:
        raise ValueError("The original 5 ms source differs from the saved run")
    for path in [Path(coarse.__file__), Path(state.__file__)]:
        if hashes[str(path)] != original["input_sha256"][str(path)]:
            raise ValueError("Forecast dependency differs from the original 5 ms run")
    with (fine.OUT / "fold_metrics.csv").open() as stream:
        old_folds = {(r["pair"], int(r["fold"]), r["window"]): r for r in csv.DictReader(stream)
                     if r["level"] == "pair" and r["model"] == "M5_native_5ms"}
    with (fine.OUT / "summary.csv").open() as stream:
        old_summary = {r["window"]: r for r in csv.DictReader(stream)
                       if r["level"] == "all" and r["model"] == "M5_native_5ms"}
    pooled, fold_rows, replay_rows = {}, [], []
    replay_totals = {window: [] for window in fine.WINDOWS}
    for names in coarse.PAIRS:
        pair = "/".join(names)
        data = coarse.paired_counts(names)
        if any(original["mat_sha256"][name] != digest for name, digest in data["sources"].items()):
            raise ValueError("MAT files differ from the original run")
        counts5, pre = fine.fine_recordings(names, data)
        counts1 = read_counts(names, data, counts5)
        prefix = count_prefix(counts1, data["area"])
        history = fine.fine_histories(counts5, data["area"])
        populations = [("pair", "", np.arange(len(data["area"])))]
        populations.extend(("area", name, np.flatnonzero(data["area"] == a)) for a, name in enumerate(names))
        for fold in range(len(coarse.FOLDS)):
            scores, replay = evaluate(data, counts1, counts5, pre, prefix, history, fold)
            for window, values in replay.items():
                actual = coarse.sum_metrics(values)
                replay_rows.append(check_replay(old_folds[pair, fold, window], actual, dict(pair=pair, fold=fold, window=window)))
                replay_totals[window].append(actual)
            for window, models in scores.items():
                for level, file, units in populations:
                    combined = state.aggregate_units(models, units)
                    pooled.setdefault((level, pair, file, window), []).append(combined)
                    fold_rows.extend(rows_for_models(dict(level=level, pair=pair, file=file, fold=fold, window=window), combined))
            primary = [row for row in fold_rows if row["pair"] == pair and row["fold"] == fold
                       and row["level"] == "pair" and row["window"] == "0_to_500ms"]
            print(json.dumps(dict(pair=pair, fold=fold, bits_per_spike_vs_split5=[r["bits_per_spike_vs_split5"] for r in primary])), flush=True)
    for window, rows in replay_totals.items():
        actual = coarse.sum_metrics(rows)
        replay_rows.append(check_replay(old_summary[window], actual, dict(pair="all", fold="", window=window)))
    for window in WINDOWS:
        pooled["all", "", "", window] = [row for (level, _, _, view), rows in pooled.items()
                                             if level == "pair" and view == window for row in rows]
    summary = []
    for (level, pair, file, window), rows in pooled.items():
        totals = {model: coarse.sum_metrics([row[model] for row in rows]) for model in MODELS}
        summary.extend(rows_for_models(dict(level=level, pair=pair, file=file, window=window), totals))
    for path in source_files:
        if hashes[str(path)] != coarse.sha256(path):
            raise RuntimeError("An input file changed during the run")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coarse.write_table(args.output_dir / "summary.csv", summary)
    coarse.write_table(args.output_dir / "fold_metrics.csv", fold_rows)
    coarse.write_table(args.output_dir / "replay_checks.csv", replay_rows)
    manifest = dict(script_sha256=coarse.sha256(__file__), input_sha256=hashes, mat_sha256=original["mat_sha256"],
                    folds_raw=original["folds_raw"], bin_width_s=BIN_S,
                    baseline="Original 5ms M5 replayed and split into five 1ms expected counts by training-only 1ms PSTH proportions",
                    native="Fixed M5 100ms physical history, two pre500ms terms and own early0–100ms gated at200ms; optional two fixed self lags covering [-2,-1) and [-1,0) ms",
                    fit="Training-only mean offset and standardization, Gaussian sigma10ms, eight prior trials, 0.25Hz floor, fixed ridge0.001 per1ms bin preserving penalty per second",
                    score="Full Poisson log mass on identical 1ms counts and inverse-cell multiplicity weights, including observed multi-spike bins; bits per spike use weighted observed spikes per view",
                    scope="Exploratory conditional forecasting given observed past spikes in the same trial and known stimulus. Finer refitting and history update frequency change together. All pairs came from one animal.",
                    checks=dict(replay_5ms_fold_and_pooled_max_abs_nats=max(r["abs_score_difference_nats"] for r in replay_rows),
                                exact_pooled_5ms_replay=all(r["abs_score_difference_nats"] == 0. for r in replay_rows if r["pair"] == "all"),
                                scores_use_identical_counts_and_weights=True, one_ms_counts_sum_to_five_ms_counts=True,
                                split_means_sum_to_five_ms_means=True, causal_lags_and_early_gate=True),
                    rows=dict(summary=len(summary), fold_metrics=len(fold_rows), replay_checks=len(replay_rows)))
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
