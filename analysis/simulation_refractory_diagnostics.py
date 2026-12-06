"""Describe frozen recovery-corrected rollouts; never fit or choose a model."""
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT, load
import simulation_autoregressive_rollout as ar
from simulation_rollout_distribution import count_diagnostics, temporal_covariance
from two_area_spiking import write_table

BASE = ROOT / "results/simulation_network"
OUT = BASE / "refractory_rollout"
TICK_EDGES = np.array([30, 60, 150, 300, 600])
TICK_LABELS = ("<1", "1–<2", "2–<5", "5–<10", "10–<20", "20+")
BIN_EDGES = np.array([2, 3, 5, 10, 20])
BIN_LABELS = ("1", "2", "3–4", "5–9", "10–19", "20+")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def intervals(values, weights, exact):
    """Only completed, same-unit intervals wholly within the score window."""
    edges = TICK_EDGES if exact else BIN_EDGES
    totals = np.zeros(len(edges) + 1)
    for trial, weight in zip(values, weights):
        for unit in range(trial.shape[1]):
            spikes = trial[:, unit]
            positions = spikes[spikes >= 0] if exact else np.flatnonzero(spikes)
            gaps = np.diff(positions)
            if np.any(gaps <= 0):
                raise AssertionError("Spike times must increase strictly within a unit")
            totals += weight * np.bincount(np.searchsorted(edges, gaps, side="right"),
                                          minlength=len(totals))
    return totals


def check_tick_grid(ticks, counts):
    np.testing.assert_array_equal(ticks >= 0, counts.astype(bool))
    bin_left = np.arange(200, 500)[None, :, None] * 30
    occupied = ticks >= 0
    phase = ticks - bin_left
    if np.any(phase[occupied] < 0) or np.any(phase[occupied] >= 30):
        raise AssertionError("A timestamp must lie in its occupied 1 ms bin")


def recorded_tick_grid(names, data, fold):
    test = np.isin(data["group"], ar.coarse.FOLDS[fold])
    trials = ar.real_future_ticks(names, data, test)
    grid = np.full((len(trials), 300, len(data["area"])), -1, dtype=np.int32)
    for r, units in enumerate(trials):
        for u, ticks in enumerate(units):
            positions = ticks // 30 - 200
            if len(np.unique(positions)) != len(positions):
                raise AssertionError("Expected at most one real event per 1 ms bin")
            grid[r, positions, u] = ticks
    return grid


def main():
    rows, interval_rows, hashes, pooled, mat_hashes = [], [], {}, {}, {}
    for names in PAIRS:
        pair = "/".join(names)
        data = ar.coarse.paired_counts(names)
        mat_hashes.update(data["sources"])
        area = np.r_[np.zeros(len(load(names[0])["labels"]), dtype=int),
                     np.ones(len(load(names[1])["labels"]), dtype=int)]
        pair_intervals = {(clock, model): np.zeros(6)
                          for clock in ("30kHz", "1ms_bins")
                          for model in ("recording", "latent_parent", "selected")}
        for fold in range(4):
            filename = f'{"_".join(names)}_fold{fold}_fit.npz'
            path, previous = OUT / filename, BASE / "latent_rollout" / filename
            for source in (path, previous):
                hashes[str(source.relative_to(ROOT))] = sha(source)
            with np.load(path) as fitted, np.load(previous) as parent:
                actual = fitted["actual_future_counts"]
                weights = fitted["weights"]
                condition, group = fitted["conditions"], fitted["groups"]
                np.testing.assert_array_equal(actual, parent["actual_future_counts"])
                for key in ("weights", "conditions", "groups", "train_rows", "test_rows"):
                    np.testing.assert_array_equal(fitted[key], parent[key])
                np.testing.assert_array_equal(fitted["parent_counts"], parent["selected_counts"])
                actual_ticks = fitted["actual_future_tick_grid"]
                np.testing.assert_array_equal(actual_ticks, recorded_tick_grid(names, data, fold))
                check_tick_grid(actual_ticks, actual)
                for clock, values in (("30kHz", actual_ticks), ("1ms_bins", actual)):
                    pair_intervals[clock, "recording"] += intervals(values, weights, clock == "30kHz")
                real_cov = temporal_covariance(actual, condition, group, weights, area)
                sd = np.sqrt(np.maximum(np.diag(real_cov), .01))
                for model, count_key, tick_key in (("latent_parent", "parent_counts", "parent_ticks"),
                                                    ("selected", "selected_counts", "selected_ticks")):
                    draws, ticks = fitted[count_key], fitted[tick_key]
                    if len(draws) != 4 or ticks.shape != draws.shape:
                        raise AssertionError("Expected four matched count/timestamp draws")
                    for draw, tick_draw in zip(draws, ticks):
                        check_tick_grid(tick_draw, draw)
                        for clock, values in (("30kHz", tick_draw), ("1ms_bins", draw)):
                            pair_intervals[clock, model] += intervals(values, weights / len(draws),
                                                                      clock == "30kHz")
                    covariance = np.mean([temporal_covariance(x, condition, group, weights, area)
                                          for x in draws], axis=0)
                    error = float(np.linalg.norm((covariance - real_cov) / np.outer(sd, sd)))
                    for a, name in enumerate(names):
                        rows.append(dict(pair=pair, fold=fold, model=model, file=name,
                                         temporal_covariance_error=error,
                                         **count_diagnostics(actual, draws, weights, area == a)))
        for (clock, model), totals in pair_intervals.items():
            pooled.setdefault((clock, model), np.zeros(6))
            pooled[clock, model] += totals
            labels = TICK_LABELS if clock == "30kHz" else BIN_LABELS
            interval_rows.extend(dict(pair=pair, clock=clock, model=model, interval_ms=label,
                                      weighted_intervals=float(value), fraction=float(value / totals.sum()))
                                 for label, value in zip(labels, totals))
    for (clock, model), totals in pooled.items():
        labels = TICK_LABELS if clock == "30kHz" else BIN_LABELS
        interval_rows.extend(dict(pair="all", clock=clock, model=model, interval_ms=label,
                                  weighted_intervals=float(value), fraction=float(value / totals.sum()))
                             for label, value in zip(labels, totals))
    write_table(OUT / "distribution_diagnostic.csv", rows)
    write_table(OUT / "interval_diagnostic.csv", interval_rows)
    cdf_rows = []
    for pair in [*("/".join(names) for names in PAIRS), "all"]:
        cdfs = {}
        for model in ("recording", "latent_parent", "selected"):
            values = {r["interval_ms"]: r["fraction"] for r in interval_rows
                      if r["pair"] == pair and r["clock"] == "30kHz" and r["model"] == model}
            cdfs[model] = np.cumsum([values[label] for label in TICK_LABELS[:-1]])
        for model, cdf in cdfs.items():
            cdf_rows.append(dict(pair=pair, model=model,
                                 mean_abs_cdf_error_pp=float(100 * np.mean(abs(cdf - cdfs["recording"]))),
                                 **{f"cdf_lt_{threshold}_ms": float(value)
                                    for threshold, value in zip((1, 2, 5, 10, 20), cdf)}))
    write_table(OUT / "interval_cdf_summary.csv", cdf_rows)
    manifest = dict(script_sha256=sha(__file__), input_sha256=hashes, mat_sha256=mat_hashes,
                    scope="Frozen-output posthoc diagnostics only. No fitting or candidate selection.",
                    interval_definition="Weighted, completed same-unit intervals wholly inside[200,500)ms. "
                    "30kHz uses timestamp gaps; <1ms means strictly<30ticks. 1ms_bins uses occupied-bin gaps. "
                    "Four generated draws averaged before pooling. These are distinct clocks/definitions.",
                    cdf_error="Mean absolute CDF error in percentage points at prespecified strict true-ISI "
                    "thresholds1,2,5,10,20ms. Descriptive pooled completed intervals, not an inferential test.",
                    other_diagnostics="Count-tail and12x12 temporal-covariance definitions match "
                    "simulation_rollout_distribution.py; area/fold mean summaries, duplicate weights retained.")
    manifest["input_sha256"][str(Path(__file__).with_name("simulation_rollout_distribution.py").relative_to(ROOT))] = sha(
        Path(__file__).with_name("simulation_rollout_distribution.py"))
    (OUT / "diagnostic_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
