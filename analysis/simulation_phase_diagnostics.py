"""Audit frozen conditional-phase rollouts on physical and binned clocks."""
import json
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT
from simulation_refractory_diagnostics import (BIN_LABELS, TICK_LABELS, check_tick_grid,
                                             intervals, recorded_tick_grid, sha)
from simulation_rollout_distribution import count_diagnostics, temporal_covariance
from two_area_spiking import write_table
import simulation_autoregressive_rollout as ar

BASE = ROOT / "results/simulation_network"
OUT = BASE / "phase_rollout"
MODELS = ("recording", "recovery_parent", "selected")


def phase_counts(ticks, weights):
    occupied = ticks >= 0
    return np.bincount(ticks[occupied] % 30,
                       weights=np.broadcast_to(weights[:, None, None], ticks.shape)[occupied],
                       minlength=30)


def check_generated_ages(ticks, ages):
    last = np.maximum.accumulate(ticks, axis=1)
    previous = np.concatenate([np.full_like(last[:, :1], -1), last[:, :-1]], axis=1)
    expected = np.minimum(np.arange(200, 500)[None, :, None] * 30 - previous, ar.clock.MAX_AGE)
    supported = previous >= 0
    np.testing.assert_array_equal(ages[supported], expected[supported])


def main():
    rows, interval_rows, phase_rows, hashes, pooled, mat_hashes = [], [], [], {}, {}, {}
    phase_pooled = {model: np.zeros(30) for model in MODELS}
    for names in PAIRS:
        pair = "/".join(names)
        data = ar.coarse.paired_counts(names)
        mat_hashes.update(data["sources"])
        area = data["area"]
        pair_intervals = {(clock, model): np.zeros(6)
                          for clock in ("30kHz", "1ms_bins") for model in MODELS}
        pair_phases = {model: np.zeros(30) for model in MODELS}
        for fold in range(4):
            filename = f'{"_".join(names)}_fold{fold}_fit.npz'
            path, previous = OUT / filename, BASE / "refractory_rollout" / filename
            for source in (path, previous):
                hashes[str(source.relative_to(ROOT))] = sha(source)
            with np.load(path) as fitted, np.load(previous) as parent:
                actual, weights = fitted["actual_future_counts"], fitted["weights"]
                condition, group = fitted["conditions"], fitted["groups"]
                for key in ("actual_future_counts", "weights", "conditions", "groups", "train_rows", "test_rows"):
                    np.testing.assert_array_equal(fitted[key], parent[key])
                np.testing.assert_array_equal(fitted["parent_counts"], parent["selected_counts"])
                np.testing.assert_array_equal(fitted["parent_ticks"], parent["selected_ticks"])
                actual_ticks = fitted["actual_future_tick_grid"]
                np.testing.assert_array_equal(actual_ticks, recorded_tick_grid(names, data, fold))
                check_tick_grid(actual_ticks, actual)
                check_generated_ages(actual_ticks, fitted["actual_ages"])
                pair_phases["recording"] += phase_counts(actual_ticks, weights)
                for clock, values in (("30kHz", actual_ticks), ("1ms_bins", actual)):
                    pair_intervals[clock, "recording"] += intervals(values, weights, clock == "30kHz")
                real_cov = temporal_covariance(actual, condition, group, weights, area)
                sd = np.sqrt(np.maximum(np.diag(real_cov), .01))
                for model, count_key, tick_key in (("recovery_parent", "parent_counts", "parent_ticks"),
                                                    ("selected", "selected_counts", "selected_ticks")):
                    draws, ticks = fitted[count_key], fitted[tick_key]
                    if len(draws) != 4 or ticks.shape != draws.shape:
                        raise AssertionError("Expected four matched count/timestamp draws")
                    ages = fitted["parent_ages" if model == "recovery_parent" else "selected_ages"]
                    for draw, tick_draw, age_draw in zip(draws, ticks, ages):
                        check_tick_grid(tick_draw, draw)
                        check_generated_ages(tick_draw, age_draw)
                        pair_phases[model] += phase_counts(tick_draw, weights / len(draws))
                        for clock, values in (("30kHz", tick_draw), ("1ms_bins", draw)):
                            pair_intervals[clock, model] += intervals(values, weights / len(draws), clock == "30kHz")
                    covariance = np.mean([temporal_covariance(x, condition, group, weights, area) for x in draws], axis=0)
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
        for model, totals in pair_phases.items():
            phase_pooled[model] += totals
            phase_rows.extend(dict(pair=pair, model=model, phase_tick=j, weighted_spikes=float(value),
                                   fraction=float(value / totals.sum())) for j, value in enumerate(totals))
    for (clock, model), totals in pooled.items():
        labels = TICK_LABELS if clock == "30kHz" else BIN_LABELS
        interval_rows.extend(dict(pair="all", clock=clock, model=model, interval_ms=label,
                                  weighted_intervals=float(value), fraction=float(value / totals.sum()))
                             for label, value in zip(labels, totals))
    for model, totals in phase_pooled.items():
        phase_rows.extend(dict(pair="all", model=model, phase_tick=j, weighted_spikes=float(value),
                               fraction=float(value / totals.sum())) for j, value in enumerate(totals))
    cdf_rows = []
    for pair in [*("/".join(names) for names in PAIRS), "all"]:
        cdfs = {}
        for model in MODELS:
            values = {r["interval_ms"]: r["fraction"] for r in interval_rows
                      if r["pair"] == pair and r["clock"] == "30kHz" and r["model"] == model}
            cdfs[model] = np.cumsum([values[label] for label in TICK_LABELS[:-1]])
        for model, cdf in cdfs.items():
            cdf_rows.append(dict(pair=pair, model=model,
                                 mean_abs_cdf_error_pp=float(100 * np.mean(abs(cdf - cdfs["recording"]))),
                                 **{f"cdf_lt_{threshold}_ms": float(value)
                                    for threshold, value in zip((1, 2, 5, 10, 20), cdf)}))
    for name, table in (("distribution_diagnostic", rows), ("interval_diagnostic", interval_rows),
                        ("interval_cdf_summary", cdf_rows), ("phase_diagnostic", phase_rows)):
        write_table(OUT / f"{name}.csv", table)
    phase_summary = []
    for pair in [*("/".join(names) for names in PAIRS), "all"]:
        distributions = {model: np.array([r["fraction"] for r in phase_rows
                                          if r["pair"] == pair and r["model"] == model]) for model in MODELS}
        for model, values in distributions.items():
            phase_summary.append(dict(pair=pair, model=model,
                total_variation_vs_recording=float(.5 * np.sum(abs(values - distributions["recording"]))),
                total_variation_vs_uniform=float(.5 * np.sum(abs(values - 1 / 30))),
                maximum_phase_fraction=float(values.max())))
    write_table(OUT / "phase_distribution_summary.csv", phase_summary)
    for name in ("simulation_refractory_diagnostics.py", "simulation_rollout_distribution.py"):
        path = Path(__file__).with_name(name)
        hashes[str(path.relative_to(ROOT))] = sha(path)
    manifest = dict(script_sha256=sha(__file__), input_sha256=hashes, mat_sha256=mat_hashes,
                    scope="Frozen-output descriptive diagnostics; no fitting or model selection.",
                    intervals="Completed same-unit intervals wholly inside[200,500)ms. Physical30kHz gaps and "
                    "occupied1ms-bin gaps are separate definitions. Four draws averaged before spike-weighted pooling.",
                    cdf="Mean absolute CDF error in percentage points at strict physical thresholds1,2,5,10,20ms.",
                    phase="Weighted physical event tick modulo30 pooled by model. Report this to expose potential phase pileup.",
                    counts="Weighted tails and zero fractions, area/fold means.12x12 temporal covariance matches prior diagnostics.")
    (OUT / "diagnostic_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
