"""Audit frozen future count tails and temporal population covariance."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT, load
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals
from two_area_spiking import write_table

BASE = ROOT / "results/simulation_network"


def temporal_covariance(counts, condition, group, weights, area):
    segments = counts.reshape(len(counts), 6, 50, len(area)).sum(axis=2)
    cells, cc, gg, ww = collapse_group_condition_cells(segments.reshape(len(counts), -1), condition, group, weights)
    residual = condition_group_residuals(cells, cc, gg, ww).reshape(len(cells), 6, len(area))
    population = np.stack([residual[:, :, area == a].mean(axis=2) for a in (0, 1)], axis=2).reshape(len(cells), 12)
    dof = (len(np.unique(cc)) - 1) * (len(np.unique(gg)) - 1)
    return population.T @ population / dof


def weighted_quantile(values, weights, probability):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, probability * cumulative[-1], side="left")]])


def count_diagnostics(actual, draws, weights, units):
    real = actual.sum(axis=1)[:, units]
    generated = np.asarray([x.sum(axis=1)[:, units] for x in draws])
    weights = weights / weights.sum()
    actual_zero = weights @ (real == 0)
    predicted_zero = np.mean(np.einsum("r,bru->bu", weights, generated == 0), axis=0)
    thresholds = np.array([weighted_quantile(real[:, u], weights, .95) for u in range(real.shape[1])])
    actual_tail = weights @ (real > thresholds)
    predicted_tail = np.mean(np.einsum("r,bru->bu", weights, generated > thresholds), axis=0)
    quantile = np.array([weighted_quantile(generated[:, :, u].reshape(-1), np.tile(weights, len(draws)) / len(draws), .95)
                         for u in range(real.shape[1])])
    return dict(recorded_zero_fraction=float(actual_zero.mean()), simulated_zero_fraction=float(predicted_zero.mean()),
                zero_fraction_unit_mae=float(np.mean(abs(predicted_zero - actual_zero))),
                recorded_95th_quantile_mean=float(thresholds.mean()), simulated_95th_quantile_mean=float(quantile.mean()),
                recorded_tail_above_95th=float(actual_tail.mean()), simulated_tail_above_95th=float(predicted_tail.mean()),
                tail_fraction_unit_mae=float(np.mean(abs(predicted_tail - actual_tail))))


def adjacent_fraction(counts, weights, units):
    adjacent = total = 0.
    for trial, weight in zip(counts, weights):
        for unit in np.flatnonzero(units):
            gaps = np.diff(np.flatnonzero(trial[:, unit]))
            adjacent += weight * np.count_nonzero(gaps == 1)
            total += weight * len(gaps)
    return np.array([adjacent, total])


def main():
    out = BASE / "latent_rollout"
    rows, matrices, input_hashes = [], [], {}
    for names in PAIRS:
        pair = "/".join(names)
        area = np.r_[np.zeros(len(load(names[0])["labels"]), dtype=int),
                     np.ones(len(load(names[1])["labels"]), dtype=int)]
        for fold in range(4):
            filename = f'{"_".join(names)}_fold{fold}_fit.npz'
            path, parent = out / filename, BASE / "stable_rollout" / filename
            for source in (path, parent):
                input_hashes[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
            with np.load(path) as fitted, np.load(parent) as baseline:
                actual = fitted["actual_future_counts"]
                np.testing.assert_array_equal(actual, baseline["actual_future_counts"])
                weights, condition, group = fitted["weights"], fitted["conditions"], fitted["groups"]
                draws_by_model = dict(parent=baseline["selected_counts"], selected=fitted["selected_counts"])
                real_cov = temporal_covariance(actual, condition, group, weights, area)
                sd = np.sqrt(np.maximum(np.diag(real_cov), .01))
                for method, draws in draws_by_model.items():
                    covariance = np.mean([temporal_covariance(x, condition, group, weights, area) for x in draws], axis=0)
                    error = (covariance - real_cov) / np.outer(sd, sd)
                    for area_index, name in enumerate(names):
                        units = area == area_index
                        values = count_diagnostics(actual, draws, weights, units)
                        real_intervals = adjacent_fraction(actual, weights, units)
                        generated_intervals = np.sum([adjacent_fraction(x, weights / len(draws), units)
                                                      for x in draws], axis=0)
                        values["recorded_adjacent_interval_fraction"] = float(real_intervals[0] / real_intervals[1])
                        values["simulated_adjacent_interval_fraction"] = float(generated_intervals[0] / generated_intervals[1])
                        values["recorded_adjacent_intervals"] = float(real_intervals[0])
                        values["recorded_completed_intervals"] = float(real_intervals[1])
                        values["simulated_adjacent_intervals"] = float(generated_intervals[0])
                        values["simulated_completed_intervals"] = float(generated_intervals[1])
                        rows.append(dict(pair=pair, fold=fold, model=method, file=name,
                                         temporal_covariance_error=float(np.linalg.norm(error)), **values))
                    for i, j in zip(*np.triu_indices(12)):
                        matrices.append(dict(pair=pair, fold=fold, model=method,
                            segment_1=int(i//2), area_1=int(i%2), segment_2=int(j//2), area_2=int(j%2),
                            recorded=float(real_cov[i,j]), simulated=float(covariance[i,j])))
    write_table(out / "distribution_diagnostic.csv", rows)
    write_table(out / "temporal_covariance_entries.csv", matrices)
    manifest = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), input_sha256=input_hashes,
        scope="Frozen-output diagnostic only. No fit or candidate choice uses this output.",
        count_tails="Each unit's heldout weighted95th quantile defines a descriptive strictly-greater tail in the same heldout population.",
        temporal_covariance="Six50ms segments from200–500ms, two area means per segment. Same condition+group residualization and degrees of freedom.",
        intervals="Weighted completed same-unit intervals wholly inside200–500ms. Adjacent means consecutive occupied1ms bins. Simulated totals average four draws; pooled fractions use summed numerators/denominators, not an average of area fractions.",
        variance_normalizer="Recorded segment population variance floored at0.01 spikes^2 for descriptive normalized matrix error.")
    (out / "distribution_diagnostic_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()
