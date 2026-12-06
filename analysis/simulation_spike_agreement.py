"""Compare independent V7 spikes with stimulus-matched repeats of held-out recordings."""

import csv
import json
from collections import defaultdict

import numpy as np

from paired_area_followup import PAIRS, ROOT, load
from simulation_gain_persistence import persistence_profile
from simulation_joint_fit import (
    POST, balanced_design, empirical_data, generated_spikes, nested_splits,
    response_provider, sha256, simulated_arrays, write_table,
)
from simulation_phase_gain import statistics
from simulation_unit_gain import trial_model
from two_area_spiking import Parameters
from two_area_spiking_phase import simulate

BASE = ROOT / "results/simulation_network"
OUT = BASE / "spike_agreement"
TOLERANCES_MS = (1, 2, 5, 10)


def event_matches(left, right, tolerance_s):
    """Maximum one-to-one matching for sorted times and a fixed symmetric tolerance."""
    i = j = matches = 0
    while i < len(left) and j < len(right):
        delta = left[i] - right[j]
        if delta < -tolerance_s:
            i += 1
        elif delta > tolerance_s:
            j += 1
        else:
            matches += 1
            i += 1
            j += 1
    return matches


def crop(trials):
    return [[spikes[(spikes >= 0.) & (spikes < .5)] for spikes in trial] for trial in trials]


def compare(trial_pairs, area):
    """Weighted numbers of left/right spikes, count ceiling and matched events."""
    scores = np.zeros((2, 3 + len(TOLERANCES_MS)))
    tolerances = np.array(TOLERANCES_MS) / 1000 + 1e-12
    for left, right, weight in trial_pairs:
        for a, x, y in zip(area, left, right):
            scores[a, :3] += weight * np.array([len(x), len(y), min(len(x), len(y))])
            if len(x) and len(y):
                scores[a, 3:] += weight * np.array([event_matches(x, y, value) for value in tolerances])
    return scores


def score_rows(context, scores):
    left, right, count_limit = scores[:3]
    return [dict(context, tolerance_ms=t, matched_spikes=matched, left_spikes=left, right_spikes=right,
                 event_f1=2 * matched / (left + right),
                 left_match_fraction=matched / left, right_match_fraction=matched / right,
                 count_ceiling=2 * count_limit / (left + right), timing_efficiency=matched / count_limit)
            for t, matched in zip(TOLERANCES_MS, scores[3:])]


def run_pair(index, names, manifest, saved):
    pair, tag = "/".join(names), "_".join(names)
    sessions = [load(name) for name in names]
    for session in sessions:
        assert manifest["source_sha256"][session["name"]] == session["sha256"]
    data = empirical_data(sessions)
    real = crop(data["spikes"])
    weights = data["weights"]
    cells = {(group, condition): np.flatnonzero((data["groups"] == group) & (data["cond"] == condition))
             for group in range(8) for condition in range(96)}

    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        paths = [BASE / directory / filename for directory in ("joint_fit", "unit_gain", "phase_gain")]
        for key, path in zip(("v3", "v4", "v6"), paths):
            assert sha256(path) == manifest["input_fits_sha256"][filename][key]
        test = nested_splits(data["groups"], fold)["outer_test"]
        groups = np.unique(data["groups"][test])
        group_a, group_b = groups
        condition, group = balanced_design(groups)
        with np.load(paths[0]) as v3, np.load(paths[1]) as v4, np.load(paths[2]) as v6:
            np.testing.assert_array_equal(v6["test_rows"], np.flatnonzero(test))
            params = Parameters(**json.loads(v3["parameters_json"].item()))
            candidate = {key: v3[key].item() for key in ("candidate", "gain_log_sd", "cross_scale")}
            network = {key: v3[key] for key in ("weights", "area", "labels")}
            area = network["area"]
            network["stimulus_latency_s"] = np.zeros(len(area))
            fitted = {key: v4[key] for key in ("baseline", "gain", "offsets")}
            eta, sd = v4["eta"], v4["unit_gain_log_sd"]
            baseline, phase = v6["baseline_covariance"], v6["phase_covariance"]
        repeat = compare(((real[i], real[j], weights[i] * weights[j])
                          for c in range(96) for i in cells[group_a, c] for j in cells[group_b, c]), area)
        np.testing.assert_allclose(repeat[:, :2].sum(), np.einsum(
            "r,ru->", weights[test], data["counts"][test][:, :, POST].sum(axis=2)), atol=1e-9)
        combined = np.zeros_like(repeat)
        fold_seed = params.seed + 10000 * index + 100 * fold
        for realization in (0, 1):
            original = saved[pair, fold, realization]
            gain_seed = fold_seed + 730000 + realization
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            innovation = np.random.default_rng(gain_seed + 2000000).normal(size=(len(normal), 2))
            gains, times = persistence_profile(normal, innovation, area, sd, baseline, phase, params,
                                               float(original["persistence"]))
            result = simulate(model, params, gains, times, seed=fold_seed + 5000 + realization,
                              response_envelope=response_provider(eta))
            counts, _ = simulated_arrays(result, len(condition), len(area), params)
            replay = statistics(counts, condition, group, np.ones(len(group)), area)["full_covariance"]
            np.testing.assert_allclose([replay[0, 0], replay[1, 1], replay[0, 1]],
                                       [float(original["simulated_" + key]) for key in
                                        ("cip_variance", "v3a_variance", "cross_covariance")], rtol=0., atol=1e-11)
            simulated = crop(generated_spikes(result, len(condition), len(area)))
            opposite = {group_a: group_b, group_b: group_a}
            # Average the two directions and the two seeds, keeping recorded trials on the left.
            combined += compare(((real[i], spikes, .25 * weights[i])
                                 for spikes, c, g in zip(simulated, condition, group)
                                 for i in cells[opposite[g], c]), area)
        np.testing.assert_allclose(combined[:, 0], .5 * repeat[:, :2].sum(axis=1), atol=1e-9)
        yield pair, fold, names, repeat, combined
    print(pair, "four folds replayed", flush=True)


def main():
    persistence_dir = BASE / "gain_persistence"
    manifest_path = persistence_dir / "manifest.json"
    metrics_path = persistence_dir / "pair_metrics.csv"
    manifest = json.loads(manifest_path.read_text())
    dependencies = manifest["dependency_sha256"] | {"simulation_gain_persistence.py": manifest["script_sha256"]}
    for filename, expected in dependencies.items():
        if sha256(ROOT / "analysis" / filename) != expected:
            raise ValueError(f"Dependency {filename} differs from the V7 revision")
    with metrics_path.open(newline="") as stream:
        saved = {(r["pair"], int(r["fold"]), int(r["realization"])): r
                 for r in csv.DictReader(stream) if r["method"] == "v7"}
    fold_rows = []
    totals = defaultdict(list)
    for index, names in enumerate(PAIRS):
        for pair, fold, files, repeat, simulated in run_pair(index, names, manifest, saved):
            for label, scores in (("real_repeat", repeat), ("v7_vs_real", simulated)):
                pair_score = scores.sum(axis=0)
                fold_rows.extend(score_rows(dict(comparison=label, pair=pair, fold=fold), pair_score))
                totals[label, "all", ""].append(pair_score)
                totals[label, pair, ""].append(pair_score)
                for name, score in zip(files, scores):
                    totals[label, pair, name].append(score)
    pooled = [row for (label, pair, file), values in totals.items()
              for row in score_rows(dict(comparison=label, pair=pair, file=file), np.sum(values, axis=0))]
    OUT.mkdir(parents=True, exist_ok=True)
    write_table(OUT / "summary.csv", pooled)
    write_table(OUT / "fold_metrics.csv", fold_rows)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        script_sha256=sha256(__file__), v7_manifest_sha256=sha256(manifest_path),
        v7_pair_metrics_sha256=sha256(metrics_path), window_s=[0., .5], tolerance_ms=TOLERANCES_MS,
        pairing="Same unit and condition across held-out blocks. Average duplicate row pairs within cells. "
                "V7 uses both cross-block directions and the original two spike seeds per fold.",
        metric="Maximum one-to-one matches with absolute time difference within tolerance. "
               "F1 is twice matched events divided by combined spikes; aggregate weighted counts before division.",
        validation="All 32 V7 full-window population covariances replayed; held-out event denominators checked.",
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
