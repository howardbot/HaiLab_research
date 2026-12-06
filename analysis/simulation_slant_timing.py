"""Test a smoothed slant timing contrast after the saved V10 recovery correction."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from paired_area_followup import PAIRS, ROOT, load
from simulation_gain_persistence import persistence_profile
from simulation_joint_fit import (
    BIN, POST, balanced_design, empirical_data, generated_spikes, nested_splits,
    response_provider, sha256, simulated_arrays, weighted_cdf, write_table,
)
from simulation_phase_gain import paired_results, statistics
from simulation_short_history import age_statistics, history_scores, observed_grid, simulated_grid
from simulation_spike_agreement import compare, crop, score_rows
from simulation_timing_refinement import TIMES, adjust_schedule, distance_curves, read_csv, timing_scores
from simulation_unit_gain import trial_model
from two_area_spiking import Parameters
from two_area_spiking_history import simulate

BASE = ROOT / "results/simulation_network"
OUT = BASE / "slant_timing"
METHODS = ("v10", "pooled_shape", "slant_shape")
SLANT_WEIGHT = .25
SMOOTH_S = .010
FLOOR_HZ = .5
LOG_CAP = .35
UPDATE = .75
GUARDS = dict(early_covariance_error=.025, full_covariance_error=.025, adjusted_fano_error=.015,
              absolute_rate_error=.005, unit_psth_rmse_hz=.07, unit_count_log_rmse=.02,
              short_isi_cdf_error=.001)


def condition_curves(counts, level, weights):
    return np.stack([np.einsum("r,rut->ut", weights[level == k] / weights[level == k].sum(),
                               counts[level == k][:, :, POST]) / BIN for k in range(12)])


def normalized(values):
    return values / values.sum(axis=-1, keepdims=True)


def shape_factors(real, simulated):
    """Pooled correction and a centered slant contrast, normalized within each cell."""
    recorded = gaussian_filter1d(real, SMOOTH_S / BIN, axis=-1, mode="nearest") + FLOOR_HZ
    reference = gaussian_filter1d(simulated, SMOOTH_S / BIN, axis=-1, mode="nearest") + FLOOR_HZ
    rec_slant, sim_slant = [x.reshape(4, 3, *x.shape[1:]).mean(axis=1) for x in (recorded, reference)]
    rec_pool, sim_pool = rec_slant.mean(axis=0), sim_slant.mean(axis=0)
    rec_mix = SLANT_WEIGHT * normalized(rec_slant) + (1 - SLANT_WEIGHT) * normalized(rec_pool)
    sim_mix = SLANT_WEIGHT * normalized(sim_slant) + (1 - SLANT_WEIGHT) * normalized(sim_pool)
    contrast = np.log(rec_mix / normalized(rec_pool)) - np.log(sim_mix / normalized(sim_pool))
    contrast = np.clip(contrast, -LOG_CAP, LOG_CAP)
    contrast -= contrast.mean(axis=0)
    pooled = np.clip(np.log(rec_pool / sim_pool), -LOG_CAP, LOG_CAP)
    taper = np.sin(.5 * np.pi * np.clip(np.minimum(TIMES, .5 - TIMES) / .02, 0., 1.)) ** 2
    profiles = []
    for deviation in (np.zeros_like(contrast), contrast):
        update = np.repeat(pooled[None] + deviation, 3, axis=0)
        multiplier = np.exp(UPDATE * update)
        weighted_reference = reference * taper
        normalizer = ((multiplier * weighted_reference).sum(axis=-1, keepdims=True)
                      / weighted_reference.sum(axis=-1, keepdims=True))
        factors = 1 + taper * (multiplier / normalizer - 1)
        np.testing.assert_allclose((factors * reference).sum(axis=-1), reference.sum(axis=-1))
        profiles.append(factors)
    return profiles


def grouped_scores(real, simulated):
    shape = normalized(gaussian_filter1d(simulated, SMOOTH_S / BIN, axis=-1, mode="nearest") + FLOOR_HZ)
    return dict(slant_distance_shape_cross_entropy_bits=float(-(real * np.log2(shape)).sum() / real.sum()),
                slant_distance_unit_psth_rmse_hz=float(np.sqrt(np.mean((real - simulated) ** 2))))


def run_pair(job):
    index, names, ancestors, v7_rows, previous, out = job
    pair, tag = "/".join(names), "_".join(names)
    sessions = [load(name) for name in names]
    for session in sessions:
        if session["sha256"] != ancestors["source_sha256"][session["name"]]:
            raise ValueError(f"Recording {session['name']} differs from earlier fits")
    data = empirical_data(sessions)
    conditions = np.unique(sessions[0]["cond"], axis=0)
    _, slant = np.unique(conditions[:, 0], return_inverse=True)
    _, distance = np.unique(conditions[:, 2], return_inverse=True)
    if len(np.unique(slant)) != 4 or len(np.unique(distance)) != 3:
        raise ValueError("Expected four slants and three distances")
    group_for_condition = 3 * slant + distance
    grid, spikes, weights = observed_grid(data["spikes"]), crop(data["spikes"]), data["weights"]
    cells = {(g, c): np.flatnonzero((data["groups"] == g) & (data["cond"] == c))
             for g in range(8) for c in range(96)}
    outputs, areas, training, fold_events = [], [], [], []
    totals = {method: [] for method in (*METHODS, "v11")}
    curve_totals = {method: [] for method in ("real", *METHODS)}
    hashes = {}
    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        paths = [BASE / directory / filename for directory in ("joint_fit", "unit_gain", "phase_gain")]
        for key, path in zip(("v3", "v4", "v6"), paths):
            if sha256(path) != ancestors["input_fits_sha256"][filename][key]:
                raise ValueError(f"Earlier fit {path.name} differs")
        v9_file, v10_file = [BASE / directory / filename for directory in ("short_history", "history_homeostasis")]
        hashes[filename] = dict(v9=sha256(v9_file), v10=sha256(v10_file))
        split = nested_splits(data["groups"], fold)
        train_mask, test_mask = split["outer_train"], split["outer_test"]
        with np.load(paths[0]) as v3, np.load(paths[1]) as v4, np.load(paths[2]) as v6, np.load(v9_file) as v9, np.load(v10_file) as v10:
            if v10["v9_fit_sha256"].item() != hashes[filename]["v9"]:
                raise ValueError(f"V10 fit ancestry differs for {filename}")
            for fit in (v9, v10):
                np.testing.assert_array_equal(fit["train_rows"], np.flatnonzero(train_mask))
            np.testing.assert_array_equal(v6["test_rows"], np.flatnonzero(test_mask))
            params = Parameters(**json.loads(v3["parameters_json"].item()))
            candidate = {key: v3[key].item() for key in ("candidate", "gain_log_sd", "cross_scale")}
            network = {key: v3[key] for key in ("weights", "area", "labels")}
            area = network["area"]
            network["stimulus_latency_s"] = np.zeros(len(area))
            fitted = {key: v4[key] for key in ("baseline", "gain", "offsets")}
            eta, sd = v4["eta"], v4["unit_gain_log_sd"]
            baseline, phase = v6["baseline_covariance"], v6["phase_covariance"]
            factors, kernel, rate = v9["v8_timing_factors"], v10["log_recovery"], v10["rate_correction"]
            if not factors.size:
                factors = None
            if not kernel.size:
                kernel = None
            if rate.size:
                factors = np.broadcast_to(rate, (3, *rate.shape)) if factors is None else factors * rate
        fold_seed = params.seed + 10000 * index + 100 * fold
        response = response_provider(eta)
        persistence = float(v7_rows[pair, fold, 0]["persistence"])

        def inputs(mask):
            condition, group = balanced_design(np.unique(data["groups"][mask]))
            design = (condition, group, np.ones(len(group)))
            target = statistics(data["counts"][mask], data["cond"][mask], data["groups"][mask], weights[mask], area)
            rates = distance_curves(data["counts"][mask], distance[data["cond"][mask]], weights[mask])
            grouped = condition_curves(data["counts"][mask], group_for_condition[data["cond"][mask]], weights[mask])
            ages = age_statistics(grid[mask], weights[mask])
            return design, target, rates, grouped, ages

        train, target, recorded_rates, real_grouped, real_ages = inputs(train_mask)

        def draw(design, correction, offset, testing=False):
            condition, group, weight = design
            gain_seed = fold_seed + (725000 if testing else 1050000) + offset
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            innovation = np.random.default_rng(gain_seed + 2000000).normal(size=(len(normal), 2))
            gains, times = persistence_profile(normal, innovation, area, sd, baseline, phase, params, persistence)
            if correction is None:
                adjusted, category = factors, distance[condition]
            else:
                base = np.ones_like(correction) if factors is None else np.tile(factors, (4, 1, 1))
                adjusted, category = base * correction, group_for_condition[condition]
            gains, times = adjust_schedule(gains, times, adjusted, category, params)
            result = simulate(model, params, gains, times, seed=fold_seed + offset, response_envelope=response,
                              log_recovery=kernel)
            counts, first = simulated_arrays(result, len(group), len(area), params)
            rates = distance_curves(counts, distance[condition], weight)
            grouped = condition_curves(counts, group_for_condition[condition], weight)
            stats = statistics(counts, condition, group, weight, area)
            ages = age_statistics(simulated_grid(result, params, len(group), len(area)), weight)
            return rates, grouped, stats, ages, first, result

        reference = np.mean([draw(train, None, seed)[1] for seed in (32000, 32001)], axis=0)
        candidates = dict(zip(METHODS, [None, *shape_factors(real_grouped, reference)]))
        checks = []
        for method, correction in candidates.items():
            reps = []
            for seed in (34000, 34001):
                rates, grouped, stats, ages, _, _ = draw(train, correction, seed)
                reps.append(timing_scores(target, stats, recorded_rates, rates) | history_scores(real_ages, ages)
                            | grouped_scores(real_grouped, grouped))
            checks.append(dict(candidate=method, **{key: np.mean([r[key] for r in reps]) for key in reps[0]}))
        for row in checks:
            row["eligible"] = all(row[key] <= checks[0][key] + allowance for key, allowance in GUARDS.items())
        winner = min((row for row in checks if row["eligible"]),
                     key=lambda row: row["slant_distance_shape_cross_entropy_bits"])
        choice = winner["candidate"]
        training.extend(dict(pair=pair, fold=fold, selected=row is winner, **row) for row in checks)
        np.savez_compressed(out / filename, candidate=choice,
                            timing_correction=np.asarray(candidates[choice] if candidates[choice] is not None else []),
                            train_rows=np.flatnonzero(train_mask), v10_fit_sha256=hashes[filename]["v10"])
        test, actual, rates_test, grouped_test, ages_test = inputs(test_mask)
        cdf = weighted_cdf(data["first"][test_mask], weights[test_mask])
        curve_totals["real"].append(grouped_test)
        condition, group, _ = test
        a, b = np.unique(group)
        opposite = {a: b, b: a}
        event_values = {method: [] for method in (*METHODS, "v11")}
        for realization in (0, 1):
            for method, correction in candidates.items():
                rates, grouped, stats, ages, first, result = draw(test, correction, 5000 + realization, True)
                identity = dict(pair=pair, fold=fold, realization=realization, method=method)
                row, area_stats, _ = paired_results(actual, stats, cdf, first, test, area, names, result, identity)
                row.update(timing_scores(actual, stats, rates_test, rates) | history_scores(ages_test, ages)
                           | grouped_scores(grouped_test, grouped))
                if method == "v10":
                    saved = previous[pair, fold, realization]
                    for key in row.keys() & saved.keys() - identity.keys():
                        np.testing.assert_allclose(row[key], float(saved[key]), rtol=0., atol=1e-11)
                curve_totals[method].append(grouped)
                simulated = crop(generated_spikes(result, len(condition), len(area)))
                matched = compare(((spikes[i], trial, .25 * weights[i])
                                   for trial, c, g in zip(simulated, condition, group)
                                   for i in cells[opposite[g], c]), area)
                for name in ((method, "v11") if method == choice else (method,)):
                    outputs.append(dict(row, method=name))
                    areas.extend(dict(x, method=name) for x in area_stats)
                    event_values[name].append(matched)
        for method, values in event_values.items():
            total = np.sum(values, axis=(0, 1))
            totals[method].append(total)
            fold_events.extend(score_rows(dict(pair=pair, fold=fold, method=method), total))
        print(pair, fold, choice, flush=True)
    np.savez_compressed(out / f"{tag}_curves.npz", **{key: np.mean(values, axis=0) for key, values in curve_totals.items()},
                        area=area, times_s=TIMES, condition_group="slant_index * 3 + distance_index")
    return outputs, areas, training, fold_events, totals, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    if out.resolve() != OUT.resolve() and out.is_dir() and any(out.iterdir()):
        raise ValueError("Choose an empty custom output directory")
    v7_path = BASE / "gain_persistence" / "manifest.json"
    v10_path = BASE / "history_homeostasis" / "manifest.json"
    v7, v10 = [json.loads(path.read_text()) for path in (v7_path, v10_path)]
    dependencies = v10["dependency_sha256"] | {"simulation_history_homeostasis.py": v10["script_sha256"]}
    for filename, expected in dependencies.items():
        if sha256(ROOT / "analysis" / filename) != expected:
            raise ValueError(f"Dependency {filename} differs from V10")
    for filename, expected in v10["inputs_sha256"].items():
        if sha256(ROOT / filename) != expected:
            raise ValueError(f"Earlier input {filename} differs from V10")
    v7_metrics, v10_metrics = v7_path.parent / "pair_metrics.csv", v10_path.parent / "pair_metrics.csv"
    v7_rows = {(r["pair"], int(r["fold"]), int(r["realization"])): r
               for r in read_csv(v7_metrics) if r["method"] == "v7"}
    previous = {(r["pair"], int(r["fold"]), int(r["realization"])): r
                for r in read_csv(v10_metrics) if r["method"] == "v10"}
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, names, v7, v7_rows, previous, out) for i, names in enumerate(PAIRS)]
    if args.jobs == 1:
        results = list(map(run_pair, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(run_pair, jobs))
    for i, name in enumerate(("pair_metrics", "area_metrics", "training_selection", "event_folds")):
        write_table(out / f"{name}.csv", [r for result in results for r in result[i]])
    event_rows = []
    for method in (*METHODS, "v11"):
        values = [np.sum(result[4][method], axis=0) for result in results]
        for pair, value in zip([*["/".join(names) for names in PAIRS], "all"], [*values, np.sum(values, axis=0)]):
            event_rows.extend(score_rows(dict(pair=pair, method=method), value))
    old_events_path = v10_path.parent / "event_summary.csv"
    old_events = {(r["pair"], int(r["tolerance_ms"])): r for r in read_csv(old_events_path) if r["method"] == "v10"}
    for row in event_rows:
        if row["method"] == "v10":
            for metric in ("matched_spikes", "left_spikes", "right_spikes", "event_f1"):
                np.testing.assert_allclose(row[metric], float(old_events[row["pair"], row["tolerance_ms"]][metric]),
                                           rtol=0., atol=1e-9)
    write_table(out / "event_summary.csv", event_rows)
    manifest = dict(script_sha256=sha256(__file__), dependency_sha256=dependencies,
                    input_sha256={str(path.relative_to(ROOT)): sha256(path)
                                  for path in (v7_path, v7_metrics, v10_path, v10_metrics, old_events_path)},
                    input_fit_sha256={name: value for result in results for name, value in result[5].items()},
                    guardrails=GUARDS, slant_weight=SLANT_WEIGHT, smooth_s=SMOOTH_S, floor_hz=FLOOR_HZ,
                    log_cap=LOG_CAP, update=UPDATE,
                    train_seeds="V10 reference +32000/1, independent candidate check +34000/1",
                    design="Fixed V10 recovery and gains. Pooled shape correction plus equal-slope centered "
                           "four-level slant shape contrast; rate-mass normalization within each slant×distance×unit.",
                    evaluation="All 16 folds and 32 paired draws. All three arms retained; choice from training only. "
                               "V10 population and spike agreement replayed.",
                    scope="Exploratory reuse of one animal and previously analyzed held-out export blocks.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
