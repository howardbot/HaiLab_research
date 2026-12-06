"""Test which frozen V11 population interactions improve held-out spike statistics."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT, load
from simulation_gain_persistence import persistence_profile
from simulation_history_homeostasis import rate_correction
from simulation_joint_fit import (
    POST, balanced_design, empirical_data, generated_spikes, nested_splits, response_provider,
    sha256, simulated_arrays, weighted_cdf, write_table,
)
from simulation_phase_gain import paired_results, statistics
from simulation_short_history import age_statistics, history_scores, observed_grid, simulated_grid
from simulation_slant_timing import condition_curves, grouped_scores
from simulation_spike_agreement import compare, crop, score_rows
from simulation_timing_refinement import adjust_schedule, distance_curves, read_csv, timing_scores
from simulation_unit_gain import trial_model
from two_area_spiking import Parameters
from two_area_spiking_history import simulate

BASE = ROOT / "results/simulation_network"
OUT = BASE / "circuit_ablation"
METHODS = ("v11", "no_cross_edges", "no_gain_coupling", "no_cross_edges_or_gain", "private_only")
GUARDS = dict(early_covariance_error=.04, full_covariance_error=.04, adjusted_fano_error=.025,
              absolute_rate_error=.01, unit_psth_rmse_hz=.12, unit_count_log_rmse=.025,
              short_isi_cdf_error=.002)


def intervention(network, baseline, phase, params, method):
    """Return a copied network and latent settings with explicit ablation semantics."""
    changed = dict(network)
    changed["weights"] = network["weights"].copy()
    mode, phases = baseline.copy(), phase.copy()
    settings = params
    if method in ("no_cross_edges", "no_cross_edges_or_gain"):
        changed["weights"][1:] = 0.
    if method in ("no_gain_coupling", "no_cross_edges_or_gain"):
        mode[0, 1] = mode[1, 0] = 0.
        phases[:, 0, 1] = phases[:, 1, 0] = 0.
    if method == "private_only":
        changed["weights"][:] = 0.
        mode, phases = np.eye(2), np.repeat(np.eye(2)[None], 2, axis=0)
        settings = replace(params, area_private_drive_sd_hz=0., common_drive_sd_hz=0.)
    return changed, mode, phases, settings


def run_pair(job):
    index, names, ancestor, original, v7_rows, out = job
    pair, tag = "/".join(names), "_".join(names)
    sessions = [load(name) for name in names]
    for session in sessions:
        if session["sha256"] != ancestor["source_sha256"][session["name"]]:
            raise ValueError(f"Recording {session['name']} differs from previous fits")
    data = empirical_data(sessions)
    conditions = np.unique(sessions[0]["cond"], axis=0)
    _, slant = np.unique(conditions[:, 0], return_inverse=True)
    _, distance = np.unique(conditions[:, 2], return_inverse=True)
    composite = 3 * slant + distance
    grid, spikes, weights = observed_grid(data["spikes"]), crop(data["spikes"]), data["weights"]
    cells = {(g, c): np.flatnonzero((data["groups"] == g) & (data["cond"] == c))
             for g in range(8) for c in range(96)}
    pair_rows, area_rows, training, component_rows, event_folds = [], [], [], [], []
    event_totals = {method: [] for method in (*METHODS, "train_selected")}
    fits = {}
    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        paths = [BASE / directory / filename for directory in
                 ("joint_fit", "unit_gain", "phase_gain", "short_history", "history_homeostasis", "slant_timing")]
        fits[filename] = {directory: sha256(path) for directory, path in zip(("v3", "v4", "v6", "v9", "v10", "v11"), paths)}
        for key in ("v3", "v4", "v6"):
            if fits[filename][key] != ancestor["input_fits_sha256"][filename][key]:
                raise ValueError(f"Earlier fit {filename} differs from saved ancestry")
        split = nested_splits(data["groups"], fold)
        train_mask, test_mask = split["outer_train"], split["outer_test"]
        with np.load(paths[0]) as v3, np.load(paths[1]) as v4, np.load(paths[2]) as v6, np.load(paths[3]) as v9, np.load(paths[4]) as v10, np.load(paths[5]) as v11:
            if (v11["v10_fit_sha256"].item() != fits[filename]["v10"]
                    or v10["v9_fit_sha256"].item() != fits[filename]["v9"]):
                raise ValueError(f"V11 or V10 fit ancestry differs for {filename}")
            for fit in (v9, v10, v11):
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
            factors, kernel, rate, shape = (v9["v8_timing_factors"], v10["log_recovery"],
                                            v10["rate_correction"], v11["timing_correction"])
            if not kernel.size:
                kernel = None
            if not factors.size:
                factors = None
            if rate.size:
                factors = np.broadcast_to(rate, (3, *rate.shape)) if factors is None else factors * rate
            if shape.size:
                factors = (np.ones_like(shape) if factors is None else np.tile(factors, (4, 1, 1))) * shape
                factor_ids = composite
            else:
                factor_ids = distance
        fold_seed = params.seed + 10000 * index + 100 * fold
        response = response_provider(eta)
        persistence = float(v7_rows[pair, fold, 0]["persistence"])
        models = {method: intervention(network, baseline, phase, params, method) for method in METHODS}

        def inputs(mask):
            condition, group = balanced_design(np.unique(data["groups"][mask]))
            design = condition, group, np.ones(len(group))
            target = statistics(data["counts"][mask], data["cond"][mask], data["groups"][mask], weights[mask], area)
            rates = distance_curves(data["counts"][mask], distance[data["cond"][mask]], weights[mask])
            grouped = condition_curves(data["counts"][mask], composite[data["cond"][mask]], weights[mask])
            ages = age_statistics(grid[mask], weights[mask])
            return design, target, rates, grouped, ages

        train, target, rates_train, grouped_train, ages_train = inputs(train_mask)

        def draw(design, method, correction, offset, testing=False):
            condition, group, weight = design
            changed, mode, phases, settings = models[method]
            gain_seed = fold_seed + (725000 if testing else 1050000) + offset
            model = trial_model(changed, fitted, condition, group, settings, candidate, 0., gain_seed)
            normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            innovation = np.random.default_rng(gain_seed + 2000000).normal(size=(len(normal), 2))
            gains, times = persistence_profile(normal, innovation, area, sd, mode, phases, settings,
                                               1. if method == "private_only" else persistence)
            adjusted = factors
            if correction is not None:
                adjusted = (np.broadcast_to(correction, (int(factor_ids.max()) + 1, *correction.shape))
                            if factors is None else factors * correction)
            gains, times = adjust_schedule(gains, times, adjusted, factor_ids[condition], settings)
            result = simulate(model, settings, gains, times, seed=fold_seed + offset, response_envelope=response,
                              log_recovery=kernel)
            counts, first = simulated_arrays(result, len(group), len(area), settings)
            rates = distance_curves(counts, distance[condition], weight)
            grouped = condition_curves(counts, composite[condition], weight)
            stats = statistics(counts, condition, group, weight, area)
            ages = age_statistics(simulated_grid(result, settings, len(group), len(area)), weight)
            return rates, grouped, stats, ages, first, result

        def score(generated):
            rates, grouped, stats, ages, _, _ = generated
            return timing_scores(target, stats, rates_train, rates) | history_scores(ages_train, ages) | grouped_scores(grouped_train, grouped)

        raw = {method: [draw(train, method, None, seed) for seed in (36000, 36001)] for method in METHODS}
        reference_curve = np.mean([row[2]["curve"][:, POST] for row in raw["v11"]], axis=0)
        corrections = {method: (None if method == "v11" else rate_correction(
            reference_curve, np.mean([row[2]["curve"][:, POST] for row in raw[method]], axis=0)))
                       for method in METHODS}
        for method, draws in raw.items():
            rows = [score(generated) for generated in draws]
            training.append(dict(pair=pair, fold=fold, stage="raw_intervention", candidate=method,
                                 selected=False, eligible=False,
                                 **{key: np.mean([r[key] for r in rows]) for key in rows[0]}))
        del raw
        checks = []
        for method in METHODS:
            rows = [score(draw(train, method, corrections[method], seed)) for seed in (38000, 38001)]
            checks.append(dict(candidate=method, **{key: np.mean([r[key] for r in rows]) for key in rows[0]}))
        for row in checks:
            row["eligible"] = all(row[key] <= checks[0][key] + allowance for key, allowance in GUARDS.items())
        winner = min((r for r in checks if r["eligible"]), key=lambda r: r["phase_covariance_error"])
        choice = winner["candidate"]
        training.extend(dict(pair=pair, fold=fold, stage="compensated_selection", selected=r is winner, **r) for r in checks)
        np.savez_compressed(out / filename, candidate=choice,
                            rate_corrections=np.stack([np.ones_like(reference_curve) if corrections[m] is None else corrections[m] for m in METHODS]),
                            methods=METHODS, train_rows=np.flatnonzero(train_mask), v11_fit_sha256=fits[filename]["v11"])

        test, actual, rates_test, grouped_test, ages_test = inputs(test_mask)
        cdf = weighted_cdf(data["first"][test_mask], weights[test_mask])
        condition, group, _ = test
        a, b = np.unique(group)
        opposite = {a: b, b: a}
        fold_counts = {method: [] for method in event_totals}
        for realization in (0, 1):
            for method in METHODS:
                rates, grouped, stats, ages, first, result = draw(test, method, corrections[method], 5000 + realization, True)
                identity = dict(pair=pair, fold=fold, realization=realization, method=method)
                row, area_stats, components = paired_results(actual, stats, cdf, first, test, area, names, result, identity)
                row.update(timing_scores(actual, stats, rates_test, rates) | history_scores(ages_test, ages) | grouped_scores(grouped_test, grouped))
                if method == "v11":
                    old = original[pair, fold, realization]
                    for metric in row.keys() & old.keys() - identity.keys():
                        np.testing.assert_allclose(row[metric], float(old[metric]), rtol=0., atol=1e-11)
                simulated = crop(generated_spikes(result, len(condition), len(area)))
                matched = compare(((spikes[i], trial, .25 * weights[i]) for trial, c, g in zip(simulated, condition, group)
                                   for i in cells[opposite[g], c]), area)
                for name in ((method, "train_selected") if method == choice else (method,)):
                    pair_rows.append(dict(row, method=name))
                    area_rows.extend(dict(x, method=name) for x in area_stats)
                    component_rows.extend(dict(x, method=name) for x in components)
                    fold_counts[name].append(matched)
        for method, values in fold_counts.items():
            total = np.sum(values, axis=(0, 1))
            event_totals[method].append(total)
            event_folds.extend(score_rows(dict(pair=pair, fold=fold, method=method), total))
        print(pair, fold, choice, flush=True)
    return pair_rows, area_rows, training, component_rows, event_folds, event_totals, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    if out.resolve() != OUT.resolve() and out.is_dir() and any(out.iterdir()):
        raise ValueError("Choose an empty custom output directory")
    v7_path, v11_path = [BASE / directory / "manifest.json" for directory in ("gain_persistence", "slant_timing")]
    v7, v11 = [json.loads(path.read_text()) for path in (v7_path, v11_path)]
    dependencies = v11["dependency_sha256"] | {"simulation_slant_timing.py": v11["script_sha256"]}
    for file, digest in dependencies.items():
        if sha256(ROOT / "analysis" / file) != digest:
            raise ValueError(f"Dependency {file} differs from V11")
    for file, digest in v11["input_sha256"].items():
        if sha256(ROOT / file) != digest:
            raise ValueError(f"Input {file} differs from V11")
    v7_metrics, v11_metrics = v7_path.parent / "pair_metrics.csv", v11_path.parent / "pair_metrics.csv"
    v7_rows = {(r["pair"], int(r["fold"]), int(r["realization"])): r for r in read_csv(v7_metrics) if r["method"] == "v7"}
    original = {(r["pair"], int(r["fold"]), int(r["realization"])): r for r in read_csv(v11_metrics) if r["method"] == "v11"}
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, names, v7, original, v7_rows, out) for i, names in enumerate(PAIRS)]
    if args.jobs == 1:
        results = list(map(run_pair, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(run_pair, jobs))
    for i, name in enumerate(("pair_metrics", "area_metrics", "training_selection", "covariance_entries", "event_folds")):
        write_table(out / f"{name}.csv", [r for result in results for r in result[i]])
    event_rows = []
    for method in (*METHODS, "train_selected"):
        values = [np.sum(r[5][method], axis=0) for r in results]
        for pair, value in zip([*["/".join(names) for names in PAIRS], "all"], [*values, np.sum(values, axis=0)]):
            event_rows.extend(score_rows(dict(pair=pair, method=method), value))
    old_events_path = v11_path.parent / "event_summary.csv"
    old_events = {(r["pair"], int(r["tolerance_ms"])): r for r in read_csv(old_events_path) if r["method"] == "v11"}
    for row in event_rows:
        if row["method"] == "v11":
            for key in ("matched_spikes", "left_spikes", "right_spikes", "event_f1"):
                np.testing.assert_allclose(row[key], float(old_events[row["pair"], row["tolerance_ms"]][key]), rtol=0., atol=1e-9)
    write_table(out / "event_summary.csv", event_rows)
    manifest = dict(script_sha256=sha256(__file__), dependency_sha256=dependencies,
                    inputs_sha256={str(path.relative_to(ROOT)): sha256(path) for path in (v7_path, v7_metrics, v11_path, v11_metrics, old_events_path)},
                    input_fits_sha256={name: value for result in results for name, value in result[6].items()},
                    methods=METHODS, guardrails=GUARDS,
                    interventions="Cross-edge removal zeros weights[1:] only. Gain decoupling zeros K12 at every phase "
                                  "and preserves K diagonals. Other shared drives stay. Private-only zeros all weights "
                                  "and area/common OU SD, uses independent unit lognormal gains and the same self-history.",
                    compensation="Each ablation gets one bounded per-unit smoothed mean-rate correction toward V11 "
                                 "paired training simulation, using historical rate_correction constants.",
                    selection="Minimize normalized 4x4 phase covariance on fresh training seeds subject to V11-relative guards.",
                    seeds="Training raw/reference +36000/1, selection +38000/1, same original held-out seeds.",
                    scope="Exploratory fixed-circuit ablations and train-selected simplification on previously analyzed blocks. "
                          "Per-unit event matching across independent real/sim trials is secondary.",
                    validation="V11 32 held-out metric replays and pooled event agreement matched.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
