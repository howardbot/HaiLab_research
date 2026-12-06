"""Test whether train-only rate correction can preserve population fit with V9 recovery."""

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
from simulation_short_history import age_statistics, fit_kernel, history_scores, observed_grid, simulated_grid
from simulation_spike_agreement import compare, crop, score_rows
from simulation_timing_refinement import TIMES, adjust_schedule, distance_curves, read_csv, timing_scores
from simulation_unit_gain import trial_model
from two_area_spiking import Parameters
from two_area_spiking_history import simulate

BASE = ROOT / "results/simulation_network"
OUT = BASE / "history_homeostasis"
GUARDS = dict(early_covariance_error=.04, full_covariance_error=.035, adjusted_fano_error=.02,
              absolute_rate_error=.008, unit_psth_rmse_hz=.12, unit_count_log_rmse=.025)
RATE_SMOOTH_S = .020
RATE_FLOOR_HZ = 1.5
RATE_STEP = .8
RATE_LOG_CAP = .18
FADE_S = .020


def rate_correction(reference, with_history):
    """One damped deterministic correction against the V8 training rate curve."""
    target = gaussian_filter1d(reference, RATE_SMOOTH_S / BIN, axis=1, mode="nearest") + RATE_FLOOR_HZ
    source = gaussian_filter1d(with_history, RATE_SMOOTH_S / BIN, axis=1, mode="nearest") + RATE_FLOOR_HZ
    log_ratio = RATE_STEP * np.clip(np.log(target / source), -RATE_LOG_CAP, RATE_LOG_CAP)
    fade = np.sin(.5 * np.pi * np.clip(np.minimum(TIMES, .5 - TIMES) / FADE_S, 0., 1.)) ** 2
    return np.exp(fade * log_ratio)


def run_pair(job):
    index, names, v7, v7_rows, historical, prior_dir, out = job
    pair, tag = "/".join(names), "_".join(names)
    sessions = [load(name) for name in names]
    for session in sessions:
        if v7["source_sha256"][session["name"]] != session["sha256"]:
            raise ValueError(f"Recording {session['name']} differs from V9")
    data = empirical_data(sessions)
    grid, spikes, weights = observed_grid(data["spikes"]), crop(data["spikes"]), data["weights"]
    _, distance = np.unique(np.unique(sessions[0]["cond"], axis=0)[:, 2], return_inverse=True)
    cells = {(g, c): np.flatnonzero((data["groups"] == g) & (data["cond"] == c))
             for g in range(8) for c in range(96)}
    pair_rows, area_rows, training, interval_rows, fold_events = [], [], [], [], []
    event_totals = {name: [] for name in ("v8", "v9", "v10")}
    fit_hashes = {}
    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        paths = [BASE / directory / filename for directory in ("joint_fit", "unit_gain", "phase_gain")]
        for key, path in zip(("v3", "v4", "v6"), paths):
            if sha256(path) != v7["input_fits_sha256"][filename][key]:
                raise ValueError(f"Earlier fit {path.name} differs from V9")
        prior_file = prior_dir / filename
        fit_hashes[filename] = sha256(prior_file)
        split = nested_splits(data["groups"], fold)
        train_mask, test_mask = split["outer_train"], split["outer_test"]
        with np.load(paths[0]) as v3, np.load(paths[1]) as v4, np.load(paths[2]) as v6, np.load(prior_file) as v9:
            np.testing.assert_array_equal(v9["train_rows"], np.flatnonzero(train_mask))
            np.testing.assert_array_equal(v6["test_rows"], np.flatnonzero(test_mask))
            params = Parameters(**json.loads(v3["parameters_json"].item()))
            candidate = {key: v3[key].item() for key in ("candidate", "gain_log_sd", "cross_scale")}
            network = {key: v3[key] for key in ("weights", "area", "labels")}
            area = network["area"]
            network["stimulus_latency_s"] = np.zeros(len(area))
            np.testing.assert_array_equal(v9["unit_labels"], network["labels"])
            fitted = {key: v4[key] for key in ("baseline", "gain", "offsets")}
            eta, sd = v4["eta"], v4["unit_gain_log_sd"]
            baseline, phase = v6["baseline_covariance"], v6["phase_covariance"]
            factors, v9_kernel = v9["v8_timing_factors"], v9["log_recovery"]
            if not factors.size:
                factors = None
        fold_seed = params.seed + 10000 * index + 100 * fold
        response = response_provider(eta)
        persistence = float(v7_rows[pair, fold, 0]["persistence"])

        def inputs(mask):
            condition, group = balanced_design(np.unique(data["groups"][mask]))
            design = (condition, group, np.ones(len(group)))
            actual = statistics(data["counts"][mask], data["cond"][mask], data["groups"][mask], weights[mask], area)
            rates = distance_curves(data["counts"][mask], distance[data["cond"][mask]], weights[mask])
            ages = age_statistics(grid[mask], weights[mask])
            return design, actual, rates, ages

        train, target, real_rates, real_ages = inputs(train_mask)

        def draw(design, setting, offset, testing=False):
            kernel, rate = setting
            condition, group, weight = design
            gain_seed = fold_seed + (725000 if testing else 1050000) + offset
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            innovation = np.random.default_rng(gain_seed + 2000000).normal(size=(len(normal), 2))
            gains, times = persistence_profile(normal, innovation, area, sd, baseline, phase, params, persistence)
            adjusted = factors
            if rate is not None:
                adjusted = np.broadcast_to(rate, (3, *rate.shape)) if factors is None else factors * rate
            gains, times = adjust_schedule(gains, times, adjusted, distance[condition], params)
            result = simulate(model, params, gains, times, seed=fold_seed + offset, response_envelope=response,
                              log_recovery=kernel)
            counts, first = simulated_arrays(result, len(group), len(area), params)
            ages = age_statistics(simulated_grid(result, params, len(group), len(area)), weight)
            rates = distance_curves(counts, distance[condition], weight)
            stats = statistics(counts, condition, group, weight, area)
            return rates, stats, ages, first, result

        v8_setting = (None, None)
        fit_draws = [draw(train, v8_setting, k)[2] for k in (24000, 24001)]
        fit_reference = {key: np.mean([entry[key] for entry in fit_draws], axis=0) for key in fit_draws[0]}
        quarter, half, full = [fit_kernel(real_ages, fit_reference, strength) for strength in (.25, .5, 1.)]
        adjacent = np.zeros_like(full)
        adjacent[0] = np.minimum(full[0] - full[-1], 0.)

        compensation_seeds = (28000, 28001)

        def mean_curve(setting):
            return np.mean([draw(train, setting, seed)[1]["curve"][:, POST] for seed in compensation_seeds], axis=0)

        reference_curve = mean_curve(v8_setting)
        compensated = {name: (kernel, rate_correction(reference_curve, mean_curve((kernel, None))))
                       for name, kernel in (("half_rate", half), ("adjacent_rate", adjacent))}
        settings = dict(v8=v8_setting, v9=(v9_kernel, None), quarter_proxy=(quarter, None),
                        half_proxy=(half, None), **compensated)
        checks = []
        for name, setting in settings.items():
            reps = []
            for k in (30000, 30001):
                rates, stats, ages, _, _ = draw(train, setting, k)
                reps.append(timing_scores(target, stats, real_rates, rates) | history_scores(real_ages, ages))
            checks.append(dict(candidate=name, **{key: np.mean([r[key] for r in reps]) for key in reps[0]}))
        for row in checks:
            row["eligible"] = all(row[key] <= checks[0][key] + allowance for key, allowance in GUARDS.items())
        winner = min((row for row in checks if row["eligible"]), key=lambda row: row["short_isi_cdf_error"])
        choice = winner["candidate"]
        training.extend(dict(pair=pair, fold=fold, selected=row is winner, **row) for row in checks)
        kernel, rate = settings[choice]
        np.savez_compressed(out / filename, candidate=choice,
                            log_recovery=np.asarray(kernel if kernel is not None else []),
                            rate_correction=np.asarray(rate if rate is not None else []),
                            train_rows=np.flatnonzero(train_mask), v9_fit_sha256=fit_hashes[filename])

        test, actual, rates_test, ages_test = inputs(test_mask)
        cdf = weighted_cdf(data["first"][test_mask], weights[test_mask])
        condition, group, _ = test
        a, b = np.unique(group)
        opposite = {a: b, b: a}
        fold_counts = {name: [] for name in event_totals}
        for realization in (0, 1):
            draws = {name: draw(test, settings[name], 5000 + realization, True)
                     for name in dict.fromkeys(("v8", "v9", choice))}
            for name, key in (("v8", "v8"), ("v9", "v9"), ("v10", choice)):
                rates, stats, ages, first, result = draws[key]
                identity = dict(pair=pair, fold=fold, realization=realization, method=name)
                row, per_area, _ = paired_results(actual, stats, cdf, first, test, area, names, result, identity)
                row.update(timing_scores(actual, stats, rates_test, rates) | history_scores(ages_test, ages))
                if name in ("v8", "v9"):
                    old = historical[pair, fold, realization, name]
                    for metric in row.keys() & old.keys() - identity.keys():
                        np.testing.assert_allclose(row[metric], float(old[metric]), rtol=0., atol=1e-11)
                pair_rows.append(row)
                area_rows.extend(per_area)
                for a_index, area_name in enumerate(names):
                    real_bands, sim_bands = [x["intervals"][:, :, area == a_index].sum(axis=(0, 2))
                                             for x in (ages_test, ages)]
                    interval_rows.extend(dict(identity, file=area_name, age_ms=label, real=real, simulated=sim)
                                         for label, real, sim in zip(("1", "2", "3–4", "5–9", "10–19", "20+"),
                                                                     real_bands, sim_bands))
                simulated = crop(generated_spikes(result, len(condition), len(area)))
                fold_counts[name].append(compare(((spikes[i], trial, .25 * weights[i])
                                                   for trial, c, g in zip(simulated, condition, group)
                                                   for i in cells[opposite[g], c]), area))
        for name, values in fold_counts.items():
            total = np.sum(values, axis=(0, 1))
            event_totals[name].append(total)
            fold_events.extend(score_rows(dict(pair=pair, fold=fold, method=name), total))
        print(pair, fold, choice, flush=True)
    return pair_rows, area_rows, training, interval_rows, fold_events, event_totals, fit_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    v7_path = BASE / "gain_persistence" / "manifest.json"
    v9_path = BASE / "short_history" / "manifest.json"
    v7, v9 = [json.loads(path.read_text()) for path in (v7_path, v9_path)]
    if out.resolve() != OUT.resolve() and out.is_dir() and any(out.iterdir()):
        raise ValueError("Choose an empty custom output directory")
    dependencies = v9["dependency_sha256"] | {"simulation_short_history.py": v9["script_sha256"]}
    for filename, digest in dependencies.items():
        if sha256(ROOT / "analysis" / filename) != digest:
            raise ValueError(f"Dependency {filename} differs from V9")
    v7_metrics = v7_path.parent / "pair_metrics.csv"
    v9_metrics = v9_path.parent / "pair_metrics.csv"
    v9_events = v9_path.parent / "event_summary.csv"
    v7_rows = {(r["pair"], int(r["fold"]), int(r["realization"])): r
               for r in read_csv(v7_metrics) if r["method"] == "v7"}
    historical = {(r["pair"], int(r["fold"]), int(r["realization"]), r["method"]): r
                  for r in read_csv(v9_metrics)}
    previous_events = {(r["pair"], r["method"], int(r["tolerance_ms"])): r for r in read_csv(v9_events)}
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, names, v7, v7_rows, historical, v9_path.parent, out) for i, names in enumerate(PAIRS)]
    if args.jobs == 1:
        results = list(map(run_pair, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(run_pair, jobs))
    for i, name in enumerate(("pair_metrics", "area_metrics", "training_selection", "isi_counts", "event_folds")):
        write_table(out / f"{name}.csv", [r for result in results for r in result[i]])
    event_rows = []
    for method in ("v8", "v9", "v10"):
        values = [np.sum(r[5][method], axis=0) for r in results]
        for pair, count in zip([*["/".join(names) for names in PAIRS], "all"], [*values, np.sum(values, axis=0)]):
            event_rows.extend(score_rows(dict(pair=pair, method=method), count))
    for row in event_rows:
        if row["method"] in ("v8", "v9"):
            old = previous_events[row["pair"], row["method"], row["tolerance_ms"]]
            for metric in ("matched_spikes", "left_spikes", "right_spikes", "event_f1"):
                np.testing.assert_allclose(row[metric], float(old[metric]), rtol=0., atol=1e-9)
    write_table(out / "event_summary.csv", event_rows)
    manifest = dict(script_sha256=sha256(__file__), dependency_sha256=dependencies,
                    inputs_sha256={str(path.relative_to(ROOT)): sha256(path)
                                   for path in (v7_path, v7_metrics, v9_path, v9_metrics, v9_events)},
                    v9_fit_sha256={name: digest for r in results for name, digest in r[6].items()},
                    guardrails=GUARDS, rate_smooth_s=RATE_SMOOTH_S, rate_floor_hz=RATE_FLOOR_HZ,
                    rate_step=RATE_STEP, rate_log_cap=RATE_LOG_CAP, fade_s=FADE_S,
                    training="Reuse V9 24000/1 reference seeds for kernel estimates. "
                             "Fit one V8-matched rate correction at 28000/1. Select at 30000/1.",
                    candidates="V8, frozen V9, quarter and half proxy, half plus rate correction, "
                               "and suppression only in the adjacent bin plus rate correction.",
                    heldout="Same blocks and seeds as V8/V9. Both baselines replayed including event coincidences.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
