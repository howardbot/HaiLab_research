"""Test a train-calibrated self-history kernel in the free-running V8 network."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT, load
from simulation_gain_persistence import persistence_profile
from simulation_joint_fit import (
    balanced_design, empirical_data, generated_spikes, nested_splits, response_provider,
    sha256, simulated_arrays, weighted_cdf, write_table,
)
from simulation_phase_gain import paired_results, statistics
from simulation_spike_agreement import compare, crop, score_rows
from simulation_timing_refinement import adjust_schedule, distance_curves, read_csv, timing_factors, timing_scores
from simulation_unit_gain import trial_model
from two_area_spiking import Parameters
from two_area_spiking_history import simulate

BASE = ROOT / "results/simulation_network"
OUT = BASE / "short_history"
TICKS_PER_S = 30000
HISTORY = 20
STOP = 500
AGE_EDGES = np.array([2, 3, 5, 10, HISTORY])
STRENGTHS = (0., .5, 1.)
SHRINK_EVENTS = 30.
GUARDS = dict(full_covariance_error=.06, adjusted_fano_error=.025, absolute_rate_error=.012,
              unit_psth_rmse_hz=.15, unit_count_log_rmse=.035)


def observed_grid(spikes):
    """Map verified 30 kHz export ticks to exact half-open integer-millisecond bins."""
    grid = np.zeros((len(spikes), len(spikes[0]), HISTORY + STOP), dtype=bool)
    for r, trial in enumerate(spikes):
        for u, times in enumerate(trial):
            ticks = times * TICKS_PER_S
            rounded = np.rint(ticks)
            if np.max(np.abs(ticks - rounded), initial=0.) > 1e-4:
                raise ValueError("Timestamp is not consistent with the 30 kHz tick grid")
            bins = rounded.astype(np.int64) // (TICKS_PER_S // 1000)
            keep = bins[(bins >= -HISTORY) & (bins < STOP)] + HISTORY
            if np.any(np.diff(keep[keep >= HISTORY]) == 0):
                raise ValueError("More than one recorded spike in an exact 1 ms bin")
            grid[r, u, keep] = True
    return grid


def simulated_grid(result, params, ntrial, nunit):
    onset = round(-params.start_s / params.dt_s)
    bins = result["sample_index"] - onset
    keep = (bins >= -HISTORY) & (bins < STOP)
    grid = np.zeros((ntrial, nunit, HISTORY + STOP), dtype=bool)
    grid[result["trial"][keep], result["unit"][keep], bins[keep] + HISTORY] = True
    return grid


def age_statistics(grid, weights):
    """Count at-risk bins and events by prior-spike age and phase of the current bin."""
    steps = np.arange(-HISTORY, STOP, dtype=np.int16)
    last = np.maximum.accumulate(np.where(grid, steps, np.int16(-2 * HISTORY)), axis=2)
    previous = last[:, :, HISTORY - 1:-1]
    age = steps[HISTORY:] - previous
    age_class = np.searchsorted(AGE_EDGES, age, side="right").astype(np.int8)
    events = grid[:, :, HISTORY:]
    intervals = events & (previous >= 0)
    shape = (2, len(AGE_EDGES) + 1, grid.shape[1])
    exposed, occupied, completed = [np.empty(shape) for _ in range(3)]
    for phase, region in enumerate((slice(0, 150), slice(150, STOP))):
        for lag in range(shape[1]):
            risk = age_class[:, :, region] == lag
            for output, mask in ((exposed, risk), (occupied, risk & events[:, :, region]),
                                 (completed, risk & intervals[:, :, region])):
                output[phase, lag] = np.einsum("r,ru->u", weights, mask.sum(axis=2))
    return dict(exposure=exposed, occupied=occupied, intervals=completed)


def fit_kernel(real, reference, strength):
    """Estimate real-minus-V8 log hazard ratios relative to age ≥20 ms."""
    def log_hazard(stats):
        probability = (stats["occupied"] + .5) / (stats["exposure"] + 1.)
        return np.log(-np.log1p(-probability))

    gap = log_hazard(real) - log_hazard(reference)
    relative = gap - gap[:, -1:, :]
    information = 2 / (1 / (real["occupied"] + 2) + 1 / (reference["occupied"] + 2))
    log_factor = strength * np.clip((information * relative).sum(axis=0) /
                                    (information.sum(axis=0) + SHRINK_EVENTS), -1., 1.)
    # Approximate per-unit count compensation on the frozen reference event mass.
    expected = reference["occupied"].sum(axis=0)
    offset = np.log((expected * np.exp(log_factor)).sum(axis=0) / expected.sum(axis=0))
    log_factor -= np.clip(offset, -.12, .12)
    return log_factor[np.searchsorted(AGE_EDGES, np.arange(1, HISTORY + 1), side="right")]


def isi_cdf(stats):
    intervals = stats["intervals"].sum(axis=0)
    return np.cumsum(intervals, axis=0)[:-1] / intervals.sum(axis=0)


def history_scores(real, generated):
    real_counts = real["occupied"].sum(axis=(0, 1))
    sim_counts = generated["occupied"].sum(axis=(0, 1))
    return dict(short_isi_cdf_error=float(np.mean(np.abs(isi_cdf(real) - isi_cdf(generated)))),
                unit_count_log_rmse=float(np.sqrt(np.mean(np.log((sim_counts + .5) / (real_counts + .5)) ** 2))))


def run_pair(job):
    index, names, v7, v7_rows, v8_rows, selection, out = job
    pair, tag = "/".join(names), "_".join(names)
    sessions = [load(name) for name in names]
    for session in sessions:
        assert v7["source_sha256"][session["name"]] == session["sha256"]
    data = empirical_data(sessions)
    real_grid, spikes = observed_grid(data["spikes"]), crop(data["spikes"])
    weights = data["weights"]
    _, distance_for_condition = np.unique(np.unique(sessions[0]["cond"], axis=0)[:, 2], return_inverse=True)
    cells = {(g, c): np.flatnonzero((data["groups"] == g) & (data["cond"] == c))
             for g in range(8) for c in range(96)}
    outputs, area_rows, training, interval_rows = [], [], [], []
    events = {method: [] for method in ("v8", "v9")}
    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        paths = [BASE / directory / filename for directory in ("joint_fit", "unit_gain", "phase_gain")]
        for key, path in zip(("v3", "v4", "v6"), paths):
            assert sha256(path) == v7["input_fits_sha256"][filename][key]
        split = nested_splits(data["groups"], fold)
        with np.load(paths[0]) as v3, np.load(paths[1]) as v4, np.load(paths[2]) as v6:
            for key in ("train_rows", "test_rows"):
                np.testing.assert_array_equal(v6[key], np.flatnonzero(split["outer_" + key.split("_")[0]]))
            params = Parameters(**json.loads(v3["parameters_json"].item()))
            candidate = {key: v3[key].item() for key in ("candidate", "gain_log_sd", "cross_scale")}
            network = {key: v3[key] for key in ("weights", "area", "labels")}
            area = network["area"]
            network["stimulus_latency_s"] = np.zeros(len(area))
            fitted = {key: v4[key] for key in ("baseline", "gain", "offsets")}
            eta, sd = v4["eta"], v4["unit_gain_log_sd"]
            baseline, phase = v6["baseline_covariance"], v6["phase_covariance"]
        fold_seed = params.seed + 10000 * index + 100 * fold
        response = response_provider(eta)
        persistence = float(v7_rows[pair, fold, 0]["persistence"])

        def inputs(mask):
            cond, group = balanced_design(np.unique(data["groups"][mask]))
            design = (cond, group, np.ones(len(group)))
            target = statistics(data["counts"][mask], data["cond"][mask], data["groups"][mask], weights[mask], area)
            rates = distance_curves(data["counts"][mask], distance_for_condition[data["cond"][mask]], weights[mask])
            ages = age_statistics(real_grid[mask], weights[mask])
            return design, target, rates, ages

        train, target, real_rates, real_ages = inputs(split["outer_train"])

        def draw(design, factors, offset, kernel=None, testing=False, measure_age=True):
            condition, group, weight = design
            distance = distance_for_condition[condition]
            gain_seed = fold_seed + (725000 if testing else 1050000) + offset
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            innovation = np.random.default_rng(gain_seed + 2000000).normal(size=(len(normal), 2))
            gains, times = persistence_profile(normal, innovation, area, sd, baseline, phase, params, persistence)
            gains, times = adjust_schedule(gains, times, factors, distance, params)
            result = simulate(model, params, gains, times, seed=fold_seed + offset, response_envelope=response,
                              log_recovery=kernel)
            counts, first = simulated_arrays(result, len(group), len(area), params)
            rates = distance_curves(counts, distance, weight)
            if not measure_age:
                return rates
            ages = age_statistics(simulated_grid(result, params, len(group), len(area)), weight)
            return rates, statistics(counts, condition, group, weight, area), ages, first, result

        baseline_rates = np.mean([draw(train, None, k, measure_age=False) for k in (20000, 20001)], axis=0)
        factors = dict(zip(("v7", "pooled_timing", "distance_timing"),
                           [None, *timing_factors(real_rates, baseline_rates)]))[selection[pair, fold]]
        prior_ages = [draw(train, factors, k)[2] for k in (24000, 24001)]
        reference = {key: np.mean([entry[key] for entry in prior_ages], axis=0) for key in prior_ages[0]}
        kernels = [fit_kernel(real_ages, reference, strength) for strength in STRENGTHS]
        checks = []
        for strength, kernel in zip(STRENGTHS, kernels):
            reps = []
            for k in (26000, 26001):
                rates, stats, ages, _, _ = draw(train, factors, k, kernel)
                reps.append(timing_scores(target, stats, real_rates, rates) | history_scores(real_ages, ages))
            checks.append(dict(strength=strength, **{key: np.mean([r[key] for r in reps]) for key in reps[0]}))
        for row in checks:
            row["eligible"] = all(row[key] <= checks[0][key] + allowance for key, allowance in GUARDS.items())
        best = min((i for i, row in enumerate(checks) if row["eligible"]),
                   key=lambda i: checks[i]["short_isi_cdf_error"])
        training.extend(dict(pair=pair, fold=fold, selected=i == best, **row) for i, row in enumerate(checks))
        np.savez_compressed(out / filename, log_recovery=kernels[best], strength=STRENGTHS[best],
                            unit_labels=network["labels"], train_rows=np.flatnonzero(split["outer_train"]),
                            v8_timing_factors=np.asarray(factors if factors is not None else []))

        mask = split["outer_test"]
        test, target_test, rates_test, age_test = inputs(mask)
        real_cdf = weighted_cdf(data["first"][mask], weights[mask])
        condition, group, _ = test
        a, b = np.unique(group)
        opposite = {a: b, b: a}
        for realization in (0, 1):
            base = None
            for method, kernel in (("v8", kernels[0]), ("v9", kernels[best])):
                if method == "v9" and best == 0:
                    rates, stats, ages, first, result = base
                else:
                    rates, stats, ages, first, result = draw(test, factors, 5000 + realization, kernel, True)
                if method == "v8":
                    base = rates, stats, ages, first, result
                identity = dict(pair=pair, fold=fold, realization=realization, method=method)
                row, area_stats, _ = paired_results(target_test, stats, real_cdf, first, test, area, names, result, identity)
                row.update(timing_scores(target_test, stats, rates_test, rates) | history_scores(age_test, ages))
                if method == "v8":
                    original = v8_rows[pair, fold, realization]
                    for key in row.keys() & original.keys() - identity.keys():
                        np.testing.assert_allclose(row[key], float(original[key]), rtol=0., atol=1e-11)
                outputs.append(row)
                area_rows.extend(area_stats)
                for i, name in enumerate(names):
                    recorded = age_test["intervals"][:, :, area == i].sum(axis=(0, 2))
                    generated = ages["intervals"][:, :, area == i].sum(axis=(0, 2))
                    interval_rows.extend(dict(identity, file=name, age_ms=label, recorded=count, generated=sim_count)
                                         for label, count, sim_count in zip(("1", "2", "3–4", "5–9", "10–19", "20+"),
                                                                          recorded, generated))
                simulated = crop(generated_spikes(result, len(condition), len(area)))
                events[method].append(compare(((spikes[i], trial, .25 * weights[i])
                                               for trial, c, g in zip(simulated, condition, group)
                                               for i in cells[opposite[g], c]), area))
        print(pair, fold, "recovery strength", STRENGTHS[best], flush=True)
    return outputs, area_rows, training, interval_rows, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    v7_path = BASE / "gain_persistence" / "manifest.json"
    v8_path = BASE / "timing_refinement" / "manifest.json"
    v7, v8 = [json.loads(path.read_text()) for path in (v7_path, v8_path)]
    dependencies = v8["dependency_sha256"] | {"simulation_timing_refinement.py": v8["script_sha256"]}
    for filename, expected in dependencies.items():
        if sha256(ROOT / "analysis" / filename) != expected:
            raise ValueError(f"Dependency {filename} differs from V8")
    if sha256(v7_path) != v8["v7_manifest_sha256"]:
        raise ValueError("V7 manifest changed")
    v7_metrics = v7_path.parent / "pair_metrics.csv"
    v8_metrics = v8_path.parent / "pair_metrics.csv"
    v8_selection = v8_path.parent / "training_selection.csv"
    if sha256(v7_metrics) != v8["v7_pair_metrics_sha256"]:
        raise ValueError("V7 metrics changed")
    v7_rows, v8_rows = [{(r["pair"], int(r["fold"]), int(r["realization"])): r
                         for r in read_csv(path) if r["method"] == method}
                        for path, method in ((v7_metrics, "v7"), (v8_metrics, "v8_selected"))]
    selection = {(r["pair"], int(r["fold"])): r["method"] for r in read_csv(v8_selection) if r["selected"] == "True"}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, names, v7, v7_rows, v8_rows, selection, out) for i, names in enumerate(PAIRS)]
    if args.jobs == 1:
        results = list(map(run_pair, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(run_pair, jobs))
    for i, name in enumerate(("pair_metrics", "area_metrics", "training_selection", "isi_counts")):
        write_table(out / f"{name}.csv", [r for result in results for r in result[i]])
    event_rows = []
    for method in ("v8", "v9"):
        totals = [np.sum(result[4][method], axis=(0, 1)) for result in results]
        for names, values in zip([*PAIRS, ("all",)], [*totals, np.sum(totals, axis=0)]):
            event_rows.extend(score_rows(dict(pair="/".join(names), method=method), values))
    previous = {(r["pair"], r["tolerance_ms"]): r for r in read_csv(v8_path.parent / "event_summary.csv")
                if r["method"] == "v8_selected"}
    for row in event_rows:
        if row["method"] == "v8":
            old = previous[row["pair"], str(row["tolerance_ms"])]
            for key in ("event_f1", "matched_spikes", "left_spikes", "right_spikes"):
                np.testing.assert_allclose(row[key], float(old[key]), rtol=0., atol=1e-9)
    write_table(out / "event_summary.csv", event_rows)
    dependencies["two_area_spiking_history.py"] = sha256(ROOT / "analysis/two_area_spiking_history.py")
    (out / "manifest.json").write_text(json.dumps(dict(
        script_sha256=sha256(__file__), dependency_sha256=dependencies,
        v8_manifest_sha256=sha256(v8_path), v8_pair_metrics_sha256=sha256(v8_metrics),
        v8_selection_sha256=sha256(v8_selection), strengths=STRENGTHS, age_edges_ms=AGE_EDGES.tolist(),
        shrink_events=SHRINK_EVENTS, guardrails=GUARDS,
        real_grid="30kHz timestamp ticks rounded to integer before half-open 1ms binning",
        design="Only self history changes; 0–500ms cosine-tapered kernel from age-specific hazard contrasts "
               "in two stimulus phases, with approximate per-unit count compensation.",
        training="Six training blocks; reference seeds +24000/1 and candidate seeds +26000/1. "
                 "Select minimum short-ISI CDF error among eligible strengths.",
        heldout="Same V8 seeds, 32 matched replays and standalone event agreement verified.",
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
