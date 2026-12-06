"""Refine V7 temporal firing profiles using training-only population simulations."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from paired_area_followup import PAIRS, ROOT, load
from simulation_gain_persistence import persistence_profile
from simulation_joint_fit import (
    BIN, CENTERS, POST, balanced_design, empirical_data, generated_spikes, nested_splits,
    response_provider, sha256, simulated_arrays, weighted_cdf, write_table,
)
from simulation_phase_gain import paired_results, scores, statistics
from simulation_spike_agreement import compare, crop, score_rows
from simulation_unit_gain import trial_model
from two_area_spiking import Parameters
from two_area_spiking_phase import simulate

BASE = ROOT / "results/simulation_network"
OUT = BASE / "timing_refinement"
METHODS = ("v7", "pooled_timing", "distance_timing")
TIMES = CENTERS[POST]
SHRINK = .5
SMOOTH_S = .006
FLOOR_HZ = .5
GUARDS = dict(full_covariance_error=.05, adjusted_fano_error=.025, absolute_rate_error=.01,
              unit_psth_rmse_hz=.12)


def distance_curves(counts, distance, weights):
    return np.stack([np.einsum("r,rut->ut", weights[distance == d] / weights[distance == d].sum(),
                               counts[distance == d][:, :, POST]) / BIN for d in range(3)])


def smoothed(rates):
    return gaussian_filter1d(rates, sigma=SMOOTH_S / BIN, axis=-1, mode="nearest") + FLOOR_HZ


def normalized(values):
    return values / values.sum(axis=-1, keepdims=True)


def timing_factors(real, simulated):
    """Correct pooled timing, with an optional shrunk distance timing contrast."""
    recorded, reference = smoothed(real), smoothed(simulated)
    recorded_pool, reference_pool = recorded.mean(axis=0), reference.mean(axis=0)
    common = np.log(recorded_pool / reference_pool)
    real_mix = SHRINK * normalized(recorded) + (1 - SHRINK) * normalized(recorded_pool)
    sim_mix = SHRINK * normalized(reference) + (1 - SHRINK) * normalized(reference_pool)
    contrast = np.log(real_mix / normalized(recorded_pool)) - np.log(sim_mix / normalized(reference_pool))

    fade = np.sin(.5 * np.pi * np.clip(np.minimum(TIMES, .5 - TIMES) / .02, 0., 1.)) ** 2
    profiles = []
    for correction in (common + np.zeros_like(contrast), common + contrast):
        ratio = np.exp(.75 * np.clip(correction, -.5, .5))
        exposure = reference * fade
        scale = (ratio * exposure).sum(axis=-1, keepdims=True) / exposure.sum(axis=-1, keepdims=True)
        factors = 1 + fade * (ratio / scale - 1)
        np.testing.assert_allclose((reference * factors).sum(axis=-1), reference.sum(axis=-1))
        profiles.append(factors)
    return profiles


def adjust_schedule(gains, gain_index, factors, distance, params):
    """Multiply the existing gain state by a deterministic distance/time factor."""
    if factors is None:
        return gains, gain_index
    origin = params.start_s - params.burn_in_s
    start, end = [round((time - origin) / params.dt_s) for time in (0., .5)]
    fine_times = np.arange(end - start) * params.dt_s
    xp = np.r_[0., TIMES, .5]
    by_time = np.array([[np.interp(fine_times, xp, np.r_[1., profile, 1.]) for profile in level]
                        for level in factors]).transpose(2, 0, 1)
    table = np.empty((len(gains) + len(fine_times), *gains.shape[1:]), dtype=gains.dtype)
    table[:len(gains)] = gains
    for step, adjustment in enumerate(by_time):
        table[len(gains) + step] = gains[gain_index[start + step]] * adjustment[distance]
    index = gain_index.copy()
    index[start:end] = np.arange(len(gains), len(table))
    return table, index


def timing_scores(target, generated, real, simulated):
    predicted_shape = normalized(smoothed(simulated))
    return dict(**scores(target, generated),
                shape_cross_entropy_bits=float(-(real * np.log2(predicted_shape)).sum() / real.sum()),
                distance_unit_psth_rmse_hz=float(np.sqrt(np.mean((simulated - real) ** 2))),
                relative_rate_error=float(simulated.sum() / real.sum() - 1),
                absolute_rate_error=float(abs(simulated.sum() / real.sum() - 1)))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def run_pair(job):
    index, names, manifest, saved = job
    pair, tag = "/".join(names), "_".join(names)
    sessions = [load(name) for name in names]
    for session in sessions:
        assert manifest["source_sha256"][session["name"]] == session["sha256"]
    data = empirical_data(sessions)
    _, distance_for_condition = np.unique(np.unique(sessions[0]["cond"], axis=0)[:, 2], return_inverse=True)
    if set(distance_for_condition) != {0, 1, 2}:
        raise ValueError("Expected three fixation distances")
    real_spikes = crop(data["spikes"])
    weights = data["weights"]
    cells = {(group, condition): np.flatnonzero((data["groups"] == group) & (data["cond"] == condition))
             for group in range(8) for condition in range(96)}
    results, training, events, areas = [], [], [], []
    event_counts = defaultdict(list)
    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        paths = [BASE / directory / filename for directory in ("joint_fit", "unit_gain", "phase_gain")]
        for key, path in zip(("v3", "v4", "v6"), paths):
            assert sha256(path) == manifest["input_fits_sha256"][filename][key]
        split = nested_splits(data["groups"], fold)
        with np.load(paths[0]) as v3, np.load(paths[1]) as v4, np.load(paths[2]) as v6:
            for key, mask in (("train_rows", split["outer_train"]), ("test_rows", split["outer_test"])):
                np.testing.assert_array_equal(v6[key], np.flatnonzero(mask))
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
        persistence = float(saved[pair, fold, 0]["persistence"])

        def inputs(mask):
            condition, group = balanced_design(np.unique(data["groups"][mask]))
            observed = statistics(data["counts"][mask], data["cond"][mask], data["groups"][mask], weights[mask], area)
            recorded_rates = distance_curves(data["counts"][mask], distance_for_condition[data["cond"][mask]], weights[mask])
            return (condition, group, np.ones(len(group))), observed, recorded_rates

        train_design, target, real_train = inputs(split["outer_train"])
        test_design, actual, real_test = inputs(split["outer_test"])

        def draw(design, factors, offset, testing=False):
            condition, group, weight = design
            distance = distance_for_condition[condition]
            gain_seed = fold_seed + (725000 if testing else 1050000) + offset
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            innovation = np.random.default_rng(gain_seed + 2000000).normal(size=(len(normal), 2))
            gains, times = persistence_profile(normal, innovation, area, sd, baseline, phase, params, persistence)
            gains, times = adjust_schedule(gains, times, factors, distance, params)
            result = simulate(model, params, gains, times, seed=fold_seed + offset, response_envelope=response)
            counts, first = simulated_arrays(result, len(group), len(area), params)
            return (distance_curves(counts, distance, weight),
                    statistics(counts, condition, group, weight, area), first, result)

        reference = np.mean([draw(train_design, None, offset)[0] for offset in (20000, 20001)], axis=0)
        factors_by_method = dict(zip(METHODS, [None, *timing_factors(real_train, reference)]))
        checks = []
        for method, factors in factors_by_method.items():
            reps = []
            for offset in (22000, 22001):
                rates, generated, _, _ = draw(train_design, factors, offset)
                reps.append(timing_scores(target, generated, real_train, rates))
            checks.append(dict(method=method, **{key: np.mean([r[key] for r in reps]) for key in reps[0]}))
        for row in checks:
            row["eligible"] = all(row[key] <= checks[0][key] + allowance for key, allowance in GUARDS.items())
        choice = min((row for row in checks if row["eligible"]), key=lambda r: r["shape_cross_entropy_bits"])["method"]
        training.extend(dict(pair=pair, fold=fold, selected=row["method"] == choice, **row) for row in checks)

        mask = split["outer_test"]
        real_cdf = weighted_cdf(data["first"][mask], weights[mask])
        condition, group, _ = test_design
        a, b = np.unique(group)
        opposite = {a: b, b: a}
        fold_event_counts = defaultdict(list)
        for realization in (0, 1):
            for method, factors in factors_by_method.items():
                rates, generated, first, result = draw(test_design, factors, 5000 + realization, True)
                identity = dict(pair=pair, fold=fold, realization=realization, method=method)
                row, area_rows, _ = paired_results(actual, generated, real_cdf, first, test_design, area, names, result, identity)
                row.update(timing_scores(actual, generated, real_test, rates))
                if method == "v7":
                    old = saved[pair, fold, realization]
                    for key in row.keys() & old.keys() - identity.keys():
                        np.testing.assert_allclose(row[key], float(old[key]), rtol=0., atol=1e-11)
                simulated = crop(generated_spikes(result, len(condition), len(area)))
                event_values = compare(((real_spikes[i], spike, .25 * weights[i])
                                        for spike, c, g in zip(simulated, condition, group)
                                        for i in cells[opposite[g], c]), area)
                versions = (method, "v8_selected") if method == choice else (method,)
                for version in versions:
                    results.append(dict(row, method=version))
                    areas.extend(dict(x, method=version) for x in area_rows)
                    fold_event_counts[version].append(event_values)
        for version, values in fold_event_counts.items():
            totals = np.sum(values, axis=0)
            event_counts[version].append(totals)
            events.extend(score_rows(dict(pair=pair, fold=fold, method=version), totals.sum(axis=0)))
        print(pair, fold, "selected", choice, flush=True)
    return results, training, events, areas, dict(event_counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    v7 = BASE / "gain_persistence"
    manifest = json.loads((v7 / "manifest.json").read_text())
    v7_metrics = v7 / "pair_metrics.csv"
    dependencies = manifest["dependency_sha256"] | {"simulation_gain_persistence.py": manifest["script_sha256"]}
    for filename, expected in dependencies.items():
        if sha256(ROOT / "analysis" / filename) != expected:
            raise ValueError(f"Dependency {filename} differs from V7")
    saved = {(r["pair"], int(r["fold"]), int(r["realization"])): r
             for r in read_csv(v7_metrics) if r["method"] == "v7"}
    jobs = [(index, names, manifest, saved) for index, names in enumerate(PAIRS)]
    if args.jobs == 1:
        results = list(map(run_pair, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(run_pair, jobs))
    OUT.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(("pair_metrics", "training_selection", "event_folds", "area_metrics")):
        write_table(OUT / f"{name}.csv", [row for result in results for row in result[i]])
    pooled = []
    for method in (*METHODS, "v8_selected"):
        values = [np.sum(result[4][method], axis=0) for result in results]
        for names, sums in zip([*PAIRS, ("all",)], [*values, np.sum(values, axis=0)]):
            pooled.extend(score_rows(dict(pair="/".join(names), method=method), sums.sum(axis=0)))
    write_table(OUT / "event_summary.csv", pooled)
    dependencies["simulation_spike_agreement.py"] = sha256(ROOT / "analysis/simulation_spike_agreement.py")
    (OUT / "manifest.json").write_text(json.dumps(dict(
        script_sha256=sha256(__file__), dependency_sha256=dependencies,
        v7_manifest_sha256=sha256(v7 / "manifest.json"), v7_pair_metrics_sha256=sha256(v7_metrics),
        phase="0–500ms after EID118, 20ms cosine taper", smoothing_s=SMOOTH_S, rate_floor_hz=FLOOR_HZ,
        distance_shape_weight=SHRINK, log_ratio_clip=.5, update_fraction=.75, guardrails=GUARDS,
        training="Two V7 simulations estimate the baseline profiles. Fresh paired seeds score three candidates.",
        selection="Minimize train distance-conditioned temporal cross-entropy subject to guardrails.",
        seeds="V7 held-out seeds; train gain base +1050000 and spike offsets +20000/1, +22000/1",
        event_comparison="Same cross-block protocol and tolerances as spike_agreement.",
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
