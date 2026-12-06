"""Test whether lower persistence of the two shared trial gain modes improves V6."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT, load
from simulation_joint_fit import (
    balanced_design, empirical_data, nested_splits, response_provider, sha256,
    simulated_arrays, weighted_cdf, write_table,
)
from simulation_phase_gain import BOUNDARIES, FADE_S, gain_profile, paired_results, scores, statistics
from simulation_population_gain import population_modes
from simulation_unit_gain import trial_model
from two_area_spiking import Parameters
from two_area_spiking_phase import simulate

GRID = (1., .67, .33, 0.)
GUARDS = dict(late_covariance_error=.04, full_covariance_error=.05,
              adjusted_fano_error=.025, unit_psth_rmse_hz=.15)


def persistence_profile(normal, innovation, area, sd, baseline, phase, params, persistence):
    """Rotate the two area modes toward independent draws only in the late phase."""
    gains, index = gain_profile(normal, area, sd, baseline, phase, params)
    if persistence == 1.:
        return gains, index

    modes = np.column_stack([area == a for a in (0, 1)])
    modes = modes / np.sqrt(modes.sum(axis=0))
    shared = (normal @ modes) @ modes.T
    private = innovation @ modes.T
    theta = np.arccos(persistence)
    timeline = list(gains)

    def append(covariance, angle):
        rotated = normal + (np.cos(angle) - 1.) * shared + np.sin(angle) * private
        latent = population_modes(rotated, area, covariance)
        timeline.append(np.exp(latent * sd - .5 * sd ** 2))
        return len(timeline) - 1

    dt = params.dt_s
    origin = params.start_s - params.burn_in_s
    late, return_to_baseline = [round((time - origin) / dt) for time in BOUNDARIES[1:]]
    fade = round(FADE_S / dt)
    index[late + fade:return_to_baseline] = append(phase[1], theta)
    for step in range(fade):
        fraction = (step + 1) / (fade + 1)
        index[late + step] = append((1 - fraction) * phase[0] + fraction * phase[1], theta * fraction)
        index[return_to_baseline + step] = append((1 - fraction) * phase[1] + fraction * baseline,
                                                 theta * (1 - fraction))
    return np.stack(timeline), index


def select_persistence(draw, real):
    checks = []
    for persistence in GRID:
        replicates = [scores(real, draw(persistence, False, 14000 + rep)[0]) for rep in (0, 1)]
        checks.append(dict(persistence=persistence, **{key: float(np.mean([row[key] for row in replicates]))
                                                      for key in replicates[0]}))
    for row in checks:
        row["eligible"] = all(row[key] <= checks[0][key] + allowance for key, allowance in GUARDS.items())
    best = min((i for i, row in enumerate(checks) if row["eligible"]),
               key=lambda i: checks[i]["cross_phase_error"])
    for i, row in enumerate(checks):
        row["selected"] = i == best
    return GRID[best], checks


def run_pair(job):
    index, names, args, previous, replay = job
    pair, tag = "/".join(names), "_".join(names)
    sessions = [load(name) for name in names]
    for session in sessions:
        if session["sha256"] != previous["source_sha256"][session["name"]]:
            raise ValueError(f"Recording {session['name']} differs from V6")
    data = empirical_data(sessions)
    pair_rows, area_rows, entries, training_rows = [], [], [], []
    input_hashes = {}
    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        paths = [directory / filename for directory in (args.v3_dir, args.v4_dir, args.v5_dir, args.v6_dir)]
        hashes = dict(zip(("v3", "v4", "v5", "v6"), map(sha256, paths)))
        if any(hashes[key] != value for key, value in previous["fit_sha256"][filename].items()):
            raise ValueError(f"Earlier fit ancestry differs for {filename}")
        input_hashes[filename] = hashes
        split = nested_splits(data["groups"], fold)
        train, test = split["outer_train"], split["outer_test"]
        with np.load(paths[0]) as v3, np.load(paths[1]) as v4, np.load(paths[3]) as v6:
            if hashes["v5"] != v6["v5_fit_sha256"].item():
                raise ValueError(f"V6 fit ancestry differs for {filename}")
            for fit in (v4, v6):
                np.testing.assert_array_equal(fit["train_rows"], np.flatnonzero(train))
                np.testing.assert_array_equal(fit["test_rows"], np.flatnonzero(test))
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

        def designs(mask):
            condition, group = balanced_design(np.unique(data["groups"][mask]))
            real = statistics(data["counts"][mask], data["cond"][mask], data["groups"][mask],
                              data["weights"][mask], area)
            return (condition, group, np.ones(len(condition))), real

        train_design, target = designs(train)
        test_design, real = designs(test)

        def draw(persistence, testing, offset):
            condition, group, weights = test_design if testing else train_design
            gain_seed = fold_seed + (725000 if testing else 950000) + offset
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            # Independent of the existing trial-gain and spike streams.
            innovation = np.random.default_rng(gain_seed + 2000000).normal(size=(len(normal), 2))
            gains, times = persistence_profile(normal, innovation, area, sd, baseline, phase, params, persistence)
            result = simulate(model, params, gains, times, seed=fold_seed + offset, response_envelope=response)
            counts, first = simulated_arrays(result, *model["targets"].shape, params)
            return statistics(counts, condition, group, weights, area), first, result

        selected, checks = select_persistence(draw, target)
        training_rows.extend(dict(pair=pair, fold=fold, **row) for row in checks)
        real_cdf = weighted_cdf(data["first"][test], data["weights"][test])
        for realization in (0, 1):
            reference = None
            for method, persistence in (("v6", 1.), ("v7", selected)):
                if method == "v7" and persistence == 1.:
                    simulated, first, result = reference
                else:
                    simulated, first, result = draw(persistence, True, 5000 + realization)
                if method == "v6":
                    reference = simulated, first, result
                else:
                    np.testing.assert_array_equal(simulated["covariance"][:2, :2], reference[0]["covariance"][:2, :2])
                identity = dict(pair=pair, fold=fold, realization=realization, method=method, persistence=persistence)
                row, areas, covariance_entries = paired_results(real, simulated, real_cdf, first, test_design,
                                                                  area, names, result, identity)
                if method == "v6":
                    saved = replay[(pair, fold, realization)]
                    for key in row.keys() - identity.keys():
                        np.testing.assert_allclose(row[key], float(saved[key]), rtol=0., atol=1e-11,
                                                   err_msg=f"V6 replay differs for {identity}, {key}")
                pair_rows.append(row)
                area_rows.extend(areas)
                entries.extend(covariance_entries)
        print(pair, fold, "selected persistence", selected, flush=True)
    return pair_rows, area_rows, entries, training_rows, input_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / "results/simulation_network"
    parser.add_argument("--v3-dir", type=Path, default=base / "joint_fit")
    parser.add_argument("--v4-dir", type=Path, default=base / "unit_gain")
    parser.add_argument("--v5-dir", type=Path, default=base / "population_gain")
    parser.add_argument("--v6-dir", type=Path, default=base / "phase_gain")
    parser.add_argument("--output-dir", type=Path, default=base / "gain_persistence")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    out = args.output_dir
    if out.resolve() in [d.resolve() for d in (args.v3_dir, args.v4_dir, args.v5_dir, args.v6_dir)]:
        raise ValueError("Choose a separate output directory")
    previous_path = args.v6_dir / "manifest.json"
    previous = json.loads(previous_path.read_text())
    dependencies = previous["dependency_sha256"] | {"simulation_phase_gain.py": previous["script_sha256"]}
    for filename, expected in dependencies.items():
        if sha256(ROOT / "analysis" / filename) != expected:
            raise ValueError(f"Dependency {filename} differs from the V6 revision")
    replay_path = args.v6_dir / "pair_metrics.csv"
    with replay_path.open(newline="") as stream:
        replay = {(row["pair"], int(row["fold"]), int(row["realization"])): row
                  for row in csv.DictReader(stream) if row["method"] == "v6"}
    jobs = [(index, names, args, previous, replay) for index, names in enumerate(PAIRS)]
    if args.jobs == 1:
        results = list(map(run_pair, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(run_pair, jobs))
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(("pair_metrics", "area_metrics", "covariance_entries", "training_selection")):
        write_table(out / f"{name}.csv", [row for result in results for row in result[i]])
    manifest = dict(script_sha256=sha256(__file__), dependency_sha256=dependencies,
                    input_fits_sha256={name: hashes for result in results for name, hashes in result[4].items()},
                    source_sha256=previous["source_sha256"], v6_manifest_sha256=sha256(previous_path),
                    v6_pair_metrics_sha256=sha256(replay_path), persistence_grid=GRID, guardrails=GUARDS,
                    training_spike_offsets=[14000, 14001], training_gain_seed_offset=950000,
                    heldout_seeds="same as V6; innovation seed adds 2000000 to gain seed",
                    design="Two shared area modes rotate toward independent innovations during late stimulus phase. "
                           "V6 covariance schedule, unit SD and recurrent circuit are frozen.",
                    selection="Minimize cross-phase covariance error on six training groups. Ties favor larger persistence.",
                    validation="32 V6 held-out metric rows replayed; V7 early covariance unchanged in every replay")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
