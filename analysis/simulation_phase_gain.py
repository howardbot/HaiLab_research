"""Fit two stimulus-phase population gain covariances and score held-out blocks."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from paired_area_followup import PAIRS, ROOT, load
from simulation_joint_fit import (
    BIN, CENTERS, POST, balanced_design, empirical_data, nested_splits,
    response_provider, sha256, simulated_arrays, weighted_cdf, write_table,
)
from simulation_population_gain import covariance_error, fano_error, population_modes, vector
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals
from simulation_unit_gain import trial_model
from two_area_spiking import Parameters
from two_area_spiking_phase import simulate

BOUNDARIES = (0., .15, .5)
FADE_S = .02
WINDOWS = tuple((CENTERS >= lo) & (CENTERS < hi) for lo, hi in zip(BOUNDARIES[:-1], BOUNDARIES[1:]))
TRANSITION = (CENTERS >= .13) & (CENTERS < .19)
SUM_PHASES = np.column_stack((np.eye(2), np.eye(2)))
LOWER = np.tile([.25, .25, -.75], 2)
UPPER = np.tile([3.5, 3.5, .75], 2)
PROBE_STEPS = np.tile([.75, .75, .35], 2)
RIDGE = .12
GUARDS = dict(adjusted_fano_error=.025, unit_psth_rmse_hz=.15,
              cross_phase_error=.05, full_covariance_error=.08)


def gain_profile(normal, area, unit_sd, baseline, phase, params):
    """Piecewise covariance with linear ramps, using one draw per trial throughout."""
    dt = params.dt_s
    start = params.start_s - params.burn_in_s
    length = round((params.end_s - start) / dt)
    fade = round(FADE_S / dt)
    gain_index = np.zeros(length, dtype=np.intp)
    matrices = [baseline, *phase]
    # Leave all prestimulus steps at baseline. Return to baseline after the late window.
    for previous, following, boundary in zip((0, 1, 2), (1, 2, 0), BOUNDARIES):
        first = round((boundary - start) / dt)
        gain_index[first:] = following
        if np.array_equal(matrices[previous], matrices[following]):
            continue
        for step in range(fade):
            fraction = (step + 1) / (fade + 1)
            gain_index[first + step] = len(matrices)
            matrices.append((1 - fraction) * matrices[previous] + fraction * matrices[following])
    centered = [population_modes(normal, area, matrix) for matrix in matrices]
    gains = np.exp(np.stack(centered) * unit_sd - .5 * unit_sd ** 2)
    return gains, gain_index


def statistics(counts, condition, group, weights, area):
    """Residual counts ordered early CIP, early V3A, late CIP, late V3A."""
    totals = np.stack([counts[:, :, window].sum(axis=2) for window in WINDOWS], axis=1)
    cells, cc, gg, ww = collapse_group_condition_cells(totals.reshape(len(counts), -1),
                                                        condition, group, weights)
    nc, ng = len(np.unique(cc)), len(np.unique(gg))
    if len(cells) != nc * ng or min(nc, ng) < 2:
        raise ValueError("Phase covariance requires complete condition-by-block cells")
    dof = (nc - 1) * (ng - 1)
    residual = condition_group_residuals(cells, cc, gg, ww).reshape(len(cells), 2, len(area))
    population = np.stack([residual[:, :, area == a].mean(axis=2) for a in (0, 1)], axis=2)
    population = population.reshape(len(cells), 4)
    covariance = population.T @ population / dof
    full_covariance = SUM_PHASES @ covariance @ SUM_PHASES.T
    mean = cells.mean(axis=0).reshape(2, len(area)).sum(axis=0)
    variance = np.sum(residual.sum(axis=1) ** 2, axis=0) / dof
    fano = np.divide(variance, mean, out=np.full_like(mean, np.nan), where=mean > 0)
    curve = np.einsum("r,rut->ut", weights / weights.sum(), counts) / BIN
    return dict(covariance=covariance, full_covariance=full_covariance, fano=fano, curve=curve)


def scores(real, simulated):
    reference = real["covariance"]
    sd = np.sqrt(np.maximum(np.diag(reference), .05))
    error = (simulated["covariance"] - reference) / np.outer(sd, sd)
    return dict(phase_covariance_error=float(np.linalg.norm(error)),
                early_covariance_error=float(np.linalg.norm(error[:2, :2])),
                late_covariance_error=float(np.linalg.norm(error[2:, 2:])),
                cross_phase_error=float(np.linalg.norm(error[:2, 2:])),
                full_covariance_error=covariance_error(real["full_covariance"], simulated["full_covariance"]),
                adjusted_fano_error=fano_error(real, simulated),
                unit_psth_rmse_hz=rmse(real["curve"][:, POST] - simulated["curve"][:, POST]))


def rmse(values):
    return float(np.sqrt(np.mean(values ** 2)))


def matrices(parameters):
    cip, v3a, rho = np.asarray(parameters).reshape(2, 3).T
    cross = rho * np.sqrt(cip * v3a)
    return np.stack((np.column_stack((cip, cross)), np.column_stack((cross, v3a))), axis=1)


def calibrate(draw, baseline, target):
    start = np.tile([baseline[0, 0], baseline[1, 1],
                     baseline[0, 1] / np.sqrt(baseline[0, 0] * baseline[1, 1])], 2)
    start = np.clip(start, LOWER, UPPER)
    direction = np.where(UPPER - start >= start - LOWER, 1., -1.)
    steps = direction * PROBE_STEPS
    probe_points = [start, *[start + step for step in np.diag(steps)]]
    probe_modes = [np.stack((baseline, baseline)), *map(matrices, probe_points[1:])]
    probes = np.array([np.mean([draw(mode, False, 10000 + rep)[0]["covariance"] for rep in (0, 1)], axis=0)
                       for mode in probe_modes])
    slope = (probes[1:] - probes[0]) / steps[:, None, None]
    reference = target["covariance"]
    sd = np.sqrt(np.maximum(np.diag(reference), .05))
    scale = np.outer(sd, sd)

    def residual(point):
        delta = point - start
        error = probes[0] + np.einsum("k,kij->ij", delta, slope) - reference
        return np.r_[(error / scale).ravel(), RIDGE * delta]

    optimum = least_squares(residual, start, bounds=(LOWER, UPPER))
    if not optimum.success:
        raise RuntimeError("Phase covariance optimizer failed to converge")
    proposed = matrices(optimum.x)
    choices = [np.stack((baseline, baseline)), .5 * baseline + .5 * proposed, proposed]
    checks = []
    for fraction, mode in zip((0., .5, 1.), choices):
        replicates = [scores(target, draw(mode, False, 12000 + rep)[0]) for rep in (0, 1)]
        mean_scores = {key: float(np.mean([row[key] for row in replicates])) for key in replicates[0]}
        checks.append(dict(fraction=fraction, **mean_scores))
    for row in checks:
        row["eligible"] = all(row[key] <= checks[0][key] + allowance for key, allowance in GUARDS.items())
    best = min((i for i, row in enumerate(checks) if row["eligible"]),
               key=lambda i: checks[i]["phase_covariance_error"])
    for i, row in enumerate(checks):
        row["selected"] = i == best
    return choices[best], checks, probes, probe_points


def paired_results(real, simulated, real_cdf, first, design, area, names, result, identity):
    row = dict(identity, **scores(real, simulated), hazard_cap_fraction=result["hazard_cap_fraction"])
    for label, stats in (("real", real), ("simulated", simulated)):
        full = stats["full_covariance"]
        for name, value in zip(("cip_variance", "v3a_variance", "cross_covariance"), vector(full)):
            row[f"{label}_{name}"] = value
        row[f"{label}_r"] = full[0, 1] / np.sqrt(full[0, 0] * full[1, 1])
    names_by_phase = ("early_cip", "early_v3a", "late_cip", "late_v3a")
    entries = [dict(identity, variable_1=names_by_phase[i], variable_2=names_by_phase[j],
                    real=real["covariance"][i, j], simulated=simulated["covariance"][i, j])
               for i, j in zip(*np.triu_indices(4))]
    sim_cdf = weighted_cdf(first, design[2])
    area_rows = []
    for index, name in enumerate(names):
        units = area == index
        curve_error = simulated["curve"][units] - real["curve"][units]
        stats = {key: dict(fano=data["fano"][units]) for key, data in (("real", real), ("simulated", simulated))}
        area_rows.append(dict(identity, file=name,
                              population_psth_rmse_hz=rmse(curve_error.mean(axis=0)[POST]),
                              unit_psth_rmse_hz=rmse(curve_error[:, POST]),
                              transition_unit_psth_rmse_hz=rmse(curve_error[:, TRANSITION]),
                              adjusted_fano_error=fano_error(stats["real"], stats["simulated"]),
                              first_spike_cdf_error=float(np.mean(abs(sim_cdf[units] - real_cdf[units])))))
    return row, area_rows, entries


def run_pair(job):
    index, names, args, manifests, saved = job
    pair, tag = "/".join(names), "_".join(names)
    v4_manifest, v5_manifest = manifests
    sessions = [load(name) for name in names]
    for session in sessions:
        if session["sha256"] != v5_manifest["source_sha256"][session["name"]]:
            raise ValueError(f"Recording {session['name']} differs from V5")
    data = empirical_data(sessions)
    pair_rows, area_rows, entries, training_rows = [], [], [], []
    hashes = {}
    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        v3_file, v4_file, v5_file = [directory / filename for directory in (args.v3_dir, args.v4_dir, args.v5_dir)]
        file_hashes = [sha256(path) for path in (v3_file, v4_file, v5_file)]
        hashes[filename] = dict(zip(("v3", "v4", "v5"), file_hashes))
        if (file_hashes[0] != v4_manifest["v3_fit_sha256"][filename]
                or file_hashes[1] != v5_manifest["v4_fit_sha256"][filename]):
            raise ValueError(f"V3 or V4 fit changed for {filename}")
        split = nested_splits(data["groups"], fold)
        train, test = split["outer_train"], split["outer_test"]
        with np.load(v3_file) as v3, np.load(v4_file) as v4, np.load(v5_file) as v5:
            if file_hashes[:2] != [v4["v3_fit_sha256"].item(), v5["v4_fit_sha256"].item()]:
                raise ValueError(f"Fit ancestry differs for {filename}")
            params = Parameters(**json.loads(v3["parameters_json"].item()))
            candidate = {key: v3[key].item() for key in ("candidate", "gain_log_sd", "cross_scale")}
            network = {key: v3[key] for key in ("weights", "area", "labels")}
            area = network["area"]
            network["stimulus_latency_s"] = np.zeros(len(area))
            fitted = {key: v4[key] for key in ("baseline", "gain", "offsets")}
            eta, unit_sd, baseline = v5["eta"], v5["unit_gain_log_sd"], v5["mode_covariance"]
            for fit in (v4, v5):
                np.testing.assert_array_equal(fit["train_rows"], np.flatnonzero(train))
                np.testing.assert_array_equal(fit["test_rows"], np.flatnonzero(test))
            for key in ("eta", "unit_gain_log_sd"):
                np.testing.assert_array_equal(v4[key], v5[key])
            np.testing.assert_array_equal(v4["times_s"], CENTERS)
            np.testing.assert_array_equal(v4["labels"], network["labels"])
        fold_seed = params.seed + 10000 * index + 100 * fold
        response = response_provider(eta)

        def draw(mode, testing, offset):
            condition, group, weights = test_design if testing else train_design
            gain_seed = fold_seed + (725000 if testing else 890000) + offset
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            gains, times = gain_profile(normal, area, unit_sd, baseline, mode, params)
            result = simulate(model, params, gains, times, seed=fold_seed + offset, response_envelope=response)
            counts, first = simulated_arrays(result, *model["targets"].shape, params)
            return statistics(counts, condition, group, weights, area), first, result

        train_c, train_g = balanced_design(np.unique(data["groups"][train]))
        train_design = (train_c, train_g, np.ones(len(train_c)))
        target = statistics(data["counts"][train], data["cond"][train], data["groups"][train],
                            data["weights"][train], area)
        phase, checks, probes, points = calibrate(draw, baseline, target)
        training_rows.extend(dict(pair=pair, fold=fold, **row) for row in checks)
        np.savez_compressed(args.output_dir / filename, phase_covariance=phase, baseline_covariance=baseline,
                            train_target_covariance=target["covariance"], probe_covariances=probes,
                            probe_parameters=points, train_rows=np.flatnonzero(train), test_rows=np.flatnonzero(test),
                            v5_fit_sha256=np.asarray(file_hashes[2]))

        test_c, test_g = balanced_design(np.unique(data["groups"][test]))
        test_design = (test_c, test_g, np.ones(len(test_c)))
        real = statistics(data["counts"][test], data["cond"][test], data["groups"][test], data["weights"][test], area)
        real_cdf = weighted_cdf(data["first"][test], data["weights"][test])
        for realization in (0, 1):
            for method, mode in (("v5", np.stack((baseline, baseline))), ("v6", phase)):
                simulated, first, result = draw(mode, True, 5000 + realization)
                identity = dict(pair=pair, fold=fold, realization=realization, method=method)
                row, areas, covariance_entries = paired_results(real, simulated, real_cdf, first, test_design,
                                                                  area, names, result, identity)
                if method == "v5":
                    previous = saved[(pair, fold, realization)]
                    for key in ("real_cip_variance", "real_v3a_variance", "real_cross_covariance",
                                "simulated_cip_variance", "simulated_v3a_variance", "simulated_cross_covariance",
                                "simulated_r", "hazard_cap_fraction"):
                        np.testing.assert_allclose(row[key], float(previous[key]), rtol=0., atol=1e-11,
                                                   err_msg=f"V5 replay differs for {identity}, {key}")
                pair_rows.append(row)
                area_rows.extend(areas)
                entries.extend(covariance_entries)
        fraction = next(row["fraction"] for row in checks if row["selected"])
        print(pair, fold, "selected phase fit fraction", fraction, flush=True)
    return pair_rows, area_rows, entries, training_rows, hashes


def plot_results(out, rows):
    import matplotlib.pyplot as plt

    keys = ("early_covariance_error", "late_covariance_error", "cross_phase_error", "full_covariance_error")
    titles = ("Early 0–150 ms", "Late 150–500 ms", "Early × late", "Full 0–500 ms")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), constrained_layout=True, sharey=True)
    x = np.arange(len(PAIRS))
    for ax, title, key in zip(axes, titles, keys):
        for method, label, shift, color in (("v5", "V5 constant gain", -.16, ".58"),
                                            ("v6", "V6 phase gain", .16, "#087e9f")):
            values = [[row[key] for row in rows if row["pair"] == "/".join(names) and row["method"] == method]
                      for names in PAIRS]
            ax.bar(x + shift, np.mean(values, axis=1), width=.31, color=color, label=label)
        ax.set(title=title, xticks=x, xticklabels=[1, 2, 3, 4], xlabel="Recording pair")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Normalized covariance error")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("CIP–V3A covariance on held-out blocks\nFour folds and two matched simulations per pair")
    fig.savefig(out / "heldout_phase_gain.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / "results/simulation_network"
    parser.add_argument("--v3-dir", type=Path, default=base / "joint_fit")
    parser.add_argument("--v4-dir", type=Path, default=base / "unit_gain")
    parser.add_argument("--v5-dir", type=Path, default=base / "population_gain")
    parser.add_argument("--output-dir", type=Path, default=base / "phase_gain")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    directories = args.v3_dir, args.v4_dir, args.v5_dir
    out = args.output_dir
    if out.resolve() in [directory.resolve() for directory in directories]:
        raise ValueError("Choose a separate output directory")
    manifest_paths = [directory / "manifest.json" for directory in directories[1:]]
    v4, v5 = [json.loads(path.read_text()) for path in manifest_paths]
    if sha256(manifest_paths[0]) != v5["v4_manifest_sha256"]:
        raise ValueError("V4 manifest differs from the one used by V5")
    dependencies = v5["dependency_sha256"] | {"simulation_population_gain.py": v5["script_sha256"]}
    for name, expected in dependencies.items():
        if sha256(ROOT / "analysis" / name) != expected:
            raise ValueError(f"Dependency {name} differs from the V5 revision")
    with (args.v5_dir / "pair_metrics.csv").open(newline="") as f:
        saved = {(row["pair"], int(row["fold"]), int(row["realization"])): row
                 for row in csv.DictReader(f) if row["method"] == "population_gain"}
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(index, names, args, (v4, v5), saved) for index, names in enumerate(PAIRS)]
    if args.jobs == 1:
        results = list(map(run_pair, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(run_pair, jobs))
    pair_rows, area_rows, entries, train_rows = [[row for result in results for row in result[i]] for i in range(4)]
    write_table(out / "pair_metrics.csv", pair_rows)
    write_table(out / "area_metrics.csv", area_rows)
    write_table(out / "covariance_entries.csv", entries)
    write_table(out / "training_selection.csv", train_rows)
    plot_results(out, pair_rows)
    dependencies.update({name: sha256(ROOT / "analysis" / name)
                         for name in ("paired_area_followup.py", "two_area_spiking_phase.py")})
    fit_hashes = {key: value for result in results for key, value in result[4].items()}
    manifest = dict(script_sha256=sha256(__file__), dependency_sha256=dependencies, fit_sha256=fit_hashes,
                    source_sha256=v5["source_sha256"], v5_manifest_sha256=sha256(manifest_paths[1]),
                    v5_pair_metrics_sha256=sha256(args.v5_dir / "pair_metrics.csv"),
                    boundaries_s=BOUNDARIES, ramp_s=FADE_S, probes=PROBE_STEPS.tolist(),
                    parameter_lower=LOWER.tolist(), parameter_upper=UPPER.tolist(), ridge=RIDGE, guardrails=GUARDS,
                    transition_psth_window_s=[.13, .19], training_simulations_per_fold=20, test_realizations=2,
                    training_seeds="fold seed +10000/+10001 for probes and +12000/+12001 for selection",
                    gain_seeds="training fold seed +890000 + spike seed offset; test same as V5",
                    v5_replay="32/32 held-out full-window count covariances, population r, and cap fractions matched",
                    design="shared trial draw; phase-varying mode covariance; V5 covariance outside training windows after ramps")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
