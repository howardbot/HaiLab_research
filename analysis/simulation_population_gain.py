"""Fit two population gain modes to training covariance and evaluate held-out blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from paired_area_followup import PAIRS, ROOT, load
from simulation_joint_fit import (
    BIN, CENTERS, POST, balanced_design, empirical_data, nested_splits,
    sample_statistics, sha256, subset_statistics, write_table,
)
from simulation_unit_gain import adjusted_dispersion, run_trial_set, trial_model
from two_area_spiking import Parameters

IDENTITY = np.eye(2)
PROBES = (
    IDENTITY,
    np.diag([2.5, 1.]),
    np.diag([1., 2.5]),
    np.array([[1., .65], [.65, 1.]]),
)
RIDGE = .12


def population_modes(normal, area, covariance):
    """Replace only the two area-mean modes while retaining unit marginal variance."""
    membership = np.column_stack([area == i for i in (0, 1)])
    sizes = membership.sum(axis=0)
    if np.any(sizes < 2) or np.any(np.diag(covariance) >= sizes):
        raise ValueError("Population mode variance must be smaller than the area's unit count")
    if np.array_equal(covariance, IDENTITY):
        return normal
    eigenvalues, vectors = np.linalg.eigh(covariance)
    if np.any(eigenvalues <= 0):
        raise ValueError("Population mode covariance must be positive definite")
    modes = membership / np.sqrt(sizes)
    projected = normal @ modes
    residual = normal - projected @ modes.T
    rescale = np.sqrt((sizes - np.diag(covariance)) / (sizes - 1.))
    root = (vectors * np.sqrt(eigenvalues)) @ vectors.T
    return residual * (membership @ rescale) + projected @ root @ modes.T


def population_trial_model(network, fitted, condition, group, params, candidate, unit_sd, covariance, seed):
    model = trial_model(network, fitted, condition, group, params, candidate, 0., seed)
    normal = np.random.default_rng(seed).normal(size=model["targets"].shape)
    normal = population_modes(normal, network["area"], covariance)
    model["trial_gain"] = np.exp(normal * unit_sd - .5 * unit_sd ** 2)
    return model


def vector(matrix):
    return np.array([matrix[0, 0], matrix[1, 1], matrix[0, 1]])


def covariance_error(real, simulated):
    """Frobenius error after scaling by the recorded population standard deviations."""
    sd = np.sqrt(np.maximum(np.diag(real), .05))
    return float(np.linalg.norm((simulated - real) / np.outer(sd, sd)))


def fit_mode_covariance(real, probes):
    """Local response surface based on paired one-coordinate simulation probes."""
    baseline = vector(probes[0])
    slope = (np.stack([vector(p) for p in probes[1:]], axis=1) - baseline[:, None]) / [1.5, 1.5, .65]
    scale = vector(np.outer(np.sqrt(np.maximum(np.diag(real), .05)), np.sqrt(np.maximum(np.diag(real), .05))))
    weights = np.array([1., 1., np.sqrt(2.)]) / scale

    def matrix(parameters):
        cip, v3a, rho = parameters
        cross = rho * np.sqrt(cip * v3a)
        return np.array([[cip, cross], [cross, v3a]])

    def residual(parameters):
        delta = vector(matrix(parameters) - IDENTITY)
        error = baseline + slope @ delta - vector(real)
        return np.r_[weights * error, RIDGE * delta]

    result = least_squares(residual, x0=[1., 1., 0.], bounds=([.25, .25, -.75], [3.5, 3.5, .75]))
    if not result.success:
        raise RuntimeError("Mode covariance optimizer failed to converge")
    return matrix(result.x)


def fano_error(real, simulated):
    return float(np.mean(abs(np.log((simulated["fano"] + .05) / (real["fano"] + .05)))))


def calibrate_covariance(draw, target, train_curve):
    probes = []
    for mode in PROBES:
        values = [draw(mode, False, 10000 + seed)[0]["covariance"] for seed in (0, 1)]
        probes.append(np.mean(values, axis=0))
    proposed = fit_mode_covariance(target["covariance"], probes)

    # A separate paired training draw checks the full nonlinear simulation after
    # the response-surface fit. Consider a half-step if the full step is too large.
    choices = [(0., IDENTITY), (.5, .5 * IDENTITY + .5 * proposed), (1., proposed)]
    checks = []
    for fraction, mode in choices:
        stats, counts, _, _ = draw(mode, False, 12000)
        mean_error = np.sqrt(np.mean((counts.mean(axis=0)[:, POST] / BIN - train_curve[:, POST]) ** 2))
        checks.append(dict(fraction=fraction,
                           covariance_error=covariance_error(target["covariance"], stats["covariance"]),
                           adjusted_fano_error=fano_error(target, stats), unit_psth_rmse_hz=float(mean_error)))
    baseline = checks[0]
    for row in checks:
        row["eligible"] = bool(row["adjusted_fano_error"] <= baseline["adjusted_fano_error"] + .025
                               and row["unit_psth_rmse_hz"] <= baseline["unit_psth_rmse_hz"] + .15)
    index = min((i for i, row in enumerate(checks) if row["eligible"]), key=lambda i: checks[i]["covariance_error"])
    for i, row in enumerate(checks):
        row["selected"] = i == index
    return choices[index][1], checks, probes


def evaluate(draw, real, real_statistics, test_design, area, mode, pair, fold, names, realization, method):
    dispersion, counts, first, result = draw(mode, True, 5000 + realization)
    statistics = sample_statistics(counts, first, *test_design, area)
    row = dict(pair=pair, fold=fold, realization=realization, method=method,
               normalized_covariance_error=covariance_error(real["covariance"], dispersion["covariance"]),
               real_r=real_statistics["population_r"], simulated_r=statistics["population_r"],
               hazard_cap_fraction=result["hazard_cap_fraction"])
    for label, matrix in [("real", real["covariance"]), ("simulated", dispersion["covariance"])]:
        for name, value in zip(["cip_variance", "v3a_variance", "cross_covariance"], vector(matrix)):
            row[f"{label}_{name}"] = value
    areas = []
    for index, name in enumerate(names):
        units = area == index
        real_psth = real_statistics["population_psth"][index]
        simulated_psth = statistics["population_psth"][index]
        errors = abs(np.log((dispersion["fano"][units] + .05) / (real["fano"][units] + .05)))
        areas.append(dict(pair=pair, fold=fold, realization=realization, method=method, file=name,
                          population_psth_rmse_hz=float(np.sqrt(np.mean((real_psth - simulated_psth) ** 2))),
                          adjusted_fano_error=float(errors.mean()),
                          first_spike_cdf_error=float(np.mean(abs(statistics["cdf"][units] - real_statistics["cdf"][units]))),
                          unit_psth_rmse_hz=float(np.sqrt(np.mean((statistics["curve"][units][:, POST] -
                                                                   real_statistics["curve"][units][:, POST]) ** 2)))))
    return row, areas


def plot_comparison(out, pair_rows):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)
    keys = ["cip_variance", "v3a_variance", "cross_covariance"]
    for method, label, color in [("v4", "V4 unit gains", "#9d9d9d"), ("population_gain", "V5 population gains", "#007eac")]:
        rows = [row for row in pair_rows if row["method"] == method]
        for ax, key in zip(axes, keys):
            ax.scatter([r["real_" + key] for r in rows], [r["simulated_" + key] for r in rows],
                       color=color, s=25, alpha=.7, label=label)
    for ax, title in zip(axes, ["CIP population variance", "V3A population variance", "CIP–V3A covariance"]):
        low = min(ax.get_xlim()[0], ax.get_ylim()[0])
        high = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([low, high], [low, high], color=".35", lw=.8)
        ax.set(title=title, xlabel="Held-out recording (spikes²)", ylabel="Simulation (spikes²)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Population count covariance after removing condition and export block\n"
                 "Four recording pairs, four folds and two matched simulations per fold", fontsize=11)
    fig.savefig(out / "heldout_population_gain.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / "results/simulation_network"
    parser.add_argument("--v3-dir", type=Path, default=base / "joint_fit")
    parser.add_argument("--v4-dir", type=Path, default=base / "unit_gain")
    parser.add_argument("--output-dir", type=Path, default=base / "population_gain")
    args = parser.parse_args()
    out = args.output_dir
    if out.resolve() in (args.v3_dir.resolve(), args.v4_dir.resolve()):
        raise ValueError("Choose a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    v4_manifest = json.loads((args.v4_dir / "manifest.json").read_text())
    dependency_hashes = v4_manifest["dependency_sha256"] | {"simulation_unit_gain.py": v4_manifest["script_sha256"]}
    for name, expected in dependency_hashes.items():
        if sha256(ROOT / "analysis" / name) != expected:
            raise ValueError(f"Dependency {name} differs from the V4 revision")
    pair_rows, area_rows, training_rows = [], [], []
    fit_hashes = {}
    for index, names in enumerate(PAIRS):
        pair, tag = "/".join(names), "_".join(names)
        sessions = [load(name) for name in names]
        for session in sessions:
            if session["sha256"] != v4_manifest["source_sha256"][session["name"]]:
                raise ValueError(f"Recording {session['name']} differs from V4")
        data = empirical_data(sessions)
        totals = data["counts"][:, :, POST].sum(axis=2)
        for fold in range(4):
            filename = f"{tag}_fold{fold}_fit.npz"
            v3_file, v4_file = args.v3_dir / filename, args.v4_dir / filename
            v3_hash = sha256(v3_file)
            fit_hashes[filename] = sha256(v4_file)
            split = nested_splits(data["groups"], fold)
            train, test = split["outer_train"], split["outer_test"]
            with np.load(v3_file) as v3, np.load(v4_file) as v4:
                if v3_hash != v4["v3_fit_sha256"].item() or v3_hash != v4_manifest["v3_fit_sha256"][filename]:
                    raise ValueError(f"V3 fit changed for {filename}")
                params = Parameters(**json.loads(v3["parameters_json"].item()))
                candidate = {key: v3[key].item() for key in ("candidate", "gain_log_sd", "cross_scale")}
                network = {key: v3[key] for key in ("weights", "area", "labels")}
                area = network["area"]
                network["stimulus_latency_s"] = np.zeros(len(area))
                fitted = {key: v4[key] for key in ("baseline", "gain", "offsets")}
                eta, unit_sd = v4["eta"], v4["unit_gain_log_sd"]
                for key, values in [("train_rows", np.flatnonzero(train)), ("test_rows", np.flatnonzero(test)),
                                    ("times_s", CENTERS), ("labels", network["labels"])]:
                    np.testing.assert_array_equal(v4[key], values)
            fold_seed = params.seed + 10000 * index + 100 * fold

            def draw(mode, testing, seed_offset):
                condition, group, weights = test_design if testing else train_design
                gain_seed = fold_seed + (725000 if testing else 820000) + seed_offset
                model = population_trial_model(network, fitted, condition, group, params, candidate, unit_sd, mode, gain_seed)
                counts, first, result = run_trial_set(model, params, eta, fold_seed + seed_offset)
                stats = adjusted_dispersion(counts[:, :, POST].sum(axis=2), condition, group, weights, area)
                return stats, counts, first, result

            train_c, train_g = balanced_design(np.unique(data["groups"][train]))
            train_design = (train_c, train_g, np.ones(len(train_c)))
            train_curve = np.einsum("r,rut->ut", data["weights"][train], data["counts"][train]) / (data["weights"][train].sum() * BIN)
            target = adjusted_dispersion(totals[train], data["cond"][train], data["groups"][train], data["weights"][train], area)
            mode, checks, probes = calibrate_covariance(draw, target, train_curve)
            training_rows.extend(dict(pair=pair, fold=fold, **row) for row in checks)
            np.savez_compressed(out / filename, mode_covariance=mode, unit_gain_log_sd=unit_sd, eta=eta,
                                train_target_covariance=target["covariance"], probe_population_covariances=probes,
                                train_rows=np.flatnonzero(train), test_rows=np.flatnonzero(test),
                                v4_fit_sha256=np.asarray(fit_hashes[filename]))

            test_c, test_g = balanced_design(np.unique(data["groups"][test]))
            test_design = (test_c, test_g, np.ones(len(test_c)))
            real = adjusted_dispersion(totals[test], data["cond"][test], data["groups"][test], data["weights"][test], area)
            real_statistics = subset_statistics(data, test, area)
            for realization in (0, 1):
                for method, matrix in [("v4", IDENTITY), ("population_gain", mode)]:
                    row, areas = evaluate(draw, real, real_statistics, test_design, area, matrix, pair, fold, names, realization, method)
                    pair_rows.append(row)
                    area_rows.extend(areas)
            print(pair, fold, "mode covariance", vector(mode).round(3), flush=True)

    write_table(out / "pair_metrics.csv", pair_rows)
    write_table(out / "area_metrics.csv", area_rows)
    write_table(out / "training_selection.csv", training_rows)
    plot_comparison(out, pair_rows)
    manifest = dict(script_sha256=sha256(__file__), v4_fit_sha256=fit_hashes, source_sha256=v4_manifest["source_sha256"],
                    v4_manifest_sha256=sha256(args.v4_dir / "manifest.json"), dependency_sha256=dependency_hashes,
                    window_s=[0., .5], mode_probes=[p.tolist() for p in PROBES], ridge=RIDGE,
                    train_selection="paired training draw comparing identity, half-step and full-step; Fano and unit PSTH guardrails",
                    guardrail_adjusted_fano_error=.025, guardrail_unit_psth_rmse_hz=.15,
                    design="V4 unit gains and temporal drive are frozen; two area-mean gain modes are calibrated using six training groups",
                    test_realizations=2, interpretation="exploratory generative population count statistics, with fixed synthetic circuitry")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
