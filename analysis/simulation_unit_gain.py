"""Calibrate per-unit trial gain against training count dispersion, then score held-out blocks."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from paired_area_followup import PAIRS, ROOT, load
from simulation_joint_fit import (
    BIN, CENTERS, POST, balanced_design, empirical_data, evaluation_rows,
    generated_spikes, nested_splits, response_provider, sample_statistics,
    set_design, sha256, simulated_arrays, subset_statistics, write_table,
)
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals
from two_area_spiking import Parameters, simulate


PROBE_SD = .55
MAX_SD = .65
PROBE_SEEDS = (0, 1)


def adjusted_dispersion(totals, condition, group, weights, area):
    """Use the same complete condition-by-block cells for variance and covariance."""
    counts, cond, groups, cell_weights = collapse_group_condition_cells(totals, condition, group, weights)
    n_conditions, n_groups = len(np.unique(cond)), len(np.unique(groups))
    if len(counts) != n_conditions * n_groups or min(n_conditions, n_groups) < 2:
        raise ValueError("Dispersion requires at least two complete condition-by-block repeats")
    dof = (n_conditions - 1) * (n_groups - 1)
    residual = condition_group_residuals(counts, cond, groups, cell_weights)
    mean = counts.mean(axis=0)
    variance = np.sum(residual ** 2, axis=0) / dof
    fano = np.divide(variance, mean, out=np.full_like(mean, np.nan), where=mean > 0)
    population = np.column_stack([residual[:, area == index].mean(axis=1) for index in (0, 1)])
    covariance = population.T @ population / dof
    return dict(mean=mean, variance=variance, fano=fano, covariance=covariance)


def unit_gain_update(target, zero_fano, probe_fano, old_sd):
    """Interpolate over gain variance with a count-scaled slope prior and shrinkage."""
    mean = target["mean"]
    raw_slope = (probe_fano - zero_fano) / np.expm1(PROBE_SD ** 2)
    count_slope = np.maximum(mean, .25)
    usable = np.isfinite(raw_slope) & (raw_slope > 0)
    slope = np.where(usable, .7 * raw_slope + .3 * count_slope, count_slope)
    prior = np.expm1(old_sd ** 2)
    target_variance = np.clip((target["fano"] - zero_fano) / slope, 0., np.expm1(MAX_SD ** 2))
    strength = .85 * mean / (mean + 2.)
    estimate = prior + strength * (target_variance - prior)
    estimate = np.where(np.isfinite(estimate), estimate, prior)
    return np.sqrt(np.log1p(estimate)), raw_slope


def trial_model(network, fitted, condition, group, params, candidate, sd, gain_seed):
    model = set_design(network, fitted, condition, group, params,
                       dict(candidate, gain_log_sd=0.), gain_seed)
    normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
    model["trial_gain"] = np.exp(normal * sd - .5 * np.asarray(sd) ** 2)
    return model


def run_trial_set(model, params, eta, seed):
    result = simulate(model, params, "both", seed=seed, response_envelope=response_provider(eta))
    counts, first = simulated_arrays(result, *model["targets"].shape, params)
    return counts, first, result


def fit_gain(network, fitted, eta, condition, group, params, candidate, training_target, fold_seed):
    """Use paired training simulations at zero and probe gain, with fixed graph and drive."""
    estimates = []
    weight = np.ones(len(group))
    for sd in (0., PROBE_SD):
        curves = []
        for index in PROBE_SEEDS:
            model = trial_model(network, fitted, condition, group, params, candidate, sd,
                                fold_seed + 800000 + index)
            counts, _, _ = run_trial_set(model, params, eta, fold_seed + 8000 + index)
            stat = adjusted_dispersion(counts[:, :, POST].sum(axis=2), condition, group, weight,
                                       network["area"])
            curves.append(stat["fano"])
        estimates.append(np.mean(curves, axis=0))
    sd, slope = unit_gain_update(training_target, *estimates, candidate["gain_log_sd"])

    # Mean-one gains can change mean output through the nonlinear network. Restore
    # the train-only temporal target with two bounded updates using a fresh seed.
    model = trial_model(network, fitted, condition, group, params, candidate, sd, fold_seed + 810000)
    eta = eta.copy()
    for _ in range(2):
        counts, _, _ = run_trial_set(model, params, eta, fold_seed + 9000)
        error = fitted["target_curve"] - counts.mean(axis=0) / BIN
        correction = gaussian_filter1d(error, sigma=.006 / BIN, axis=1, mode="nearest")
        eta[:, CENTERS >= 0] += np.clip(.65 * correction[:, CENTERS >= 0], -50., 50.)
    return sd, eta, estimates, slope


def plot_results(directory, rows, pair_rows):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    for method, label, color in [("v3", "V3 shared gain scale", "#a0a0a0"),
                                 ("unit_gain", "V4 unit gain scales", "#087e9f")]:
        area_data = [row for row in rows if row["method"] == method]
        pair_data = [row for row in pair_rows if row["method"] == method]
        for ax, data, key in [(axes[0], area_data, "median_adjusted_fano"),
                              (axes[1], pair_data, "adjusted_population_r"),
                              (axes[2], pair_data, "residual_cross_covariance")]:
            ax.scatter([row[f"real_{key}"] for row in data], [row[f"sim_{key}"] for row in data],
                       color=color, label=label, s=20, alpha=.65)
    for ax, title in zip(axes, ["Unit dispersion (area median)", "Population correlation", "Population covariance (spikes²)"]):
        lower = min(ax.get_xlim()[0], ax.get_ylim()[0])
        upper = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lower, upper], [lower, upper], color="black", alpha=.5, lw=.8)
        ax.set(title=title, xlabel="Held-out recording", ylabel="Simulation")
    axes[0].legend(fontsize=8)
    fig.suptitle("Response statistics after removing stimulus condition and export block\n"
                 "Each point uses one outer fold and simulation realization", fontsize=12)
    fig.savefig(directory / "heldout_unit_gain.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-dir", type=Path, default=ROOT / "results/simulation_network/joint_fit")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/simulation_network/unit_gain")
    args = parser.parse_args()
    out = args.output_dir
    if out.resolve() == args.v3_dir.resolve():
        raise ValueError("Choose a separate output directory for the per-unit fit")
    out.mkdir(parents=True, exist_ok=True)
    baseline_manifest = json.loads((args.v3_dir / "manifest.json").read_text())
    for name, expected in baseline_manifest["dependency_sha256"].items():
        if sha256(ROOT / "analysis" / name) != expected:
            raise ValueError(f"Dependency {name} differs from the revision used by V3")
    area_rows, pair_rows, unit_rows, gain_rows = [], [], [], []
    source_hashes, fit_hashes = {}, {}

    for index, names in enumerate(PAIRS):
        pair, tag = "/".join(names), "_".join(names)
        sessions = [load(name) for name in names]
        for session in sessions:
            name = session["name"]
            if session["sha256"] != baseline_manifest["source_sha256"][name]:
                raise ValueError(f"Recording {name} differs from the data used by V3")
            source_hashes[name] = session["sha256"]
        data = empirical_data(sessions)
        for fold in range(4):
            fit_path = args.v3_dir / f"{tag}_fold{fold}_fit.npz"
            fit_hashes[fit_path.name] = sha256(fit_path)
            with np.load(fit_path) as saved:
                params = Parameters(**json.loads(saved["parameters_json"].item()))
                candidate = {key: saved[key].item() for key in ("candidate", "gain_log_sd", "cross_scale")}
                network = {key: saved[key] for key in ("weights", "area", "labels")}
                network["stimulus_latency_s"] = np.zeros(len(network["area"]))  # trained response callback contains its own timing
                fitted = {key: saved[key] for key in ("baseline", "gain", "offsets")}
                fitted["target_curve"] = saved["train_target_curve"]
                eta = saved["eta"]
                split = nested_splits(data["groups"], fold)
                train, test = split["outer_train"], split["outer_test"]
                np.testing.assert_array_equal(np.flatnonzero(train), saved["train_rows"])
                np.testing.assert_array_equal(np.flatnonzero(test), saved["test_rows"])
                np.testing.assert_array_equal(CENTERS, saved["times_s"])
            area = network["area"]
            totals = data["counts"][:, :, POST].sum(axis=2)
            target = adjusted_dispersion(totals[train], data["cond"][train], data["groups"][train], data["weights"][train], area)
            train_c, train_g = balanced_design(np.unique(data["groups"][train]))
            seed = params.seed + 10000 * index + 100 * fold
            sd, new_eta, probes, slopes = fit_gain(network, fitted, eta, train_c, train_g, params, candidate, target, seed)
            np.savez_compressed(out / f"{tag}_fold{fold}_fit.npz", **fitted, eta=new_eta, times_s=CENTERS,
                                unit_gain_log_sd=sd, labels=network["labels"], train_rows=np.flatnonzero(train),
                                test_rows=np.flatnonzero(test), v3_fit_sha256=np.asarray(fit_hashes[fit_path.name]))
            for unit, label in enumerate(network["labels"]):
                gain_rows.append(dict(pair=pair, fold=fold, unit=label, v3_log_sd=candidate["gain_log_sd"],
                                      unit_log_sd=sd[unit], real_train_adjusted_fano=target["fano"][unit],
                                      zero_probe_fano=probes[0][unit], high_probe_fano=probes[1][unit],
                                      raw_probe_slope=slopes[unit]))

            real = subset_statistics(data, test, area, isi=True)
            real_disp = adjusted_dispersion(totals[test], data["cond"][test], data["groups"][test], data["weights"][test], area)
            test_c, test_g = balanced_design(np.unique(data["groups"][test]))
            test_weights = np.ones(len(test_c))
            for realization in range(2):
                spike_seed, gain_seed = seed + 5000 + realization, seed + 730000 + realization
                for method, shape, gain in [("v3", eta, candidate["gain_log_sd"]), ("unit_gain", new_eta, sd)]:
                    model = trial_model(network, fitted, test_c, test_g, params, candidate, gain, gain_seed)
                    counts, first, result = run_trial_set(model, params, shape, spike_seed)
                    if method == "v3" and fold == 0 and realization == 0:
                        with np.load(args.v3_dir / f"{tag}_joint_fit_example_spikes.npz") as old:
                            for key in ("trial", "unit", "sample_index"):
                                np.testing.assert_array_equal(result[key], old[key], err_msg=f"V3 replay {pair}")
                    sim = sample_statistics(counts, first, test_c, test_g, test_weights, area,
                                            spikes=generated_spikes(result, *model["targets"].shape),
                                            refractory_s=params.refractory_s)
                    sim["hazard_cap_fraction"] = result["hazard_cap_fraction"]
                    disp = adjusted_dispersion(counts[:, :, POST].sum(axis=2), test_c, test_g, test_weights, area)
                    errors = np.abs(np.log((disp["fano"] + .05) / (real_disp["fano"] + .05)))
                    ar, ur = evaluation_rows(pair, names, network, real, sim, method, fold, realization,
                                             candidate["candidate"], spike_seed)
                    for a, row in enumerate(ar):
                        take = area == a
                        row.update(real_median_adjusted_fano=float(np.median(real_disp["fano"][take])),
                                   sim_median_adjusted_fano=float(np.median(disp["fano"][take])),
                                   adjusted_fano_abs_log_error=float(errors[take].mean()))
                    for unit, row in enumerate(ur):
                        for key in ("mean", "variance", "fano"):
                            row[f"real_adjusted_{key}"] = real_disp[key][unit]
                            row[f"sim_adjusted_{key}"] = disp[key][unit]
                        row["adjusted_fano_abs_log_error"] = errors[unit]
                    row = dict(pair=pair, fold=fold, method=method, realization=realization,
                               real_adjusted_population_r=real["population_r"], sim_adjusted_population_r=sim["population_r"])
                    for prefix, statistic in [("real", real_disp), ("sim", disp)]:
                        cov = statistic["covariance"]
                        row.update({f"{prefix}_residual_cross_covariance": cov[0, 1],
                                    f"{prefix}_residual_cip_variance": cov[0, 0], f"{prefix}_residual_v3a_variance": cov[1, 1]})
                    area_rows.extend(ar)
                    unit_rows.extend(ur)
                    pair_rows.append(row)
            print(pair, fold, f"per-unit log-SD range {sd.min():.3f}–{sd.max():.3f}", flush=True)

    for name, rows in [("area_metrics", area_rows), ("unit_metrics", unit_rows),
                       ("pair_metrics", pair_rows), ("training_gains", gain_rows)]:
        write_table(out / f"{name}.csv", rows)
    plot_results(out, area_rows, pair_rows)
    manifest = dict(source_sha256=source_hashes, v3_fit_sha256=fit_hashes,
                    script_sha256=sha256(__file__), v3_manifest_sha256=sha256(args.v3_dir / "manifest.json"),
                    dependency_sha256={name: sha256(ROOT / "analysis" / name) for name in
                                       ("simulation_joint_fit.py", "simulation_statistics.py", "two_area_spiking.py")},
                    gain_probe_log_sd=PROBE_SD, max_gain_log_sd=MAX_SD, probe_realizations=list(PROBE_SEEDS),
                    post_onset_mean_updates=2, score_window_s=[0, .5], test_realizations=2,
                    dispersion="additive condition and block residual variance divided by raw mean count",
                    design="reuse saved V3 fold choices; unit gains and mean correction use only the six training groups",
                    limitations=["exploratory follow-up on previously analyzed recordings",
                                 "probe changes all unit gains together; slopes are effective, not isolated derivatives",
                                 "one damped unit gain update, followed by temporal mean correction",
                                 "outcome is a generative spike statistic, not an anatomical estimate"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
