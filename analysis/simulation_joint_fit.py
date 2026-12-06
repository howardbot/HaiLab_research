"""Nested exploratory calibration of PSTH, count variability and shared activity.

The six-candidate plan is fixed in simulation_network/joint_fit_plan_2026-11-09.md.
All generator estimates and candidate choices exclude outer-test responses.
Evaluation Fano/correlations are descriptive, separately centered real/simulated
statistics, not estimated held-out biological mechanisms or spike forecasts.
"""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from paired_area_followup import ROOT, PAIRS, load
from two_area_spiking import Parameters, prepare_pair, simulate, softplus, inverse_softplus, write_table
from simulation_statistics import (window_counts, collapse_group_condition_cells,
    conditional_fano, condition_group_residuals, condition_adjusted_population_correlation,
    isi_statistics)

BIN = .005
EDGES = -.5 + np.arange(301) * BIN
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
CDF_TIMES = np.arange(0, .201, .010)
POST = (CENTERS >= 0) & (CENTERS < .5)
FOLDS = [(0, 4), (1, 5), (2, 6), (3, 7)]
CANDIDATES = [dict(candidate=name, common_sd_hz=common, gain_log_sd=gain, cross_scale=cross)
              for name, common, gain, cross in [
                  ("A", 0., 0., 1.), ("B", 2.5, 0., 1.),
                  ("C", 0., .25, 1.), ("D", 2.5, .25, 1.),
                  ("E", 0., .4, 1.), ("F", 2.5, .4, 0.)]]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nested_splits(groups, fold):
    groups = np.asarray(groups)
    test_groups = np.asarray(FOLDS[fold])
    available = np.array([g for g in range(8) if g not in test_groups])
    inner_validation = available[[1, 4]]
    inner_training = available[~np.isin(available, inner_validation)]
    result = dict(outer_train=np.isin(groups, available), outer_test=np.isin(groups, test_groups),
                  inner_train=np.isin(groups, inner_training), inner_validation=np.isin(groups, inner_validation))
    assert not np.any(result["inner_train"] & result["inner_validation"])
    assert not np.any(result["outer_train"] & result["outer_test"])
    return result


def balanced_design(groups, two_repeats=False):
    groups = np.asarray(sorted(groups), int)
    if two_repeats:
        assert len(groups) == 4
        c = np.tile(np.arange(96), 2)
        g = np.array([groups[(condition + repeat * 2) % 4]
                      for repeat in range(2) for condition in range(96)])
    else:
        c = np.tile(np.arange(96), len(groups))
        g = np.repeat(groups, 96)
    return c, g


def empirical_data(sessions):
    n = len(sessions[0]["trials"])
    nu = sum(len(s["labels"]) for s in sessions)
    counts = np.zeros((n, nu, len(CENTERS)))
    first = np.full((n, nu), np.inf)
    spikes = [[] for _ in range(n)]
    offset = 0
    for s in sessions:
        assert np.all(s["ev"][118] - .5 >= s["ev"][111] - 1e-9)
        assert np.all(s["ev"][118] + 1. <= s["ev"][112] + 1e-9)
        for trial in range(n):
            for unit, raw in enumerate(s["spikes"][trial]):
                rel = np.sort(raw - s["ev"][118][trial])
                spikes[trial].append(rel)
                bins = np.searchsorted(EDGES, rel, side="right") - 1
                counts[trial, offset + unit] = np.bincount(bins[(bins >= 0) & (bins < len(CENTERS))], minlength=len(CENTERS))
                hit = rel[(rel >= 0) & (rel < .2)]
                if len(hit):
                    first[trial, offset + unit] = hit[0]
        offset += len(s["labels"])
    _, cond = np.unique(sessions[0]["cond"], axis=0, return_inverse=True)
    groups = np.array([int(np.atleast_1d(t.EID)[(np.atleast_1d(t.EID) >= 2200)
                       & (np.atleast_1d(t.EID) < 2500)][0]) - 2201 for t in sessions[0]["trials"]])
    weights = np.ones(n)
    for group in range(8):
        for condition in range(96):
            use = (groups == group) & (cond == condition)
            assert use.any()
            weights[use] = 1. / use.sum()
    return dict(counts=counts, first=first, spikes=spikes, cond=cond, groups=groups, weights=weights)


def weighted_curve(counts, mask, weights):
    w = weights[mask]
    return np.einsum("r,rut->ut", w / w.sum(), counts[mask]) / BIN


def stationary_eta(rate, p):
    dead = int(np.ceil(p.refractory_s / p.dt_s)) - 1
    rate = np.clip(rate, .05, .85 / ((dead + 1) * p.dt_s))
    probability = rate * p.dt_s / (1 - dead * rate * p.dt_s)
    return inverse_softplus(-np.log1p(-probability) / p.dt_s, p.softplus_scale_hz)


def fit_training_parameters(counts, cond, groups, weights, train, p):
    train_curve = weighted_curve(counts, train, weights)
    baseline = np.clip(train_curve[:, CENTERS < 0].mean(1), .1, 180.)
    template = gaussian_filter1d(train_curve, sigma=.006 / BIN, axis=1, mode="nearest")
    template[:, CENTERS < 0] = baseline[:, None]
    dead = int(np.ceil(p.refractory_s / p.dt_s)) - 1
    template = np.clip(template, .05, .85 / ((dead + 1) * p.dt_s))
    grand = train_curve[:, POST].mean(1)
    targets = []
    for condition in range(96):
        take = train & (cond == condition)
        w = weights[take]
        assert w.sum() > 0, "Condition absent from training rows"
        mean = np.einsum("r,ru->u", w / w.sum(), counts[take][:, :, POST].sum(2) / .5)
        targets.append((w.sum() * mean + 8. * grand) / (w.sum() + 8.))
    targets = np.clip(np.asarray(targets), .1, 180.)
    denominator = np.where(grand >= baseline, 1., -1.) * np.maximum(abs(grand - baseline), 5.)
    gain = np.clip(1 + (targets - grand) / denominator, .25, 2.5)
    known = np.unique(groups[train])
    group_mean = np.array([weighted_curve(counts, train & (groups == group), weights)[:, CENTERS < 0].mean(1)
                           for group in known])
    offsets = np.array([np.interp(np.arange(8), known, group_mean[:, u]) - baseline[u]
                        for u in range(len(baseline))]).T
    eta0 = inverse_softplus(baseline / (1 - baseline * p.refractory_s), p.softplus_scale_hz)
    eta = stationary_eta(template, p) - eta0[:, None]
    eta[:, CENTERS < 0] = 0.
    return dict(baseline=baseline, gain=gain, offsets=offsets, eta=eta,
                target_curve=template, train_curve=train_curve)


def response_provider(eta, centers=CENTERS):
    def response(times, pulses, latency):
        out = np.zeros((len(times), len(latency)))
        for onset, duration in pulses:
            for unit in range(len(latency)):
                step = np.interp(times - onset, centers, eta[unit], left=0., right=eta[unit, -1])
                off = np.interp(times - onset - duration, centers, eta[unit], left=0., right=eta[unit, -1])
                step[times < onset] = 0.
                off[times < onset + duration] = 0.
                out[:, unit] += step - off
        return out
    return response


def set_design(network, fitted, conditions, groups, p, candidate, gain_seed):
    model = dict(network)
    model["base"] = fitted["baseline"].copy()
    model["conditions"] = (network["conditions"][:96][conditions].copy()
                           if "conditions" in network else np.asarray(conditions)[:, None])
    model["trial_condition"], model["blocks"] = np.asarray(conditions), np.asarray(groups)
    model["slow"] = fitted["offsets"][groups]
    eta0 = inverse_softplus(model["base"] / (1 - model["base"] * p.refractory_s), p.softplus_scale_hz)
    hazard = softplus(eta0 + fitted["gain"][conditions], p.softplus_scale_hz)
    model["targets"] = hazard / (1 + hazard * p.refractory_s)
    model["weights"] = network["weights"].copy()
    model["weights"][1:] *= candidate["cross_scale"]
    z = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
    sd = candidate["gain_log_sd"]
    model["trial_gain"] = np.exp(sd * z - .5 * sd * sd)
    return model


def simulated_arrays(result, ntrials, nunits, p):
    counts = np.zeros((ntrials, nunits, len(CENTERS)))
    bins = result["sample_index"] // int(round(BIN / p.dt_s))
    keep = (bins >= 0) & (bins < len(CENTERS))
    np.add.at(counts, (result["trial"][keep], result["unit"][keep], bins[keep]), 1.)
    first = np.full((ntrials, nunits), np.inf)
    lo, hi = [round((time - p.start_s) / p.dt_s) for time in [0., .2]]
    take = (result["sample_index"] >= lo) & (result["sample_index"] < hi)
    np.minimum.at(first, (result["trial"][take], result["unit"][take]),
                  (result["sample_index"][take] - lo) * p.dt_s)
    return counts, first


def joint_components(real, sim, training_mean_hz, valid_fano_mask):
    mask = np.asarray(valid_fano_mask, bool)
    rmse = float(np.sqrt(np.mean((real["population_psth"] - sim["population_psth"]) ** 2)))
    cdf_error = float(np.mean(abs(real["cdf"] - sim["cdf"])))
    required = [rmse, cdf_error, training_mean_hz, real["population_r"], sim["population_r"]]
    valid = (mask.any() and np.all(np.isfinite(required)) and training_mean_hz > 0
             and np.all(np.isfinite(real["fano"][mask])) and np.all(np.isfinite(sim["fano"][mask])))
    fano_error = (float(np.mean(abs(np.log((sim["fano"][mask] + .05) / (real["fano"][mask] + .05)))))
                  if valid else np.inf)
    components = dict(population_psth_rmse_hz=rmse, normalized_psth=rmse / max(training_mean_hz, 1e-12),
                      unit_cdf_mae=cdf_error, normalized_cdf=cdf_error / .05,
                      mean_absolute_log_fano_ratio=fano_error, normalized_fano=fano_error / np.log(2.),
                      population_r_real=float(real["population_r"]), population_r_simulated=float(sim["population_r"]),
                      normalized_correlation=abs(sim["population_r"] - real["population_r"]) / .1,
                      training_mean_hz=float(training_mean_hz), n_fixed_fano_units=int(mask.sum()))
    components["joint_score"] = (sum(components[key] for key in
                                      ["normalized_psth", "normalized_cdf", "normalized_fano", "normalized_correlation"])
                                  if valid else np.inf)
    return components


def select_candidate(rows):
    finite_rmse = [row["population_psth_rmse_hz"] for row in rows if np.isfinite(row["population_psth_rmse_hz"])]
    if not finite_rmse:
        raise ValueError("No finite candidate PSTH error")
    gate = 1.1 * min(finite_rmse) + .25
    annotated = [dict(row, psth_gate_hz=gate,
                      eligible=bool(row["population_psth_rmse_hz"] <= gate and np.isfinite(row["joint_score"])))
                 for row in rows]
    eligible = [row for row in annotated if row["eligible"]]
    if not eligible:
        raise ValueError("No finite joint-score candidate passes the fixed PSTH gate")
    winner = min(eligible, key=lambda row: row["joint_score"])["candidate"]
    for row in annotated:
        row["selected"] = row["candidate"] == winner
    return winner, annotated


def weighted_cdf(first, weights):
    weights = np.asarray(weights, float)
    return np.einsum("r,rut->ut", weights / weights.sum(),
                     np.asarray(first)[:, :, None] <= CDF_TIMES[None, None, :])


def generated_spikes(result, ntrials, nunits):
    ids = result["trial"] * nunits + result["unit"]
    order = np.argsort(ids, kind="stable")
    sizes = np.bincount(ids, minlength=ntrials * nunits)
    flat = np.split(result["time_s"][order], np.cumsum(sizes)[:-1])
    return [flat[t * nunits:(t + 1) * nunits] for t in range(ntrials)]


def sample_statistics(counts, first, conditions, groups, weights, area, spikes=None, refractory_s=.001):
    curve = np.einsum("r,rut->ut", weights / weights.sum(), counts) / BIN
    total = window_counts(counts, CENTERS, 0., .5)
    cells, cc, gg, ww = collapse_group_condition_cells(total, conditions, groups, weights)
    fano = conditional_fano(total, conditions, weights, group_ids=groups)
    condition_corr = condition_adjusted_population_correlation(cells, cc, area, weights=ww)
    residuals = condition_group_residuals(cells, cc, gg, ww)
    zero = {condition: np.zeros(total.shape[1]) for condition in np.unique(cc)}
    adjusted = condition_adjusted_population_correlation(residuals, cc, area, weights=ww, condition_means=zero)
    output = dict(curve=curve,
                  population_psth=np.array([curve[area == a][:, POST].mean(0) for a in [0, 1]]),
                  cdf=weighted_cdf(first, weights),
                  no_spike=np.average(np.isinf(first), axis=0, weights=weights),
                  fano=fano["fano"], mean_count=fano["mean_count"],
                  condition_variance=fano["conditional_variance"],
                  population_r=adjusted["population_r"], condition_only_r=condition_corr["population_r"],
                  mean_unit_pair_r=adjusted["mean_unit_pair_r"], n_rows=len(counts), n_cells=len(cells))
    if spikes is not None:
        output["isi"] = isi_statistics(spikes, window=(0., .5), weights=weights, refractory_s=refractory_s)
    return output


def subset_statistics(data, mask, area, isi=False, refractory_s=.001):
    return sample_statistics(data["counts"][mask], data["first"][mask], data["cond"][mask],
                             data["groups"][mask], data["weights"][mask], area,
                             spikes=[data["spikes"][i] for i in np.flatnonzero(mask)] if isi else None,
                             refractory_s=refractory_s)


def calibrate(network, fitted, conditions, groups, p, candidate, iterations, seed, gain_seed):
    model = set_design(network, fitted, conditions, groups, p, candidate, gain_seed)
    eta = fitted["eta"].copy()
    convergence = []
    for iteration in range(iterations):
        result = simulate(model, p, "both", seed=seed, response_envelope=response_provider(eta))
        counts, _ = simulated_arrays(result, len(conditions), len(network["area"]), p)
        simulated_curve = counts.mean(0) / BIN
        error = gaussian_filter1d(fitted["target_curve"] - simulated_curve,
                                  sigma=.006 / BIN, axis=1, mode="nearest")
        eta += np.clip(.65 * error, -50., 50.)
        eta[:, CENTERS < 0] = 0.
        convergence.append(dict(iteration=iteration,
                                training_rmse_hz=float(np.sqrt(np.mean(error[:, POST] ** 2))),
                                hazard_cap_fraction=result["hazard_cap_fraction"]))
    return eta, convergence


def simulate_statistics(network, fitted, eta, conditions, groups, p, candidate, seed, gain_seed, isi=False, centers=CENTERS):
    model = set_design(network, fitted, conditions, groups, p, candidate, gain_seed)
    result = simulate(model, p, "both", seed=seed, response_envelope=response_provider(eta, centers))
    counts, first = simulated_arrays(result, len(conditions), len(network["area"]), p)
    stats = sample_statistics(counts, first, conditions, groups, np.ones(len(conditions)), network["area"],
                              spikes=generated_spikes(result, len(conditions), len(network["area"])) if isi else None,
                              refractory_s=p.refractory_s)
    stats["hazard_cap_fraction"] = result["hazard_cap_fraction"]
    return stats, result


def interval_fraction(stats, unit_mask, threshold_index):
    isi = stats["isi"]
    mass = isi["weighted_intervals"][unit_mask]
    values = isi["fraction_below"][unit_mask, threshold_index]
    return float(np.nansum(values * mass) / mass.sum()) if mass.sum() else np.nan


def evaluation_rows(pair, names, network, real, sim, method, fold, realization, candidate, seed):
    area_rows, unit_rows = [], []
    for a, name in enumerate(names):
        units = network["area"] == a
        rc, sc = real["curve"][units].mean(0), sim["curve"][units].mean(0)
        area_rows.append(dict(pair=pair, file=name, fold=fold, method=method, realization=realization,
                              candidate=candidate, seed=seed, n_units=int(units.sum()),
                              n_real_rows=real["n_rows"], n_simulated_trials=sim["n_rows"],
                              psth_rmse_0_500ms_hz=float(np.sqrt(np.mean((rc[POST] - sc[POST]) ** 2))),
                              psth_rmse_0_1000ms_hz=float(np.sqrt(np.mean((rc[CENTERS >= 0] - sc[CENTERS >= 0]) ** 2))),
                              baseline_real_hz=float(rc[CENTERS < 0].mean()), baseline_simulated_hz=float(sc[CENTERS < 0].mean()),
                              stimulus_real_hz=float(rc[POST].mean()), stimulus_simulated_hz=float(sc[POST].mean()),
                              no_spike_real_0_200ms=float(real["no_spike"][units].mean()),
                              no_spike_simulated_0_200ms=float(sim["no_spike"][units].mean()),
                              unconditional_unit_first_spike_cdf_mae=float(np.mean(abs(real["cdf"][units] - sim["cdf"][units]))),
                              median_real_conditional_fano=float(np.nanmedian(real["fano"][units])),
                              median_simulated_conditional_fano=float(np.nanmedian(sim["fano"][units])),
                              mean_absolute_log_fano_ratio=float(np.mean(abs(np.log((sim["fano"][units] + .05) / (real["fano"][units] + .05))))),
                              isi_real_fraction_lt1ms=interval_fraction(real, units, 0),
                              isi_simulated_fraction_lt1ms=interval_fraction(sim, units, 0),
                              isi_real_fraction_lt2ms=interval_fraction(real, units, 1),
                              isi_simulated_fraction_lt2ms=interval_fraction(sim, units, 1),
                              median_real_isi_cv=float(np.nanmedian(real["isi"]["isi_cv"][units])),
                              median_simulated_isi_cv=float(np.nanmedian(sim["isi"]["isi_cv"][units])),
                              hazard_cap_fraction=sim["hazard_cap_fraction"]))
    for unit, label in enumerate(network["labels"]):
        rc, sc = real["curve"][unit], sim["curve"][unit]
        unit_rows.append(dict(pair=pair, unit=label, file=names[int(network["area"][unit])],
                              fold=fold, method=method, realization=realization, candidate=candidate,
                              psth_rmse_0_500ms_hz=float(np.sqrt(np.mean((rc[POST] - sc[POST]) ** 2))),
                              psth_rmse_0_1000ms_hz=float(np.sqrt(np.mean((rc[CENTERS >= 0] - sc[CENTERS >= 0]) ** 2))),
                              real_fano=float(real["fano"][unit]), simulated_fano=float(sim["fano"][unit]),
                              real_no_spike=float(real["no_spike"][unit]), simulated_no_spike=float(sim["no_spike"][unit]),
                              first_spike_cdf_mae=float(np.mean(abs(real["cdf"][unit] - sim["cdf"][unit]))),
                              real_isi_cv=float(real["isi"]["isi_cv"][unit]), simulated_isi_cv=float(sim["isi"]["isi_cv"][unit]),
                              real_isi_fraction_lt1ms=float(real["isi"]["fraction_below"][unit, 0]),
                              simulated_isi_fraction_lt1ms=float(sim["isi"]["fraction_below"][unit, 0]),
                              real_isi_fraction_lt2ms=float(real["isi"]["fraction_below"][unit, 1]),
                              simulated_isi_fraction_lt2ms=float(sim["isi"]["fraction_below"][unit, 1])))
    return area_rows, unit_rows


def save_plots(out, pooled, area_rows, pair_rows):
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(4, 2, figsize=(12, 11), constrained_layout=True)
    shown = CENTERS.reshape(75, 4).mean(1)
    for pair_index, names, area, real, old, new in pooled:
        for a, name in enumerate(names):
            ax = axes[pair_index, a]
            for curve, label, color, style in [(real, "Held-out real", "black", "-"),
                                                (old, "Saved v2 temporal fit", "#999999", "--"),
                                                (new, "Nested joint fit", "#007eac", "-")]:
                values = curve[area == a].mean(0).reshape(75, 4).mean(1)
                ax.plot(shown, values, label=label, color=color, ls=style)
            ax.axvline(0, color="gray", lw=.7)
            ax.set(title=name, xlabel="Time from EID118 (s)", ylabel="Rate (Hz/unit)")
            ax.grid(alpha=.15)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle("Held-out responses: mean and variability calibrated without outer-test responses\n"
                 "20 ms display bins; E/I identities and circuit remain synthetic", fontsize=12)
    fig.savefig(out / "heldout_psth_comparison.png", dpi=170)
    fig.savefig(out / "heldout_psth_comparison.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for method, color, label in [("v2_temporal", "#999999", "Saved v2"), ("joint_fit", "#007eac", "Joint fit")]:
        ar = [row for row in area_rows if row["method"] == method]
        pr = [row for row in pair_rows if row["method"] == method]
        axes[0, 0].scatter([r["median_real_conditional_fano"] for r in ar],
                            [r["median_simulated_conditional_fano"] for r in ar], s=24, alpha=.6, color=color, label=label)
        axes[0, 1].scatter([r["population_r_real"] for r in pr], [r["population_r_simulated"] for r in pr],
                            s=24, alpha=.6, color=color, label=label)
        axes[1, 0].scatter([r["no_spike_real_0_200ms"] for r in ar], [r["no_spike_simulated_0_200ms"] for r in ar],
                            s=24, alpha=.6, color=color, label=label)
        axes[1, 1].scatter([r["isi_real_fraction_lt2ms"] for r in ar], [r["isi_simulated_fraction_lt2ms"] for r in ar],
                            s=24, alpha=.6, color=color, label=label)
    labels = ["Median unit conditional Fano", "Condition + group population r", "No spike in0–200 ms", "Within-trial ISI fraction<2 ms"]
    for ax, label in zip(axes.flat, labels):
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color="black", lw=.8, alpha=.5)
        ax.set(xlabel="Real: " + label, ylabel="Simulated", title=label)
        ax.grid(alpha=.15)
    axes[0, 0].legend()
    fig.suptitle("Outer-test statistics: every realization evaluated separately\n"
                 "Reference statistics are descriptive; two repeats per condition are noisy", fontsize=12)
    fig.savefig(out / "heldout_variability_comparison.png", dpi=170)
    fig.savefig(out / "heldout_variability_comparison.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--fold", type=int, nargs="+", choices=range(4), default=[0, 1, 2, 3])
    parser.add_argument("--v2-fit-dir", type=Path, default=ROOT / "results/simulation_network/real_comparison")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/simulation_network/joint_fit")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pbase = Parameters(dt_s=.001, refractory_s=.001, max_hazard_hz=2000., end_s=1.)
    v2_manifest_path = args.v2_fit_dir / "manifest.json"
    v2_manifest = json.loads(v2_manifest_path.read_text())
    p2 = Parameters(**v2_manifest["parameters"])
    plan_path = ROOT / "simulation_network/joint_fit_plan_2026-11-09.md"
    dependency_paths = [ROOT / "analysis" / name for name in
                        ["two_area_spiking.py", "simulation_statistics.py", "paired_area_followup.py"]]
    dependency_hashes = {path.name: sha256(path) for path in dependency_paths}
    assert dependency_hashes["two_area_spiking.py"].startswith("51036563"), "Unexpected simulator revision"
    selection_rows, area_rows, pair_rows, unit_rows, convergence_rows, winners = [], [], [], [], [], []
    source_hashes, v2_hashes, replay_checks = {}, {}, []
    pooled, timings = [], []
    start_run = time.perf_counter()
    for pair_index in [pair - 1 for pair in args.pair]:
        names, pair = PAIRS[pair_index], "/".join(PAIRS[pair_index])
        tag = "_".join(names)
        sessions = [load(name) for name in names]
        source_hashes.update({s["name"]: s["sha256"] for s in sessions})
        data = empirical_data(sessions)
        network = prepare_pair(pair_index, pbase, 96)
        old_network = prepare_pair(pair_index, p2, 96)
        np.testing.assert_array_equal(network["weights"], old_network["weights"])
        area = network["area"]
        real_curves, old_curves, new_curves = [], [], []
        for fold in args.fold:
            fold_start = time.perf_counter()
            split = nested_splits(data["groups"], fold)
            inner_groups = np.unique(data["groups"][split["inner_train"]])
            validation_groups = np.unique(data["groups"][split["inner_validation"]])
            train_groups = np.unique(data["groups"][split["outer_train"]])
            test_groups = np.unique(data["groups"][split["outer_test"]])
            fitted_inner = fit_training_parameters(data["counts"], data["cond"], data["groups"], data["weights"], split["inner_train"], pbase)
            training_stats = subset_statistics(data, split["inner_train"], area)
            real_validation = subset_statistics(data, split["inner_validation"], area)
            valid_fano = np.isfinite(training_stats["fano"]) & (training_stats["mean_count"] > 0)
            training_mean = float(training_stats["population_psth"].mean())
            train_c, train_g = balanced_design(inner_groups, two_repeats=True)
            val_c, val_g = balanced_design(validation_groups)
            fold_seed = pbase.seed + 10000 * pair_index + 100 * fold
            candidate_rows = []
            for candidate in CANDIDATES:
                p = replace(pbase, common_drive_sd_hz=candidate["common_sd_hz"])
                eta, progress = calibrate(network, fitted_inner, train_c, train_g, p, candidate, 1,
                                          fold_seed + 1000, fold_seed + 700000)
                stats, result = simulate_statistics(network, fitted_inner, eta, val_c, val_g, p, candidate,
                                                    fold_seed + 2000, fold_seed + 710000)
                components = joint_components(real_validation, stats, training_mean, valid_fano)
                candidate_rows.append(dict(pair=pair, fold=fold, **candidate, **components,
                                           n_inner_training_real_rows=int(split["inner_train"].sum()),
                                           n_inner_validation_real_rows=int(split["inner_validation"].sum()),
                                           n_inner_synthetic_training_trials=len(train_c), n_inner_synthetic_validation_trials=len(val_c),
                                           hazard_cap_fraction=stats["hazard_cap_fraction"]))
                convergence_rows.extend(dict(pair=pair, fold=fold, stage="inner", candidate=candidate["candidate"], **row) for row in progress)
            winner, annotated = select_candidate(candidate_rows)
            selection_rows.extend(annotated)
            selected = next(c for c in CANDIDATES if c["candidate"] == winner)
            p = replace(pbase, common_drive_sd_hz=selected["common_sd_hz"])
            fitted = fit_training_parameters(data["counts"], data["cond"], data["groups"], data["weights"], split["outer_train"], p)
            full_c, full_g = balanced_design(train_groups)
            assert len(full_c) == 576
            eta, progress = calibrate(network, fitted, full_c, full_g, p, selected, 3,
                                      fold_seed + 3000, fold_seed + 720000)
            convergence_rows.extend(dict(pair=pair, fold=fold, stage="outer_refit", candidate=winner, **row) for row in progress)
            outer_train_stats = subset_statistics(data, split["outer_train"], area)
            outer_mean = float(outer_train_stats["population_psth"].mean())
            outer_valid_fano = np.isfinite(outer_train_stats["fano"]) & (outer_train_stats["mean_count"] > 0)
            real_test = subset_statistics(data, split["outer_test"], area, isi=True)
            test_c, test_g = balanced_design(test_groups)
            old_path = args.v2_fit_dir / f"{tag}_fold{fold}_fit.npz"
            v2_hashes[old_path.name] = sha256(old_path)
            with np.load(old_path) as old:
                old_fitted = {key: old[key].copy() for key in ["baseline", "gain", "offsets"]}
                old_eta, old_times = old["eta"].copy(), old["times_s"].copy()
                np.testing.assert_array_equal(old["test_rows"], np.flatnonzero(split["outer_test"]))
            winners.append(dict(pair=pair, fold=fold, **selected, inner_training_groups=inner_groups.tolist(),
                                inner_validation_groups=validation_groups.tolist(), outer_train_groups=train_groups.tolist(),
                                outer_test_groups=test_groups.tolist(), parameters=asdict(p)))
            np.savez_compressed(out / f"{tag}_fold{fold}_fit.npz", eta=eta, times_s=CENTERS,
                                baseline=fitted["baseline"], gain=fitted["gain"], offsets=fitted["offsets"],
                                train_target_curve=fitted["target_curve"], train_curve=fitted["train_curve"],
                                train_rows=np.flatnonzero(split["outer_train"]), test_rows=np.flatnonzero(split["outer_test"]),
                                inner_train_rows=np.flatnonzero(split["inner_train"]), inner_validation_rows=np.flatnonzero(split["inner_validation"]),
                                test_groups=test_groups, weights=network["weights"], area=area, inhibitory=network["inhibitory"],
                                labels=np.asarray(network["labels"]), candidate=np.asarray(winner),
                                common_sd_hz=selected["common_sd_hz"], gain_log_sd=selected["gain_log_sd"], cross_scale=selected["cross_scale"],
                                parameters_json=np.asarray(json.dumps(asdict(p))))
            real_curves.append(real_test["curve"])
            for realization in range(2):
                seed = fold_seed + 5000 + realization
                for method in ["v2_temporal", "joint_fit"]:
                    if method == "joint_fit":
                        stats, result = simulate_statistics(network, fitted, eta, test_c, test_g, p, selected,
                                                            seed, fold_seed + 730000 + realization, isi=True)
                        new_curves.append(stats["curve"])
                    else:
                        old_candidate = dict(candidate="v2", common_sd_hz=p2.common_drive_sd_hz, gain_log_sd=0., cross_scale=1.)
                        stats, result = simulate_statistics(old_network, old_fitted, old_eta, test_c, test_g, p2, old_candidate,
                                                            seed, fold_seed + 730000 + realization, isi=True, centers=old_times)
                        old_curves.append(stats["curve"])
                        if fold == 0 and realization == 0:
                            example = args.v2_fit_dir / f"{tag}_example_spikes.npz"
                            if example.exists():
                                with np.load(example) as saved:
                                    match = all(np.array_equal(saved[key], result[key]) for key in ["sample_index", "trial", "unit"])
                                assert match, "Saved v2 baseline regeneration differs"
                                replay_checks.append(dict(pair=pair, identical_saved_v2_example=True))
                    score = joint_components(real_test, stats, outer_mean, outer_valid_fano)
                    pair_rows.append(dict(pair=pair, fold=fold, method=method, realization=realization,
                                          candidate=winner if method == "joint_fit" else "v2", seed=seed,
                                          **score, real_condition_only_r=real_test["condition_only_r"],
                                          simulated_condition_only_r=stats["condition_only_r"],
                                          real_condition_group_mean_unit_pair_r=real_test["mean_unit_pair_r"],
                                          simulated_condition_group_mean_unit_pair_r=stats["mean_unit_pair_r"],
                                          hazard_cap_fraction=stats["hazard_cap_fraction"]))
                    ar, ur = evaluation_rows(pair, names, network, real_test, stats, method, fold, realization,
                                             winner if method == "joint_fit" else "v2", seed)
                    area_rows.extend(ar)
                    unit_rows.extend(ur)
                    if fold == 0 and realization == 0:
                        np.savez_compressed(out / f"{tag}_{method}_example_spikes.npz", **result)
            timings.append(dict(pair=pair, fold=fold, seconds=time.perf_counter() - fold_start))
            for filename, rows in [("candidate_selection.csv", selection_rows), ("area_metrics.csv", area_rows),
                                    ("pair_metrics.csv", pair_rows), ("unit_metrics.csv", unit_rows),
                                    ("training_convergence.csv", convergence_rows), ("fold_timing.csv", timings)]:
                write_table(out / filename, rows)
            (out / "winner_configs.json").write_text(json.dumps(winners, indent=2) + "\n")
            print(json.dumps(dict(pair=pair, fold=fold, winner=winner, fold_seconds=round(timings[-1]["seconds"], 2),
                                  total_seconds=round(time.perf_counter() - start_run, 2))), flush=True)
        means = [np.mean(curves, axis=0) for curves in [real_curves, old_curves, new_curves]]
        np.savez_compressed(out / f"{tag}_pooled_curves.npz", real=means[0], v2=means[1], joint=means[2],
                            area=area, labels=np.asarray(network["labels"]), times_s=CENTERS)
        pooled.append((pair_index, names, area, *means))
    save_plots(out, pooled, area_rows, pair_rows)
    final_hashes = {path.name: sha256(path) for path in dependency_paths}
    assert final_hashes == dependency_hashes, "A dependency changed during the run"
    old_snapshot = list((ROOT / "simulation_network/source_snapshots").glob("*" + v2_manifest["simulator_sha256"][:8] + "*"))
    manifest = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), script_sha256=sha256(__file__),
                    plan_file=str(plan_path), plan_sha256=sha256(plan_path), dependency_sha256=dependency_hashes,
                    source_sha256=source_hashes, candidate_grid=CANDIDATES, pairs=args.pair, folds=args.fold,
                    outer_group_folds=FOLDS, inner_validation_rule="sorted six outer-training groups at indices1 and4; remaining4 fit",
                    parameters=asdict(pbase), v2_parameters=asdict(p2),
                    v2_fit_directory=str(args.v2_fit_dir), v2_fit_manifest_sha256=sha256(v2_manifest_path),
                    v2_fit_sha256=v2_hashes, v2_original_simulator_sha256=v2_manifest["simulator_sha256"],
                    v2_source_snapshots=[dict(path=str(path), sha256=sha256(path)) for path in old_snapshot],
                    fitting_bin_s=BIN, training_smoothing_sigma_s=.006, display_bin_s=.020,
                    candidate_training_iterations=1, final_training_iterations=3,
                    correction="0.65*smooth6ms(target-mean), clipped±50eachiteration; zeroETA before0",
                    template_rate_clip_hz=[.05, 850.],
                    scoring="PSTH_RMSE0-500/trainareaMeanHz + unitweightedCDF_MAE/.05 + meanabslogFanoRatio/log2 + abs(condition+group_r_difference)/.1",
                    psth_gate="1.1*minimum finite population_PSTH_RMSE+.25Hz; minimumjointscore among finite eligible candidates; ties in A..F order",
                    score_psth="equalweight two area-mean curves,5ms bins0..500ms",
                    cdf="unit CDF at0..200ms in10ms steps, realrowweights; no-spike rows remain in denominator",
                    fano="helper pooledconditionalcountvariance/mean,0..500ms; duplicategroup-conditionrows averaged; slowgroupvariance retained",
                    correlation="collapsegroup-conditioncells, fitown additivecondition+groupmeans on each evaluation subset, correlateareameanresiduals; descriptive reference statistic",
                    trial_gain="mean-one lognormal independently perunit/trial, constant overtrial; separate shared-normal RNG acrosscandidates; effectivepredictivevariance, not intrinsic-noise identification",
                    seed_rule="foldseed=20261109+10000*pairIndex+100*fold; innertrain+1000/val+2000/finaltrain+3000/test+5000+realization; gainRNG+700000/+710000/+720000/+730000+realization",
                    realization_rule="Each of two outer realizations scored independently; only display PSTHs averaged",
                    row_counts=dict(candidates=len(selection_rows), area_metrics=len(area_rows), pair_metrics=len(pair_rows), unit_metrics=len(unit_rows)),
                    runtime_seconds=time.perf_counter() - start_run, saved_v2_replay_checks=replay_checks,
                    evidence_status="exploratory nested held-out generative-statistic calibration; not circuit inference or single-spike prediction",
                    checks=dict(dependency_sources_unchanged=True, outer_test_excluded_from_fit_selection=True,
                                no_trial_gain_shared_between_units=True, partialgroup2209_excluded=True),
                    limitations=["All prior outcomes were explored; this is not an untouched confirmatory dataset",
                                 "One inner split, one realization per candidate and two per outertest; selection may be noisy",
                                 "Percondition two-repeat Fano/correlation reference statistics are descriptive and noisy",
                                 "Predictive independent gains may compensate for misspecified baseline/group offsets or other unmodeled states",
                                 "E/I types, weights, graph, delay and external-drive parameterization remain assumed; chosen cross0 is not anatomical evidence",
                                 "1ms bins and refractory allow1ms intervals but cannot reproduce sub-ms timing",
                                 "Template clipping, bounded corrections and hazardcap constrain achievable intensity; capfractions retained",
                                 "No within-trial pulse-train response or adaptation is validated"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(output_dir=str(out), complete=True, seconds=round(manifest["runtime_seconds"], 2))), flush=True)


if __name__ == "__main__":
    main()
