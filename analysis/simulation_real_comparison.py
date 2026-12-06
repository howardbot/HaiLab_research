"""Compare real and simulated onset responses; calibrate on training blocks only.

The synthetic graph/EI labels remain fixed assumptions. Calibration adjusts only
the input response, not inferred biological connectivity. Four folds hold out
two export groups; no test neural responses enter parameter estimation. The
principal window ends at +1s, before the compound EID120 transition.
"""
import argparse
from dataclasses import asdict
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from paired_area_followup import ROOT, PAIRS, load, corr
from two_area_spiking import (Parameters, prepare_pair, simulate, softplus,
                              inverse_softplus, write_table)

BIN = .01
EDGES = -.5 + np.arange(151) * BIN
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
FOLDS = [(0, 4), (1, 5), (2, 6), (3, 7)]


def empirical_arrays(sessions):
    n = len(sessions[0]["trials"])
    counts = np.zeros((n, sum(len(s["labels"]) for s in sessions), 150))
    first = np.full(counts.shape[:2], np.inf)
    unit_offset = 0
    for s in sessions:
        assert np.all(s["ev"][118] - .5 >= s["ev"][111] - 1e-9)
        assert np.all(s["ev"][118] + 1 <= s["ev"][112] + 1e-9)
        for tr in range(n):
            for un, sp in enumerate(s["spikes"][tr]):
                rel = sp - s["ev"][118][tr]
                k = np.searchsorted(EDGES, rel, side="right") - 1
                counts[tr, unit_offset + un] = np.bincount(k[(k >= 0) & (k < 150)], minlength=150)
                selected = rel[(rel >= 0) & (rel < .2)]
                if len(selected):
                    first[tr, unit_offset + un] = selected.min()
        unit_offset += len(s["labels"])
    _, cond = np.unique(sessions[0]["cond"], axis=0, return_inverse=True)
    group = np.array([int(np.atleast_1d(t.EID)[(np.atleast_1d(t.EID) >= 2200)
                      & (np.atleast_1d(t.EID) < 2500)][0]) - 2201 for t in sessions[0]["trials"]])
    weight = np.ones(n)
    for g in range(8):
        for c in range(96):
            take = (group == g) & (cond == c)
            assert take.any()
            weight[take] = 1. / take.sum()
    return counts, first, cond, group, weight


def weighted_curve(counts, mask, weights):
    w = weights[mask]
    return np.einsum("r,rut->ut", w / w.sum(), counts[mask]) / BIN


def eta_for_stationary_rate(rate, p):
    """Invert Bernoulli rate with an integer-bin dead time (constant-rate limit)."""
    dead = int(np.ceil(p.refractory_s / p.dt_s)) - 1
    rate = np.clip(rate, .05, .85 / ((dead + 1) * p.dt_s))
    probability = rate * p.dt_s / (1 - dead * rate * p.dt_s)
    hazard = -np.log1p(-probability) / p.dt_s
    return inverse_softplus(hazard, p.softplus_scale_hz)


def fit_training_parameters(counts, cond, groups, weights, train, p):
    """Only train responses are indexed here; labels/group IDs are known design."""
    train_curve = weighted_curve(counts, train, weights)
    baseline = train_curve[:, CENTERS < 0].mean(1)
    baseline = np.clip(baseline, .1, 180.)
    template = gaussian_filter1d(train_curve, sigma=1., axis=1, mode="nearest")
    template[:, CENTERS < 0] = baseline[:, None]
    template = np.clip(template, .05, 425.)
    post = (CENTERS >= 0) & (CENTERS < .5)
    grand = train_curve[:, post].mean(1)
    targets = []
    for c in range(96):
        take = train & (cond == c)
        w = weights[take]
        mean_rate = np.einsum("r,ru->u", w / w.sum(), counts[take][:, :, post].sum(2) / .5)
        targets.append((w.sum() * mean_rate + 8 * grand) / (w.sum() + 8))
    targets = np.clip(np.asarray(targets), .1, 180.)
    denominator = np.where(grand >= baseline, 1., -1.) * np.maximum(abs(grand - baseline), 5.)
    gain = np.clip(1 + (targets - grand) / denominator, .25, 2.5)
    known_groups = np.unique(groups[train])
    group_baselines = np.array([weighted_curve(counts, train & (groups == g), weights)[:, CENTERS < 0].mean(1)
                                for g in known_groups])
    offsets = np.array([np.interp(np.arange(8), known_groups, group_baselines[:, u]) - baseline[u]
                        for u in range(len(baseline))]).T
    eta0 = inverse_softplus(baseline / (1 - baseline * p.refractory_s), p.softplus_scale_hz)
    eta = eta_for_stationary_rate(template, p) - eta0[:, None]
    eta[:, CENTERS < 0] = 0.
    return dict(baseline=baseline, generic_targets=targets, gain=gain, offsets=offsets,
                eta=eta, target_curve=template, train_curve=train_curve)


def set_design(network, fitted, condition_ids, groups, p, calibrated):
    model = dict(network)
    model["base"] = fitted["baseline"].copy()
    model["conditions"] = np.array([[c // 24, (c // 3) % 8, c % 3] for c in condition_ids])
    model["trial_condition"] = np.asarray(condition_ids)
    model["blocks"] = np.asarray(groups)
    model["slow"] = fitted["offsets"][groups]
    if calibrated:
        eta0 = inverse_softplus(model["base"] / (1 - model["base"] * p.refractory_s), p.softplus_scale_hz)
        hazard = softplus(eta0 + fitted["gain"][condition_ids], p.softplus_scale_hz)
        model["targets"] = hazard / (1 + hazard * p.refractory_s)
    else:
        model["targets"] = fitted["generic_targets"][condition_ids]
    return model


def response_provider(eta):
    """Training-estimated step response, sampled without test neural input.

    Only the continuous reference response is validated here. Step superposition
    for other pulse schedules would be a separate unvalidated assumption.
    """
    def response(times, pulses, latency):
        out = np.zeros((len(times), len(latency)))
        for onset, duration in pulses:
            for un in range(len(latency)):
                step = np.interp(times - onset, CENTERS, eta[un], left=0., right=eta[un, -1])
                off = np.interp(times - onset - duration, CENTERS, eta[un], left=0., right=eta[un, -1])
                # A visual step cannot affect the interval before it begins.
                step[times < onset] = 0.
                off[times < onset + duration] = 0.
                out[:, un] += step - off
        return out
    return response


def simulated_arrays(result, ntrials, nunits, p):
    counts = np.zeros((ntrials, nunits, 150))
    samples_per_bin = round(BIN / p.dt_s)
    bins = result["sample_index"] // samples_per_bin
    keep = bins < 150
    np.add.at(counts, (result["trial"][keep], result["unit"][keep], bins[keep]), 1)
    first = np.full((ntrials, nunits), np.inf)
    lo, hi = [round((t - p.start_s) / p.dt_s) for t in [0, .2]]
    choose = (result["sample_index"] >= lo) & (result["sample_index"] < hi)
    latency = (result["sample_index"][choose] - lo) * p.dt_s
    np.minimum.at(first, (result["trial"][choose], result["unit"][choose]), latency)
    return counts, first


def metrics(real_curve, simulated_curve, real_first, simulated_first):
    post = (CENTERS >= 0) & (CENTERS < .5)
    full = CENTERS >= 0
    cdf_t = np.arange(0, .201, .01)
    rcdf = np.mean(real_first[:, :, None] <= cdf_t, axis=0)
    scdf = np.mean(simulated_first[:, :, None] <= cdf_t, axis=0)
    return dict(psth_rmse_0_500ms_hz=float(np.sqrt(np.mean((real_curve[:, post] - simulated_curve[:, post]) ** 2))),
                psth_rmse_0_1000ms_hz=float(np.sqrt(np.mean((real_curve[:, full] - simulated_curve[:, full]) ** 2))),
                baseline_real_hz=float(real_curve[:, CENTERS < 0].mean()),
                baseline_simulated_hz=float(simulated_curve[:, CENTERS < 0].mean()),
                stimulus_real_hz=float(real_curve[:, post].mean()),
                stimulus_simulated_hz=float(simulated_curve[:, post].mean()),
                no_spike_real_0_200ms=float(np.isinf(real_first).mean()),
                no_spike_simulated_0_200ms=float(np.isinf(simulated_first).mean()),
                unconditional_first_spike_cdf_mae=float(np.mean(abs(rcdf - scdf))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4])
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--realizations", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/simulation_network/real_comparison")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    p = Parameters(end_s=1., max_hazard_hz=2000.)
    area_rows, unit_rows, sources, convergence = [], [], {}, []
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), sharex=True, constrained_layout=True)
    for pair_index in [x - 1 for x in args.pair]:
        names = PAIRS[pair_index]
        sessions = [load(x) for x in names]
        sources.update({s["name"]: s["sha256"] for s in sessions})
        counts, first, cond, group, weight = empirical_arrays(sessions)
        network = prepare_pair(pair_index, p, 96)
        area = network["area"]
        out_real, out_step, out_fit = [], [], []
        for fold, test_groups in enumerate(FOLDS):
            train = (group < 8) & ~np.isin(group, test_groups)
            test = np.isin(group, test_groups)
            assert not np.any(train & test)
            fitted = fit_training_parameters(counts, cond, group, weight, train, p)
            # Every known condition is present in both train and test.
            assert len(np.unique(cond[train])) == len(np.unique(cond[test])) == 96
            available = np.unique(group[train])
            # Two synthetic training replicates per condition, distributed among
            # six observed groups. No test spikes are passed to the generator.
            train_c = np.tile(np.arange(96), 2)
            train_g = np.array([available[(c + r * 3) % len(available)] for r in range(2) for c in range(96)])
            train_model = set_design(network, fitted, train_c, train_g, p, True)
            eta = fitted["eta"].copy()
            calibration_seed = p.seed + 10000 * pair_index + 100 * fold
            for iteration in range(args.iterations):
                sim = simulate(train_model, p, "both", seed=calibration_seed, response_envelope=response_provider(eta))
                scount, _ = simulated_arrays(sim, len(train_c), len(area), p)
                sim_curve = scount.mean(0) / BIN
                error = gaussian_filter1d(fitted["target_curve"] - sim_curve, 1., axis=1)
                eta += np.clip(.65 * error, -35., 35.)
                # Baseline is a training-only constant, not a flexible time fit.
                eta[:, CENTERS < 0] = 0.
                convergence.append(dict(pair="/".join(names), fold=fold, iteration=iteration,
                                        training_simulation_rmse_hz=float(np.sqrt(np.mean(error ** 2)))))
            test_c = np.tile(np.arange(96), 2)
            test_g = np.repeat(np.asarray(test_groups), 96)
            real_curve = weighted_curve(counts, test, weight)
            real_first = first[test]
            aggregated = {}
            for method in ["training_step", "training_temporal"]:
                calibrated = method == "training_temporal"
                model = set_design(network, fitted, test_c, test_g, p, calibrated)
                generated_curves, generated_first = [], []
                for realization in range(args.realizations):
                    seed = calibration_seed + 5000 + realization
                    result = simulate(model, p, "both", seed=seed,
                                      response_envelope=response_provider(eta) if calibrated else None)
                    scount, sfirst = simulated_arrays(result, len(test_c), len(area), p)
                    curve = scount.mean(0) / BIN
                    generated_curves.append(curve)
                    generated_first.append(sfirst)
                    for a, name in enumerate(names):
                        u = area == a
                        area_rows.append(dict(pair="/".join(names), file=name, fold=fold, method=method,
                                              realization=realization, n_test_real_rows=int(test.sum()), n_simulated_trials=len(test_c),
                                              **metrics(real_curve[u].mean(0, keepdims=True), curve[u].mean(0, keepdims=True),
                                                        real_first[:, u], sfirst[:, u]), hazard_cap_fraction=result["hazard_cap_fraction"]))
                    if fold == 0 and realization == 0 and calibrated:
                        np.savez_compressed(args.output_dir / f'{"_".join(names)}_example_spikes.npz', **result)
                aggregated[method] = np.mean(generated_curves, axis=0)
                for un, label in enumerate(network["labels"]):
                    unit_rows.append(dict(pair="/".join(names), unit=label, fold=fold, method=method,
                                          psth_rmse_0_500ms_hz=float(np.sqrt(np.mean((real_curve[un, 50:100] - aggregated[method][un, 50:100]) ** 2)))))
            out_real.append(real_curve)
            out_step.append(aggregated["training_step"])
            out_fit.append(aggregated["training_temporal"])
            np.savez_compressed(args.output_dir / f'{"_".join(names)}_fold{fold}_fit.npz', eta=eta,
                                baseline=fitted["baseline"], gain=fitted["gain"], offsets=fitted["offsets"],
                                train_rows=np.flatnonzero(train), test_rows=np.flatnonzero(test),
                                train_target_curve=fitted["target_curve"], heldout_real_curve=real_curve,
                                training_step_curve=aggregated["training_step"], training_temporal_curve=aggregated["training_temporal"],
                                test_groups=np.array(test_groups), times_s=CENTERS)
            print(json.dumps(dict(pair="/".join(names), fold=fold, finished=True)), flush=True)
        curves = [np.mean(x, axis=0) for x in [out_real, out_step, out_fit]]
        for a, name in enumerate(names):
            ax = axes[pair_index, a]
            u = area == a
            # Display 20-ms bins without additional smoothing on real or model.
            for curve, label, color, style in zip(curves, ["Held-out real", "Training mean + generic step", "Training temporal drive"],
                                                  ["black", "#999999", "#007eac"], ["-", "--", "-"]):
                y = curve[u].mean(0).reshape(75, 2).mean(1)
                ax.plot(CENTERS.reshape(75, 2).mean(1), y, label=label, color=color, ls=style)
            ax.axvline(0, color=".7", lw=.8)
            ax.set(title=f'{name} ({u.sum()} unit entries)', ylabel="Hz / unit")
            if pair_index == 0 and a == 0:
                ax.legend(fontsize=8)
        np.savez_compressed(args.output_dir / f'{"_".join(names)}_pooled_curves.npz',
                            real=curves[0], step=curves[1], temporal=curves[2], area=area,
                            times_s=CENTERS, labels=np.array(network["labels"]))
    for a in range(2):
        axes[-1, a].set_xlabel("Seconds from visual onset (EID118)")
    fig.suptitle("Real versus simulated: four held-out export-block folds\nInput timing is calibrated on other blocks; E/I identities and connectivity remain synthetic", fontsize=13)
    for ext in ["png", "svg"]:
        fig.savefig(args.output_dir / ("heldout_psth_comparison." + ext), dpi=160)
    plt.close(fig)
    write_table(args.output_dir / "area_metrics.csv", area_rows)
    write_table(args.output_dir / "unit_metrics.csv", unit_rows)
    write_table(args.output_dir / "training_convergence.csv", convergence)
    manifest = dict(date="2026-11-09", parameters=asdict(p), iterations=args.iterations,
                    realizations_per_test_fold=args.realizations, folds=FOLDS, source_sha256=sources,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    simulator_sha256=hashlib.sha256((ROOT / "analysis/two_area_spiking.py").read_bytes()).hexdigest(),
                    evidence_status="exploratory held-out response-shape calibration; not inferred circuitry or exact spike replay",
                    train_only_estimates=["baseline", "condition gains", "temporal response", "baseline block offsets", "simulation drive correction"],
                    fixed_before_test=["four export-group folds", "10ms fit bins", "10ms Gaussian train smoothing", "synthetic E/I graph", "two correction iterations"],
                    limitations=["all previous data outcomes were explored; no untouched confirmatory dataset",
                                 "heldout group offsets interpolate training baseline; chronology not verified",
                                 "stimulus condition influence is strongly shrunk; no condition-specific temporal kernels",
                                 "25% E/I signs and cross-area weights remain assumed",
                                 "generic step and temporal methods share the same graph/noise seeds",
                                 "test empirical first-spike summaries include extra rows unweighted; PSTHs are condition/group balanced",
                                 "no fit or validation of within-trial pulse adaptation; only observed continuous stimulus tested",
                                 "mean-shape calibration is not a point-process likelihood fit or single-spike forecasting"])
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
