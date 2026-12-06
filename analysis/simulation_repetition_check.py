"""Fixed-template counting-noise control, not a recurrent-network rerun.

Increasing repetitions changes exposure only. A frozen finite-simulation PSTH
and a smoothed six-group real-data curve are separate Poisson generators. Their
mathematical expectations therefore stay fixed as repeat count changes. Errors
to a fixed two-group real-data curve retain a template mismatch floor.
"""
from datetime import datetime, timezone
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

from paired_area_followup import PAIRS, ROOT, load
from two_area_spiking import write_table


OUT = ROOT / "results" / "simulation_network" / "repetition_check"
PROTOTYPE = ROOT / "results" / "simulation_network" / "prototype"
MODEL_SEED = 20261109
POISSON_SEED = 20261113
REPETITIONS = [1, 2, 4, 8, 16, 32, 64, 128]
DRAWS = 100
CONDITIONS = 96
BIN_S = .020
EDGES = -.5 + np.arange(76) * BIN_S
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
TRAIN_GROUPS = list(range(2201, 2207))
HOLDOUT_GROUPS = [2207, 2208]
SMOOTH_SIGMA_S = .020


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def real_group_curves(session):
    """Equal weight per group and condition; duplicate rows are averaged."""
    raw_group = []
    for trial in session["trials"]:
        ids = np.atleast_1d(trial.EID)
        hits = ids[(ids >= 2200) & (ids < 2500)]
        assert len(hits) == 1
        raw_group.append(int(hits[0]))
    raw_group = np.asarray(raw_group)
    _, condition = np.unique(session["cond"], axis=0, return_inverse=True)
    assert len(np.unique(condition)) == CONDITIONS
    nunit = len(session["labels"])
    trial_counts = np.zeros((len(session["trials"]), len(CENTERS)))
    for trial_index, spikes in enumerate(session["spikes"]):
        onset = session["ev"][118][trial_index]
        assert onset + EDGES[0] >= session["ev"][111][trial_index] - 1e-9
        assert onset + EDGES[-1] <= session["ev"][112][trial_index] + 1e-9
        for unit_spikes in spikes:
            aligned = unit_spikes - onset
            # Explicit final-edge exclusion keeps all bins half-open.
            aligned = aligned[(aligned >= EDGES[0]) & (aligned < EDGES[-1])]
            trial_counts[trial_index] += np.histogram(aligned, EDGES)[0]
    curves = {}
    for group in TRAIN_GROUPS + HOLDOUT_GROUPS:
        by_condition = []
        for c in range(CONDITIONS):
            take = (raw_group == group) & (condition == c)
            assert np.any(take), (session["name"], group, c)
            by_condition.append(trial_counts[take].mean(0))
        curves[group] = np.mean(by_condition, axis=0) / (nunit * BIN_S)
    train_raw = np.mean([curves[group] for group in TRAIN_GROUPS], axis=0)
    holdout = np.mean([curves[group] for group in HOLDOUT_GROUPS], axis=0)
    metadata = dict(n_units=nunit,
                    training_n_raw_trials=int(np.isin(raw_group, TRAIN_GROUPS).sum()),
                    holdout_n_raw_trials=int(np.isin(raw_group, HOLDOUT_GROUPS).sum()),
                    training_n_condition_group_cells=CONDITIONS * len(TRAIN_GROUPS),
                    holdout_n_condition_group_cells=CONDITIONS * len(HOLDOUT_GROUPS))
    return train_raw, holdout, metadata


def frozen_model_curves(network, result):
    """Freeze an observed model realization; do not call it true expectation."""
    area = network["area"]
    ntrial = len(network["conditions"])
    assert ntrial == CONDITIONS * 8
    dt = .001
    samples_per_bin = int(round(BIN_S / dt))
    samples = result["sample_index"]
    bins = samples // samples_per_bin
    valid = (bins >= 0) & (bins < len(CENTERS))
    curves = []
    for area_index in [0, 1]:
        mask = valid & (area[result["unit"]] == area_index)
        counts = np.bincount(bins[mask], minlength=len(CENTERS))
        nunit = int(np.count_nonzero(area == area_index))
        curves.append(counts / (ntrial * nunit * BIN_S))
    return curves


def expected_mse_terms(generator, target, exposure):
    """Exact squared-error expectation for independent Poisson bin totals."""
    noise = float(np.mean(generator / exposure))
    mismatch = float(np.mean((generator - target) ** 2))
    return dict(expected_mse_to_generator_hz2=noise,
                fixed_mismatch_mse_hz2=mismatch,
                expected_mse_to_fixed_real_hz2=noise + mismatch)


def mse_mc_standard_error(generator, target, exposure, draws):
    """Exact standard error of the draw-mean MSE under this Poisson control."""
    delta = generator - target
    variance_per_bin = (generator / exposure ** 3 + 2 * generator ** 2 / exposure ** 2
                        + 4 * delta * generator / exposure ** 2
                        + 4 * delta ** 2 * generator / exposure)
    return float(np.sqrt(np.sum(variance_per_bin) / (len(generator) ** 2 * draws)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_hashes, model_hashes = {}, {}
    summaries, draws_rows, curve_rows, floors, metadata_rows = [], [], [], [], []
    plotting = []
    for pair_index, pair_names in enumerate(PAIRS):
        pair = "/".join(pair_names)
        tag = "_".join(pair_names)
        network_path = PROTOTYPE / f"{tag}_seed{MODEL_SEED}_network.npz"
        spikes_path = PROTOTYPE / f"{tag}_both_reference_seed{MODEL_SEED}.npz"
        model_hashes[network_path.name] = sha256(network_path)
        model_hashes[spikes_path.name] = sha256(spikes_path)
        with np.load(network_path) as network, np.load(spikes_path) as result:
            model_curves = frozen_model_curves(network, result)
        for area_index, name in enumerate(pair_names):
            session = load(name)
            source_hashes[name] = session["sha256"]
            train_raw, fixed_real, metadata = real_group_curves(session)
            metadata_rows.append(dict(pair=pair, area=name, **metadata))
            train_smooth = gaussian_filter1d(train_raw, sigma=SMOOTH_SIGMA_S / BIN_S, mode="reflect")
            generators = {"frozen_prototype_psth": model_curves[area_index],
                          "empirical_training_smoothed": train_smooth}
            for bin_index, time in enumerate(CENTERS):
                curve_rows.append(dict(pair=pair, area=name, time_center_s=float(time),
                                       bin_left_s=float(EDGES[bin_index]), bin_right_s=float(EDGES[bin_index + 1]),
                                       frozen_prototype_hz=float(generators["frozen_prototype_psth"][bin_index]),
                                       empirical_training_raw_hz=float(train_raw[bin_index]),
                                       empirical_training_smoothed_hz=float(train_smooth[bin_index]),
                                       empirical_holdout_hz=float(fixed_real[bin_index])))
            for generator_index, (generator_name, curve) in enumerate(generators.items()):
                fixed_curve = curve.copy()
                floor = float(np.mean((curve - fixed_real) ** 2))
                floors.append(dict(pair=pair, area=name, generator=generator_name,
                                   fixed_mismatch_mse_hz2=floor, fixed_mismatch_rmse_hz=float(np.sqrt(floor))))
                for repetitions in REPETITIONS:
                    exposure = repetitions * CONDITIONS * metadata["n_units"] * BIN_S
                    rng = np.random.default_rng(POISSON_SEED + pair_index * 100000
                                                + area_index * 10000 + generator_index * 1000 + repetitions)
                    rates = rng.poisson(curve[None, :] * exposure,
                                        size=(DRAWS, len(curve))) / exposure
                    mse_generator = np.mean((rates - curve) ** 2, axis=1)
                    mse_real = np.mean((rates - fixed_real) ** 2, axis=1)
                    rmse_generator, rmse_real = np.sqrt(mse_generator), np.sqrt(mse_real)
                    terms = expected_mse_terms(curve, fixed_real, exposure)
                    se_generator = mse_mc_standard_error(curve, curve, exposure, DRAWS)
                    se_real = mse_mc_standard_error(curve, fixed_real, exposure, DRAWS)
                    row = dict(pair=pair, area=name, generator=generator_name,
                               repetitions_per_condition=repetitions, total_poisson_trials=CONDITIONS * repetitions,
                               n_units=metadata["n_units"], n_draws=DRAWS, n_bins=len(CENTERS),
                               exposure_unit_trial_seconds_per_bin=exposure,
                               **terms,
                               mc_mean_mse_to_generator_hz2=float(mse_generator.mean()),
                               mc_mean_mse_to_fixed_real_hz2=float(mse_real.mean()),
                               mc_mean_rmse_to_generator_hz=float(rmse_generator.mean()),
                               mc_mean_rmse_to_fixed_real_hz=float(rmse_real.mean()),
                               mc_p025_rmse_to_generator_hz=float(np.quantile(rmse_generator, .025)),
                               mc_p975_rmse_to_generator_hz=float(np.quantile(rmse_generator, .975)),
                               mc_p025_rmse_to_fixed_real_hz=float(np.quantile(rmse_real, .025)),
                               mc_p975_rmse_to_fixed_real_hz=float(np.quantile(rmse_real, .975)),
                               exact_mc_standard_error_mse_to_generator_hz2=se_generator,
                               exact_mc_standard_error_mse_to_fixed_real_hz2=se_real,
                               mc_z_mse_to_generator=float((mse_generator.mean() - terms["expected_mse_to_generator_hz2"]) / se_generator),
                               mc_z_mse_to_fixed_real=float((mse_real.mean() - terms["expected_mse_to_fixed_real_hz2"]) / se_real))
                    summaries.append(row)
                    for draw in range(DRAWS):
                        draws_rows.append(dict(pair=pair, area=name, generator=generator_name,
                                               repetitions_per_condition=repetitions, draw=draw,
                                               mse_to_generator_hz2=float(mse_generator[draw]),
                                               mse_to_fixed_real_hz2=float(mse_real[draw]),
                                               rmse_to_generator_hz=float(rmse_generator[draw]),
                                               rmse_to_fixed_real_hz=float(rmse_real[draw])))
                    np.testing.assert_array_equal(curve, fixed_curve)
            plotting.append(dict(pair=pair, area=name, train=train_smooth, real=fixed_real,
                                 model=model_curves[area_index]))
    write_table(OUT / "summary.csv", summaries)
    write_table(OUT / "monte_carlo_draws.csv", draws_rows)
    write_table(OUT / "fixed_curves.csv", curve_rows)
    write_table(OUT / "mismatch_floors.csv", floors)
    write_table(OUT / "empirical_split.csv", metadata_rows)

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(4, 2, figsize=(12, 13), constrained_layout=True)
    for ax, item in zip(axes.flat, plotting):
        selected = [row for row in summaries if row["area"] == item["area"]]
        for generator_name, color, label in [("frozen_prototype_psth", "#be5b27", "Frozen prototype"),
                                              ("empirical_training_smoothed", "#267359", "Smoothed real training")]:
            rows = [row for row in selected if row["generator"] == generator_name]
            x = [row["repetitions_per_condition"] for row in rows]
            ax.plot(x, [row["mc_mean_rmse_to_generator_hz"] for row in rows], "o--", color=color,
                    alpha=.7, ms=3, label=label + ": to own generator")
            ax.plot(x, [row["mc_mean_rmse_to_fixed_real_hz"] for row in rows], "o-", color=color,
                    ms=3, label=label + ": to fixed real groups 7/8")
            ax.fill_between(x, [row["mc_p025_rmse_to_fixed_real_hz"] for row in rows],
                            [row["mc_p975_rmse_to_fixed_real_hz"] for row in rows], color=color, alpha=.12)
            ax.axhline(np.sqrt(rows[0]["fixed_mismatch_mse_hz2"]), color=color, lw=.8, alpha=.6)
        ax.set(title=item["area"], xlabel="Poisson repetitions per condition (96 conditions)",
               ylabel="PSTH RMSE (Hz/unit)", xscale="log", xticks=REPETITIONS)
        ax.set_xticklabels(REPETITIONS)
        ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.suptitle("Fixed-template counting-noise control: more repeats preserve the mismatch floor\n"
                 "100 Poisson draws; bands are draw percentiles, not biological confidence intervals", fontsize=12)
    fig.savefig(OUT / "repetition_rmse.png", dpi=170)
    fig.savefig(OUT / "repetition_rmse.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(4, 2, figsize=(12, 11), constrained_layout=True)
    for ax, item in zip(axes.flat, plotting):
        ax.plot(CENTERS, item["real"], color="#222222", label="Real groups 2207/2208", lw=1)
        ax.plot(CENTERS, item["model"], color="#be5b27", label="Frozen finite prototype PSTH", lw=1.3)
        ax.plot(CENTERS, item["train"], color="#267359", label="Real groups 2201–2206, smoothed", lw=1.3)
        ax.axvline(0., color="gray", lw=.8)
        ax.set(title=item["area"], xlabel="Seconds from EID118", ylabel="Population rate (Hz/unit)")
        ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    fig.suptitle("The fixed curves used in the repetition control\n"
                 "Prototype uses all-data anchors; real group split is by export marker, not verified chronology", fontsize=12)
    fig.savefig(OUT / "fixed_templates.png", dpi=170)
    fig.savefig(OUT / "fixed_templates.pdf")
    plt.close(fig)

    z_generator = max(abs(row["mc_z_mse_to_generator"]) for row in summaries)
    z_real = max(abs(row["mc_z_mse_to_fixed_real"]) for row in summaries)
    assert len(summaries) == len(PAIRS) * 2 * 2 * len(REPETITIONS)
    assert max(z_generator, z_real) < 6., "Monte Carlo results inconsistent with exact counting-noise moments"
    manifest = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=sha256(__file__), source_sha256=source_hashes, prototype_sha256=model_hashes,
        model_seed=MODEL_SEED, poisson_seed=POISSON_SEED, draws_per_setting=DRAWS,
        repetitions_per_condition=REPETITIONS, nominal_condition_count=CONDITIONS,
        bin_width_s=BIN_S, window_s=[float(EDGES[0]), float(EDGES[-1])],
        real_training_raw_groups=TRAIN_GROUPS, real_holdout_raw_groups=HOLDOUT_GROUPS,
        real_group_weighting="equal mean over conditions within each group, then equal mean over groups; duplicate condition rows averaged",
        smoothing=dict(training_only=True, gaussian_sigma_s=SMOOTH_SIGMA_S, boundary="reflect"),
        frozen_prototype="Observed both/reference seed20261109 PSTH across 768 simulation trials, frozen as the exact Poisson template; NOT the true recurrent-model expectation",
        counting_model="Independent Poisson totals per area/time bin with mean template_rate * n_units * 96 * repetitions * bin_width; conditions set exposure, no condition-specific Poisson curves are generated",
        expected_mse_identity="E[mean((estimate-target)^2)]=mean(template/exposure)+mean((template-target)^2), conditional on both fixed curves",
        rmse_interpretation="mean RMSE is not sqrt(expected MSE); identity is verified on squared errors",
        evidence_status="Counting-noise control only; prototype all-data anchors prevent held-out biological-generalization inference",
        summary_row_count=len(summaries), monte_carlo_draw_row_count=len(draws_rows),
        checks=dict(generator_fixed_across_repetitions=True, all_condition_group_cells_present=True,
                    exact_poisson_mse_moments_checked=True,
                    max_absolute_mc_z_to_generator=z_generator, max_absolute_mc_z_to_fixed_real=z_real),
        limitations=["No recurrent network is rerun; no refractory effects, spike correlations or adaptation are preserved by the Poisson control",
                     "Frozen finite-simulation PSTH is estimated from one simulation, not the exact recurrent expectation",
                     "The real holdout curve is noisy and may differ across export groups; its noise/drift remains in the fixed mismatch floor",
                     "Prototype anchors use all 775 real trials, including groups 2207/2208; this is not an independent predictive validation",
                     "Training-only smoothing supplies a descriptive comparator, not an identified true biological intensity",
                     "Increasing repetitions reduces conditional counting error; it cannot correct fixed template mismatch",
                     "Poisson Monte Carlo draw percentiles do not quantify uncertainty in real data or model parameters"])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output_dir": str(OUT), "summary_rows": len(summaries),
                      "draw_rows": len(draws_rows), "max_mc_z_generator": z_generator,
                      "max_mc_z_real": z_real}, indent=2))


if __name__ == "__main__":
    main()
