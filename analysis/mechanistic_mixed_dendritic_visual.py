"""Recount held-out short intervals and plot mixed-dendrite outcomes."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_fastburst_metrics import PHASES, WINDOWS_S
from mechanistic_lif_fit import sha
from paired_area_followup import ROOT, load


OUT = ROOT / "results/simulation_network/mechanistic_mixed_dendritic"
DIAG = ROOT / "results/mechanistic_mixed_dendritic_diagnostics"
MODELS = (
    "inherited_control", "geometry_matched_passive", "all_active_diagnostic",
    "mixed_candidate", "effective_selected",
)
AREAS = ("CIP", "V3A")
EDGES_MS = np.array([0., 2., 3., 4., 4.5, 5., 10., 20., np.inf])
COLLATERAL = (
    "first_early_mae", "first_legacy_mae", "first_cond25_mae", "first_full_mae",
    "first_no_spike_mae", "mmd", "area_psth_rmse_hz", "peak_amplitude_error",
    "peak_time_error_ms", "postpeak_error", "covariance_error", "real_cross_r",
    "sim_cross_r", "fano_distribution_w1", "isi_cdf_mae", "pre_band25_mae",
)


def event_counts(step, trial, unit, weights, n_units, start_s, dt_s):
    """Return weighted interval-bin and spike counts by phase and observed unit."""
    step, trial, unit = (np.asarray(value, dtype=np.int64) for value in (step, trial, unit))
    if not (step.shape == trial.shape == unit.shape):
        raise ValueError("Spike step, trial and unit must have the same shape")
    if np.any((trial < 0) | (trial >= len(weights))) or np.any((unit < 0) | (unit >= n_units)):
        raise ValueError("Out-of-range trial or observed unit")
    bounds = np.rint((WINDOWS_S - start_s) / dt_s).astype(np.int64)
    np.testing.assert_allclose(start_s + bounds * dt_s, WINDOWS_S, rtol=0, atol=1e-12)
    edges = np.round(EDGES_MS / (1000 * dt_s), 10)
    key = trial * n_units + unit
    order = np.lexsort((step, key))
    step, trial, unit, key = (value[order] for value in (step, trial, unit, key))
    same = np.diff(key) == 0
    left, right = step[:-1][same], step[1:][same]
    gap_unit, gap_trial = unit[1:][same], trial[1:][same]
    bin_count = len(edges) - 1
    bins = np.searchsorted(edges, right - left, side="right") - 1
    encoded = gap_unit * bin_count + bins
    intervals = np.zeros((len(bounds), n_units, bin_count), dtype=float)
    spikes = np.zeros((len(bounds), n_units), dtype=float)
    for phase, (lo, hi) in enumerate(bounds):
        take = (left >= lo) & (right < hi)
        intervals[phase] = np.bincount(
            encoded[take], weights=weights[gap_trial[take]], minlength=n_units * bin_count,
        ).reshape(n_units, bin_count)
        take = (step >= lo) & (step < hi)
        spikes[phase] = np.bincount(unit[take], weights=weights[trial[take]], minlength=n_units)
    return intervals, spikes


def recorded_counts(names, sessions, rows, weights, area):
    step, trial, unit = [], [], []
    offset = 0
    for region, name in enumerate(names):
        session = sessions[name]
        count = len(session["labels"])
        np.testing.assert_array_equal(np.flatnonzero(area == region), np.arange(offset, offset + count))
        for t, row in enumerate(rows):
            for u, events in enumerate(session["spikes"][row]):
                clock = (events - session["ev"][118][row]) * 30_000
                ticks = np.rint(clock).astype(np.int64)
                np.testing.assert_allclose(clock, ticks, rtol=0, atol=1e-4)
                take = (ticks >= -7500) & (ticks < 15000)
                step.extend(ticks[take])
                trial.extend([t] * int(take.sum()))
                unit.extend([offset + u] * int(take.sum()))
        offset += count
    return event_counts(step, trial, unit, weights, len(area), 0., 1. / 30_000)


def generated_counts(archive, graph, p, weights, area, readout):
    prefix = f"outer_graph{graph}_"
    raw = lambda name: archive[prefix + name]
    np.testing.assert_array_equal(raw("network_readout_indices"), readout)
    network_area = raw("network_area")
    np.testing.assert_array_equal(network_area[readout], area)
    lookup = np.full(len(network_area), -1, dtype=int)
    lookup[readout] = np.arange(len(area))
    unit = lookup[raw("spike_unit")]
    keep = unit >= 0
    intervals, spikes = event_counts(raw("spike_step")[keep], raw("spike_trial")[keep],
                                    unit[keep], weights, len(area), p["start_s"], p["dt_s"])
    return intervals, spikes, ~raw("network_inhibitory")[readout]


def population(intervals, area):
    total = np.stack([intervals[:, area == a].sum(axis=1) for a in range(2)], axis=1)
    denominator = total.sum(axis=-1)
    if np.any(denominator == 0):
        raise ValueError("Each phase and area needs at least one interval")
    exposure = np.diff(WINDOWS_S, axis=1) * np.bincount(area, minlength=2)[None, :]
    return total / denominator[..., None], total / exposure[..., None], denominator


def unit_profiles(intervals, spikes, area):
    """Summarize across units in each area while keeping raw counts available."""
    counts = intervals[0].sum(axis=-1)
    short = intervals[0, :, 1:5].sum(axis=-1)
    fraction = np.divide(short, counts, out=np.full_like(short, np.nan), where=counts > 0)
    duration = WINDOWS_S[0, 1] - WINDOWS_S[0, 0]
    profiles = {}
    for a, name in enumerate(AREAS):
        mask = area == a
        n = int(mask.sum())
        q = fraction[mask & (counts > 0)]
        mass = short[mask]
        occupied = np.count_nonzero(mass > 0) / n
        profiles[name] = {
            "unit_count": n,
            "unit_count_with_any_interval": len(q),
            "unit_fraction_with_a_2to5ms_interval": float(occupied),
            "unit_fraction_quantiles_10_50_90": np.quantile(q, [.1, .5, .9]).tolist(),
            "unit_density_quantiles_10_50_90": np.quantile(mass / duration, [.1, .5, .9]).tolist(),
            "top_quartile_share_of_short_intervals": (
                float(np.sort(mass)[-max(1, (n + 3) // 4):].sum() / mass.sum()) if mass.sum() else None
            ),
            "unit_rate_hz": (spikes[0, mask] / duration).tolist(),
            "unit_interval_counts": counts[mask].tolist(),
            "unit_2to5ms_interval_fraction": [float(v) if np.isfinite(v) else None for v in fraction[mask]],
            "unit_2to5ms_interval_density": (mass / duration).tolist(),
        }
    return profiles


def checks(p, d, expected, expected_d):
    """Validate the independently split [2, 5) band against frozen counts."""
    for actual, saved in ((p, expected), (d, expected_d)):
        coarsened = np.concatenate([actual[..., :1], actual[..., 1:5].sum(axis=-1, keepdims=True),
                                    actual[..., 5:7]], axis=-1)
        np.testing.assert_allclose(coarsened, saved, atol=1e-11, rtol=0)


def matching(e, subtype, area_tolerance=1., subtype_tolerance=2.):
    """Report independent constraints on pooled E and E by assigned subtype."""
    residual = np.asarray(e) - e[0]
    class_residual = np.asarray(subtype) - subtype[0]
    answer = {}
    for model, group, sub in zip(MODELS, residual, class_residual):
        area_ok = bool(np.all(np.abs(group.mean(axis=0)) <= area_tolerance + 1e-10))
        subtype_ok = bool(np.all(np.abs(sub.mean(axis=0)) <= subtype_tolerance + 1e-10))
        answer[model] = dict(
            graph_area_residual_hz=group.tolist(), graph_area_subtype_residual_hz=sub.tolist(),
            mean_area_matched=area_ok, mean_subtype_matched=subtype_ok,
            matched=area_ok and subtype_ok,
            both_constraints_each_graph_matched=bool(
                np.all(np.abs(group) <= area_tolerance + 1e-10)
                and np.all(np.abs(sub) <= subtype_tolerance + 1e-10)
            ),
        )
    return answer


def summary_profile(profiles):
    fields = ("unit_fraction_with_a_2to5ms_interval", "unit_fraction_quantiles_10_50_90",
              "unit_density_quantiles_10_50_90", "top_quartile_share_of_short_intervals")
    answer = {}
    for area in AREAS:
        answer[area] = {}
        for field in fields:
            values = [p[area][field] for p in profiles if p[area][field] is not None]
            answer[area][field] = np.mean(values, axis=0).tolist() if values else None
    return answer


def figure(data, destination):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), sharey=True, layout="constrained")
    scheme = (
        ("Recording", data["recording_fraction"], "#172c3c"),
        ("Inherited", data["fraction_by_model"][0], "#8194a0"),
        ("All active", data["fraction_by_model"][2], "#c5755e"),
        ("Mixed candidate", data["fraction_by_model"][3], "#477bbb"),
        ("Effective model", data["fraction_by_model"][4], "#298370"),
    )
    starts = np.arange(6)
    captions = ("<2", "2–3", "3–4", "4–4.5", "4.5–5", "5–10")
    width = .158
    for a, ax in enumerate(axes):
        for i, (label, values, color) in enumerate(scheme):
            y = np.asarray(values)[a, :6] * 100
            ax.bar(starts + (i - 2) * width, y, width, color=color, label=label)
        ax.set(title=AREAS[a], xlabel="Interval length (ms)", xticks=starts, xticklabels=captions)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of all intervals (%)")
    fig.suptitle("Short spike intervals before stimulation\n"
                 "16 held-out folds, −250 to 0 ms", fontsize=14, weight="semibold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", frameon=False, ncol=5)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete" or manifest["rows"]["fits"] != 16:
        raise ValueError("The completed 16-case experiment is required")
    outer_csv = OUT / "outer_metrics.csv"
    inputs = {str(path.resolve()): sha(path) for path in (manifest_path, outer_csv, Path(__file__))}
    with outer_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(row["pair"], int(row["fold"]), row["model"], int(row["graph_index"])): row for row in rows}
    assert len(rows) == len(index) == 16 * len(MODELS) * 2
    sessions, cases = {}, []
    real_population, simulated_population = [], []
    profiles = {name: [] for name in ("recording", *MODELS)}
    checked_scores = []
    for filename, digest in sorted(manifest["output_fit_sha256"].items()):
        path = OUT / filename
        assert sha(path) == digest
        inputs[str(path)] = digest
        with np.load(path, allow_pickle=False) as fit:
            assert tuple(map(str, fit["variant_names"])) == MODELS
            paired = str(fit["pair"])
            names = paired.split("/")
            fold = int(fit["fold"])
            area, readout = fit["area"], fit["readout_indices"]
            p = json.loads(fit["parameters_json"].item())
            expected = json.loads(fit["real_outer_fastburst_json"].item())
            for name in names:
                if name not in sessions:
                    sessions[name] = load(name)
                source_digest = sessions[name]["sha256"]
                assert source_digest == expected["sources"][name]
                inputs[str(ROOT / "data" / f"{name}.mat")] = source_digest
            rw = balanced_weights(fit["real_conditions"], fit["real_groups"], fit["real_weights"])
            sw = balanced_weights(fit["sim_conditions"], fit["sim_groups"], fit["sim_weights"])
            real_counts, real_spikes = recorded_counts(names, sessions, fit["test_rows"], rw, area)
            rp, rd, rn = population(real_counts, area)
            checks(rp, rd, expected["band_probability"], expected["band_density"])
            np.testing.assert_allclose(rn, expected["interval_count"], atol=1e-10, rtol=0)
            profile_real = unit_profiles(real_counts, real_spikes, area)
            profiles["recording"].append(profile_real)
            real_population.append((rp, rd))
            p_expected = fit["all_outer_band_probability"]
            d_expected = fit["all_outer_band_density"]
            n_expected = fit["all_outer_interval_count"]
            subtype_mask = fit["outer_mixed_active_mask"]
            outer_rates = fit["all_outer_observed_e_pre_rates_hz"]
            outer_subtypes = fit["all_outer_subtype_pre_rates_hz"]
            out_by_model, model_profiles = [], {}
            archive_results = {}
            for model_idx, (model, raw_path, raw_digest) in enumerate(
                    zip(MODELS, fit["archive_paths"], fit["archive_sha256"], strict=True)):
                raw_path, raw_digest = str(raw_path), str(raw_digest)
                if raw_path not in inputs:
                    assert sha(raw_path) == raw_digest
                    inputs[raw_path] = raw_digest
                else:
                    assert inputs[raw_path] == raw_digest
                if raw_path not in archive_results:
                    with np.load(raw_path, allow_pickle=False) as archive:
                        archive_results[raw_path] = [generated_counts(archive, g, p, sw, area, readout)
                                                     for g in range(2)]
                graph_values, unit_values = [], []
                for graph, (counts, spikes, excitatory) in enumerate(archive_results[raw_path]):
                    probability, density, denominator = population(counts, area)
                    checks(probability, density, p_expected[model_idx, graph], d_expected[model_idx, graph])
                    np.testing.assert_allclose(denominator, n_expected[model_idx, graph], atol=1e-10, rtol=0)
                    actual_error = np.abs((probability[0, :, 1:5] - rp[0, :, 1:5]).sum(axis=-1)).mean()
                    saved_error = float(index[paired, fold, model, graph]["pre_band25_mae"])
                    np.testing.assert_allclose(actual_error, saved_error, atol=1e-11, rtol=0)
                    checked_scores.append(float(abs(actual_error - saved_error)))
                    rates = spikes[0] / .25
                    mask = subtype_mask[graph]
                    assert np.all(~mask | excitatory)
                    actual_e = [rates[(area == a) & excitatory].mean() for a in range(2)]
                    actual_sub = [[rates[(area == a) & excitatory & (mask == subtype)].mean()
                                   for subtype in (False, True)] for a in range(2)]
                    np.testing.assert_allclose(actual_e, outer_rates[model_idx, graph], atol=1e-10, rtol=0)
                    np.testing.assert_allclose(actual_sub, outer_subtypes[model_idx, graph], atol=1e-10, rtol=0)
                    graph_values.append((probability, density))
                    unit_values.append(unit_profiles(counts, spikes, area))
                out_by_model.append(graph_values)
                profiles[model].extend(unit_values)
                model_profiles[model] = unit_values
            simulated_population.append(out_by_model)
            raw_model_2to5 = np.asarray(out_by_model)[:, :, 0, 0, :, 1:5].sum(axis=-1)
            raw_model_density_2to5 = np.asarray(out_by_model)[:, :, 1, 0, :, 1:5].sum(axis=-1)
            cases.append(dict(
                pair=paired, fold=fold, promotion_pass=bool(fit["promotion_pass"]),
                subtype_dc_offsets_pa=fit["subtype_dc_offsets_pa"].tolist(),
                graph_assigned_active_observed_mask=subtype_mask.tolist(),
                graph_active_counts_by_area=np.column_stack(
                    [np.count_nonzero(subtype_mask & (area == a), axis=1) for a in range(2)]
                ).tolist(),
                outer_pre_2to5_fraction_by_model_graph_area=raw_model_2to5.tolist(),
                outer_pre_2to5_density_by_model_graph_area=raw_model_density_2to5.tolist(),
                outer_pre_2to5_recording_fraction=rp[0, :, 1:5].sum(axis=-1).tolist(),
                outer_pre_2to5_recording_density=rd[0, :, 1:5].sum(axis=-1).tolist(),
                training_matching=matching(fit["all_training_observed_e_pre_rates_hz"],
                                           fit["all_training_subtype_pre_rates_hz"]),
                outer_matching=matching(outer_rates, outer_subtypes),
                recording_unit_profiles=profile_real, model_unit_profiles=model_profiles,
            ))
        print(f"Recounted {paired}, fold {fold + 1}", flush=True)
    real = np.asarray(real_population)  # case × metric × phase × area × bin
    sim = np.asarray(simulated_population)  # case × model × graph × metric × phase × area × bin
    stages = {}
    for k, phase in enumerate(PHASES):
        actual, predicted = real[:, 0, k], sim[:, :, :, 0, k]
        target, measured = actual[..., 1:5].sum(axis=-1), predicted[..., 1:5].sum(axis=-1)
        target_lt10, measured_lt10 = actual[..., :6].sum(axis=-1), predicted[..., :6].sum(axis=-1)
        target_mean, measured_mean = target.mean(axis=0), measured.mean(axis=(0, 2))
        narrow = predicted[..., 3].mean(axis=(0, 2))
        stages[phase] = dict(
            recording_fraction=actual.mean(axis=0).tolist(),
            fraction_by_model=predicted.mean(axis=(0, 2)).tolist(),
            recording_density=real[:, 1, k].mean(axis=0).tolist(),
            density_by_model=sim[:, :, :, 1, k].mean(axis=(0, 2)).tolist(),
            recording_2to5_fraction=target_mean.tolist(),
            model_2to5_fraction=measured_mean.tolist(),
            recording_lt10_fraction=target_lt10.mean(axis=0).tolist(),
            model_lt10_fraction=measured_lt10.mean(axis=(0, 2)).tolist(),
            recording_2to5_density=real[:, 1, k, :, 1:5].sum(axis=-1).mean(axis=0).tolist(),
            model_2to5_density=sim[:, :, :, 1, k, :, 1:5].sum(axis=-1).mean(axis=(0, 2)).tolist(),
            recording_4to4p5_share_of_2to5=(actual[..., 3].mean(axis=0) / target_mean).tolist(),
            model_4to4p5_share_of_2to5=[
                [float(num / den) if den > 0 else None for num, den in zip(nums, dens)]
                for nums, dens in zip(narrow, measured_mean)
            ],
            mean_2to5_fraction_mae_by_model=np.abs(measured - target[:, None, None]).mean(axis=(0, 2, 3)).tolist(),
            mean_lt10_fraction_mae_by_model=np.abs(
                measured_lt10 - target_lt10[:, None, None]
            ).mean(axis=(0, 2, 3)).tolist(),
            mean_fine_bin_fraction_mae_by_model=np.abs(predicted - actual[:, None, None]).mean(axis=(0, 2, 3)).tolist(),
        )
    collateral = {model: {field: float(np.mean([float(r[field]) for r in rows if r["model"] == model]))
                          for field in COLLATERAL if field in rows[0]} for model in MODELS}
    counts = {
        stage: {model: {
            field: sum(case[f"{stage}_matching"][model][field] for case in cases)
            for field in ("mean_area_matched", "mean_subtype_matched", "matched",
                          "both_constraints_each_graph_matched")
        } for model in MODELS} for stage in ("training", "outer")
    }
    result = dict(
        status="complete", models=MODELS, areas=AREAS, phases=PHASES,
        edges_ms=[float(x) if np.isfinite(x) else None for x in EDGES_MS],
        promoted_cases=sum(c["promotion_pass"] for c in cases), cases=cases,
        stages=stages, pre_unit_heterogeneity={model: summary_profile(group) for model, group in profiles.items()},
        matching_case_counts=counts, outer_collateral_by_model=collateral,
        estimand=("Within-trial adjacent intervals with both endpoints inside each half-open phase. "
                  "Equal conditions and observed groups within condition, equal held-out case and graph "
                  "weights after count aggregation. Unit summaries average within-area graph/case "
                  "quantiles, conditioning fraction quantiles on units with an observed interval. "
                  "All-active/passive are previous diagnostic archives. Effective models use the "
                  "frozen training decision. Fold test groups are disjoint, with recordings and "
                  "training groups reused across folds. Subtypes are synthetic assignments."),
    )
    DIAG.mkdir(parents=True, exist_ok=True)
    image = DIAG / "mixed_dendritic_timing.png"
    summary = DIAG / "summary.json"
    figure(stages["pre"], image)
    summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    validation = dict(status="PASS", fit_count=len(cases), raw_outer_graph_primary_checks=len(checked_scores),
                      maximum_primary_abs_difference=max(checked_scores), primary_recounted_from_events=True)
    artifact = {path.name: sha(path) for path in (image, summary)}
    (DIAG / "manifest.json").write_text(json.dumps(dict(
        status="complete", source_sha256={str(Path(__file__).resolve()): sha(__file__)},
        input_sha256=inputs, artifact_sha256=artifact, validation=validation,
    ), indent=2) + "\n")
    print(json.dumps(dict(promoted=result["promoted_cases"], validation=validation, matching_case_counts=counts)),
          flush=True)


if __name__ == "__main__":
    main()
