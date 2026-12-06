"""Summarize held-out timing for activity-dependent dendritic recruitment."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_fastburst_metrics import PHASES
from mechanistic_lif_fit import sha
from mechanistic_mixed_dendritic_visual import (
    AREAS, COLLATERAL, checks, generated_counts, population, recorded_counts,
)
from mechanistic_stateburst_visual import (
    BINS, COLORS, averaged_profiles, recruitment_summary, refined, unit_profiles,
)
from paired_area_followup import ROOT, load


OUT = ROOT / "results/simulation_network/mechanistic_activityburst"
DIAG = ROOT / "results/mechanistic_activityburst_diagnostics"
MODELS = (
    "inherited_control", "stateburst_diagnostic", "activityburst_candidate", "effective_selected",
)
PAIR4 = "CIP_4/V3A_4"
LABELS = ("Recording", "Previous selected model", "Original burst gate", "Activity gate", "Selected model")


def rate_matching(fit, stage):
    rates = fit[f"all_{stage}_observed_e_pre_rates_hz"]
    residuals = rates - rates[0]
    tolerance = float(fit["rate_tolerance_hz"])
    return {model: dict(by_graph_area_hz=residual.tolist(),
                        rates_by_graph_area_hz=rate.tolist(),
                        mean_by_area_hz=residual.mean(axis=0).tolist(),
                        mean_matched=bool(np.all(np.abs(residual.mean(axis=0)) <= tolerance + 1e-10)),
                        each_graph_matched=bool(np.all(np.abs(residual) <= tolerance + 1e-10)))
            for model, rate, residual in zip(MODELS, rates, residuals, strict=True)}


def event_recruitment(archive, graph, parameters, weights, area, readout, excitatory):
    report = recruitment_summary(archive, graph, parameters, weights, area, readout, excitatory)
    prefix = f"outer_graph{graph}_dendritic_recruitment_"
    steps = archive[prefix + "step"]
    bounds = np.rint((np.array([-.25, 0.]) - parameters["start_s"]) / parameters["dt_s"]).astype(int)
    present = (steps >= bounds[0]) & (steps < bounds[1])
    trials = archive[prefix + "trial"][present]
    units = archive[prefix + "unit"][present]
    network_area = archive[f"outer_graph{graph}_network_area"]
    columns = (("strength", "mean_recruitment_strength"), ("activity_hz", "mean_prior_activity_hz"))
    for key, label in columns:
        if prefix + key not in archive:
            continue
        v = archive[prefix + key][present]
        for a, name in enumerate(AREAS):
            take = network_area[units] == a
            report[name][label] = float(np.average(v[take], weights=weights[trials[take]])) if take.any() else None
    return report


def average_recruitment(cases):
    grouped = {}
    for label in MODELS[1:3]:
        grouped[label] = {}
        for area in AREAS:
            rows = [g[area] for case in cases for g in case["recruitment_by_model_graph"][label]]
            grouped[label][area] = {
                key: float(np.mean([r[key] for r in rows if r[key] is not None]))
                if any(r[key] is not None for r in rows) else None
                for key in rows[0]
            }
    return grouped


def phase_summary(actual, measured, actual_density, measured_density):
    """Calculate absolute errors separately for each case, graph and area."""
    residual = measured - actual[:, None, None]
    result = dict(
        recording_fraction=actual.mean(axis=0).tolist(),
        fraction_by_model=measured.mean(axis=(0, 2)).tolist(),
        recording_density=actual_density.mean(axis=0).tolist(),
        density_by_model=measured_density.mean(axis=(0, 2)).tolist(),
        per_bin_fraction_mae_by_model=np.abs(residual).mean(axis=(0, 2, 3)).tolist(),
        refined_2to5_fraction_mae_by_model=np.abs(residual[..., 1:4]).mean(axis=(0, 2, 3, 4)).tolist(),
    )
    for name, subset in (("2to4", slice(1, 3)), ("2to5", slice(1, 4)), ("lt10", slice(0, 5))):
        result[f"recording_{name}_fraction"] = actual[..., subset].sum(axis=-1).mean(axis=0).tolist()
        result[f"model_{name}_fraction"] = measured[..., subset].sum(axis=-1).mean(axis=(0, 2)).tolist()
        result[f"recording_{name}_density"] = actual_density[..., subset].sum(axis=-1).mean(axis=0).tolist()
        result[f"model_{name}_density"] = measured_density[..., subset].sum(axis=-1).mean(axis=(0, 2)).tolist()
        result[f"mean_{name}_fraction_mae_by_model"] = (
            np.abs(residual[..., subset].sum(axis=-1)).mean(axis=(0, 2, 3)).tolist()
        )
    return result


def figure(summary, destination):
    fig, panels = plt.subplots(2, 2, figsize=(10.7, 7.15), layout="constrained")
    pre = summary["stages"]["pre"]
    p = np.asarray([pre["recording_fraction"], *pre["fraction_by_model"]])
    coverage = np.array([
        [summary["pre_unit_heterogeneity"][model][area]["2to4"]["coverage"] for area in AREAS]
        for model in ("recording", *MODELS)
    ])
    pair_pre = summary["pre_by_pair"][PAIR4]
    density = np.asarray([pair_pre["recording_2to4_density"], *pair_pre["model_2to4_density"]])
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        offset = (i - 2) * .16
        for area, ax in enumerate(panels[0]):
            ax.bar(np.arange(5) + offset, 100 * p[i, area, :5], .16, color=color, label=label)
        panels[1, 0].bar(np.arange(2) + offset, 100 * coverage[i], .16, color=color)
        panels[1, 1].bar(np.arange(2) + offset, density[i], .16, color=color)
    for area, ax in enumerate(panels[0]):
        ax.set(title=AREAS[area], xlabel="Interval length (ms)", xticks=np.arange(5),
               xticklabels=BINS[:5], ylim=(0, 1.11 * np.max(p[..., :5]) * 100))
    panels[0, 0].set_ylabel("Share of all intervals (%)")
    panels[1, 0].set(title="Unit coverage", ylabel="Units with a 2–4 ms interval (%)",
                    xticks=np.arange(2), xticklabels=AREAS, ylim=(0, 105))
    panels[1, 1].set(title="CIP₄ / V3A₄", ylabel="2–4 ms intervals per unit per second",
                    xticks=np.arange(2), xticklabels=AREAS, ylim=(0, 1.15 * density.max()))
    for ax in panels.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
    fig.suptitle("Short spike intervals before stimulation\n"
                 "16 held-out folds, −250 to 0 ms", fontsize=14, weight="semibold")
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside lower center",
               frameon=False, ncol=5, fontsize=9)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    manifest_file, outer_csv = OUT / "manifest.json", OUT / "outer_metrics.csv"
    manifest = json.loads(manifest_file.read_text())
    if manifest["status"] != "complete" or manifest["rows"]["fits"] != 16:
        raise ValueError("The completed 16-case experiment is required")
    path = Path(__file__).resolve()
    sources = {str(p): sha(p) for p in (path, path.with_name("mechanistic_stateburst_visual.py"),
                                      path.with_name("mechanistic_mixed_dendritic_visual.py"))}
    inputs = {str(p.resolve()): sha(p) for p in (manifest_file, outer_csv)}
    inputs.update(sources)
    with outer_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in rows}
    assert len(rows) == len(index) == 16 * len(MODELS) * 2
    sessions, cases = {}, []
    real_values, simulated_values = [], []
    profiles = {name: [] for name in ("recording", *MODELS)}
    errors = {"pre_fine_mae": [], "pre_band25_mae": []}
    for filename, digest in sorted(manifest["output_fit_sha256"].items()):
        path = OUT / filename
        assert sha(path) == digest
        inputs[str(path)] = digest
        with np.load(path, allow_pickle=False) as fit:
            assert tuple(map(str, fit["variant_names"])) == MODELS
            pair, fold = str(fit["pair"]), int(fit["fold"])
            names = pair.split("/")
            area = fit["area"]
            readout = fit["readout_indices"]
            parameters = json.loads(fit["parameters_json"].item())
            expected = json.loads(fit["real_outer_fastburst_json"].item())
            for name in names:
                if name not in sessions:
                    sessions[name] = load(name)
                digest = sessions[name]["sha256"]
                assert digest == expected["sources"][name]
                inputs[str(ROOT / "data" / f"{name}.mat")] = digest
            rw = balanced_weights(fit["real_conditions"], fit["real_groups"], fit["real_weights"])
            sw = balanced_weights(fit["sim_conditions"], fit["sim_groups"], fit["sim_weights"])
            counts, spikes = recorded_counts(names, sessions, fit["test_rows"], rw, area)
            p, d, den = population(counts, area)
            checks(p, d, expected["band_probability"], expected["band_density"])
            np.testing.assert_allclose(den, expected["interval_count"], atol=1e-10, rtol=0)
            rp, rd = refined(p), refined(d)
            rf = json.loads(fit["real_outer_fine_json"].item())
            np.testing.assert_allclose(rp[0, :, 1:4], rf["pre_fine_probability"], atol=1e-11, rtol=0)
            np.testing.assert_allclose(rd[0, :, 1:4], rf["pre_fine_density"], atol=1e-11, rtol=0)
            np.testing.assert_allclose(den[0], rf["pre_fine_interval_count"], atol=1e-10, rtol=0)
            profile = unit_profiles(counts, spikes, area)
            profiles["recording"].append(profile)
            real_values.append((rp, rd))
            expected_p = fit["all_outer_band_probability"]
            expected_d = fit["all_outer_band_density"]
            expected_n = fit["all_outer_interval_count"]
            expected_rates = fit["all_outer_observed_e_pre_rates_hz"]
            expected_fp = fit["all_outer_pre_fine_probability"]
            expected_fd = fit["all_outer_pre_fine_density"]
            expected_fn = fit["all_outer_pre_fine_interval_count"]
            cache, model_values, model_profiles, recruitment = {}, [], {}, {}
            for i, (model, raw_path, digest) in enumerate(
                    zip(MODELS, fit["archive_paths"], fit["archive_sha256"], strict=True)):
                raw_path, digest = str(raw_path), str(digest)
                if raw_path not in inputs:
                    assert sha(raw_path) == digest
                    inputs[raw_path] = digest
                else:
                    assert inputs[raw_path] == digest
                if raw_path not in cache:
                    with np.load(raw_path, allow_pickle=False) as archive:
                        cache[raw_path] = [generated_counts(archive, g, parameters, sw, area, readout)
                                           for g in range(2)]
                        prefix = "outer_graph0_"
                        if prefix + "dendritic_recruitment_step" in archive:
                            cache[raw_path + "_recruitment"] = [
                                event_recruitment(archive, g, parameters, sw, area, readout, entry[2])
                                for g, entry in enumerate(cache[raw_path])
                            ]
                if raw_path + "_recruitment" in cache:
                    recruitment[model] = cache[raw_path + "_recruitment"]
                vals, prof = [], []
                for g, (counts, spikes, excitatory) in enumerate(cache[raw_path]):
                    p, d, n = population(counts, area)
                    checks(p, d, expected_p[i, g], expected_d[i, g])
                    np.testing.assert_allclose(n, expected_n[i, g], atol=1e-10, rtol=0)
                    r = [(spikes[0, (area == a) & excitatory] / .25).mean() for a in range(2)]
                    np.testing.assert_allclose(r, expected_rates[i, g], atol=1e-10, rtol=0)
                    p, d = refined(p), refined(d)
                    np.testing.assert_allclose(p[0, :, 1:4], expected_fp[i, g], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(d[0, :, 1:4], expected_fd[i, g], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(n[0], expected_fn[i, g], atol=1e-10, rtol=0)
                    delta = p[0, :, 1:4] - rp[0, :, 1:4]
                    row = index[pair, fold, model, g]
                    for key, value in (
                        ("pre_fine_mae", np.abs(delta).mean()),
                        ("pre_band25_mae", np.abs(delta.sum(axis=-1)).mean()),
                    ):
                        saved = float(row[key])
                        np.testing.assert_allclose(value, saved, atol=1e-11, rtol=0)
                        errors[key].append(float(abs(value - saved)))
                    vals.append((p, d))
                    prof.append(unit_profiles(counts, spikes, area))
                model_values.append(vals)
                profiles[model].extend(prof)
                model_profiles[model] = prof
            assert all(m in recruitment for m in MODELS[1:3])
            simulated_values.append(model_values)
            vals = np.asarray(model_values)
            cases.append(dict(pair=pair, fold=fold, promotion_pass=bool(fit["promotion_pass"]),
                              rate_matching={s: rate_matching(fit, s) for s in ("training", "outer")},
                              pre_recording_fraction_by_area_bin=rp[0].tolist(),
                              pre_recording_density_by_area_bin=rd[0].tolist(),
                              pre_fraction_by_model_graph_area_bin=vals[:, :, 0, 0].tolist(),
                              pre_density_by_model_graph_area_bin=vals[:, :, 1, 0].tolist(),
                              recording_unit_profiles=profile, model_unit_profiles=model_profiles,
                              recruitment_by_model_graph=recruitment))
        print(f"Recounted {pair}, fold {fold + 1}", flush=True)
    real, sim = map(np.asarray, (real_values, simulated_values))
    stages = {phase: phase_summary(real[:, 0, k], sim[:, :, :, 0, k],
                                   real[:, 1, k], sim[:, :, :, 1, k])
              for k, phase in enumerate(PHASES)}
    pair_summaries = {}
    for pair in sorted({case["pair"] for case in cases}):
        mask = np.asarray([case["pair"] == pair for case in cases])
        pair_summaries[pair] = phase_summary(real[mask, 0, 0], sim[mask, :, :, 0, 0],
                                             real[mask, 1, 0], sim[mask, :, :, 1, 0])
        pair_summaries[pair]["recruitment"] = average_recruitment([c for c in cases if c["pair"] == pair])
    collateral = {model: {key: float(np.mean([float(r[key]) for r in rows if r["model"] == model]))
                          for key in COLLATERAL if key in rows[0]} for model in MODELS}
    matching = {stage: {model: {
        key: sum(case["rate_matching"][stage][model][key] for case in cases)
        for key in ("mean_matched", "each_graph_matched")
    } for model in MODELS} for stage in ("training", "outer")}
    summary = dict(
        status="complete", models=MODELS, bins_ms=BINS, areas=AREAS,
        promoted_cases=sum(c["promotion_pass"] for c in cases), cases=cases,
        stages=stages, pre_by_pair=pair_summaries,
        pre_unit_heterogeneity={model: averaged_profiles(group) for model, group in profiles.items()},
        outer_collateral_by_model=collateral, matching_case_counts=matching,
        recruitment_pre=average_recruitment(cases),
        estimand=("Within-trial adjacent intervals with both endpoints inside each half-open phase. "
                  "Trial groups within condition and conditions have equal weights. Case and graph weights "
                  "are equal after interval aggregation. Unit coverage is the share of all observed units "
                  "with an interval in the band. Recruitment is a simulated event. Follower rates "
                  "count only intervals ending within PRE and include late PRE recruitment events "
                  "with no in-phase follower in the denominator. Disjoint test groups "
                  "reuse recordings and overlapping training folds. The effective model applies the "
                  "frozen training decision."),
    )
    DIAG.mkdir(parents=True, exist_ok=True)
    image, path = DIAG / "activityburst_timing.png", DIAG / "summary.json"
    figure(summary, image)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    validation = dict(status="PASS", fit_count=len(cases),
                      independently_recounted_scores={key: len(values) for key, values in errors.items()},
                      maximum_abs_difference={key: max(values) for key, values in errors.items()},
                      pooled_rates_recounted_from_events=True)
    (DIAG / "manifest.json").write_text(json.dumps(dict(
        status="complete", source_sha256=sources, input_sha256=inputs,
        artifact_sha256={p.name: sha(p) for p in (image, path)}, validation=validation,
    ), indent=2) + "\n")
    print(json.dumps(dict(promoted=summary["promoted_cases"], validation=validation,
                          matching_case_counts=matching)), flush=True)


if __name__ == "__main__":
    main()
