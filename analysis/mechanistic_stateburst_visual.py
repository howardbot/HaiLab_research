"""Recount held-out intervals and compare dynamically recruited burst models."""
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
from mechanistic_mixed_dendritic_visual import (
    AREAS, COLLATERAL, checks, generated_counts, population, recorded_counts,
)
from paired_area_followup import ROOT, load


OUT = ROOT / "results/simulation_network/mechanistic_stateburst"
DIAG = ROOT / "results/mechanistic_stateburst_diagnostics"
MODELS = (
    "inherited_control", "mixed_dendritic_diagnostic",
    "stateburst_candidate", "effective_selected",
)
BINS = ("<2", "2–3", "3–4", "4–5", "5–10", "10–20", "≥20")
COLORS = ("#172c3c", "#8b9fa9", "#c17b5f", "#3877b5", "#257f65")
LABELS = ("Recording", "Previous model", "Mixed dendrite", "Dynamic burst model", "Selected model")


def refined(values):
    """Keep integer millisecond bands around the timing targets."""
    return np.concatenate([values[..., :3], values[..., 3:5].sum(axis=-1, keepdims=True),
                           values[..., 5:]], axis=-1)


def unit_profiles(intervals, spikes, area):
    """Unit fractions and densities in PRE, preserving the interval denominator."""
    by_unit = refined(intervals[0])
    duration = WINDOWS_S[0, 1] - WINDOWS_S[0, 0]
    profiles = {}
    for i, region in enumerate(AREAS):
        select = area == i
        counts = by_unit[select]
        all_isi = counts.sum(axis=-1)
        out = {"n_units": len(counts), "rates_hz": (spikes[0, select] / duration).tolist(),
               "interval_counts": all_isi.tolist()}
        for name, subset in (("2to4", slice(1, 3)), ("2to5", slice(1, 4))):
            short = counts[:, subset].sum(axis=-1)
            keep = all_isi > 0
            density_unit = short / duration
            fractions = short[keep] / all_isi[keep]
            n_top = max(1, (len(counts) + 3) // 4)
            mass = short.sum()
            out[name] = dict(
                coverage=float(np.count_nonzero(short > 0) / len(counts)),
                fraction_percentiles=np.quantile(fractions, [.1, .5, .9]).tolist() if len(fractions) else None,
                density_percentiles=np.quantile(density_unit, [.1, .5, .9]).tolist(),
                top_quartile_mass=float(np.sort(short)[-n_top:].sum() / mass) if mass > 0 else None,
                short_counts=short.tolist(),
            )
        profiles[region] = out
    return profiles


def averaged_profiles(profiles):
    answer = {}
    for area in AREAS:
        answer[area] = {}
        for band in ("2to4", "2to5"):
            answer[area][band] = {}
            for field in ("coverage", "fraction_percentiles", "density_percentiles", "top_quartile_mass"):
                values = [entry[area][band][field] for entry in profiles
                          if entry[area][band][field] is not None]
                answer[area][band][field] = np.mean(values, axis=0).tolist() if values else None
    return answer


def residuals(fit, stage):
    rates = fit[f"all_{stage}_observed_e_pre_rates_hz"]
    error = rates - rates[0]
    tolerance = float(fit["rate_tolerance_hz"])
    return {model: dict(by_graph_area_hz=value.tolist(),
                        mean_by_area_hz=value.mean(axis=0).tolist(),
                        mean_matched=bool(np.all(np.abs(value.mean(axis=0)) <= tolerance + 1e-10)),
                        each_graph_matched=bool(np.all(np.abs(value) <= tolerance + 1e-10)))
            for model, value in zip(MODELS, error, strict=True)}


def recruitment_summary(archive, graph, parameters, weights, area, readout, excitatory):
    """Describe simulated recruitment and immediately following PRE intervals."""
    prefix = f"outer_graph{graph}_"
    lo, hi = np.rint((np.array([-.25, 0.]) - parameters["start_s"]) / parameters["dt_s"]).astype(int)
    n_unit = len(archive[prefix + "network_area"])
    lookup = np.full(n_unit, -1, dtype=int)
    lookup[readout] = np.arange(len(area))

    def events(tag):
        step, trial, unit = [archive[prefix + tag + field].astype(np.int64) for field in ("step", "trial", "unit")]
        unit = lookup[unit]
        keep = (step >= lo) & (step < hi) & (unit >= 0)
        return step[keep], trial[keep], unit[keep]

    s, t, u = events("spike_")
    rs, rt, ru = events("dendritic_recruitment_")
    assert np.all(excitatory[ru])
    trial_unit = t * len(area) + u
    order = np.lexsort((s, trial_unit))
    s, t, u, trial_unit = (value[order] for value in (s, t, u, trial_unit))
    interval_start, duration = np.arange(len(s) - 1), np.diff(s)
    lower, upper = np.round(np.array([.002, .004]) / parameters["dt_s"], 10)
    take = (np.diff(trial_unit) == 0) & (duration >= lower) & (duration < upper)
    interval_start = interval_start[take]
    # The PRE step range forms an injective clock within each trial and unit.
    event_id = trial_unit * (hi - lo) + (s - lo)
    recruitment_id = (rt * len(area) + ru) * (hi - lo) + (rs - lo)
    assert np.isin(recruitment_id, event_id).all()
    starts_at_recruitment = np.isin(event_id[interval_start], recruitment_id)
    interval_area = area[u[interval_start]]
    w_interval = weights[t[interval_start]]
    output = {}
    for region, name in enumerate(AREAS):
        r = area[ru] == region
        duration, total_e = .25, int(((area == region) & excitatory).sum())
        recruitment_weight = weights[rt[r]].sum()
        d = interval_area == region
        all_weight = w_interval[d].sum()
        following_weight = w_interval[d & starts_at_recruitment].sum()
        output[name] = dict(
            e_unit_coverage=len(np.unique(ru[r])) / total_e,
            events_per_e_unit_second=float(recruitment_weight / (duration * total_e)),
            share_of_2to4ms_intervals_starting_at_recruitment=(
                float(following_weight / all_weight) if all_weight else None
            ),
            share_of_recruitments_followed_by_2to4ms_interval=(
                float(following_weight / recruitment_weight) if recruitment_weight else None
            ),
        )
    return output


def figure(summary, destination):
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.85), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, .80]})
    pre = summary["stages"]["pre"]
    probabilities = np.asarray([pre["recording_fraction"], *pre["fraction_by_model"]])
    profiles = summary["pre_unit_heterogeneity"]
    coverage = np.array([[profiles[model][area]["2to4"]["coverage"] for area in AREAS]
                         for model in ("recording", *MODELS)])
    width = .16
    for i_area, ax in enumerate(axes[:2]):
        for i_model, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
            ax.bar(np.arange(5) + (i_model - 2) * width, probabilities[i_model, i_area, :5] * 100,
                   width, color=color, label=label)
        ax.set(title=AREAS[i_area], xlabel="Interval length (ms)", xticks=np.arange(5),
               xticklabels=BINS[:5], ylim=(0, 1.12 * np.max(probabilities[..., :5]) * 100))
    axes[0].set_ylabel("Share of all intervals (%)")
    for i_model, color in enumerate(COLORS):
        axes[2].bar(np.arange(2) + (i_model - 2) * width, 100 * coverage[i_model],
                    width, color=color)
    axes[2].set(title="Unit coverage", ylabel="Units with a 2–4 ms interval (%)",
                xticks=np.arange(2), xticklabels=AREAS, ylim=(0, 105))
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
    fig.suptitle("Short spike intervals before stimulation\n"
                 "16 held-out folds, −250 to 0 ms", fontsize=14, weight="semibold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", frameon=False, ncol=5)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main():
    manifest_file, outer_csv = OUT / "manifest.json", OUT / "outer_metrics.csv"
    manifest = json.loads(manifest_file.read_text())
    if manifest["status"] != "complete" or manifest["rows"]["fits"] != 16:
        raise ValueError("The completed 16-case experiment is required")
    source = Path(__file__).resolve()
    inherited_counter = source.with_name("mechanistic_mixed_dendritic_visual.py")
    sources = {str(path): sha(path) for path in (source, inherited_counter)}
    inputs = {str(path.resolve()): sha(path) for path in (manifest_file, outer_csv)}
    inputs.update(sources)
    with outer_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in rows}
    assert len(rows) == len(index) == 16 * len(MODELS) * 2
    sessions, cases = {}, []
    real_values, simulated_values = [], []
    profiles = {name: [] for name in ("recording", *MODELS)}
    band25_errors, fine_errors = [], []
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
            rp, rd, rn = population(counts, area)
            checks(rp, rd, expected["band_probability"], expected["band_density"])
            np.testing.assert_allclose(rn, expected["interval_count"], atol=1e-10, rtol=0)
            rp, rd = refined(rp), refined(rd)
            reference_fine = json.loads(fit["real_outer_fine_json"].item())
            np.testing.assert_allclose(rp[0, :, 1:4], reference_fine["pre_fine_probability"], atol=1e-11, rtol=0)
            np.testing.assert_allclose(rd[0, :, 1:4], reference_fine["pre_fine_density"], atol=1e-11, rtol=0)
            np.testing.assert_allclose(rn[0], reference_fine["pre_fine_interval_count"], atol=1e-10, rtol=0)
            real_profile = unit_profiles(counts, spikes, area)
            profiles["recording"].append(real_profile)
            real_values.append((rp, rd))
            expected_p = fit["all_outer_band_probability"]
            expected_d = fit["all_outer_band_density"]
            expected_n = fit["all_outer_interval_count"]
            expected_rates = fit["all_outer_observed_e_pre_rates_hz"]
            expected_fine_p = fit["all_outer_pre_fine_probability"]
            expected_fine_d = fit["all_outer_pre_fine_density"]
            expected_fine_n = fit["all_outer_pre_fine_interval_count"]
            rate_match = {stage: residuals(fit, stage) for stage in ("training", "outer")}
            archive_results, model_profiles, model_values = {}, {}, []
            recruitment = None
            for i, (model, raw_path, raw_digest) in enumerate(
                    zip(MODELS, fit["archive_paths"], fit["archive_sha256"], strict=True)):
                raw_path, raw_digest = str(raw_path), str(raw_digest)
                if raw_path not in inputs:
                    assert sha(raw_path) == raw_digest
                    inputs[raw_path] = raw_digest
                else:
                    assert inputs[raw_path] == raw_digest
                if raw_path not in archive_results:
                    with np.load(raw_path, allow_pickle=False) as archive:
                        archive_results[raw_path] = [
                            generated_counts(archive, g, parameters, sw, area, readout) for g in range(2)
                        ]
                        if model == "stateburst_candidate":
                            recruitment = [
                                recruitment_summary(archive, g, parameters, sw, area, readout, values[2])
                                for g, values in enumerate(archive_results[raw_path])
                            ]
                model_profiles[model] = []
                graph_values = []
                for graph, (counts, spikes, excitatory) in enumerate(archive_results[raw_path]):
                    p, d, n = population(counts, area)
                    checks(p, d, expected_p[i, graph], expected_d[i, graph])
                    np.testing.assert_allclose(n, expected_n[i, graph], atol=1e-10, rtol=0)
                    graph_rates = [(spikes[0, (area == a) & excitatory] / .25).mean() for a in range(2)]
                    np.testing.assert_allclose(graph_rates, expected_rates[i, graph], atol=1e-10, rtol=0)
                    p, d = refined(p), refined(d)
                    profile = unit_profiles(counts, spikes, area)
                    np.testing.assert_allclose(p[0, :, 1:4], expected_fine_p[i, graph], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(d[0, :, 1:4], expected_fine_d[i, graph], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(n[0], expected_fine_n[i, graph], atol=1e-10, rtol=0)
                    row = index[pair, fold, model, graph]
                    delta = p[0, :, 1:4] - rp[0, :, 1:4]
                    for key, value, errors in (
                        ("pre_band25_mae", np.abs(delta.sum(axis=-1)).mean(), band25_errors),
                        ("pre_fine_mae", np.abs(delta).mean(), fine_errors),
                    ):
                        saved_error = float(row[key])
                        np.testing.assert_allclose(value, saved_error, atol=1e-11, rtol=0)
                        errors.append(float(abs(value - saved_error)))
                    graph_values.append((p, d))
                    model_profiles[model].append(profile)
                    profiles[model].append(profile)
                model_values.append(graph_values)
            simulated_values.append(model_values)
            assert recruitment is not None
            graph_values = np.asarray(model_values)
            cases.append(dict(pair=pair, fold=fold, promotion_pass=bool(fit["promotion_pass"]),
                              rate_matching=rate_match, recording_unit_profiles=real_profile,
                              model_unit_profiles=model_profiles,
                              pre_recording_fraction_by_area_bin=rp[0].tolist(),
                              pre_recording_density_by_area_bin=rd[0].tolist(),
                              pre_fraction_by_model_graph_area_bin=graph_values[:, :, 0, 0].tolist(),
                              pre_density_by_model_graph_area_bin=graph_values[:, :, 1, 0].tolist(),
                              candidate_recruitment_by_graph=recruitment))
        print(f"Recounted {pair}, fold {fold + 1}", flush=True)
    real = np.asarray(real_values)
    sim = np.asarray(simulated_values)
    stages = {}
    for k, phase in enumerate(PHASES):
        actual, predicted = real[:, 0, k], sim[:, :, :, 0, k]
        actual_rate, predicted_rate = real[:, 1, k], sim[:, :, :, 1, k]
        delta = predicted - actual[:, None, None]
        report = dict(
            recording_fraction=actual.mean(axis=0).tolist(),
            fraction_by_model=predicted.mean(axis=(0, 2)).tolist(),
            recording_density=actual_rate.mean(axis=0).tolist(),
            density_by_model=predicted_rate.mean(axis=(0, 2)).tolist(),
            per_bin_fraction_mae_by_model=np.abs(delta).mean(axis=(0, 2, 3)).tolist(),
            refined_2to5_fraction_mae_by_model=np.abs(delta[..., 1:4]).mean(axis=(0, 2, 3, 4)).tolist(),
        )
        for band, subset in (("2to4", slice(1, 3)), ("2to5", slice(1, 4)), ("lt10", slice(0, 5))):
            report[f"recording_{band}_fraction"] = actual[..., subset].sum(axis=-1).mean(axis=0).tolist()
            report[f"model_{band}_fraction"] = predicted[..., subset].sum(axis=-1).mean(axis=(0, 2)).tolist()
            report[f"recording_{band}_density"] = actual_rate[..., subset].sum(axis=-1).mean(axis=0).tolist()
            report[f"model_{band}_density"] = predicted_rate[..., subset].sum(axis=-1).mean(axis=(0, 2)).tolist()
            report[f"mean_{band}_fraction_mae_by_model"] = np.abs(delta[..., subset].sum(axis=-1)).mean(axis=(0, 2, 3)).tolist()
        stages[phase] = report
    collateral = {model: {field: float(np.mean([float(r[field]) for r in rows if r["model"] == model]))
                          for field in COLLATERAL if field in rows[0]} for model in MODELS}
    matching = {stage: {model: {
        field: sum(c["rate_matching"][stage][model][field] for c in cases)
        for field in ("mean_matched", "each_graph_matched")
    } for model in MODELS} for stage in ("training", "outer")}
    recruitment = {}
    for area in AREAS:
        values = [graph[area] for case in cases for graph in case["candidate_recruitment_by_graph"]]
        recruitment[area] = {
            key: float(np.mean([v[key] for v in values if v[key] is not None]))
            if any(v[key] is not None for v in values) else None
            for key in values[0]
        }
    summary = dict(
        status="complete", models=MODELS, bins_ms=BINS, areas=AREAS,
        promoted_cases=sum(c["promotion_pass"] for c in cases), cases=cases,
        stages=stages, pre_unit_heterogeneity={m: averaged_profiles(values) for m, values in profiles.items()},
        outer_collateral_by_model=collateral, matching_case_counts=matching,
        candidate_recruitment=recruitment,
        estimand=("Within-trial adjacent intervals with both endpoints inside each half-open phase. "
                  "Equal conditions, groups within condition, cases and graphs after interval aggregation. "
                  "Unit coverage is the share of all observed units with any interval in the specified band. "
                  "Unit fraction quantiles condition on units with an observed interval. "
                  "Disjoint fold test groups reuse recordings and overlapping training folds. "
                  "Archived mixed dendrite is descriptive. The effective model applies the frozen training decision. "
                  "Recruitment is a simulated event. The follower rate includes PRE recruitment events near the phase boundary "
                  "whose next spike lies outside the phase as non-followers."),
    )
    DIAG.mkdir(parents=True, exist_ok=True)
    image, summary_file = DIAG / "stateburst_timing.png", DIAG / "summary.json"
    figure(summary, image)
    summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    validation = dict(status="PASS", fit_count=len(cases), raw_outer_graph_band25_checks=len(band25_errors),
                      raw_outer_graph_fine_checks=len(fine_errors), maximum_band25_abs_difference=max(band25_errors),
                      maximum_fine_abs_difference=max(fine_errors), pooled_rates_recounted_from_events=True)
    (DIAG / "manifest.json").write_text(json.dumps(dict(
        status="complete", source_sha256=sources,
        input_sha256=inputs, artifact_sha256={path.name: sha(path) for path in (image, summary_file)},
        validation=validation,
    ), indent=2) + "\n")
    print(json.dumps(dict(promoted=summary["promoted_cases"], validation=validation,
                          matching_case_counts=matching)), flush=True)


if __name__ == "__main__":
    main()
