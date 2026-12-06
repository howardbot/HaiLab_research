"""Recount held-out interval density and unit coverage for two dendritic pathways."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mechanistic_activityburst_visual import phase_summary
from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_fastburst_metrics import PHASES
from mechanistic_lif_fit import sha
from mechanistic_mixed_dendritic_visual import (
    AREAS, COLLATERAL, checks, generated_counts, population, recorded_counts,
)
from mechanistic_stateburst_visual import BINS, COLORS, refined
from paired_area_followup import ROOT, load


OUT = ROOT / "results/simulation_network/mechanistic_dualplateau"
DIAG = ROOT / "results/mechanistic_dualplateau_diagnostics"
MODELS = (
    "inherited_control", "activityburst_diagnostic", "dualplateau_candidate", "effective_selected",
)
LABELS = ("Recording", "Previous selected model", "Activity gate", "Dual plateau", "Selected model")
BAND_FIELDS = ("exists_2to4", "exists_5to10", "exists_both", "density_both_at_least_half")


def unit_coverage(intervals, area):
    """Use all observed units as the denominator for coverage."""
    first = intervals[0, :, 1:3].sum(axis=-1) / .25
    second = intervals[0, :, 5] / .25
    cover = np.column_stack((first > 0, second > 0, (first > 0) & (second > 0),
                             (first >= .5) & (second >= .5)))
    return {
        name: dict(zip(BAND_FIELDS, cover[area == a].mean(axis=0).tolist()), n_units=int((area == a).sum()),
                   density_2to4_by_unit=first[area == a].tolist(),
                   density_5to10_by_unit=second[area == a].tolist())
        for a, name in enumerate(AREAS)
    }


def recorded_summary(fit, pair, sessions, area):
    names = pair.split("/")
    old = json.loads(fit["real_outer_fastburst_json"].item())
    expected = json.loads(fit["real_outer_dual_json"].item())
    for name in names:
        if name not in sessions:
            sessions[name] = load(name)
        assert sessions[name]["sha256"] == old["sources"][name]
    weights = balanced_weights(fit["real_conditions"], fit["real_groups"], fit["real_weights"])
    counts, _ = recorded_counts(names, sessions, fit["test_rows"], weights, area)
    p, d, n = population(counts, area)
    checks(p, d, old["band_probability"], old["band_density"])
    np.testing.assert_allclose(n, old["interval_count"], atol=1e-10, rtol=0)
    p, d = refined(p), refined(d)
    np.testing.assert_allclose(p[0, :, 1:5], expected["pre_dual_probability"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(d[0, :, 1:5], expected["pre_dual_density"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(n[0], expected["pre_dual_interval_count"], atol=1e-10, rtol=0)
    return p, d, unit_coverage(counts, area)


def rate_matching(fit, stage):
    rates = fit[f"all_{stage}_observed_e_pre_rates_hz"]
    tolerance = float(fit["rate_tolerance_hz"])
    return {
        model: dict(rates_by_graph_area_hz=value.tolist(), residual_by_graph_area_hz=delta.tolist(),
                    mean_matched=bool(np.all(np.abs(delta.mean(axis=0)) <= tolerance + 1e-10)),
                    each_graph_matched=bool(np.all(np.abs(delta) <= tolerance + 1e-10)))
        for model, value, delta in zip(MODELS, rates, rates - rates[0], strict=True)
    }


def recruited_followers(raw, graph, p, weights, area, readout):
    """Measure next-spike conversion only where the full follower window is recorded."""
    prefix = f"outer_graph{graph}_"
    lo, hi = np.rint((np.array([-.25, 0.]) - p["start_s"]) / p["dt_s"]).astype(int)
    lookup = np.full(len(raw[prefix + "network_area"]), -1, dtype=int)
    lookup[readout] = np.arange(len(area))
    excitatory = ~raw[prefix + "network_inhibitory"][readout]

    def events(tag):
        step, trial, unit = [raw[prefix + tag + field].astype(np.int64) for field in ("step", "trial", "unit")]
        unit = lookup[unit]
        keep = (step >= lo) & (step < hi) & (unit >= 0)
        return step[keep], trial[keep], unit[keep], keep

    step, trial, unit, _ = events("spike_")
    key = trial * len(area) + unit
    order = np.lexsort((step, key))
    step, trial, unit, key = (value[order] for value in (step, trial, unit, key))
    ids = key * (hi - lo) + (step - lo)
    gaps = np.diff(step)
    same = np.diff(key) == 0
    results = {}
    for name, tag, band in (
        ("fast", "dendritic_recruitment_", (2., 4.)),
        ("slow", "dendritic_plateau_", (5., 10.)),
    ):
        if prefix + tag + "step" not in raw:
            continue
        rs, rt, ru, keep = events(tag)
        assert np.all(excitatory[ru])
        rid = (rt * len(area) + ru) * (hi - lo) + (rs - lo)
        assert np.isin(rid, ids).all()
        low, high = np.round(np.asarray(band) / (p["dt_s"] * 1000), 10)
        complete = rs + np.ceil(high) <= hi
        in_band = same & (gaps >= low) & (gaps < high)
        band_ids = ids[:-1][in_band]
        band_area = area[unit[:-1][in_band]]
        band_weights = weights[trial[:-1][in_band]]
        belongs = np.isin(band_ids, rid)
        followers = np.isin(rid, band_ids)
        strength = raw[prefix + tag + "strength"][keep]
        results[name] = {}
        for i, region in enumerate(AREAS):
            r = area[ru] == i
            r_complete = r & complete
            recruited_weight = weights[rt[r]].sum()
            full_weight = weights[rt[r_complete]].sum()
            band_weight = band_weights[band_area == i].sum()
            results[name][region] = dict(
                event_density_per_e_unit_second=float(recruited_weight / (.25 * ((area == i) & excitatory).sum())),
                eligible_event_fraction=float(full_weight / recruited_weight) if recruited_weight else None,
                unit_coverage_among_e=float(len(np.unique(ru[r])) / ((area == i) & excitatory).sum()),
                mean_strength=float(np.average(strength[r], weights=weights[rt[r]])) if recruited_weight else None,
                share_recruited_with_band_follower=(
                    float(weights[rt[r_complete & followers]].sum() / full_weight) if full_weight else None
                ),
                share_band_interval_starting_at_recruitment=(
                    float(band_weights[(band_area == i) & belongs].sum() / band_weight) if band_weight else None
                ),
            )
    return results


def mean_followers(cases):
    result = {}
    for label, branches in (("activityburst_diagnostic", ("fast",)),
                            ("dualplateau_candidate", ("fast", "slow"))):
        result[label] = {}
        for branch in branches:
            result[label][branch] = {}
            for area in AREAS:
                rows = [g[branch][area] for c in cases for g in c["followers_by_model_graph"][label]]
                result[label][branch][area] = {
                    k: float(np.mean([r[k] for r in rows if r[k] is not None]))
                    if any(r[k] is not None for r in rows) else None for k in rows[0]
                }
    return result


def summary_for_phase(actual, candidate, actual_density, candidate_density):
    answer = phase_summary(actual, candidate, actual_density, candidate_density)
    delta = candidate - actual[:, None, None]
    density_delta = candidate_density - actual_density[:, None, None]
    answer["mean_dual_mae_by_model"] = np.abs(delta[..., 1:5]).mean(axis=(0, 2, 3, 4)).tolist()
    answer["mean_slow_fraction_mae_by_model"] = np.abs(delta[..., 4]).mean(axis=(0, 2, 3)).tolist()
    answer["mean_slow_density_mae_by_model"] = np.abs(density_delta[..., 4]).mean(axis=(0, 2, 3)).tolist()
    return answer


def figure(summary, destination):
    fig, panels = plt.subplots(2, 2, figsize=(10.9, 7.1), layout="constrained")
    pre = summary["stages"]["pre"]
    d = np.asarray([pre["recording_density"], *pre["density_by_model"]])
    coverage = np.array([[summary["pre_unit_coverage"][m][a]["exists_both"] for a in AREAS]
                         for m in ("recording", *MODELS)])
    pairs = summary["pre_by_pair"]
    density = np.stack([
        np.asarray([p["recording_density"], *p["density_by_model"]])[..., 4] for p in pairs.values()
    ]).transpose(1, 2, 0).reshape(5, 8)
    tick_labels = [name.replace("_", "") for area in range(2) for pair in pairs
                   for name in (pair.split("/")[area],)]
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        shift = (i - 2) * .16
        for a, ax in enumerate(panels[0]):
            ax.bar(np.arange(4) + shift, d[i, a, 1:5], .16, color=color, label=label)
        panels[1, 0].bar(np.arange(2) + shift, 100 * coverage[i], .16, color=color)
        panels[1, 1].plot(np.arange(8) + (i - 2) * .076, density[i], marker="o", ms=4,
                          color=color, alpha=.91, linestyle="none")
    for a, ax in enumerate(panels[0]):
        ax.set(title=AREAS[a], xlabel="Interval length (ms)", xticks=np.arange(4),
               xticklabels=BINS[1:5], ylim=(0, 1.1 * d[..., 1:5].max()))
    panels[0, 0].set_ylabel("Intervals per unit per second")
    panels[1, 0].set(title="Coverage of both interval bands", ylabel="Units with 2–4 and 5–10 ms intervals (%)",
                    xticks=np.arange(2), xticklabels=AREAS, ylim=(0, 105))
    panels[1, 1].set(title="5–10 ms density by recording", ylabel="Intervals per unit per second",
                    xticks=np.arange(8), xticklabels=tick_labels, ylim=(0, 1.13 * density.max()))
    panels[1, 1].axvline(3.5, color="#cdd3d8", lw=1)
    for ax in panels.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
    fig.suptitle("Fast and slow spike intervals before stimulation\n"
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
    source = Path(__file__).resolve()
    sources = {str(p): sha(p) for p in (source, source.with_name("mechanistic_activityburst_visual.py"),
                                      source.with_name("mechanistic_stateburst_visual.py"),
                                      source.with_name("mechanistic_mixed_dendritic_visual.py"))}
    inputs = {str(p.resolve()): sha(p) for p in (manifest_file, outer_csv)}
    inputs.update(sources)
    with outer_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in rows}
    assert len(rows) == len(index) == 16 * len(MODELS) * 2
    sessions, cases, real_values, simulated_values = {}, [], [], []
    profiles = {model: [] for model in ("recording", *MODELS)}
    errors = {key: [] for key in ("pre_dual_mae", "pre_slow_mae", "pre_fine_mae", "pre_band25_mae")}
    for filename, digest in sorted(manifest["output_fit_sha256"].items()):
        path = OUT / filename
        assert sha(path) == digest
        inputs[str(path)] = digest
        with np.load(path, allow_pickle=False) as fit:
            assert tuple(map(str, fit["variant_names"])) == MODELS
            pair, fold = str(fit["pair"]), int(fit["fold"])
            area, readout = fit["area"], fit["readout_indices"]
            parameters = json.loads(fit["parameters_json"].item())
            rp, rd, coverage = recorded_summary(fit, pair, sessions, area)
            for name in pair.split("/"):
                inputs[str(ROOT / "data" / f"{name}.mat")] = sessions[name]["sha256"]
            real_values.append((rp, rd))
            profiles["recording"].append(coverage)
            weights = balanced_weights(fit["sim_conditions"], fit["sim_groups"], fit["sim_weights"])
            old = [fit[f"all_outer_{key}"] for key in ("band_probability", "band_density", "interval_count",
                                                     "observed_e_pre_rates_hz")]
            dual = [fit[f"all_outer_pre_dual_{key}"] for key in ("probability", "density", "interval_count")]
            cache, model_values, model_coverage, model_followers = {}, [], {}, {}
            for i, (model, raw_path, raw_sha) in enumerate(
                    zip(MODELS, fit["archive_paths"], fit["archive_sha256"], strict=True)):
                raw_path, raw_sha = str(raw_path), str(raw_sha)
                if raw_path not in inputs:
                    assert sha(raw_path) == raw_sha
                    inputs[raw_path] = raw_sha
                else:
                    assert inputs[raw_path] == raw_sha
                if raw_path not in cache:
                    with np.load(raw_path, allow_pickle=False) as archive:
                        cache[raw_path] = [
                            generated_counts(archive, g, parameters, weights, area, readout) for g in range(2)
                        ]
                        if model in MODELS[1:3]:
                            model_followers[model] = [
                                recruited_followers(archive, g, parameters, weights, area, readout)
                                for g in range(2)
                            ]
                vals, cov = [], []
                for g, (counts, spikes, excitatory) in enumerate(cache[raw_path]):
                    p, d, n = population(counts, area)
                    checks(p, d, old[0][i, g], old[1][i, g])
                    np.testing.assert_allclose(n, old[2][i, g], atol=1e-10, rtol=0)
                    rates = [(spikes[0, (area == a) & excitatory] / .25).mean() for a in range(2)]
                    np.testing.assert_allclose(rates, old[3][i, g], atol=1e-10, rtol=0)
                    p, d = refined(p), refined(d)
                    np.testing.assert_allclose(p[0, :, 1:5], dual[0][i, g], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(d[0, :, 1:5], dual[1][i, g], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(n[0], dual[2][i, g], atol=1e-10, rtol=0)
                    delta = p[0, :, 1:5] - rp[0, :, 1:5]
                    row = index[pair, fold, model, g]
                    for key, value in (
                        ("pre_dual_mae", np.abs(delta).mean()),
                        ("pre_slow_mae", np.abs(delta[:, 3]).mean()),
                        ("pre_fine_mae", np.abs(delta[:, :3]).mean()),
                        ("pre_band25_mae", np.abs(delta[:, :3].sum(axis=-1)).mean()),
                    ):
                        saved = float(row[key])
                        np.testing.assert_allclose(value, saved, atol=1e-11, rtol=0)
                        errors[key].append(float(abs(value - saved)))
                    vals.append((p, d))
                    cov.append(unit_coverage(counts, area))
                model_values.append(vals)
                profiles[model].extend(cov)
                model_coverage[model] = cov
            simulated_values.append(model_values)
            vals = np.asarray(model_values)
            cases.append(dict(pair=pair, fold=fold, promotion_pass=bool(fit["promotion_pass"]),
                              rate_matching={s: rate_matching(fit, s) for s in ("training", "outer")},
                              pre_recording_fraction_by_area_bin=rp[0].tolist(),
                              pre_recording_density_by_area_bin=rd[0].tolist(),
                              pre_fraction_by_model_graph_area_bin=vals[:, :, 0, 0].tolist(),
                              pre_density_by_model_graph_area_bin=vals[:, :, 1, 0].tolist(),
                              recording_unit_coverage=coverage, model_unit_coverage=model_coverage,
                              followers_by_model_graph=model_followers))
        print(f"Recounted {pair}, fold {fold + 1}", flush=True)
    real, sim = map(np.asarray, (real_values, simulated_values))
    stages = {phase: summary_for_phase(real[:, 0, k], sim[:, :, :, 0, k],
                                       real[:, 1, k], sim[:, :, :, 1, k])
              for k, phase in enumerate(PHASES)}
    pairs = {}
    for pair in sorted({case["pair"] for case in cases}):
        select = np.asarray([case["pair"] == pair for case in cases])
        pairs[pair] = summary_for_phase(real[select, 0, 0], sim[select, :, :, 0, 0],
                                        real[select, 1, 0], sim[select, :, :, 1, 0])
        pairs[pair]["recruited_followers"] = mean_followers([c for c in cases if c["pair"] == pair])
    coverage = {model: {area: {
        key: float(np.mean([row[area][key] for row in group])) for key in BAND_FIELDS
    } for area in AREAS} for model, group in profiles.items()}
    collateral = {model: {key: float(np.mean([float(r[key]) for r in rows if r["model"] == model]))
                          for key in (*COLLATERAL, *errors) if key in rows[0]} for model in MODELS}
    matching = {stage: {model: {
        key: sum(case["rate_matching"][stage][model][key] for case in cases)
        for key in ("mean_matched", "each_graph_matched")
    } for model in MODELS} for stage in ("training", "outer")}
    summary = dict(
        status="complete", models=MODELS, bins_ms=BINS, areas=AREAS,
        promoted_cases=sum(c["promotion_pass"] for c in cases), cases=cases, stages=stages,
        pre_by_pair=pairs, pre_unit_coverage=coverage, outer_collateral_by_model=collateral,
        matching_case_counts=matching, recruited_followers=mean_followers(cases),
        estimand=("Within-trial adjacent intervals have both endpoints inside each half-open phase. "
                  "Trial groups within condition and conditions have equal weights. Graphs and cases "
                  "have equal weights after aggregation. Unit coverage uses all observed units. "
                  "Coverage of both bands refers to a unit producing intervals in both bands within "
                  "the held-out trials. The intervals can come from different trials. "
                  "If the full follower window fits in PRE, a simulated recruitment can count toward "
                  "the conversion rate. Each conversion requires an adjacent spike from the same unit "
                  "and trial within the branch-specific interval band. "
                  "Disjoint test groups reuse recordings and overlapping training folds. "
                  "The effective model applies the frozen training decision."),
    )
    DIAG.mkdir(parents=True, exist_ok=True)
    image, path = DIAG / "dualplateau_timing.png", DIAG / "summary.json"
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
