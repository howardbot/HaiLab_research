"""Recount held-out joint interval coverage and consecutive PRE sequences."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mechanistic_dualplateau_visual import recruited_followers, summary_for_phase
from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_fastburst_metrics import PHASES
from mechanistic_lif_fit import sha
from mechanistic_mixed_dendritic_visual import (
    AREAS, COLLATERAL, checks, generated_counts, population, recorded_counts,
)
from mechanistic_stateburst_visual import BINS, COLORS, refined
from paired_area_followup import ROOT, load


OUT = ROOT / "results/simulation_network/mechanistic_coupledplateau"
DIAG = ROOT / "results/mechanistic_coupledplateau_diagnostics"
MODELS = (
    "inherited_control", "dualplateau_diagnostic", "coupledplateau_candidate", "effective_selected",
)
LABELS = ("Recording", "Previous selected model", "Separate gates", "Coupled gates", "Selected model")
JOINT_THRESHOLDS = ("any_in_both_bands", "both_densities_at_least_half")


def joint_distribution(counts, area):
    fast = counts[0, :, 1:3].sum(axis=-1) / .25
    slow = counts[0, :, 5] / .25
    density = np.column_stack([fast, slow])
    hit = np.column_stack([(density > 0).all(axis=1), (density >= .5 - 1e-12).all(axis=1)])
    return np.stack([hit[area == z].mean(axis=0) for z in range(2)]), density


def sequential_counts(step, trial, unit, weights, area, dt_s, hi):
    """Count example triples, their denominators and fully visible opportunities by area."""
    key = trial * len(area) + unit
    order = np.lexsort((step, key))
    step, trial, unit, key = (value[order] for value in (step, trial, unit, key))
    g = np.diff(step)
    same = np.diff(key) == 0
    edges = np.round(np.array([.002, .004, .005, .010]) / dt_s, 10)
    fast = same & (g >= edges[0]) & (g < edges[1])
    slow = same & (g >= edges[2]) & (g < edges[3])
    fs = fast[:-1] & slow[1:]
    sf = slow[:-1] & fast[1:]
    visible = step[1:] + np.ceil(edges[-1]) <= hi
    reg = area[unit[1:]]
    w = weights[trial[1:]]
    out = {}
    for z, name in enumerate(AREAS):
        select = reg == z
        n = int((area == z).sum())
        f, s = w[select & fast].sum(), w[select & slow].sum()
        nfs = w[:-1][select[:-1] & fs].sum()
        nsf = w[:-1][select[:-1] & sf].sum()
        n_visible = w[select & fast & visible].sum()
        nfs_visible = w[:-1][select[:-1] & fs & visible[:-1]].sum()
        out[name] = dict(
            weighted_fast_intervals=float(f), weighted_slow_intervals=float(s),
            weighted_fast_then_slow=float(nfs), weighted_slow_then_fast=float(nsf),
            weighted_fast_with_full_follower_window=float(n_visible),
            weighted_fast_then_slow_with_full_follower_window=float(nfs_visible),
            fast_then_slow_per_unit_second=float(nfs / (.25 * n)),
            slow_then_fast_per_unit_second=float(nsf / (.25 * n)),
            share_of_slow_immediately_after_fast=(float(nfs / s) if s else None),
            share_of_slow_immediately_before_fast=(float(nsf / s) if s else None),
            share_of_fast_followed_by_slow_with_full_window=(float(nfs_visible / n_visible) if n_visible else None),
            unit_fraction_with_fast_then_slow=float(len(np.unique(unit[1:-1][select[:-1] & fs])) / n),
        )
    return out


def record_sequences(names, sessions, rows, weights, area):
    steps, trials, units = [], [], []
    offset = 0
    for name in names:
        session = sessions[name]
        for i, row in enumerate(rows):
            for u, spikes in enumerate(session["spikes"][row]):
                step = np.rint((spikes - session["ev"][118][row]) * 30000).astype(np.int64)
                step = step[(step >= -7500) & (step < 0)]
                steps.append(step)
                trials.append(np.full(step.size, i, dtype=int))
                units.append(np.full(step.size, offset + u, dtype=int))
        offset += len(session["labels"])
    return sequential_counts(np.concatenate(steps), np.concatenate(trials), np.concatenate(units),
                             weights, area, 1. / 30000, 0)


def simulation_sequences(archive, graph, parameters, weights, area, readout):
    prefix = f"outer_graph{graph}_"
    step, trial, unit = (archive[prefix + f"spike_{key}"] for key in ("step", "trial", "unit"))
    lookup = np.full(len(archive[prefix + "network_area"]), -1, dtype=int)
    lookup[readout] = np.arange(len(area))
    unit = lookup[unit]
    clock = parameters["dt_s"]
    lo, hi = np.rint((np.array([-.25, 0.]) - parameters["start_s"]) / clock).astype(int)
    keep = (step >= lo) & (step < hi) & (unit >= 0)
    return sequential_counts(step[keep], trial[keep], unit[keep], weights, area, clock, hi)


def plateau_priming(archive, graph, p, weights):
    """Check how often PRE slow recruitment came through the primed pathway."""
    prefix = f"outer_graph{graph}_"
    slow = prefix + "dendritic_plateau_"
    lo, hi = np.rint((np.array([-.25, 0.]) - p["start_s"]) / p["dt_s"]).astype(int)
    step = archive[slow + "step"]
    trial = archive[slow + "trial"]
    unit = archive[slow + "unit"]
    primed = archive[slow + "primed"]
    pre_priming = archive[slow + "pre_priming"]
    regions = archive[prefix + "network_area"]
    result = {}
    for z, name in enumerate(AREAS):
        select = (step >= lo) & (step < hi) & (regions[unit] == z)
        event_weights = weights[trial[select]]
        result[name] = dict(
            weighted_events=float(event_weights.sum()),
            share_primed=float(np.average(primed[select], weights=event_weights)) if select.any() else None,
            mean_pre_priming=float(np.average(pre_priming[select], weights=event_weights)) if select.any() else None,
        )
    return result


def matching(fit, stage):
    rates = fit[f"all_{stage}_observed_e_pre_rates_hz"]
    tolerance = float(fit["rate_tolerance_hz"])
    return {model: dict(rates_by_graph_area_hz=r.tolist(), residual_by_graph_area_hz=d.tolist(),
                        mean_matched=bool(np.all(abs(d.mean(axis=0)) <= tolerance + 1e-10)),
                        each_graph_matched=bool(np.all(abs(d) <= tolerance + 1e-10)))
            for model, r, d in zip(MODELS, rates, rates - rates[0], strict=True)}


def summarize_sequences(cases):
    result = {}
    for model in ("recording", *MODELS):
        if model == "recording":
            group = [case["recording_sequences"] for case in cases]
        else:
            group = [g for case in cases for g in case["sequences_by_model_graph"][model]]
        result[model] = {}
        for area in AREAS:
            rows = [g[area] for g in group]
            result[model][area] = {}
            for key in rows[0]:
                defined = [r[key] for r in rows if r[key] is not None]
                result[model][area][key] = float(np.mean(defined)) if defined else None
                if key.startswith("share_"):
                    result[model][area][f"{key}_available_graphs_or_folds"] = len(defined)
    return result


def summarize_recruitment(cases):
    result = {}
    for model in MODELS[1:3]:
        result[model] = {}
        for a in AREAS:
            rows = ([g["followers"]["fast"][a] for c in cases for g in c["recruitment_by_model_graph"][model]],
                    [g["followers"]["slow"][a] for c in cases for g in c["recruitment_by_model_graph"][model]])
            result[model][a] = {}
            for branch, series in zip(("fast", "slow"), rows, strict=True):
                fields = ("event_density_per_e_unit_second", "share_recruited_with_band_follower",
                          "share_band_interval_starting_at_recruitment")
                result[model][a][branch] = {
                    field: float(np.mean([r[field] for r in series if r[field] is not None]))
                    if any(r[field] is not None for r in series) else None for field in fields
                }
            priming = [g["priming"][a] for c in cases for g in c["recruitment_by_model_graph"][model]
                       if "priming" in g]
            if priming:
                result[model][a]["priming"] = {
                    field: float(np.mean([r[field] for r in priming if r[field] is not None]))
                    if any(r[field] is not None for r in priming) else None
                    for field in ("share_primed", "mean_pre_priming")
                }
    return result


def figure(summary, path):
    fig, ax = plt.subplots(2, 2, figsize=(11.1, 7.15), layout="constrained")
    c = np.asarray([summary["pre_joint_recording_coverage"],
                    *summary["pre_joint_coverage_by_model"]]) * 100
    d = summary["pre_sequences"]
    seq = np.asarray([[d[model][area]["fast_then_slow_per_unit_second"] for area in AREAS]
                      for model in ("recording", *MODELS)])
    pairs = summary["pre_by_pair"]
    robust = np.stack([np.asarray([p["joint_recording_coverage"],
                                   *p["joint_coverage_by_model"]])[..., 1]
                       for p in pairs.values()]).transpose(1, 2, 0).reshape(5, -1)
    names = [pair.split("/")[a].replace("_", "") for a in range(2) for pair in pairs]
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        for j in range(2):
            ax[0, j].bar(np.arange(2) + (i - 2) * .16, c[i, :, j], .16, color=color, label=label)
        ax[1, 0].bar(np.arange(2) + (i - 2) * .16, seq[i], .16, color=color)
        ax[1, 1].plot(np.arange(len(names)) + (i - 2) * .073, 100 * robust[i],
                      color=color, marker="o", ms=4.5, linestyle="none")
    for j, title in enumerate(("Both bands present", "Both densities at least 0.5 per unit/s")):
        ax[0, j].set(title=title, xticks=np.arange(2), xticklabels=AREAS, ylim=(0, 105))
    ax[0, 0].set_ylabel("Observed units (%)")
    ax[1, 0].set(title="2–4 ms followed by 5–10 ms", ylabel="Consecutive pairs per unit per second",
                 xticks=np.arange(2), xticklabels=AREAS, ylim=(0, 1.14 * seq.max()))
    ax[1, 1].set(title="Units reaching both density thresholds", ylabel="Observed units (%)",
                 xticks=np.arange(len(names)), xticklabels=names, ylim=(0, 105))
    ax[1, 1].axvline(len(pairs) - .5, color="#cdd3d8", lw=1)
    for a in ax.flat:
        a.spines[["right", "top"]].set_visible(False)
        a.grid(axis="y", alpha=.19)
        a.set_axisbelow(True)
    fig.suptitle("Fast and slow intervals within the same recorded or simulated unit\n"
                 "16 held-out folds, −250 to 0 ms", fontsize=14, weight="semibold")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center",
               frameon=False, ncol=5, fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    manifest_file, outer_csv = OUT / "manifest.json", OUT / "outer_metrics.csv"
    manifest = json.loads(manifest_file.read_text())
    if manifest["status"] != "complete" or manifest["rows"]["fits"] != 16:
        raise ValueError("The completed 16-case experiment is required")
    source = Path(__file__).resolve()
    source_names = ("mechanistic_dualplateau_visual.py", "mechanistic_activityburst_visual.py",
                    "mechanistic_stateburst_visual.py", "mechanistic_mixed_dendritic_visual.py")
    sources = {str(p): sha(p) for p in (source, *(source.with_name(name) for name in source_names))}
    inputs = {str(p.resolve()): sha(p) for p in (manifest_file, outer_csv)}
    inputs.update(sources)
    with outer_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in rows}
    assert len(rows) == len(index) == 16 * len(MODELS) * 2
    sessions, cases, real_values, simulated_values = {}, [], [], []
    errors = {key: [] for key in ("pre_joint_mae", "pre_dual_mae", "pre_slow_mae",
                                   "pre_fine_mae", "pre_band25_mae")}
    for filename, digest in sorted(manifest["output_fit_sha256"].items()):
        path = OUT / filename
        assert sha(path) == digest
        inputs[str(path)] = digest
        with np.load(path, allow_pickle=False) as fit:
            assert tuple(map(str, fit["variant_names"])) == MODELS
            pair, fold = str(fit["pair"]), int(fit["fold"])
            area, readout = fit["area"], fit["readout_indices"]
            parameters = json.loads(fit["parameters_json"].item())
            names = pair.split("/")
            expected = json.loads(fit["real_outer_fastburst_json"].item())
            real_joint = json.loads(fit["real_outer_joint_json"].item())
            for name in names:
                if name not in sessions:
                    sessions[name] = load(name)
                assert sessions[name]["sha256"] == expected["sources"][name]
                inputs[str(ROOT / "data" / f"{name}.mat")] = sessions[name]["sha256"]
            rw = balanced_weights(fit["real_conditions"], fit["real_groups"], fit["real_weights"])
            sw = balanced_weights(fit["sim_conditions"], fit["sim_groups"], fit["sim_weights"])
            counts, _ = recorded_counts(names, sessions, fit["test_rows"], rw, area)
            rc, rj = joint_distribution(counts, area)
            np.testing.assert_allclose(rc, real_joint["pre_joint_coverage"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(rj, real_joint["pre_joint_density"], atol=1e-10, rtol=0)
            p, d, den = population(counts, area)
            checks(p, d, expected["band_probability"], expected["band_density"])
            np.testing.assert_allclose(den, expected["interval_count"], atol=1e-10, rtol=0)
            rp, rd = refined(p), refined(d)
            real_values.append((rp, rd))
            record_seq = record_sequences(names, sessions, fit["test_rows"], rw, area)
            arr_joint = fit["all_outer_pre_joint_coverage"]
            arr_density = fit["all_outer_pre_joint_density"]
            arr_rates = fit["all_outer_observed_e_pre_rates_hz"]
            arr_bands = fit["all_outer_band_probability"]
            arr_bands_d = fit["all_outer_band_density"]
            arr_dual = fit["all_outer_pre_dual_probability"]
            arr_dual_d = fit["all_outer_pre_dual_density"]
            cache, model_values, model_sequences, model_joint, model_density = {}, [], {}, [], []
            recruitment, recruitment_cache, e_i_coverage = {}, {}, []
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
                            (generated_counts(archive, g, parameters, sw, area, readout),
                             simulation_sequences(archive, g, parameters, sw, area, readout))
                            for g in range(2)
                        ]
                        if "outer_graph0_dendritic_plateau_step" in archive:
                            details = [dict(followers=recruited_followers(archive, g, parameters, sw, area, readout))
                                       for g in range(2)]
                            if "outer_graph0_dendritic_plateau_primed" in archive:
                                for g, entry in enumerate(details):
                                    entry["priming"] = plateau_priming(archive, g, parameters, sw)
                            recruitment_cache[raw_path] = details
                if model in MODELS[1:3]:
                    recruitment[model] = recruitment_cache[raw_path]
                vals, sequences, cv, dc = [], [], [], []
                for graph, ((counts, spikes, excitatory), seq) in enumerate(cache[raw_path]):
                    c, density = joint_distribution(counts, area)
                    if model == MODELS[2]:
                        hits = np.column_stack([(density > 0).all(axis=1),
                                                (density >= .5 - 1e-12).all(axis=1)])
                        e_i_coverage.append([
                            [hits[(area == a) & (excitatory == is_e)].mean(axis=0).tolist()
                             for is_e in (True, False)] for a in range(2)
                        ])
                    np.testing.assert_allclose(c, arr_joint[i, graph], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(density, arr_density[i, graph], atol=1e-10, rtol=0)
                    p, d, _ = population(counts, area)
                    checks(p, d, arr_bands[i, graph], arr_bands_d[i, graph])
                    p, d = refined(p), refined(d)
                    np.testing.assert_allclose(p[0, :, 1:5], arr_dual[i, graph], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(d[0, :, 1:5], arr_dual_d[i, graph], atol=1e-11, rtol=0)
                    rate = [(spikes[0, (area == area_i) & excitatory] / .25).mean() for area_i in range(2)]
                    np.testing.assert_allclose(rate, arr_rates[i, graph], atol=1e-10, rtol=0)
                    delta = p[0, :, 1:5] - rp[0, :, 1:5]
                    row = index[pair, fold, model, graph]
                    for key, value in (
                        ("pre_joint_mae", np.abs(c - rc).mean()),
                        ("pre_dual_mae", np.abs(delta).mean()),
                        ("pre_slow_mae", np.abs(delta[:, -1]).mean()),
                        ("pre_fine_mae", np.abs(delta[:, :3]).mean()),
                        ("pre_band25_mae", np.abs(delta[:, :3].sum(axis=-1)).mean()),
                    ):
                        value_csv = float(row[key])
                        np.testing.assert_allclose(value, value_csv, atol=1e-11, rtol=0)
                        errors[key].append(float(abs(value - value_csv)))
                    vals.append((p, d))
                    sequences.append(seq)
                    cv.append(c.tolist())
                    dc.append(density.tolist())
                model_values.append(vals)
                model_sequences[model] = sequences
                model_joint.append(cv)
                model_density.append(dc)
            simulated_values.append(model_values)
            cases.append(dict(
                pair=pair, fold=fold, promotion_pass=bool(fit["promotion_pass"]),
                recording_joint_coverage=rc.tolist(), recording_joint_density_by_unit=rj.tolist(),
                joint_coverage_by_model_graph_area_threshold=model_joint,
                joint_density_by_model_graph_unit_band=model_density,
                candidate_joint_coverage_by_graph_area_celltype_threshold=e_i_coverage,
                recording_sequences=record_seq, sequences_by_model_graph=model_sequences,
                recruitment_by_model_graph=recruitment,
                rate_matching={s: matching(fit, s) for s in ("training", "outer")},
            ))
        print(f"Recounted {pair}, fold {fold + 1}", flush=True)
    real, sim = map(np.asarray, (real_values, simulated_values))
    jc = np.asarray([c["recording_joint_coverage"] for c in cases])
    jm = np.asarray([c["joint_coverage_by_model_graph_area_threshold"] for c in cases])
    stages = {phase: summary_for_phase(real[:, 0, k], sim[:, :, :, 0, k], real[:, 1, k], sim[:, :, :, 1, k])
              for k, phase in enumerate(PHASES)}
    pair_summaries = {}
    for pair in sorted({c["pair"] for c in cases}):
        keep = np.array([c["pair"] == pair for c in cases])
        pair_summaries[pair] = dict(
            joint_recording_coverage=jc[keep].mean(axis=0).tolist(),
            joint_coverage_by_model=jm[keep].mean(axis=(0, 2)).tolist(),
            joint_mae_by_model=np.abs(jm[keep] - jc[keep, None, None]).mean(axis=(0, 2, 3, 4)).tolist(),
            sequences=summarize_sequences([c for c in cases if c["pair"] == pair]),
            recruitment=summarize_recruitment([c for c in cases if c["pair"] == pair]),
            interval_density_and_fraction=summary_for_phase(
                real[keep, 0, 0], sim[keep, :, :, 0, 0], real[keep, 1, 0], sim[keep, :, :, 1, 0]),
        )
    collateral = {model: {key: float(np.mean([float(r[key]) for r in rows if r["model"] == model]))
                          for key in (*COLLATERAL, *errors) if key in rows[0]} for model in MODELS}
    rate_match_counts = {stage: {model: {
        key: sum(c["rate_matching"][stage][model][key] for c in cases)
        for key in ("mean_matched", "each_graph_matched")
    } for model in MODELS} for stage in ("training", "outer")}
    summary = dict(
        status="complete", models=MODELS, bins_ms=BINS, areas=AREAS, joint_thresholds=JOINT_THRESHOLDS,
        promoted_cases=sum(c["promotion_pass"] for c in cases), cases=cases, stages=stages,
        pre_by_pair=pair_summaries, pre_sequences=summarize_sequences(cases),
        pre_recruitment=summarize_recruitment(cases),
        pre_joint_recording_coverage=jc.mean(axis=0).tolist(),
        pre_joint_coverage_by_model=jm.mean(axis=(0, 2)).tolist(),
        pre_joint_mae_by_model=np.abs(jm - jc[:, None, None]).mean(axis=(0, 2, 3, 4)).tolist(),
        candidate_joint_coverage_by_area_celltype_threshold=np.mean(
            [c["candidate_joint_coverage_by_graph_area_celltype_threshold"] for c in cases],
            axis=(0, 1)).tolist(),
        candidate_celltype_axis=("simulated_excitatory", "simulated_inhibitory"),
        outer_collateral_by_model=collateral, matching_case_counts=rate_match_counts,
        estimand=("Consecutive intervals and pairs of intervals use adjacent spikes of the same unit "
                  "and trial inside one half-open phase. Trial groups in a condition and conditions "
                  "have equal weights. Graph and case weights are equal after aggregation. "
                  "Joint coverage uses all observed units. Each covered unit produces both interval "
                  "bands across the fold but can produce them in different trials. Undefined sequence "
                  "fractions are omitted from means and counts of available graphs or folds are saved. "
                  "The forward sequence fraction requires a full 10 ms at the end of a fast interval. "
                  "Recorded units and overlapping training folds are reused across disjoint test groups."),
    )
    DIAG.mkdir(parents=True, exist_ok=True)
    image, path = DIAG / "coupledplateau_timing.png", DIAG / "summary.json"
    figure(summary, image)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    validation = dict(status="PASS", fit_count=len(cases), pooled_rates_recounted_from_events=True,
                      independently_recounted_scores={key: len(values) for key, values in errors.items()},
                      maximum_abs_difference={key: max(values) for key, values in errors.items()})
    (DIAG / "manifest.json").write_text(json.dumps(dict(
        status="complete", source_sha256=sources, input_sha256=inputs,
        artifact_sha256={p.name: sha(p) for p in (image, path)}, validation=validation,
    ), indent=2) + "\n")
    print(json.dumps(dict(promoted=summary["promoted_cases"], validation=validation,
                          matching_case_counts=rate_match_counts)), flush=True)


if __name__ == "__main__":
    main()
