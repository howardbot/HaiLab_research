"""Validate joint interval timing and separate simulated E/I contributions."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mechanistic_coupledplateau_visual import (
    JOINT_THRESHOLDS, joint_distribution, record_sequences, simulation_sequences,
)
from mechanistic_dualplateau_visual import summary_for_phase
from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_fastburst_metrics import PHASES
from mechanistic_lif_fit import sha
from mechanistic_mixed_dendritic_visual import (
    AREAS, COLLATERAL, checks, generated_counts, population, recorded_counts,
)
from mechanistic_stateburst_visual import BINS, COLORS, refined
from paired_area_followup import ROOT, load


OUT = ROOT / "results/simulation_network/mechanistic_interneuron"
DIAG = ROOT / "results/mechanistic_interneuron_diagnostics"
MODELS = ("inherited_control", "dualplateau_diagnostic", "interneuron_candidate", "effective_selected")
LABELS = ("Recording", "Previous selected model", "Dual plateau", "Interneuron dynamics", "Selected model")
TYPES = ("simulated_excitatory", "simulated_inhibitory")


def class_profiles(density, spikes, classes, area):
    """Describe adjacent intervals by synthetic cell type in PRE."""
    out = {}
    for a, name in enumerate(AREAS):
        out[name] = {}
        for c, select_e in zip(TYPES, (True, False), strict=True):
            take = (area == a) & (classes == select_e)
            values = density[take]
            rates = spikes[0, take] / .25
            if not len(values):
                raise AssertionError("The simulated region requires both E and I units")
            out[name][c] = dict(
                n_units=int(take.sum()), pre_rate_hz=float(rates.mean()),
                mean_density_by_interval_band=values.mean(axis=0).tolist(),
                median_density_by_interval_band=np.median(values, axis=0).tolist(),
                coverage_of_each_band=(values > 0).mean(axis=0).tolist(),
                joint_coverage=[float((values > 0).all(axis=1).mean()),
                                float((values >= .5 - 1e-12).all(axis=1).mean())],
                per_unit_density_by_interval_band=values.tolist(),
            )
    return out


def rate_matching(fit, stage):
    rates = fit[f"all_{stage}_observed_pre_rates_hz_by_type"]
    tolerance = np.asarray(fit["type_rate_tolerance_hz"])
    return {
        model: dict(rates_by_graph_area_type_hz=r.tolist(), residual_by_graph_area_type_hz=d.tolist(),
                    mean_matched=bool(np.all(abs(d.mean(axis=0)) <= tolerance + 1e-10)),
                    each_graph_matched=bool(np.all(abs(d) <= tolerance + 1e-10)),
                    mean_type_matched=np.all(abs(d.mean(axis=0)) <= tolerance + 1e-10, axis=0).tolist(),
                    each_graph_type_matched=np.all(abs(d) <= tolerance + 1e-10, axis=(0, 1)).tolist())
        for model, r, d in zip(MODELS, rates, rates - rates[0], strict=True)
    }


def rebound_followers(raw, prefix, parameters, weights, area, readout, inhibitory):
    """Count short intervals led by a simulated own-spike rebound activation."""
    p = parameters
    lo, hi = np.rint((np.array([-.25, 0.]) - p["start_s"]) / p["dt_s"]).astype(int)
    lookup = np.full(len(raw[prefix + "network_area"]), -1, dtype=int)
    lookup[readout] = np.arange(len(area))

    def events(tag):
        s, t, u = [raw[prefix + tag + field].astype(np.int64) for field in ("step", "trial", "unit")]
        u = lookup[u]
        keep = (s >= lo) & (s < hi) & (u >= 0)
        return s[keep], t[keep], u[keep]

    s, t, u = events("spike_")
    rs, rt, ru = events("interneuron_rebound_")
    key = t * len(area) + u
    order = np.lexsort((s, key))
    s, t, u, key = (v[order] for v in (s, t, u, key))
    ids = key * (hi - lo) + s - lo
    rid = (rt * len(area) + ru) * (hi - lo) + rs - lo
    assert np.all(inhibitory[ru]) and np.isin(rid, ids).all()
    gap, same = np.diff(s), np.diff(key) == 0
    out = {a: {} for a in AREAS}
    for band, bounds in (("fast", (2., 4.)), ("slow", (5., 10.))):
        start, stop = np.round(np.asarray(bounds) / (p["dt_s"] * 1000), 10)
        has_gap = same & inhibitory[u[:-1]] & (gap >= start) & (gap < stop)
        follower = np.isin(rid, ids[:-1][has_gap])
        led_by_trigger = np.isin(ids[:-1], rid) & has_gap
        for a, name in enumerate(AREAS):
            opportunity = (area[ru] == a) & (rs + np.ceil(stop) <= hi)
            all_opportunities = weights[rt[opportunity]].sum()
            regional_intervals = (area[u[:-1]] == a) & has_gap
            all_intervals = weights[t[:-1][regional_intervals]].sum()
            out[name][f"share_rebound_triggers_with_{band}_follower"] = (
                float(weights[rt[opportunity & follower]].sum() / all_opportunities)
                if all_opportunities else None
            )
            out[name][f"share_{band}_intervals_started_at_rebound_trigger"] = (
                float(weights[t[:-1][regional_intervals & led_by_trigger]].sum() / all_intervals)
                if all_intervals else None
            )
            out[name]["rebound_trigger_density_per_i_unit_second"] = (
                float(weights[rt[area[ru] == a]].sum() / (.25 * ((area == a) & inhibitory).sum()))
            )
    return out


def presynaptic_context(raw, graph, area, readout, parameters, weights):
    """Summarize saved state snapshots and same-unit simulated rebound followers."""
    prefix = f"outer_graph{graph}_"
    time = raw[prefix + "trace_times_s"]
    pre = (time >= -.25 - 1e-12) & (time < -1e-12)
    inhibitory = raw[prefix + "network_inhibitory"][readout]
    conductance = raw[prefix + "g_inh_trace_ns"][pre][:, readout]
    voltage = raw[prefix + "voltage_trace_mv"][pre][:, readout]
    has_rebound = prefix + "interneuron_rebound_g_trace_ns" in raw
    if has_rebound:
        rebound_units = raw[prefix + "interneuron_units"]
        rebound_region = raw[prefix + "network_area"][rebound_units]
        rebound = raw[prefix + "interneuron_rebound_g_trace_ns"][pre]
        availability = raw[prefix + "interneuron_rebound_h_trace"][pre]
        activation = raw[prefix + "interneuron_rebound_m_trace"][pre]
    has_triggers = prefix + "interneuron_rebound_step" in raw
    if has_triggers:
        triggers = rebound_followers(raw, prefix, parameters, weights, area, readout, inhibitory)
    result = {}
    for a, name in enumerate(AREAS):
        select = (area == a) & inhibitory
        g_inh, vm = conductance[:, select], voltage[:, select]
        result[name] = dict(mean_inhibitory_conductance_ns=float(g_inh.mean()),
                            max_inhibitory_conductance_ns=float(g_inh.max()),
                            fraction_samples_g_inh_above_1ns=float((g_inh > 1).mean()),
                            voltage_10pct_mv=float(np.quantile(vm, .1)),
                            fraction_samples_voltage_below_minus70=float((vm <= -70.).mean()))
        if has_rebound:
            select = rebound_region == a
            result[name].update(mean_rebound_conductance_ns=float(rebound[:, select].mean()),
                                max_rebound_conductance_ns=float(rebound[:, select].max()),
                                mean_rebound_availability=float(availability[:, select].mean()),
                                mean_rebound_activation=float(activation[:, select].mean()))
        if has_triggers:
            result[name].update(triggers[name])
    return result


def mean_classes(cases):
    out = {}
    fields = ("pre_rate_hz", "mean_density_by_interval_band", "median_density_by_interval_band",
              "coverage_of_each_band", "joint_coverage")
    for model in MODELS:
        out[model] = {}
        for area in AREAS:
            out[model][area] = {}
            for c in TYPES:
                group = [graph[area][c] for case in cases for graph in case["classes_by_model_graph"][model]]
                out[model][area][c] = {key: np.mean([x[key] for x in group], axis=0).tolist() for key in fields}
    return out


def mean_context(cases):
    result = {}
    for model in MODELS:
        result[model] = {}
        for area in AREAS:
            group = [g[area] for case in cases for g in case["trace_context_by_model_graph"][model]]
            result[model][area] = {}
            for key in sorted({k for g in group for k in g}):
                vals = [g[key] for g in group if g.get(key) is not None]
                result[model][area][key] = float(np.mean(vals)) if vals else None
    return result


def mean_sequences(cases):
    fields = ("fast_then_slow_per_unit_second", "share_of_slow_immediately_after_fast",
              "share_of_fast_followed_by_slow_with_full_window", "unit_fraction_with_fast_then_slow")
    out = {}
    for model in ("recording", *MODELS):
        entries = ([c["recording_sequences"] for c in cases] if model == "recording"
                   else [g for c in cases for g in c["sequences_by_model_graph"][model]])
        out[model] = {}
        for area in AREAS:
            out[model][area] = {}
            for key in fields:
                defined = [r[area][key] for r in entries if r[area][key] is not None]
                out[model][area][key] = dict(value=float(np.mean(defined)) if defined else None,
                                            available_graphs_or_folds=len(defined))
    return out


def strict_matches(cases):
    """Describe graph pairs matched in both areas and both synthetic classes."""
    output = {}
    for comparator in MODELS[:2]:
        entries, available, residuals = [], 0, []
        for case in cases:
            by_model = case["rate_matching"]["outer"]
            reference = np.asarray(by_model[comparator]["rates_by_graph_area_type_hz"])
            candidate = np.asarray(by_model[MODELS[2]]["rates_by_graph_area_type_hz"])
            threshold = np.asarray(case["type_rate_tolerance_hz"])
            graphs = np.all(abs(candidate - reference) <= threshold + 1e-10, axis=(1, 2))
            available += len(graphs)
            residuals.extend(candidate - reference)
            entries.extend((case, graph) for graph in np.flatnonzero(graphs))
        report = dict(matched_graph_count=len(entries), graph_count=available,
                      max_abs_residual_by_area_type_hz=np.max(abs(np.asarray(residuals)), axis=0).tolist(),
                      graphs=[dict(pair=c["pair"], fold=c["fold"], graph_index=int(g)) for c, g in entries])
        if entries:
            by_type = {}
            for label in (comparator, MODELS[2]):
                by_type[label] = {}
                for a in AREAS:
                    by_type[label][a] = {
                        c: {key: np.mean([case["classes_by_model_graph"][label][g][a][c][key]
                                         for case, g in entries], axis=0).tolist()
                            for key in ("pre_rate_hz", "mean_density_by_interval_band", "joint_coverage")}
                        for c in TYPES
                    }
            model_indices = (MODELS.index(comparator), MODELS.index(MODELS[2]))
            ref = np.array([c["recording_joint_coverage"] for c, _ in entries])
            values = np.array([[c["joint_coverage_by_model_graph_area_threshold"][i][g]
                                for i in model_indices] for c, g in entries])
            target_density = np.array([c["recording_pre_density_by_area_band"] for c, _ in entries])
            densities = np.array([[c["model_pre_density_by_graph_area_band"][i][g] for i in model_indices]
                                  for c, g in entries])
            report.update(class_profiles=by_type, joint_recording_coverage=ref.mean(axis=0).tolist(),
                          recording_density_by_area_band=target_density.mean(axis=0).tolist(),
                          density_by_model_area_band={m: densities[:, i].mean(axis=0).tolist()
                                                      for i, m in enumerate((comparator, MODELS[2]))},
                          joint_coverage_by_model={m: values[:, i].mean(axis=0).tolist() for i, m in
                                                   enumerate((comparator, MODELS[2]))},
                          joint_mae_by_model={m: value for m, value in zip(
                              (comparator, MODELS[2]), abs(values - ref[:, None]).mean(axis=(0, 2, 3)).tolist(),
                              strict=True)})
        output[comparator] = report
    return output


def figure(summary, path):
    fig, panels = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    coverage = np.asarray([summary["pre_joint_recording_coverage"],
                           *summary["pre_joint_coverage_by_model"]]) * 100
    class_stats = summary["pre_classes"]
    robust = np.array([
        [[class_stats[m][a][c]["joint_coverage"][1] for c in TYPES] for a in AREAS] for m in MODELS
    ]) * 100
    fast = np.array([
        [class_stats[m][a][TYPES[1]]["mean_density_by_interval_band"][0] for a in AREAS] for m in MODELS
    ])
    slow = np.array([
        [class_stats[m][a][TYPES[1]]["mean_density_by_interval_band"][1] for a in AREAS] for m in MODELS
    ])
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        shift = (i - 2) * .16
        for j, ax in enumerate(panels[0]):
            ax.bar(np.arange(2) + shift, coverage[i, :, j], .16, color=color, label=label)
        if i == 0:
            continue
        panels[1, 0].bar(np.arange(4) + shift, robust[i - 1].ravel(), .16, color=color)
        panels[1, 1].bar(np.arange(4) + shift, np.column_stack([fast[i - 1], slow[i - 1]]).ravel(),
                         .16, color=color)
    for j, title in enumerate(("Both interval bands present", "Both densities at least 0.5 per unit/s")):
        panels[0, j].set(title=title, xticks=np.arange(2), xticklabels=AREAS, ylim=(0, 105))
    panels[0, 0].set_ylabel("All observed units (%)")
    panels[1, 0].set(title="Joint density by simulated cell type", ylabel="Units above both thresholds (%)",
                    xticks=np.arange(4), xticklabels=("CIP E", "CIP I", "V3A E", "V3A I"), ylim=(0, 105))
    panels[1, 1].set(title="Interval density in simulated I units", ylabel="Intervals per I unit per second",
                    xticks=np.arange(4), xticklabels=("CIP\n2–4 ms", "CIP\n5–10 ms", "V3A\n2–4 ms", "V3A\n5–10 ms"),
                    ylim=(0, max(.1, 1.16 * np.max([fast, slow]))))
    for ax in panels.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
    fig.suptitle("Fast and slow intervals with simulated interneuron dynamics\n"
                 "16 held-out folds, −250 to 0 ms", fontsize=14, weight="semibold")
    fig.legend(*panels[0, 0].get_legend_handles_labels(), loc="outside lower center",
               frameon=False, ncol=5, fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    manifest_file, outer_csv = OUT / "manifest.json", OUT / "outer_metrics.csv"
    manifest = json.loads(manifest_file.read_text())
    if manifest["status"] != "complete" or manifest["rows"]["fits"] != 16:
        raise ValueError("The completed 16-case experiment is required")
    source = Path(__file__).resolve()
    source_names = ("mechanistic_coupledplateau_visual.py", "mechanistic_dualplateau_visual.py",
                    "mechanistic_activityburst_visual.py", "mechanistic_stateburst_visual.py",
                    "mechanistic_mixed_dendritic_visual.py")
    sources = {str(p): sha(p) for p in (source, *(source.with_name(name) for name in source_names))}
    inputs = {str(p.resolve()): sha(p) for p in (manifest_file, outer_csv)}
    inputs.update(sources)
    with outer_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    score_rows = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in rows}
    assert len(rows) == len(score_rows) == 16 * len(MODELS) * 2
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
            exact_joint = json.loads(fit["real_outer_joint_json"].item())
            for name in names:
                if name not in sessions:
                    sessions[name] = load(name)
                assert sessions[name]["sha256"] == expected["sources"][name]
                inputs[str(ROOT / "data" / f"{name}.mat")] = sessions[name]["sha256"]
            rw = balanced_weights(fit["real_conditions"], fit["real_groups"], fit["real_weights"])
            sw = balanced_weights(fit["sim_conditions"], fit["sim_groups"], fit["sim_weights"])
            counts, _ = recorded_counts(names, sessions, fit["test_rows"], rw, area)
            rc, rj = joint_distribution(counts, area)
            np.testing.assert_allclose(rc, exact_joint["pre_joint_coverage"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(rj, exact_joint["pre_joint_density"], atol=1e-10, rtol=0)
            p, d, den = population(counts, area)
            checks(p, d, expected["band_probability"], expected["band_density"])
            np.testing.assert_allclose(den, expected["interval_count"], atol=1e-10, rtol=0)
            rp, rd = refined(p), refined(d)
            real_values.append((rp, rd))
            record_seq = record_sequences(names, sessions, fit["test_rows"], rw, area)
            joint = fit["all_outer_pre_joint_coverage"]
            joint_density = fit["all_outer_pre_joint_density"]
            rates = fit["all_outer_observed_pre_rates_hz_by_type"]
            bands = fit["all_outer_band_probability"]
            band_density = fit["all_outer_band_density"]
            dual = fit["all_outer_pre_dual_probability"]
            dual_density = fit["all_outer_pre_dual_density"]
            cache, model_values, model_sequences, model_joint, model_classes, model_context = {}, [], {}, [], {}, {}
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
                             simulation_sequences(archive, g, parameters, sw, area, readout),
                             presynaptic_context(archive, g, area, readout, parameters, sw))
                            for g in range(2)
                        ]
                vals, sequences, cv, classes, contexts = [], [], [], [], []
                for graph, ((counts, spikes, excitatory), seq, context) in enumerate(cache[raw_path]):
                    c, density = joint_distribution(counts, area)
                    np.testing.assert_allclose(c, joint[i, graph], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(density, joint_density[i, graph], atol=1e-10, rtol=0)
                    p, d, _ = population(counts, area)
                    checks(p, d, bands[i, graph], band_density[i, graph])
                    p, d = refined(p), refined(d)
                    np.testing.assert_allclose(p[0, :, 1:5], dual[i, graph], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(d[0, :, 1:5], dual_density[i, graph], atol=1e-11, rtol=0)
                    class_summary = class_profiles(density, spikes, excitatory, area)
                    raw_rates = [[class_summary[a][t]["pre_rate_hz"] for t in TYPES] for a in AREAS]
                    np.testing.assert_allclose(raw_rates, rates[i, graph], atol=1e-10, rtol=0)
                    delta = p[0, :, 1:5] - rp[0, :, 1:5]
                    row = score_rows[pair, fold, model, graph]
                    for key, value in (
                        ("pre_joint_mae", np.abs(c - rc).mean()),
                        ("pre_dual_mae", np.abs(delta).mean()),
                        ("pre_slow_mae", np.abs(delta[:, -1]).mean()),
                        ("pre_fine_mae", np.abs(delta[:, :3]).mean()),
                        ("pre_band25_mae", np.abs(delta[:, :3].sum(axis=-1)).mean()),
                    ):
                        saved = float(row[key])
                        np.testing.assert_allclose(value, saved, atol=1e-11, rtol=0)
                        errors[key].append(float(abs(value - saved)))
                    vals.append((p, d))
                    sequences.append(seq)
                    cv.append(c.tolist())
                    classes.append(class_summary)
                    contexts.append(context)
                model_values.append(vals)
                model_sequences[model] = sequences
                model_joint.append(cv)
                model_classes[model] = classes
                model_context[model] = contexts
            simulated_values.append(model_values)
            pre_density = np.asarray(model_values)[:, :, 1, 0]
            combined_density = np.stack((pre_density[..., 1:3].sum(axis=-1), pre_density[..., 4]), axis=-1)
            recording_density = np.stack((rd[0, :, 1:3].sum(axis=-1), rd[0, :, 4]), axis=-1)
            cases.append(dict(
                pair=pair, fold=fold, promotion_pass=bool(fit["promotion_pass"]),
                type_rate_tolerance_hz=fit["type_rate_tolerance_hz"].tolist(),
                recording_joint_coverage=rc.tolist(), recording_joint_density_by_unit=rj.tolist(),
                joint_coverage_by_model_graph_area_threshold=model_joint,
                recording_pre_density_by_area_band=recording_density.tolist(),
                model_pre_density_by_graph_area_band=combined_density.tolist(),
                classes_by_model_graph=model_classes,
                trace_context_by_model_graph=model_context,
                recording_sequences=record_seq, sequences_by_model_graph=model_sequences,
                rate_matching={s: rate_matching(fit, s) for s in ("training", "outer")},
            ))
        print(f"Recounted {pair}, fold {fold + 1}", flush=True)
    real, sim = map(np.asarray, (real_values, simulated_values))
    jc = np.asarray([c["recording_joint_coverage"] for c in cases])
    jm = np.asarray([c["joint_coverage_by_model_graph_area_threshold"] for c in cases])
    stages = {phase: summary_for_phase(real[:, 0, k], sim[:, :, :, 0, k], real[:, 1, k], sim[:, :, :, 1, k])
              for k, phase in enumerate(PHASES)}
    pairs = {}
    for pair in sorted({c["pair"] for c in cases}):
        keep = np.array([c["pair"] == pair for c in cases])
        chosen = [c for c in cases if c["pair"] == pair]
        pairs[pair] = dict(
            joint_recording_coverage=jc[keep].mean(axis=0).tolist(),
            joint_coverage_by_model=jm[keep].mean(axis=(0, 2)).tolist(),
            joint_mae_by_model=np.abs(jm[keep] - jc[keep, None, None]).mean(axis=(0, 2, 3, 4)).tolist(),
            classes=mean_classes(chosen), sequences=mean_sequences(chosen), trace_context=mean_context(chosen),
            interval_density_and_fraction=summary_for_phase(
                real[keep, 0, 0], sim[keep, :, :, 0, 0], real[keep, 1, 0], sim[keep, :, :, 1, 0]),
        )
    collateral = {model: {key: float(np.mean([float(r[key]) for r in rows if r["model"] == model]))
                          for key in (*COLLATERAL, *errors) if key in rows[0]} for model in MODELS}
    matched = {stage: {model: {
        key: np.sum([case["rate_matching"][stage][model][key] for case in cases], axis=0).tolist()
        for key in ("mean_matched", "each_graph_matched", "mean_type_matched", "each_graph_type_matched")
    } for model in MODELS} for stage in ("training", "outer")}
    summary = dict(
        status="complete", models=MODELS, bins_ms=BINS, areas=AREAS, unit_types=TYPES,
        joint_thresholds=JOINT_THRESHOLDS, promoted_cases=sum(c["promotion_pass"] for c in cases),
        cases=cases, stages=stages, pre_by_pair=pairs, pre_sequences=mean_sequences(cases),
        pre_classes=mean_classes(cases), pre_trace_context=mean_context(cases),
        pre_joint_recording_coverage=jc.mean(axis=0).tolist(),
        pre_joint_coverage_by_model=jm.mean(axis=(0, 2)).tolist(),
        pre_joint_mae_by_model=np.abs(jm - jc[:, None, None]).mean(axis=(0, 2, 3, 4)).tolist(),
        outer_collateral_by_model=collateral, matching_case_counts=matched,
        strict_outer_graph_matches=strict_matches(cases),
        estimand=("Joint coverage uses all observed units and permits intervals from different "
                  "trials. Simulated cell-type summaries have no direct recorded type comparators. "
                  "Adjacent intervals use one unit and trial and belong to a half-open phase. Trial "
                  "groups within conditions and conditions have equal weights. Graph and case means "
                  "receive equal weights after aggregation. The forward sequence fraction requires "
                  "a full 10 ms of visibility after a fast interval. The selected model applies "
                  "the frozen training decision. Conductance and voltage traces describe the saved "
                  "first simulated trial on each graph. Rebound-trigger follower fractions require "
                  "the full endpoint window inside PRE and refer to simulated events."),
    )
    DIAG.mkdir(parents=True, exist_ok=True)
    image, path = DIAG / "interneuron_timing.png", DIAG / "summary.json"
    figure(summary, image)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    validation = dict(status="PASS", fit_count=len(cases), e_i_rates_recounted_from_events=True,
                      independently_recounted_scores={key: len(values) for key, values in errors.items()},
                      maximum_abs_difference={key: max(values) for key, values in errors.items()})
    (DIAG / "manifest.json").write_text(json.dumps(dict(
        status="complete", source_sha256=sources, input_sha256=inputs,
        artifact_sha256={p.name: sha(p) for p in (image, path)}, validation=validation,
    ), indent=2) + "\n")
    print(json.dumps(dict(promoted=summary["promoted_cases"], validation=validation,
                          matching_case_counts=matched)), flush=True)


if __name__ == "__main__":
    main()
