"""Validate phasic I-cell timing against rate-qualified archive comparisons."""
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
from mechanistic_interneuron_visual import TYPES, class_profiles
from mechanistic_lif_fit import sha
from mechanistic_mixed_dendritic_visual import (
    AREAS, COLLATERAL, checks, generated_counts, population, recorded_counts,
)
from mechanistic_stateburst_visual import BINS, COLORS, refined
from paired_area_followup import ROOT, load


OUT = ROOT / "results/simulation_network/mechanistic_phasicinterneuron"
DIAG = ROOT / "results/mechanistic_phasicinterneuron_diagnostics"
MODELS = ("inherited_control", "dualplateau_diagnostic", "phasicinterneuron_candidate", "effective_selected")
LABELS = ("Recording", "Previous selected model", "Dual plateau", "Phasic I current", "Selected model")
KEYS = ("pre_joint_mae", "pre_dual_mae", "pre_slow_mae", "pre_fine_mae", "pre_band25_mae")
SEQUENCE_KEYS = ("fast_then_slow_per_unit_second", "share_of_slow_immediately_after_fast",
                 "share_of_fast_followed_by_slow_with_full_window", "unit_fraction_with_fast_then_slow")


def rates_report(fit, stage):
    typed = fit[f"all_{stage}_observed_pre_rates_hz_by_type"]
    tolerance = np.asarray(fit["type_rate_tolerance_hz"])
    return {
        model: dict(rates_by_graph_area_type_hz=r.tolist(),
                    residual_by_graph_area_type_hz=d.tolist(),
                    mean_matched=bool(np.all(abs(d.mean(axis=0)) <= tolerance + 1e-10)),
                    each_graph_matched=bool(np.all(abs(d) <= tolerance + 1e-10)),
                    mean_type_matched=np.all(abs(d.mean(axis=0)) <= tolerance + 1e-10, axis=0).tolist(),
                    each_graph_type_matched=np.all(abs(d) <= tolerance + 1e-10, axis=(0, 1)).tolist())
        for model, r, d in zip(MODELS, typed, typed - typed[0], strict=True)
    }


def trigger_followers(raw, graph, parameters, weights, area, readout):
    """Relate a phasic trigger to the immediate next spike of the same I cell."""
    prefix = f"outer_graph{graph}_"
    stimulus = prefix + "phasicinterneuron_"
    dt, start = parameters["dt_s"], parameters["start_s"]
    lo, hi = np.rint((np.array([-.25, 0.]) - start) / dt).astype(int)
    lookup = np.full(len(raw[prefix + "network_area"]), -1, dtype=int)
    lookup[readout] = np.arange(len(area))
    inhibitory = raw[prefix + "network_inhibitory"][readout]

    def events(tag):
        s, t, u = [raw[tag + key].astype(np.int64) for key in ("step", "trial", "unit")]
        u = lookup[u]
        keep = (s >= lo) & (s < hi) & (u >= 0)
        return s[keep], t[keep], u[keep], keep

    steps, trials, units, _ = events(prefix + "spike_")
    fs, ft, fu, event_mask = events(stimulus)
    assert np.all(inhibitory[fu])
    ids = (trials * len(area) + units) * (hi - lo) + steps - lo
    order = np.argsort(ids)
    ids, steps, trials, units = (v[order] for v in (ids, steps, trials, units))
    trigger_id = (ft * len(area) + fu) * (hi - lo) + fs - lo
    ix = np.searchsorted(ids, trigger_id)
    assert np.all(ix < len(ids)) and np.array_equal(ids[ix], trigger_id)
    same = (np.diff(trials) == 0) & (np.diff(units) == 0)
    following_interval = np.full(len(steps), np.inf)
    following_interval[:-1] = np.where(same, np.diff(steps), np.inf)
    lower, split, longer, upper = np.round(np.array([.002, .004, .005, .010]) / dt, 10)
    visible = fs + np.ceil(upper) <= hi
    amplitude = raw[stimulus + "amplitude_pa"][event_mask]
    result = {}
    for a, name in enumerate(AREAS):
        in_area = area[fu] == a
        eligible = visible & in_area
        complete_weight = weights[ft[eligible]].sum()
        result[name] = dict(
            weighted_trigger_count=float(weights[ft[in_area]].sum()),
            weighted_trigger_count_with_full_window=float(complete_weight),
            triggers_per_i_unit_second=float(weights[ft[in_area]].sum() / (.25 * ((area == a) & inhibitory).sum())),
        )
        for band, left, right in (("fast", lower, split), ("slow", longer, upper)):
            seq = (following_interval >= left) & (following_interval < right)
            take = eligible & seq[ix]
            all_short = (area[units] == a) & inhibitory[units] & seq
            w_num = weights[ft[take]].sum()
            w_interval = weights[trials[all_short]].sum()
            result[name][f"share_triggers_with_{band}_follower"] = float(w_num / complete_weight) if complete_weight else None
            result[name][f"mean_trigger_amplitude_pa_given_{band}_follower"] = (
                float(np.average(amplitude[take], weights=weights[ft[take]])) if w_num else None
            )
            result[name][f"share_{band}_intervals_starting_at_trigger"] = (
                float(weights[ft[in_area & seq[ix]]].sum() / w_interval) if w_interval else None
            )
        other = eligible & ~(((following_interval[ix] >= lower) & (following_interval[ix] < split))
                             | ((following_interval[ix] >= longer) & (following_interval[ix] < upper)))
        result[name]["mean_trigger_amplitude_pa_without_fast_or_slow_follower"] = (
            float(np.average(amplitude[other], weights=weights[ft[other]])) if other.any() else None
        )
    return result


def mean_triggers(cases, entries=None):
    if entries is None:
        entries = [(case, g) for case in cases for g in range(2)]
    if not entries:
        return None
    ans = {}
    for area in AREAS:
        rows = [case["candidate_triggers_by_graph"][g][area] for case, g in entries]
        ans[area] = {key: _defined_mean([r[key] for r in rows]) for key in rows[0]}
    return ans


def compare_graphs(cases, comparator, strict):
    """Compare on the same graph IDs and their paired recorded folds."""
    m = MODELS.index(comparator)
    ref, old_joint, new_joint = [], [], []
    densities, types, entries, deltas, selected = [], [], [], [], []
    targets, old_seq, new_seq = [], [], []
    for c in cases:
        rates = c["rate_matching"]["outer"]
        old_rate, new_rate = [np.asarray(rates[model]["rates_by_graph_area_type_hz"])
                              for model in (comparator, MODELS[2])]
        delta = new_rate - old_rate
        deltas.extend(delta)
        keep = (np.all(abs(delta) <= np.asarray(c["tolerance"]) + 1e-10, axis=(1, 2))
                if strict else np.ones(len(delta), dtype=bool))
        v = np.asarray(c["joint_coverage_by_model_graph_area_threshold"])
        d = np.asarray(c["pre_density_by_model_graph_area_band"])
        for g in np.flatnonzero(keep):
            entries.append(dict(pair=c["pair"], fold=c["fold"], graph_index=int(g)))
            selected.append((c, g))
            ref.append(c["recording_joint"])
            old_joint.append(v[m, g])
            new_joint.append(v[2, g])
            densities.append([c["recording_pre_density_by_area_band"], d[m, g], d[2, g]])
            types.append([c["classes_by_model_graph"][model][g] for model in (comparator, MODELS[2])])
            targets.append(c["recording_sequences"])
            old_seq.append(c["sequences_by_model_graph"][comparator][g])
            new_seq.append(c["sequences_by_model_graph"][MODELS[2]][g])
    out = dict(graph_count=len(entries), available_graph_count=len(deltas), graphs=entries,
               max_abs_residual_by_area_type_hz=np.max(abs(np.asarray(deltas)), axis=0).tolist())
    if not entries:
        return out
    r, old, new = map(np.asarray, (ref, old_joint, new_joint))
    all_labels = ("recording", comparator, MODELS[2])
    out.update(
        coverage_by_model_area_threshold={k: v.mean(axis=0).tolist() for k, v in zip(all_labels, (r, old, new))},
        joint_mae_by_model={k: float(abs(v - r).mean()) for k, v in zip(all_labels[1:], (old, new))},
        joint_mae_by_model_threshold={k: abs(v - r).mean(axis=(0, 1)).tolist()
                                      for k, v in zip(all_labels[1:], (old, new))},
        density_by_model_area_band={k: v.tolist() for k, v in zip(all_labels, np.mean(densities, axis=0))},
        class_profiles_by_model={model: {
            area: {cell: {
                key: np.mean([item[i][area][cell][key] for item in types], axis=0).tolist()
                for key in ("pre_rate_hz", "joint_coverage", "mean_density_by_interval_band")
            } for cell in TYPES} for area in AREAS
        } for i, model in enumerate(all_labels[1:])},
        sequences_by_model={model: {
            area: {key: _defined_mean([r[area][key] for r in rows]) for key in SEQUENCE_KEYS}
            for area in AREAS
        } for model, rows in zip(all_labels, (targets, old_seq, new_seq))},
        candidate_triggers=mean_triggers(cases, selected),
    )
    return out


def _defined_mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def figure(summary, path):
    fig, panels = plt.subplots(2, 2, figsize=(11, 7.25), layout="constrained")
    joint = np.asarray([summary["pre_joint_recording_coverage"], *summary["pre_joint_coverage_by_model"]])
    c = MODELS[1]
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        for t, ax in enumerate(panels[0]):
            ax.bar(np.arange(2) + (i - 2) * .16, 100 * joint[i, :, t], .16, color=color, label=label)
    for t, text in enumerate(("Both interval bands present", "Both densities ≥ 0.5 per unit/s")):
        panels[0, t].set(title=text, xticks=np.arange(2), xticklabels=AREAS, ylim=(0, 105))
    panels[0, 0].set_ylabel("All observed units (%)")
    group = {}
    for scope in ("all", "strict"):
        values = summary["comparison_by_subset"][scope][c]
        if values["graph_count"]:
            group[scope] = np.asarray([
                [values["class_profiles_by_model"][m][a][TYPES[1]]["mean_density_by_interval_band"]
                 for a in AREAS] for m in MODELS[1:3]
            ])
    shared_y = max(.1, 1.14 * max((x.max() for x in group.values()), default=0.))
    for ax, subset, title in (
        (panels[1, 0], "all", "All simulated graphs"),
        (panels[1, 1], "strict", "Matched E and I rates in both areas"),
    ):
        v = summary["comparison_by_subset"][subset][c]
        count = v["graph_count"]
        if count:
            for i, (row, color) in enumerate(zip(group[subset], COLORS[2:4], strict=True)):
                ax.bar(np.arange(4) + (i - .5) * .32, row.ravel(), .32, color=color)
        else:
            ax.text(.5, .5, "No graphs met both-area E and I rate limits", ha="center", va="center",
                    transform=ax.transAxes)
        ax.set(title=f"{title} ({count}/{v['available_graph_count']})", xticks=np.arange(4),
               xticklabels=("CIP\n2–4 ms", "CIP\n5–10 ms", "V3A\n2–4 ms", "V3A\n5–10 ms"),
               ylabel="Intervals per simulated I unit per second", ylim=(0, shared_y))
    for ax in panels.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.19)
        ax.set_axisbelow(True)
    fig.suptitle("Fast and slow intervals with a spike-triggered current in I cells\n"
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
    source_names = ("mechanistic_interneuron_visual.py", "mechanistic_coupledplateau_visual.py",
                    "mechanistic_dualplateau_visual.py", "mechanistic_activityburst_visual.py",
                    "mechanistic_stateburst_visual.py", "mechanistic_mixed_dendritic_visual.py")
    paths = (source, *(source.with_name(name) for name in source_names))
    sources = {str(p): sha(p) for p in paths}
    inputs = {str(p.resolve()): sha(p) for p in (manifest_file, outer_csv)}
    inputs.update(sources)
    with outer_csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    score_rows = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in rows}
    assert len(rows) == len(score_rows) == 16 * len(MODELS) * 2
    sessions, cases, real_values, simulated_values = {}, [], [], []
    errors = {key: [] for key in KEYS}
    for filename, digest in sorted(manifest["output_fit_sha256"].items()):
        path = OUT / filename
        assert sha(path) == digest
        inputs[str(path)] = digest
        with np.load(path, allow_pickle=False) as fit:
            assert tuple(map(str, fit["variant_names"])) == MODELS
            pair, fold = str(fit["pair"]), int(fit["fold"])
            area, readout = fit["area"], fit["readout_indices"]
            p = json.loads(fit["parameters_json"].item())
            names = pair.split("/")
            expected = json.loads(fit["real_outer_fastburst_json"].item())
            target = json.loads(fit["real_outer_joint_json"].item())
            for name in names:
                if name not in sessions:
                    sessions[name] = load(name)
                assert sessions[name]["sha256"] == expected["sources"][name]
                inputs[str(ROOT / "data" / f"{name}.mat")] = sessions[name]["sha256"]
            rw = balanced_weights(fit["real_conditions"], fit["real_groups"], fit["real_weights"])
            sw = balanced_weights(fit["sim_conditions"], fit["sim_groups"], fit["sim_weights"])
            counts, _ = recorded_counts(names, sessions, fit["test_rows"], rw, area)
            target_joint, target_density = joint_distribution(counts, area)
            np.testing.assert_allclose(target_joint, target["pre_joint_coverage"], atol=1e-12, rtol=0)
            np.testing.assert_allclose(target_density, target["pre_joint_density"], atol=1e-10, rtol=0)
            rp, rd, den = population(counts, area)
            checks(rp, rd, expected["band_probability"], expected["band_density"])
            np.testing.assert_allclose(den, expected["interval_count"], atol=1e-10, rtol=0)
            rp, rd = refined(rp), refined(rd)
            real_values.append((rp, rd))
            seq_real = record_sequences(names, sessions, fit["test_rows"], rw, area)
            fields = ("pre_joint_coverage", "pre_joint_density", "observed_pre_rates_hz_by_type",
                      "band_probability", "band_density", "pre_dual_probability", "pre_dual_density")
            observed = {key: fit[f"all_outer_{key}"] for key in fields}
            cache, coverage, values, class_summary, seq, triggers = {}, [], [], {}, {}, None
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
                            (generated_counts(archive, g, p, sw, area, readout),
                             simulation_sequences(archive, g, p, sw, area, readout))
                            for g in range(2)
                        ]
                        if model == MODELS[2]:
                            triggers = [trigger_followers(archive, g, p, sw, area, readout) for g in range(2)]
                model_values, model_joint = [], []
                class_summary[model], seq[model] = [], []
                for g, ((counts, spikes, exc), intervals) in enumerate(cache[raw_path]):
                    joint, density = joint_distribution(counts, area)
                    np.testing.assert_allclose(joint, observed["pre_joint_coverage"][i, g], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(density, observed["pre_joint_density"][i, g], atol=1e-10, rtol=0)
                    prob, dens, _ = population(counts, area)
                    checks(prob, dens, observed["band_probability"][i, g], observed["band_density"][i, g])
                    prob, dens = refined(prob), refined(dens)
                    np.testing.assert_allclose(prob[0, :, 1:5], observed["pre_dual_probability"][i, g], atol=1e-11, rtol=0)
                    np.testing.assert_allclose(dens[0, :, 1:5], observed["pre_dual_density"][i, g], atol=1e-11, rtol=0)
                    profile = class_profiles(density, spikes, exc, area)
                    rates = [[profile[a][t]["pre_rate_hz"] for t in TYPES] for a in AREAS]
                    np.testing.assert_allclose(rates, observed["observed_pre_rates_hz_by_type"][i, g], atol=1e-10, rtol=0)
                    delta = prob[0, :, 1:5] - rp[0, :, 1:5]
                    row = score_rows[pair, fold, model, g]
                    for key, v in zip(KEYS, (abs(joint - target_joint).mean(), abs(delta).mean(),
                                             abs(delta[:, -1]).mean(), abs(delta[:, :3]).mean(),
                                             abs(delta[:, :3].sum(-1)).mean()), strict=True):
                        saved = float(row[key])
                        np.testing.assert_allclose(v, saved, atol=1e-11, rtol=0)
                        errors[key].append(float(abs(v - saved)))
                    model_values.append((prob, dens))
                    model_joint.append(joint.tolist())
                    class_summary[model].append(profile)
                    seq[model].append(intervals)
                coverage.append(model_joint)
                values.append(model_values)
            simulated_values.append(values)
            d = np.asarray(values)[:, :, 1, 0]
            cases.append(dict(
                pair=pair, fold=fold, tolerance=fit["type_rate_tolerance_hz"].tolist(),
                promotion_pass=bool(fit["promotion_pass"]), recording_joint=target_joint.tolist(),
                joint_coverage_by_model_graph_area_threshold=coverage, classes_by_model_graph=class_summary,
                pre_density_by_model_graph_area_band=np.stack((d[..., 1:3].sum(-1), d[..., 4]), -1).tolist(),
                recording_pre_density_by_area_band=np.stack((rd[0, :, 1:3].sum(-1), rd[0, :, 4]), -1).tolist(),
                recording_sequences=seq_real, sequences_by_model_graph=seq,
                candidate_triggers_by_graph=triggers,
                rate_matching={stage: rates_report(fit, stage) for stage in ("training", "outer")},
            ))
        print(f"Recounted {pair}, fold {fold + 1}", flush=True)
    real, sim = map(np.asarray, (real_values, simulated_values))
    stages = {phase: summary_for_phase(real[:, 0, k], sim[:, :, :, 0, k], real[:, 1, k], sim[:, :, :, 1, k])
              for k, phase in enumerate(PHASES)}
    jc = np.asarray([c["recording_joint"] for c in cases])
    jm = np.asarray([c["joint_coverage_by_model_graph_area_threshold"] for c in cases])
    comparison = {scope: {model: compare_graphs(cases, model, scope == "strict") for model in MODELS[:2]}
                  for scope in ("all", "strict")}
    pairs = {pair: {scope: {model: compare_graphs([c for c in cases if c["pair"] == pair], model, scope == "strict")
                            for model in MODELS[:2]} for scope in ("all", "strict")}
             for pair in sorted({c["pair"] for c in cases})}
    collateral = {model: {key: float(np.mean([float(r[key]) for r in rows if r["model"] == model]))
                          for key in dict.fromkeys((*COLLATERAL, *KEYS)) if key in rows[0]} for model in MODELS}
    match = {stage: {model: {
        key: np.sum([c["rate_matching"][stage][model][key] for c in cases], axis=0).tolist()
        for key in ("mean_matched", "each_graph_matched", "mean_type_matched", "each_graph_type_matched")
    } for model in MODELS} for stage in ("training", "outer")}
    summary = dict(
        status="complete", models=MODELS, joint_thresholds=JOINT_THRESHOLDS, bins_ms=BINS,
        areas=AREAS, unit_types=TYPES, promoted_cases=sum(c["promotion_pass"] for c in cases),
        cases=cases, stages=stages, pre_joint_recording_coverage=jc.mean(axis=0).tolist(),
        pre_joint_coverage_by_model=jm.mean(axis=(0, 2)).tolist(),
        pre_joint_mae_by_model=abs(jm - jc[:, None, None]).mean(axis=(0, 2, 3, 4)).tolist(),
        comparison_by_subset=comparison, comparison_by_pair=pairs,
        candidate_triggers=mean_triggers(cases),
        outer_collateral_by_model=collateral, matching_case_counts=match,
        estimand=("Each covered observed unit meets the criteria in both bands across held-out trials. "
                  "The recorded units do not have confirmed E/I labels. Within-condition trial groups "
                  "and conditions have equal weights. Graph and case weights are equal after interval "
                  "aggregation. Strict subsets use pairwise graph E/I rate limits in both areas. "
                  "They are descriptive subsets of the completed comparison and played no role in "
                  "selection. Adjacent sequences use the same unit and trial. The selected model "
                  "applies the frozen training decision. Trigger-to-follower fractions use only "
                  "simulated triggers followed by at least 10 ms of visible PRE time."),
    )
    DIAG.mkdir(parents=True, exist_ok=True)
    image, path = DIAG / "phasicinterneuron_timing.png", DIAG / "summary.json"
    figure(summary, image)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    validation = dict(status="PASS", fit_count=len(cases), e_i_rates_recounted_from_events=True,
                      independently_recounted_scores={k: len(x) for k, x in errors.items()},
                      maximum_abs_difference={k: max(x) for k, x in errors.items()})
    (DIAG / "manifest.json").write_text(json.dumps(dict(
        status="complete", source_sha256=sources, input_sha256=inputs,
        artifact_sha256={p.name: sha(p) for p in (image, path)}, validation=validation,
    ), indent=2) + "\n")
    print(json.dumps(dict(promoted=summary["promoted_cases"], validation=validation,
                          matching_case_counts=match)), flush=True)


if __name__ == "__main__":
    main()
