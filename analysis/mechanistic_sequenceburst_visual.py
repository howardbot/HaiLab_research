"""Recount and compare short consecutive intervals in recorded and simulated trials."""

import csv
import json
from pathlib import Path

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_lif_fit import sha
from paired_area_followup import ROOT, load


AREAS = ("CIP", "V3A")
WINDOW_S = .25
MODELS = ("inherited_control", "phasicinterneuron_diagnostic", "sequenceburst_candidate",
          "effective_selected")
BRANCHES = ("recording", *MODELS)
LABELS = dict(zip(BRANCHES, ("Recording", "Previous selected", "Phasic I current",
                            "Sequence candidate", "Final selected"), strict=True))
COLORS = dict(zip(BRANCHES, ("#162e42", "#9ba5ab", "#bc6549", "#357db5", "#188166"), strict=True))
PREVIOUS = ROOT / "results/simulation_network/mechanistic_phasicinterneuron"
OUT = ROOT / "results/simulation_network/mechanistic_sequenceburst"
DIAG = ROOT / "results/mechanistic_sequenceburst_diagnostics"
SEQUENCE = "fast_then_slow_per_unit_s"
COLLATERAL = ("mmd", "area_psth_rmse_hz", "covariance_error", "fano_distribution_w1",
              "isi_cdf_mae", "pre_dual_mae", "pre_isi10_mae", "first_full_mae",
              "first_no_spike_mae", "peak_amplitude_error", "peak_time_error_ms", "postpeak_error")


def pre_sequence_profiles(step, trial, unit, weights, area, dt, stop_step, inhibitory=None, recruitment=None):
    """Count each sequence once per starting spike of an observed cell in PRE."""
    step, trial, unit = (np.asarray(x, dtype=np.int64) for x in (step, trial, unit))
    order = np.lexsort((step, unit, trial))
    step, trial, unit = step[order], trial[order], unit[order]
    same = (np.diff(unit) == 0) & (np.diff(trial) == 0)
    gap = np.diff(step)
    edges = np.rint(np.array([.002, .004, .005, .010]) / dt).astype(int)
    np.testing.assert_allclose(edges * dt, [.002, .004, .005, .010], atol=1e-12, rtol=0)
    fast = same & (gap >= edges[0]) & (gap < edges[1])
    slow = same & (gap >= edges[2]) & (gap < edges[3])
    fast_slow = fast[:-1] & slow[1:]
    slow_fast = slow[:-1] & fast[1:]
    full = step[1:] + edges[-1] <= stop_step
    visible_fast = fast & full
    end_units, end_weights = unit[1:], weights[trial[1:]]

    def tally(take, ends=end_units, w=end_weights):
        return np.bincount(ends[take], weights=w[take], minlength=len(area))

    per_unit = dict(fast=tally(fast), slow=tally(slow), visible_fast=tally(visible_fast))
    for key, take in (
        ("fast_then_slow", fast_slow), ("slow_then_fast", slow_fast),
        ("visible_fast_then_slow", fast_slow & full[:-1]),
    ):
        per_unit[key] = tally(take, end_units[:-1], end_weights[:-1])
    per_unit["spike"] = np.bincount(unit, weights=weights[trial], minlength=len(area))

    def summarize(take):
        total = {k: float(np.sum(v[take])) for k, v in per_unit.items()}
        exposure = WINDOW_S * np.count_nonzero(take)
        return dict(
            weighted=total,
            unit_count=int(take.sum()),
            fast_per_unit_s=float(total["fast"] / exposure),
            slow_per_unit_s=float(total["slow"] / exposure),
            fast_then_slow_per_unit_s=float(total["fast_then_slow"] / exposure),
            slow_then_fast_per_unit_s=float(total["slow_then_fast"] / exposure),
            pre_rate_hz=float(total["spike"] / exposure),
            fast_followed_by_slow=float(total["visible_fast_then_slow"] / total["visible_fast"])
            if total["visible_fast"] else None,
            fast_then_slow_unit_fraction=float(np.mean(per_unit["fast_then_slow"][take] > 0)),
            sequence_density_by_unit=(per_unit["fast_then_slow"][take] / WINDOW_S).tolist(),
            shortest_bands_by_unit=(np.column_stack((per_unit["fast"][take], per_unit["slow"][take]))
                                     / WINDOW_S).tolist(),
        )

    ret = {name: {"all_units": summarize(area == i)} for i, name in enumerate(AREAS)}
    if inhibitory is not None:
        for i, name in enumerate(AREAS):
            ret[name].update(excitatory=summarize((area == i) & ~inhibitory),
                             inhibitory=summarize((area == i) & inhibitory))
    if recruitment is not None:
        rt, ru, rs = recruitment
        event_id = (trial * len(area) + unit) * stop_step + step
        recruitment_id = (rt * len(area) + ru) * stop_step + rs
        np.testing.assert_array_equal(np.isin(recruitment_id, event_id), True)
        gate = np.isin(event_id, recruitment_id)[1:]
        assert not np.any(inhibitory[ru])
        for i, name in enumerate(AREAS):
            take = (area[end_units] == i) & ~inhibitory[end_units]
            candidates = take & visible_fast
            completed = take[:-1] & fast_slow & full[:-1]
            numerator = float(end_weights[:-1][completed & gate[:-1]].sum())
            denominator = float(end_weights[:-1][completed].sum())
            n_fast = float(end_weights[candidates].sum())
            gated_fast = float(end_weights[candidates & gate].sum())
            ret[name]["aftercurrent_recruitment"] = dict(
                weighted_fast_with_full_follower_window=n_fast,
                weighted_recruited_fast_with_full_follower_window=gated_fast,
                weighted_complete_sequences=denominator,
                weighted_complete_sequences_with_recruitment=numerator,
                share_of_fully_observable_fast_recruiting=gated_fast / n_fast if n_fast else None,
                share_of_fully_observable_sequences_recruited=numerator / denominator if denominator else None,
                share_of_recruited_fast_followed_by_slow=numerator / gated_fast if gated_fast else None,
            )
    return ret


def recorded_sequences(names, sessions, rows, weights, area):
    step, trial, unit = [], [], []
    offset = 0
    for name in names:
        session = sessions[name]
        count = len(session["labels"])
        for t, row in enumerate(rows):
            onset = session["ev"][118][row]
            for u, events in enumerate(session["spikes"][row]):
                clock = (events - onset) * 30_000
                ticks = np.rint(clock).astype(np.int64)
                np.testing.assert_allclose(clock, ticks, rtol=0, atol=1e-4)
                pre = ticks[(ticks >= -7500) & (ticks < 0)]
                step.extend(pre)
                trial.extend([t] * len(pre))
                unit.extend([offset + u] * len(pre))
        offset += count
    return pre_sequence_profiles(step, trial, unit, weights, area, 1 / 30_000, 0)


def generated_sequences(raw, graph, p, weights, area, readout):
    tag = f"outer_graph{graph}_"
    step, trial, unit = (raw[tag + "spike_" + k] for k in ("step", "trial", "unit"))
    all_area = raw[tag + "network_area"]
    np.testing.assert_array_equal(all_area[readout], area)
    np.testing.assert_array_equal(raw[tag + "network_readout_indices"], readout)
    lookup = np.full(len(all_area), -1, dtype=np.int64)
    lookup[readout] = np.arange(len(area))
    unit = lookup[unit]
    clock = p["dt_s"]
    start, stop = np.rint((np.array([-WINDOW_S, 0]) - p["start_s"]) / clock).astype(int)
    pre = (step >= start) & (step < stop) & (unit >= 0)
    recruitment = None
    if tag + "sequenceburst_step" in raw.files:
        gs, gt, gu = (raw[tag + "sequenceburst_" + key] for key in ("step", "trial", "unit"))
        gu = lookup[gu]
        keep = (gs >= start) & (gs < stop) & (gu >= 0)
        recruitment = (gt[keep].astype(np.int64), gu[keep], gs[keep].astype(np.int64))
    return pre_sequence_profiles(step[pre], trial[pre], unit[pre], weights, area, clock, stop,
                                 raw[tag + "network_inhibitory"][readout], recruitment)


def coverage(profile):
    bands = [np.asarray(profile[a]["all_units"]["shortest_bands_by_unit"]) for a in AREAS]
    return np.array([[(v > 0).all(axis=1).mean(), (v >= .5 - 1e-12).all(axis=1).mean()] for v in bands])


def comparison(graphs):
    result = dict(graph_count=len(graphs), graph_ids=[(g["pair"], g["fold"], g["graph"]) for g in graphs])
    if not graphs:
        return result

    def values(branch, key, group):
        rows = [g["profiles"][branch] for g in graphs]
        return [[r[a][group][key] for a in AREAS] for r in rows]

    def defined_mean(rows):
        series = [x for x in rows if x is not None]
        return float(np.mean(series)) if series else None

    sequence = {branch: np.asarray(values(branch, SEQUENCE, "all_units")) for branch in BRANCHES}
    joint = {branch: np.stack([coverage(g["profiles"][branch]) for g in graphs]) for branch in BRANCHES}
    result.update(
        sequence_density_per_unit_s={branch: v.mean(axis=0).tolist() for branch, v in sequence.items()},
        sequence_mae_per_unit_s={branch: float(abs(sequence[branch] - sequence["recording"]).mean())
                                 for branch in MODELS},
        joint_coverage={branch: v.mean(axis=0).tolist() for branch, v in joint.items()},
        joint_coverage_mae={branch: abs(joint[branch] - joint["recording"]).mean(axis=(0, 1)).tolist()
                            for branch in MODELS},
        profiles={branch: {
            group: {key: [defined_mean(x) for x in zip(*values(branch, key, group), strict=True)]
                    for key in ("fast_per_unit_s", "slow_per_unit_s", SEQUENCE,
                                "slow_then_fast_per_unit_s", "fast_followed_by_slow",
                                "fast_then_slow_unit_fraction", "pre_rate_hz")}
            for group in (("all_units",) if branch == "recording"
                          else ("all_units", "excitatory", "inhibitory"))}
            for branch in BRANCHES},
        outer_collateral={branch: {key: float(np.mean([float(g["scores"][branch][key]) for g in graphs]))
                                   for key in COLLATERAL} for branch in MODELS},
    )
    mechanism = [g["profiles"][MODELS[2]] for g in graphs]
    if all("aftercurrent_recruitment" in row[AREAS[0]] for row in mechanism):
        result["candidate_aftercurrent_recruitment"] = {
            a: {k: defined_mean([row[a]["aftercurrent_recruitment"][k] for row in mechanism])
                for k in mechanism[0][a]["aftercurrent_recruitment"]} for a in AREAS}
    return result


def figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11.4, 7.1), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    all_ax, matched_ax, pair_ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    everyone, matched = (summary["comparisons"][k] for k in ("all", "matched_phasic"))

    def add_bars(ax, values, labels):
        width = .78 / len(labels)
        for i, k in enumerate(labels):
            ax.bar(np.arange(2) + width * (i - (len(labels) - 1) / 2),
                   values[k], width, color=COLORS[k], label=LABELS[k])
        ax.set_xticks(range(2), AREAS)

    count = everyone["graph_count"]
    all_density = everyone["sequence_density_per_unit_s"]
    add_bars(all_ax, all_density, BRANCHES)
    all_ax.set_title(f"All held-out networks ({count})")
    all_ax.set_ylabel("Sequences per unit per second")
    all_ax.set_ylim(0, max(max(map(max, all_density.values())) * 1.18, .01))
    match_n = matched["graph_count"]
    matched_ax.set_title(f"Fast gaps followed by a slow gap ({match_n}/{count} rate-matched)")
    matched_ax.set_ylabel("2–4 ms intervals followed by 5–10 ms (%)")
    if match_n:
        labels = ("recording", *MODELS[1:3])
        conditional = {
            k: 100 * np.asarray(matched["profiles"][k]["all_units"]["fast_followed_by_slow"], dtype=float)
            for k in labels
        }
        add_bars(matched_ax, conditional, labels)
        matched_ax.set_ylim(0, 100)
    else:
        matched_ax.text(.5, .5, "No networks within 1 Hz in all four E/I groups",
                        transform=matched_ax.transAxes, ha="center")
        matched_ax.set_xticks([])

    pairs = summary["by_pair"]
    positions = np.arange(2 * len(pairs))
    labels = [pair.split("/")[a].replace("_", " ") for a in range(2) for pair in pairs]
    models = ("recording", *MODELS[1:])
    for i, k in enumerate(models):
        values = [r["sequence_density_per_unit_s"][k][a] for a in range(2) for r in pairs.values()]
        pair_ax.plot(positions + .09 * (i - 1.5), values, "o", color=COLORS[k], ms=6)
    pair_ax.axvline(len(pairs) - .5, lw=1, color="#d4d9df")
    pair_ax.set(title="Across recording groups", ylabel="Sequences per unit per second", ylim=(0, None))
    pair_ax.set_xticks(positions, labels)
    for ax in (all_ax, matched_ax, pair_ax):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.23)
        ax.set_axisbelow(True)
    fig.suptitle("A 2–4 ms interval immediately followed by 5–10 ms\n"
                 "Same observed unit and trial, −250 to 0 ms", fontsize=14, weight="semibold")
    fig.legend(*all_ax.get_legend_handles_labels(), loc="outside lower center", ncol=5,
               frameon=False, fontsize=9)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def observed_vector(profile, key):
    return np.concatenate([profile[a]["all_units"][key] for a in AREAS], axis=0)


def digest_file(path, inputs, expected=None):
    path = str(Path(path).resolve())
    if path not in inputs:
        inputs[path] = sha(path)
    if expected is not None and inputs[path] != expected:
        raise ValueError(f"Input fingerprint differs from the locked run: {path}")
    return inputs[path]


def archive_links(fit):
    return list(zip(map(str, fit["archive_paths"]), map(str, fit["archive_sha256"]), strict=True))


def verify_graph_reference(archive, graph, example):
    """Validate that paired comparisons held wiring and stochastic inputs fixed."""
    tag = f"outer_graph{graph}_"
    keys = ("network_area", "network_inhibitory", "network_graph_seed", "network_channel_delays_s",
            "network_active_weights_exc_ns", "network_active_weights_inh_ns", "simulation_seed",
            "state_global_trace", "state_regional_trace", "private_noise_trace", "condition_gains")
    current = {key: archive[tag + key] for key in keys}
    if example is not None:
        for key in keys:
            np.testing.assert_array_equal(current[key], example[key], err_msg=f"Paired draw changed {key}")
    return current


def check_rates(profile, expected):
    v = np.array([[profile[a][group]["pre_rate_hz"] for group in ("excitatory", "inhibitory")] for a in AREAS])
    np.testing.assert_allclose(v, expected, rtol=0., atol=1e-10)
    return v


def verify_raw_scores(profile, recorded, row):
    seq = np.array([profile[a]["all_units"][SEQUENCE] for a in AREAS])
    target = np.array([recorded[a]["all_units"][SEQUENCE] for a in AREAS])
    joint = float(abs(coverage(profile) - coverage(recorded)).mean())
    expected = [float(row[k]) for k in ("pre_joint_mae", "pre_sequence_mae")]
    np.testing.assert_allclose([joint, abs(seq - target).mean()], expected, rtol=0., atol=1e-11)


def verify_per_unit(profile, sequence, bands):
    np.testing.assert_allclose(observed_vector(profile, "sequence_density_by_unit"), sequence, rtol=0, atol=1e-11)
    np.testing.assert_allclose(observed_vector(profile, "shortest_bands_by_unit"), bands, rtol=0, atol=1e-11)


def final_case(filename, fit_digest, prior_digests, scores, sessions, inputs):
    path = OUT / filename
    digest_file(path, inputs, fit_digest)
    prior_path = PREVIOUS / filename
    digest_file(prior_path, inputs, prior_digests[filename])
    with np.load(path, allow_pickle=False) as fit, np.load(prior_path, allow_pickle=False) as previous:
        if tuple(map(str, fit["variant_names"])) != MODELS:
            raise ValueError(f"Unexpected branch labels in {path}")
        links = archive_links(fit)
        prior_links = archive_links(previous)
        assert links[:2] == [prior_links[3], prior_links[2]]
        promoted = bool(fit["promotion_pass"])
        inner_pass, train_pass = (bool(fit[key]) for key in ("inner_sequenceburst_eligible", "train_sequenceburst_eligible"))
        assert promoted == (inner_pass and train_pass)
        assert fit["parent_phasicinterneuron_fit_path"].item() == str(prior_path)
        assert fit["parent_phasicinterneuron_fit_sha256"].item() == prior_digests[filename]
        assert links[3] == links[2 if promoted else 0]
        assert int(fit["selected_variant_index"]) == 3
        np.testing.assert_array_equal(fit["area"], previous["area"])
        np.testing.assert_array_equal(fit["readout_indices"], previous["readout_indices"])
        for key in ("test_rows", "test_graph_seeds", "real_conditions", "real_groups", "real_weights",
                    "sim_conditions", "sim_groups", "sim_weights"):
            np.testing.assert_array_equal(fit[key], previous[key], err_msg=f"Design changed {key}")

        pair, fold = str(fit["pair"]), int(fit["fold"])
        area, readout = fit["area"], fit["readout_indices"]
        names = pair.split("/")
        loaded = json.loads(previous["real_outer_fastburst_json"].item())
        for name in names:
            if name not in sessions:
                sessions[name] = load(name)
            assert sessions[name]["sha256"] == loaded["sources"][name]
            digest_file(ROOT / "data" / f"{name}.mat", inputs, sessions[name]["sha256"])
        p = json.loads(fit["parameters_json"].item())
        real_weights = balanced_weights(fit["real_conditions"], fit["real_groups"], fit["real_weights"])
        sim_weights = balanced_weights(fit["sim_conditions"], fit["sim_groups"], fit["sim_weights"])
        real = recorded_sequences(names, sessions, fit["test_rows"], real_weights, area)
        verify_per_unit(real, fit["real_outer_pre_sequence_density"], fit["real_outer_pre_sequence_band_density"])
        seq = fit["all_outer_pre_sequence_density"]
        bands = fit["all_outer_pre_sequence_band_density"]
        rates = fit["all_outer_observed_pre_rates_hz_by_type"]
        tolerance = fit["type_rate_tolerance_hz"]
        np.testing.assert_allclose(tolerance, 1.0, rtol=0, atol=1e-12)
        profiles, by_rate = {}, {}
        cache = {}
        fingerprint = [None, None]
        for i, (model, (raw_path, raw_digest)) in enumerate(zip(MODELS, links, strict=True)):
            digest_file(raw_path, inputs, raw_digest)
            if raw_path not in cache:
                with np.load(raw_path, allow_pickle=False) as archive:
                    cache[raw_path] = [generated_sequences(archive, g, p, sim_weights, area, readout) for g in range(2)]
                    for g in range(2):
                        fingerprint[g] = verify_graph_reference(archive, g, fingerprint[g])
            profiles[model] = cache[raw_path]
            by_rate[model] = np.stack([check_rates(profiles[model][g], rates[i, g]) for g in range(2)])
            for g in range(2):
                row = scores[pair, fold, model, g]
                assert (row["promotion_pass"] == "True") == promoted
                assert int(row["graph_seed"]) == int(fit["test_graph_seeds"][g])
                verify_raw_scores(profiles[model][g], real, row)
                verify_per_unit(profiles[model][g], seq[i, g], bands[i, g])

    return [dict(pair=pair, fold=fold, graph=g, promotion_pass=promoted,
                 inner_eligible=inner_pass, training_eligible=train_pass,
                 profiles=dict(recording=real, **{m: v[g] for m, v in profiles.items()}),
                 rate_hz_by_model={m: v[g].tolist() for m, v in by_rate.items()},
                 strict_match={m: bool(np.all(abs(by_rate[MODELS[2]][g] - by_rate[m][g]) <= tolerance + 1e-10))
                               for m in MODELS[:2]},
                 scores={model: scores[pair, fold, model, g] for model in MODELS}) for g in range(2)]


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    inputs = {}
    manifest_path, prior_path = OUT / "manifest.json", PREVIOUS / "manifest.json"
    score_csv, selection_csv = OUT / "outer_metrics.csv", OUT / "selection.csv"
    for path in (manifest_path, prior_path, score_csv, selection_csv):
        digest_file(path, inputs)
    manifest, prior = (json.loads(p.read_text()) for p in (manifest_path, prior_path))
    if manifest["status"] != "complete" or manifest["rows"]["fits"] != 16:
        raise ValueError("The completed 16-fold experiment is required")
    source = Path(__file__).resolve()
    sources = {str(path): digest_file(path, inputs) for path in (
        source, source.with_name("mechanistic_factorial_timing_report.py"),
        source.with_name("paired_area_followup.py"), source.with_name("mechanistic_lif_fit.py"),
    )}
    rows = csv_rows(score_csv)
    scores = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in rows}
    assert len(rows) == len(scores) == 16 * 2 * len(MODELS)
    selections = {(r["pair"], int(r["fold"])): r for r in csv_rows(selection_csv)}
    assert len(selections) == 16
    sessions, graphs = {}, []
    for filename, digest in sorted(manifest["output_fit_sha256"].items()):
        case = final_case(filename, digest, prior["output_fit_sha256"], scores, sessions, inputs)
        g = case[0]
        row = selections[g["pair"], g["fold"]]
        assert (row["promotion_pass"] == "True") == g["promotion_pass"]
        assert (row["inner_sequenceburst_eligible"] == "True") == g["inner_eligible"]
        assert (row["train_sequenceburst_eligible"] == "True") == g["training_eligible"]
        graphs.extend(case)
        print(f"Recounted {g['pair']}, fold {g['fold'] + 1}", flush=True)
    by_pair = {pair: comparison([g for g in graphs if g["pair"] == pair])
               for pair in sorted({g["pair"] for g in graphs})}
    comparisons = dict(all=comparison(graphs),
                       matched_phasic=comparison([g for g in graphs if g["strict_match"][MODELS[1]]]),
                       matched_inherited=comparison([g for g in graphs if g["strict_match"][MODELS[0]]]),
                       matched_both=comparison([g for g in graphs if all(g["strict_match"].values())]))
    summary = dict(
        status="complete", models=MODELS, areas=AREAS, comparisons=comparisons, by_pair=by_pair, graphs=graphs,
        promoted_cases=[[g["pair"], g["fold"]] for g in graphs if g["graph"] == 0 and g["promotion_pass"]],
        estimand=("Three consecutive threshold crossings of the same cell in one held-out trial, all in "
                  "PRE [−250,0) ms, with successive intervals in [2,4) ms and [5,10) ms. "
                  "Counts per observed unit per second use balanced stimulus and within-stimulus trial group weights. "
                  "Graphs and folds are weighted equally. Conditional fractions require an observable 10 ms "
                  "after the middle crossing. Recorded units have no confirmed E/I labels. Strict subsets retain "
                  "graphs with no more than 1 Hz difference in paired candidate/comparator simulated mean-rate "
                  "groups (CIP E, CIP I, V3A E, V3A I). Selection comes from the experiment's frozen training decision."),
    )
    DIAG.mkdir(parents=True, exist_ok=True)
    image, output = DIAG / "sequenceburst_timing.png", DIAG / "summary.json"
    figure(summary, image)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    validation = dict(status="PASS", fits=len(graphs) // 2, raw_paired_graphs=len(graphs),
                      independently_recounted_sequence_joint_and_typed_rates=len(graphs) * len(MODELS),
                      promoted_count=len(summary["promoted_cases"]))
    (DIAG / "manifest.json").write_text(json.dumps(dict(
        status="complete", source_sha256=sources, input_sha256=inputs,
        artifact_sha256={p.name: sha(p) for p in (image, output)}, validation=validation,
    ), indent=2) + "\n")
    print(json.dumps(dict(validation=validation, matched=summary["comparisons"]["matched_phasic"]["graph_count"],
                          sequence_mae=summary["comparisons"]["all"]["sequence_mae_per_unit_s"])), flush=True)


if __name__ == "__main__":
    main()
