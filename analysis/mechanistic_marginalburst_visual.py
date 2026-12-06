"""Recount and visualize rates, short intervals and ISI ordering from raw spikes."""

import json
from pathlib import Path

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_lif_fit import sha
from mechanistic_sequenceburst_visual import COLLATERAL, csv_rows, digest_file, verify_graph_reference
from paired_area_followup import ROOT, load


OUT = ROOT / "results/simulation_network/mechanistic_marginalburst"
PREVIOUS = ROOT / "results/simulation_network/mechanistic_sequenceburst"
DIAG = ROOT / "results/mechanistic_marginalburst_diagnostics"
AREAS = ("CIP", "V3A")
MODELS = ("previous_selected", "phasic", "sequence", "candidate", "selected")
BRANCHES = ("recording", *MODELS)
LABELS = dict(zip(BRANCHES, ("Recording", "Previous selected", "Phasic I", "Doublet-triggered E",
                            "Short aftercurrent", "Final selected"), strict=True))
COLORS = dict(zip(BRANCHES, ("#172c3c", "#9ca6ac", "#af684e", "#b5a051", "#3176ae", "#1d8065"),
                  strict=True))
DRIVER_MODELS = ("inherited_control", "phasicinterneuron_diagnostic", "sequenceburst_diagnostic",
                 "marginalburst_candidate", "effective_selected")
FAST, SLOW, ORDERED, SHUFFLED, RATE = ("density_2_4", "density_5_10", "density_fast_then_slow",
                                      "shuffled_fast_then_slow", "pre_rate_hz")
CONDITIONAL = "prob_slow_after_fast"
EXCESS = "ordered_minus_shuffled"
FAST_DETAIL = ("density_2_2_4", "density_2_4_3", "density_3_4")
REGIONAL_FEATURES = (FAST, SLOW, ORDERED, SHUFFLED, EXCESS, RATE, CONDITIONAL, *FAST_DETAIL)


def event_profile(spike_step, trial, unit, weights, area, dt, end_step, inhibitory=None, recruitment=None):
    """Count fully contained PRE intervals per neuron and weighted trial."""
    n_units = len(area)
    step, trial, unit = (np.asarray(v, dtype=np.int64) for v in (spike_step, trial, unit))
    order = np.lexsort((step, unit, trial))
    step, trial, unit = (v[order] for v in (step, trial, unit))
    cluster = n_units * trial + unit
    gaps = np.diff(step)
    same = cluster[1:] == cluster[:-1]
    edges = np.ceil(np.array([.002, .004, .005, .010]) / dt - 1e-10).astype(int)
    fast = same & (edges[0] <= gaps) & (gaps < edges[1])
    slow = same & (edges[2] <= gaps) & (gaps < edges[3])
    ordered = fast[:-1] & slow[1:]
    observable = step[1:] + edges[-1] <= end_step

    def count(take, width):
        u, t = unit[1:1+width], trial[1:1+width]
        return np.bincount(u[take], weights=weights[t[take]], minlength=n_units)

    per_unit = {FAST: count(fast, len(fast)), SLOW: count(slow, len(slow)),
                ORDERED: count(ordered, len(ordered)),
                RATE: np.bincount(unit, weights=weights[trial], minlength=n_units)}
    fast_edges = np.ceil(np.array([.002, .0024, .003, .004]) / dt - 1e-10).astype(int)
    for key, left, right in zip(FAST_DETAIL, fast_edges[:-1], fast_edges[1:], strict=True):
        per_unit[key] = count(fast & (left <= gaps) & (gaps < right), len(fast))
    np.testing.assert_allclose(sum(per_unit[key] for key in FAST_DETAIL), per_unit[FAST], rtol=0., atol=1e-11)
    # A random permutation of n gaps has n-1 adjacent slots. Two disjoint
    # classes with n_fast and n_slow gaps occupy a slot with probability
    # n_fast*n_slow / (n*(n-1)). Preserve every unit/trial's interval multiset.
    total, nf, ns = (np.bincount(cluster[1:][mask], minlength=n_units * len(weights))
                     for mask in (same, fast, slow))
    shuffled = np.divide(nf * ns, total, out=np.zeros_like(total, dtype=float), where=total > 0)
    per_unit[SHUFFLED] = weights @ shuffled.reshape(len(weights), n_units)
    per_unit[EXCESS] = per_unit[ORDERED] - per_unit[SHUFFLED]
    visible_fast = count(fast & observable, len(fast))
    visible_ordered = count(ordered & observable[:-1], len(ordered))
    density = {key: value * 4 for key, value in per_unit.items()}
    marginal = np.column_stack((density[FAST], density[SLOW]))
    both_present = (marginal > 0).all(axis=1)
    both_frequent = (marginal >= .5 - 1e-12).all(axis=1)

    def area_profile(take):
        conditional_count = visible_fast[take].sum()
        return {**{key: float(value[take].mean()) if take.any() else None
                   for key, value in density.items()},
                CONDITIONAL: float(visible_ordered[take].sum() / conditional_count) if conditional_count else None,
                "unit_count": int(take.sum()),
                "joint_coverage": [float(x[take].mean()) if take.any() else None
                                   for x in (both_present, both_frequent)]}

    profiles = {}
    for i, name in enumerate(AREAS):
        region = area == i
        profiles[name] = {"all_units": area_profile(region)}
        if inhibitory is not None:
            profiles[name].update(excitatory=area_profile(region & ~inhibitory),
                                  inhibitory=area_profile(region & inhibitory))
    if recruitment is not None:
        recruited_step, recruited_trial, recruited_unit = recruitment
        assert inhibitory is not None and not np.any(inhibitory[recruited_unit])
        stride = max(end_step - min(0, step.min(initial=0)), 1)
        event_id = cluster * stride + step
        gate_id = (recruited_trial.astype(np.int64) * n_units + recruited_unit) * stride + recruited_step
        assert np.isin(gate_id, event_id).all()
        gate = np.isin(event_id, gate_id)
        after_gate = gate[:-1] & fast
        for i, name in enumerate(AREAS):
            eligible = (area[unit] == i) & ~inhibitory[unit]
            gate_visible = gate & eligible & (step + edges[1] <= end_step)
            counts_total = weights[trial[:-1][fast & eligible[:-1]]].sum()
            counts_gated = weights[trial[:-1][after_gate & eligible[:-1]]].sum()
            count_gate_visible = weights[trial[gate_visible]].sum()
            counts_followed = weights[trial[:-1][after_gate & gate_visible[:-1]]].sum()
            profiles[name]["recruitment"] = dict(
                share_fast_isi_starting_with_gate=float(counts_gated / counts_total) if counts_total else None,
                share_eligible_gates_with_fast_follower=float(counts_followed / count_gate_visible)
                if count_gate_visible else None,
            )
    return dict(by_area=profiles, by_unit={key: value.tolist() for key, value in density.items()})


def recording_profile(pair, sessions, fit, weights):
    steps, trials, units = [], [], []
    offset = 0
    for name in pair.split("/"):
        session = sessions[name]
        for t, row in enumerate(fit["test_rows"]):
            onset = session["ev"][118][row]
            for u, times in enumerate(session["spikes"][row]):
                ticks = (times - onset) * 30_000
                integer = np.rint(ticks).astype(np.int64)
                np.testing.assert_allclose(ticks, integer, rtol=0, atol=1e-4)
                integer = integer[(integer >= -7500) & (integer < 0)]
                steps.append(integer)
                trials.append(np.full(len(integer), t, dtype=int))
                units.append(np.full(len(integer), offset + u, dtype=int))
        offset += len(session["labels"])
    return event_profile(np.concatenate(steps), np.concatenate(trials), np.concatenate(units),
                         weights, fit["area"], 1 / 30_000, 0)


def simulated_profile(raw, graph, p, weights, area, readout):
    prefix = f"outer_graph{graph}_"
    step, trial, unit = [raw[prefix + f"spike_{key}"] for key in ("step", "trial", "unit")]
    network_area = raw[prefix + "network_area"]
    np.testing.assert_array_equal(readout, raw[prefix + "network_readout_indices"])
    np.testing.assert_array_equal(network_area[readout], area)
    lookup = np.full(len(network_area), -1, dtype=int)
    lookup[readout] = np.arange(len(readout))
    observed_unit = lookup[unit]
    dt = p["dt_s"]
    start, stop = np.rint((np.array([-.25, 0.]) - p["start_s"]) / dt).astype(int)
    np.testing.assert_allclose(p["start_s"] + np.array([start, stop]) * dt, [-.25, 0.], atol=1e-12, rtol=0.)
    keep = (step >= start) & (step < stop) & (observed_unit >= 0)
    recruitment = None
    if prefix + "marginalburst_step" in raw.files:
        gs, gt, gu = [raw[prefix + f"marginalburst_{key}"] for key in ("step", "trial", "unit")]
        gu = lookup[gu]
        contains = (gs >= start) & (gs < stop) & (gu >= 0)
        recruitment = (gs[contains], gt[contains], gu[contains])
    return event_profile(step[keep], trial[keep], observed_unit[keep], weights, area, dt, stop,
                         raw[prefix + "network_inhibitory"][readout], recruitment)


def metric(profile, key, subtype="all_units"):
    return np.array([profile["by_area"][a][subtype][key] for a in AREAS], dtype=float)


def e_i_rates(profile):
    return np.column_stack([metric(profile, RATE, k) for k in ("excitatory", "inhibitory")])


def mean_defined(rows):
    values = np.asarray(rows, dtype=float)
    defined = np.isfinite(values)
    mean = np.divide(np.where(defined, values, 0.).sum(axis=0), defined.sum(axis=0),
                     out=np.full(values.shape[1:], np.nan), where=defined.any(axis=0))
    return np.where(np.isfinite(mean), mean, None).tolist()


def comparison(graphs):
    result = dict(graph_count=len(graphs), graph_ids=[(g["pair"], g["fold"], g["graph"]) for g in graphs])
    if not graphs:
        return result
    result["area_means"] = {
        model: {group: {key: mean_defined([metric(g["profiles"][model], key, group) for g in graphs])
                        for key in (*REGIONAL_FEATURES, "joint_coverage")}
                for group in (("all_units",) if model == "recording" else ("all_units", "excitatory", "inhibitory"))}
        for model in BRANCHES}
    result["mae"] = {
        model: {key: float(np.stack([abs(metric(g["profiles"][model], key) - metric(g["profiles"]["recording"], key))
                                     for g in graphs]).mean())
                for key in (FAST, SLOW, ORDERED, SHUFFLED, EXCESS, "joint_coverage", *FAST_DETAIL)}
        for model in MODELS}
    result["joint_coverage_mae_by_threshold"] = {
        model: np.stack([abs(metric(g["profiles"][model], "joint_coverage") -
                             metric(g["profiles"]["recording"], "joint_coverage")) for g in graphs]).mean((0, 1)).tolist()
        for model in MODELS}
    result["outer_collateral"] = {
        model: {key: float(np.mean([float(g["scores"][model][key]) for g in graphs])) for key in COLLATERAL}
        for model in MODELS}
    gated = [g["profiles"]["candidate"]["by_area"] for g in graphs]
    if all("recruitment" in p[AREAS[0]] for p in gated):
        result["candidate_recruitment"] = {
            key: mean_defined([[p[area]["recruitment"][key] for area in AREAS] for p in gated])
            for key in gated[0][AREAS[0]]["recruitment"]}
    return result


def figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.2, 7.3), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    dense, excess, pairs = (fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :]))
    all_graphs, matched = (summary["comparisons"][key] for key in ("all", "matched_phasic"))

    def bars(ax, result, key, models):
        width = .82 / len(models)
        for idx, model in enumerate(models):
            position = np.arange(2) + width * (idx - (len(models) - 1) / 2)
            values = result["area_means"][model]["all_units"][key]
            ax.bar(position, values, width, color=COLORS[model], label=LABELS[model])
        ax.set_xticks(range(2), AREAS)

    bars(dense, all_graphs, FAST, BRANCHES)
    dense.set(title="Frequency of 2–4 ms intervals", ylabel="Intervals per unit per second", ylim=(0, None))
    match = matched["graph_count"]
    if match:
        order_models = ("recording", "phasic", "sequence", "candidate")
        bars(excess, matched, EXCESS, order_models)
        excess.axhline(0., color="#6e7782", lw=.8)
    else:
        excess.text(.5, .5, "No E/I rate-matched network draws", ha="center", transform=excess.transAxes)
    excess.set_title(f"Fast then slow, excess over shuffle ({match}/{all_graphs['graph_count']} rate-matched)")
    excess.set_ylabel("Excess sequences per unit per second")

    recorded_pairs = summary["by_pair"]
    positions = np.arange(2 * len(recorded_pairs))
    labels = [pair.split("/")[i].replace("_", " ") for i in range(2) for pair in recorded_pairs]
    models = ("recording", "phasic", "candidate", "selected")
    for idx, model in enumerate(models):
        values = [p["area_means"][model]["all_units"][FAST][a] for a in range(2) for p in recorded_pairs.values()]
        pairs.plot(positions + .09 * (idx - 1.5), values, "o", color=COLORS[model], ms=7)
    pairs.axvline(len(recorded_pairs) - .5, lw=.75, color="#cbd5dc")
    pairs.set(title="2–4 ms intervals across recording groups", ylabel="Intervals per unit per second", ylim=(0, None))
    pairs.set_xticks(positions, labels)
    for ax in (dense, excess, pairs):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
    fig.suptitle("Short intervals in observed CIP and V3A units\nSame-unit events during −250 to 0 ms", fontsize=15,
                 weight="semibold")
    fig.legend(*dense.get_legend_handles_labels(), loc="outside lower center", ncol=6, frameon=False, fontsize=9)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def archive_links(fit):
    return list(zip(map(str, fit["archive_paths"]), map(str, fit["archive_sha256"]), strict=True))


def verify_arrays(profile, fit, scope, branch=None, graph=None):
    """Observe all per-unit counts before comparing fitted area summaries."""
    idx = () if branch is None else (branch, graph)
    for key, value in (
        ("pre_sequence_density", profile["by_unit"][ORDERED]),
        ("pre_sequence_band_density", np.column_stack([profile["by_unit"][m] for m in (FAST, SLOW)])),
        ("pre_sequence_shuffle_density", profile["by_unit"][SHUFFLED]),
        ("pre_sequence_order_excess_density", profile["by_unit"][EXCESS]),
        ("pre_sequence_area_density", metric(profile, ORDERED)),
        ("pre_sequence_area_band_density", np.column_stack([metric(profile, m) for m in (FAST, SLOW)])),
        ("pre_sequence_shuffle_area_density", metric(profile, SHUFFLED)),
        ("pre_sequence_order_excess_area_density", metric(profile, EXCESS)),
    ):
        np.testing.assert_allclose(value, fit[scope + key][idx], rtol=0, atol=1e-10, err_msg=key)


def verify_scores(profile, recorded, row):
    for name, key in (("pre_fast_density_mae", FAST), ("pre_slow_density_mae", SLOW),
                      ("pre_sequence_mae", ORDERED), ("pre_sequence_order_excess_mae", EXCESS),
                      ("pre_joint_mae", "joint_coverage")):
        score = abs(metric(profile, key) - metric(recorded, key)).mean()
        np.testing.assert_allclose(score, float(row[name]), rtol=0, atol=1e-10, err_msg=name)


def run_case(filename, digest, prior_digests, scores, sessions, inputs):
    path, previous_path = OUT / filename, PREVIOUS / filename
    digest_file(path, inputs, digest)
    digest_file(previous_path, inputs, prior_digests[filename])
    with np.load(path, allow_pickle=False) as fit, np.load(previous_path, allow_pickle=False) as previous:
        assert tuple(map(str, fit["variant_names"])) == DRIVER_MODELS
        selected = bool(fit["promotion_pass"])
        eligibility = [bool(fit[f"{stage}_marginalburst_eligible"]) for stage in ("inner", "train")]
        assert selected == all(eligibility)
        archives, previous_archives = archive_links(fit), archive_links(previous)
        assert archives[:3] == [previous_archives[i] for i in (3, 1, 2)]
        assert archives[-1] == archives[3 if selected else 0]
        assert int(fit["selected_variant_index"]) == 4
        for key in ("area", "readout_indices", "test_rows", "test_graph_seeds", "parameters_json",
                    "real_conditions", "real_groups", "real_weights", "sim_conditions", "sim_groups", "sim_weights"):
            np.testing.assert_array_equal(fit[key], previous[key], err_msg=key)
        pair, fold = str(fit["pair"]), int(fit["fold"])
        real_weights = balanced_weights(fit["real_conditions"], fit["real_groups"], fit["real_weights"])
        sim_weights = balanced_weights(fit["sim_conditions"], fit["sim_groups"], fit["sim_weights"])
        data_hashes = json.loads(str(previous["mat_sources_json"]))
        for name in pair.split("/"):
            if name not in sessions:
                sessions[name] = load(name)
            assert sessions[name]["sha256"] == data_hashes[name]
            digest_file(ROOT / "data" / f"{name}.mat", inputs, data_hashes[name])
        record = recording_profile(pair, sessions, fit, real_weights)
        verify_arrays(record, fit, "real_outer_")
        params = json.loads(str(fit["parameters_json"]))
        area, readout = fit["area"], fit["readout_indices"]
        expected_rate = fit["all_outer_observed_pre_rates_hz_by_type"]
        ns = expected_rate.shape[1]
        np.testing.assert_allclose(fit["type_rate_tolerance_hz"], 1., atol=1e-12, rtol=0)
        by_path = {}
        profiles, rate_arrays = {}, {}
        graph_reference = [None] * ns
        for branch, (model, (archive_path, digest)) in enumerate(zip(MODELS, archives, strict=True)):
            digest_file(archive_path, inputs, digest)
            if archive_path not in by_path:
                with np.load(archive_path, allow_pickle=False) as archive:
                    cache = []
                    for graph in range(ns):
                        graph_reference[graph] = verify_graph_reference(archive, graph, graph_reference[graph])
                        cache.append(simulated_profile(archive, graph, params, sim_weights, area, readout))
                    by_path[archive_path] = cache
            profiles[model] = by_path[archive_path]
            rate_arrays[model] = [e_i_rates(profile) for profile in profiles[model]]
            np.testing.assert_allclose(rate_arrays[model], expected_rate[branch], rtol=0, atol=1e-10)
            for graph, profile in enumerate(profiles[model]):
                row = scores[pair, fold, DRIVER_MODELS[branch], graph]
                assert (row["promotion_pass"] == "True") == selected
                assert int(row["graph_seed"]) == int(fit["test_graph_seeds"][graph])
                verify_arrays(profile, fit, "all_outer_", branch, graph)
                verify_scores(profile, record, row)
    return [dict(pair=pair, fold=fold, graph=graph, promotion_pass=selected, training_eligibility=eligibility,
                 profiles=dict(recording=record, **{key: rows[graph] for key, rows in profiles.items()}),
                 type_rate_hz={model: rows[graph].tolist() for model, rows in rate_arrays.items()},
                 strict_match={model: bool(np.max(abs(rate_arrays["candidate"][graph] - rate_arrays[model][graph]))
                                          <= 1. + 1e-10) for model in MODELS[:3]},
                 scores={model: scores[pair, fold, label, graph] for model, label in zip(MODELS, DRIVER_MODELS)})
            for graph in range(ns)]


def main():
    inputs = {}
    manifest_path, previous_path = OUT / "manifest.json", PREVIOUS / "manifest.json"
    score_path, selection_path = OUT / "outer_metrics.csv", OUT / "selection.csv"
    for path in (manifest_path, previous_path, score_path, selection_path):
        digest_file(path, inputs)
    manifest, previous = (json.loads(p.read_text()) for p in (manifest_path, previous_path))
    assert manifest["status"] == "complete" and manifest["rows"]["fits"] == 16
    scores = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in csv_rows(score_path)}
    selections = {(r["pair"], int(r["fold"])): r for r in csv_rows(selection_path)}
    assert len(scores) == 160 and len(selections) == 16
    sessions, graphs = {}, []
    for filename, digest in sorted(manifest["output_fit_sha256"].items()):
        case = run_case(filename, digest, previous["output_fit_sha256"], scores, sessions, inputs)
        first = case[0]
        pair, fold = first["pair"], first["fold"]
        assert (selections[pair, fold]["promotion_pass"] == "True") == first["promotion_pass"]
        for stage, eligible in zip(("inner", "train"), first["training_eligibility"], strict=True):
            assert (selections[pair, fold][f"{stage}_marginalburst_eligible"] == "True") == eligible
        graphs.extend(case)
        print(f"Verified original spike events for {pair}, fold {fold + 1}", flush=True)
    summary = dict(status="complete", areas=AREAS, models=MODELS,
                   comparisons=dict(all=comparison(graphs),
                                    matched_phasic=comparison([g for g in graphs if g["strict_match"]["phasic"]]),
                                    matched_previous=comparison([g for g in graphs if g["strict_match"]["previous_selected"]]),
                                    matched_both=comparison([g for g in graphs if g["strict_match"]["phasic"]
                                                             and g["strict_match"]["previous_selected"]])),
                   by_pair={pair: comparison([g for g in graphs if g["pair"] == pair])
                            for pair in sorted({g["pair"] for g in graphs})},
                   promoted_cases=[[g["pair"], g["fold"]] for g in graphs if not g["graph"] and g["promotion_pass"]],
                   graphs=graphs,
                   estimand=("PRE native-clock [2,4) and [5,10) ms intervals, all events of each interval or triple in "
                             "[-250,0) ms of the same observed cell/trial. Mean counts/unit/s preserve balanced weights. "
                             "The probability following a fast interval requires the full next 10 ms to fall in PRE. "
                             "Shuffled sequence expectation permutes only the order of a cell/trial's observed gaps. "
                             "Graphs and folds are weighted equally. Real E/I labels are unavailable. Strict match "
                             "subsets compare only graph draws with at most one Hz difference in all four typed rates."))
    source = Path(__file__).resolve()
    sources = {str(path): digest_file(path, inputs) for path in (source, *[source.with_name(name) for name in
               ("mechanistic_sequenceburst_visual.py", "mechanistic_factorial_timing_report.py",
                "mechanistic_lif_fit.py", "paired_area_followup.py")])}
    DIAG.mkdir(parents=True, exist_ok=True)
    image, output = DIAG / "marginalburst_timing.png", DIAG / "summary.json"
    figure(summary, image)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    validation = dict(status="PASS", fits=len(graphs) // 2, raw_paired_graphs=len(graphs),
                      independently_recounted_profiles=len(graphs) * len(MODELS),
                      promoted_count=len(summary["promoted_cases"]))
    (DIAG / "manifest.json").write_text(json.dumps(dict(status="complete", source_sha256=sources, input_sha256=inputs,
        artifact_sha256={p.name: sha(p) for p in (image, output)}, validation=validation), indent=2) + "\n")
    print(json.dumps(dict(validation=validation, matched=summary["comparisons"]["matched_phasic"]["graph_count"],
                          mae=summary["comparisons"]["all"]["mae"])), flush=True)


if __name__ == "__main__":
    main()
