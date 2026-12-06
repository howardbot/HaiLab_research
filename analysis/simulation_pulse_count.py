"""Within-trial pulse-count counterfactuals for the original prototype.

This changes stimulus schedules, not trial repetitions. No observed pulse-train
data are available. Comparing their output to the continuous-stimulus real PSTH
is descriptive and does not validate the counterfactual pulse responses.
"""
from dataclasses import asdict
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

from paired_area_followup import ROOT, PAIRS, load
from two_area_spiking import Parameters, SCHEDULES, prepare_pair, simulate, summarize, write_table


OUT = ROOT / "results" / "simulation_network" / "pulse_count_check"
MODEL_SEED = 20261109
CONDITION_SEED = 20261114
N_CONDITIONS = 24
COUNTS = [1, 2, 4, 8, 16]
BIN_S = .020
EDGES = -.5 + np.arange(76) * BIN_S
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
FULL_EDGES = -.5 + np.arange(101) * BIN_S
FULL_CENTERS = (FULL_EDGES[:-1] + FULL_EDGES[1:]) / 2
GROUPS = list(range(2201, 2209))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pulse_cases():
    cases = [dict(case="reference", family="continuous_reference", pulse_count=1,
                  pulse_width_s=1.017, total_on_s=1.017, pulses=[(0., 1.017)])]
    for family in ["fixed_40ms_width", "fixed_640ms_total_on"]:
        for count in COUNTS:
            width = .040 if family == "fixed_40ms_width" else .640 / count
            onsets = np.linspace(0., 1. - width, count) if count > 1 else np.array([0.])
            cases.append(dict(case=f"pulse_count_{family}_N{count}", family=family,
                              pulse_count=count, pulse_width_s=width, total_on_s=width * count,
                              pulses=[(float(onset), width) for onset in onsets]))
    return cases


def subset_original_model(pair_index, p):
    """Keep the original graph; selection randomness cannot alter cell types."""
    model = prepare_pair(pair_index, p, n_conditions=96)
    rng = np.random.default_rng(CONDITION_SEED + pair_index)
    chosen = np.sort(rng.choice(96, N_CONDITIONS, replace=False))
    take = np.isin(model["trial_condition"], chosen)
    for key in ["targets", "slow", "blocks", "trial_condition", "conditions"]:
        model[key] = model[key][take].copy()
    assert model["targets"].shape[0] == N_CONDITIONS * 8
    return model, chosen


def empirical_curve(session, selected_conditions):
    """Match 24 selected conditions, equal-weighted within eight export groups."""
    nunit = len(session["labels"])
    group = []
    for trial in session["trials"]:
        ids = np.atleast_1d(trial.EID)
        hit = ids[(ids >= 2200) & (ids < 2500)]
        assert len(hit) == 1
        group.append(int(hit[0]))
    group = np.asarray(group)
    conditions = np.array([np.all(session["cond"] == cond, axis=1) for cond in selected_conditions])
    chosen = np.any(conditions, axis=0) & np.isin(group, GROUPS)
    trial_counts = np.zeros((len(session["trials"]), len(CENTERS)))
    for ti in np.flatnonzero(chosen):
        onset = session["ev"][118][ti]
        assert onset + EDGES[0] >= session["ev"][111][ti] - 1e-9
        assert onset + EDGES[-1] <= session["ev"][112][ti] + 1e-9
        for spikes in session["spikes"][ti]:
            aligned = spikes - onset
            aligned = aligned[(aligned >= EDGES[0]) & (aligned < EDGES[-1])]
            trial_counts[ti] += np.histogram(aligned, EDGES)[0]
    cells = []
    for raw_group in GROUPS:
        for condition in conditions:
            take = (group == raw_group) & condition
            assert np.any(take)
            cells.append(trial_counts[take].mean(0))
    return (np.mean(cells, axis=0) / (nunit * BIN_S),
            dict(n_empirical_raw_trials=int(chosen.sum()),
                 n_empirical_condition_group_cells=len(cells),
                 n_empirical_conditions=len(selected_conditions)))


def simulated_curves(model, result, p):
    sample = result["sample_index"]
    ntrial = len(model["conditions"])
    bin_index = sample // int(round(BIN_S / p.dt_s))
    valid = (bin_index >= 0) & (bin_index < len(FULL_CENTERS))
    curves = []
    for area in [0, 1]:
        units = model["area"] == area
        take = valid & units[result["unit"]]
        counts = np.bincount(bin_index[take], minlength=len(FULL_CENTERS))
        curves.append(counts / (ntrial * int(units.sum()) * BIN_S))
    return curves


def rate_metrics(curve, prefix):
    masks = {"baseline_minus500_0ms": CENTERS < 0,
             "early_0_200ms": (CENTERS >= 0) & (CENTERS < .2),
             "stimulus_0_500ms": (CENTERS >= 0) & (CENTERS < .5),
             "full_0_1000ms": CENTERS >= 0,
             "sustained_500_1000ms": CENTERS >= .5}
    result = {prefix + name + "_hz": float(curve[take].mean()) for name, take in masks.items()}
    result[prefix + "peak_20ms_bin_0_1000ms_hz"] = float(curve[CENTERS >= 0].max())
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    simulator_path = ROOT / "analysis" / "two_area_spiking.py"
    simulator_hash = sha256(simulator_path)
    cases = pulse_cases()
    # Runtime-only schedule registration leaves the existing source unchanged.
    for case in cases:
        if case["case"] != "reference":
            assert case["case"] not in SCHEDULES
            SCHEDULES[case["case"]] = case["pulses"]
    rows, curve_rows, pulse_rows, selected_rows = [], [], [], []
    sources, network_hashes, graphs = {}, {}, []
    plot_data = []
    for case in cases:
        for pulse_index, (onset, width) in enumerate(case["pulses"]):
            pulse_rows.append(dict(case=case["case"], family=case["family"], pulse_count=case["pulse_count"],
                                   total_on_s=case["total_on_s"], pulse_index=pulse_index,
                                   onset_s=onset, duration_s=width))
    for pair_index, pair_names in enumerate(PAIRS):
        p = Parameters(seed=MODEL_SEED)
        model, chosen = subset_original_model(pair_index, p)
        pair = "/".join(pair_names)
        tag = "_".join(pair_names)
        original_network = ROOT / "results" / "simulation_network" / "prototype" / f"{tag}_seed{MODEL_SEED}_network.npz"
        with np.load(original_network) as saved:
            np.testing.assert_array_equal(model["weights"], saved["weights"])
            np.testing.assert_array_equal(model["inhibitory"], saved["inhibitory"])
            np.testing.assert_array_equal(model["area"], saved["area"])
        network_hashes[original_network.name] = sha256(original_network)
        graphs.append(dict(pair=pair, n_units=len(model["labels"]),
                           n_local_edges=int(np.count_nonzero(model["weights"][0])),
                           n_feedforward_edges=int(np.count_nonzero(model["weights"][1])),
                           n_feedback_edges=int(np.count_nonzero(model["weights"][2]))))
        unique_conditions = np.unique(model["conditions"], axis=0)
        for index, condition in zip(chosen, unique_conditions):
            selected_rows.append(dict(pair=pair, original_condition_index=int(index), slant=float(condition[0]),
                                      tilt=float(condition[1]), FixDistance=float(condition[2])))
        real_curves, real_metadata = [], []
        for name in pair_names:
            session = load(name)
            sources[name] = session["sha256"]
            curve, metadata = empirical_curve(session, unique_conditions)
            real_curves.append(curve)
            real_metadata.append(metadata)
        spike_seed = MODEL_SEED + 1000 * (pair_index + 1)
        reference_baseline, sixteen_result = None, None
        pair_curves = {}
        for case in cases:
            result = simulate(model, p, scenario="both", schedule=case["case"], seed=spike_seed)
            curves = simulated_curves(model, result, p)
            pair_curves[case["case"]] = curves
            before = result["sample_index"] < int(round((0. - p.start_s) / p.dt_s))
            baseline_events = np.column_stack([result["sample_index"][before], result["trial"][before], result["unit"][before]])
            if reference_baseline is None:
                reference_baseline = baseline_events.copy()
            else:
                np.testing.assert_array_equal(baseline_events, reference_baseline)
            if case["family"] == "fixed_40ms_width" and case["pulse_count"] == 16:
                sixteen_result = [result[key].copy() for key in ["sample_index", "trial", "unit"]]
            if case["family"] == "fixed_640ms_total_on" and case["pulse_count"] == 16:
                for key, previous in zip(["sample_index", "trial", "unit"], sixteen_result):
                    np.testing.assert_array_equal(result[key], previous)
            for area_index, summary in enumerate(summarize(model, result, p, "both", case["case"], MODEL_SEED)):
                curve, real = curves[area_index][:len(CENTERS)], real_curves[area_index]
                summary.update(case=case["case"], family=case["family"], pulse_count=case["pulse_count"],
                               pulse_width_s=case["pulse_width_s"], total_on_s=case["total_on_s"],
                               spike_seed=spike_seed, n_selected_conditions=N_CONDITIONS,
                               **real_metadata[area_index], **rate_metrics(curve, "sim_"), **rate_metrics(real, "real_"))
                for name, take in {"0_500ms": (CENTERS >= 0) & (CENTERS < .5),
                                   "0_1000ms": CENTERS >= 0,
                                   "minus500_1000ms": np.ones(len(CENTERS), bool)}.items():
                    summary[f"psth_rmse_{name}_hz"] = float(np.sqrt(np.mean((curve[take] - real[take]) ** 2)))
                rows.append(summary)
                for bin_index, time in enumerate(FULL_CENTERS):
                    curve_rows.append(dict(pair=pair, area=summary["area"], case=case["case"],
                                           family=case["family"], pulse_count=case["pulse_count"],
                                           time_center_s=float(time), simulated_hz=float(curves[area_index][bin_index]),
                                           continuous_stimulus_real_hz=float(real[bin_index]) if bin_index < len(CENTERS) else None))
            print(json.dumps({"pair": pair, "case": case["case"],
                              "rmse_0_1000ms_hz": [row["psth_rmse_0_1000ms_hz"] for row in rows[-2:]]}), flush=True)
        plot_data.append(dict(pair=pair, names=pair_names, real=real_curves, curves=pair_curves))
    write_table(OUT / "metrics.csv", rows)
    write_table(OUT / "psth_curves.csv", curve_rows)
    write_table(OUT / "pulse_schedules.csv", pulse_rows)
    write_table(OUT / "selected_conditions.csv", selected_rows)

    palette = plt.get_cmap("viridis")(np.linspace(.08, .9, len(COUNTS)))
    for family, title in [("fixed_40ms_width", "40 ms per pulse; total on-time increases"),
                           ("fixed_640ms_total_on", "640 ms total on-time; pulse width decreases")]:
        fig, axes = plt.subplots(4, 2, figsize=(13, 11), constrained_layout=True)
        for pair_index, item in enumerate(plot_data):
            for area_index, name in enumerate(item["names"]):
                ax = axes[pair_index, area_index]
                ax.plot(CENTERS, item["real"][area_index], color="black", lw=1.4, label="Real: continuous stimulus")
                ax.plot(FULL_CENTERS, item["curves"]["reference"][area_index], color="#b04e35", lw=1.3,
                        ls="--", label="Prototype: continuous reference")
                for count, color in zip(COUNTS, palette):
                    case = f"pulse_count_{family}_N{count}"
                    ax.plot(FULL_CENTERS, item["curves"][case][area_index], color=color, lw=.9, alpha=.9, label=f"{count} pulses")
                ax.axvline(0., color="gray", lw=.7)
                ax.axvline(1., color="gray", lw=.7, ls=":")
                ax.set(title=name, xlabel="Time from onset (s)", ylabel="Rate (Hz/unit)")
                ax.grid(alpha=.2)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4)
        fig.suptitle("Within one trial: " + title + "\n"
                     "Counterfactual pulse responses; matched graph, drives, 24 conditions × 8 blocks", fontsize=12)
        fig.savefig(OUT / (family + "_all_areas.png"), dpi=160)
        fig.savefig(OUT / (family + "_all_areas.pdf"))
        plt.close(fig)
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), constrained_layout=True)
    for pair_index, item in enumerate(plot_data):
        for area_index, name in enumerate(item["names"]):
            ax = axes[pair_index, area_index]
            rr = [row for row in rows if row["area"] == name]
            for family, color, label in [("fixed_40ms_width", "#416986", "40 ms width: increasing total on-time"),
                                          ("fixed_640ms_total_on", "#94701d", "640 ms total on-time")]:
                for window, linestyle in [("0_500ms", "--"), ("0_1000ms", "-")]:
                    take = [row for row in rr if row["family"] == family]
                    ax.plot([row["pulse_count"] for row in take], [row[f"psth_rmse_{window}_hz"] for row in take],
                            "o", ls=linestyle, color=color, ms=3, label=label + f" | {window}")
            reference = next(row for row in rr if row["case"] == "reference")
            ax.axhline(reference["psth_rmse_0_1000ms_hz"], color="#b04e35", lw=1, label="Continuous reference | 0–1000 ms")
            ax.set(title=name, xlabel="Within-trial pulses", ylabel="RMSE (Hz/unit)",
                   xscale="log", xticks=COUNTS)
            ax.set_xticklabels(COUNTS)
            ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.suptitle("More within-trial pulses do not guarantee a closer match to the observed continuous response\n"
                 "One fixed graph/seed; descriptive counterfactual comparison", fontsize=12)
    fig.savefig(OUT / "pulse_count_rmse.png", dpi=170)
    fig.savefig(OUT / "pulse_count_rmse.pdf")
    plt.close(fig)
    assert sha256(simulator_path) == simulator_hash
    assert len(rows) == len(PAIRS) * 2 * len(cases)
    assert all(row["n_trials"] == N_CONDITIONS * 8 for row in rows)
    manifest = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(), script_sha256=sha256(__file__),
        simulator_sha256=simulator_hash, prototype_network_sha256=network_hashes, source_sha256=sources,
        parameters=asdict(Parameters(seed=MODEL_SEED)), scenario="both", model_seed=MODEL_SEED,
        spike_seed_rule="model_seed+1000*one_based_pair_index", condition_selection_seed=CONDITION_SEED,
        n_selected_conditions=N_CONDITIONS, n_balanced_export_blocks=8, n_trials_per_case=N_CONDITIONS * 8,
        n_cases=len(cases), n_network_runs=len(cases) * len(PAIRS), metric_rows=len(rows),
        schedules=cases, n_psth_bins=len(CENTERS), bin_width_s=BIN_S,
        metric_window_s=[float(EDGES[0]), float(EDGES[-1])],
        full_simulated_plot_window_s=[float(FULL_EDGES[0]), float(FULL_EDGES[-1])],
        original_graphs=graphs,
        fixed_width_design="N=1,2,4,8,16 pulses of40ms; total on-time40,80,160,320,640ms; evenly spaced onset from0 to1-width except N1 at0",
        fixed_total_on_design="640ms divided among N=1,2,4,8,16 pulses; widths640,320,160,80,40ms; evenly spaced within0..1s",
        real_curve="Same24conditions × raw groups2201..2208; equal condition/group weights, duplicate rows averaged; 20ms bins without smoothing",
        comparison_status="Descriptive comparison to real continuous-stimulus PSTH; no observed repeated-pulse targets",
        graph_control="prepare_pair96 preserves original prototype graph; subset24conditions afterward using independent RNG; equality checked against saved original network",
        checks=dict(original_graph_and_types_match_saved_prototype=True,
                    identical_baseline_spike_events_across_cases=True,
                    both_N16_families_identical_spike_events=True, simulator_source_unchanged=True,
                    all_runs_192_trials=True),
        limitations=["Pulse responses are model counterfactuals; actual data used continuous approximately1.017s stimuli",
                     "Changing pulse count also changes gaps/frequency; fixed width changes total input energy while fixed total on-time changes pulse width",
                     "Response kernels sum linearly; adaptation/depression/facilitation are not explicitly fitted",
                     "One original graph and spike seed per pair; no uncertainty or monotonicity inference",
                     "Last pulse responses can start after the1.0s metric endpoint because of46/52ms response-kernel delays; full simulated traces extend to1.5s",
                     "Model anchors use all real trials; waveform comparisons are not held-out predictive validation",
                     "20ms bin maxima are noisy descriptive peaks, not validated response-onset estimates",
                     "All real export groups are mixed descriptively; stored group order is not a verified absolute clock"])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output_dir": str(OUT), "network_runs": len(cases) * len(PAIRS), "metric_rows": len(rows)}))


if __name__ == "__main__":
    main()
