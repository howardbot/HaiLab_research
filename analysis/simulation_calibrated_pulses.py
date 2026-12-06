"""Within-trial pulse hypotheses from saved training-only temporal fits.

No fit is performed here. Fold-0 training parameters are frozen, and selected
real test groups supply a descriptive continuous-stimulus comparator only.
Pulse responses use linear step superposition, which has not been validated by
the observed continuous-stimulus experiment.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import marshal
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hailab-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paired_area_followup import PAIRS, ROOT, load
from two_area_spiking import Parameters, SCHEDULES, prepare_pair, simulate, write_table
from simulation_real_comparison import empirical_arrays, weighted_curve, set_design


FIT_DEFAULT = ROOT / "results" / "simulation_network" / "real_comparison"
OUT_DEFAULT = ROOT / "results" / "simulation_network" / "calibrated_pulses"
COUNTS = [1, 2, 4, 8, 16]
CONDITION_SEED = 20261114
BIN_S = .020
EDGES = -.5 + np.arange(101) * BIN_S
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2
REAL_CENTERS = CENTERS[:75]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cases():
    result = [dict(case="reference", family="continuous_reference", pulse_count=1,
                   pulse_width_s=1.017, total_on_s=1.017, pulses=[(0., 1.017)])]
    for family in ["fixed_40ms_width", "fixed_640ms_total_on"]:
        for n in COUNTS:
            width = .040 if family == "fixed_40ms_width" else .640 / n
            onsets = np.linspace(0., 1. - width, n) if n > 1 else np.array([0.])
            result.append(dict(case=f"calibrated_{family}_N{n}", family=family, pulse_count=n,
                               pulse_width_s=width, total_on_s=width * n,
                               pulses=[(float(onset), width) for onset in onsets]))
    return result


def saved_step_response(eta, fitted_times):
    """Unvalidated linear superposition of saved visual step responses.

    Timing is already encoded in ETA. The generic literature latency argument
    is not added a second time. The same step is subtracted at each offset.
    """
    def response(times, pulses, generic_latency):
        out = np.zeros((len(times), eta.shape[0]))
        for onset, duration in pulses:
            for unit in range(eta.shape[0]):
                step = np.interp(times - onset, fitted_times, eta[unit], left=0., right=eta[unit, -1])
                off = np.interp(times - onset - duration, fitted_times, eta[unit], left=0., right=eta[unit, -1])
                step[times < onset] = 0.
                off[times < onset + duration] = 0.
                out[:, unit] += step - off
        assert out.shape[1] == len(generic_latency)
        return out
    return response


def simulation_curves(model, result, p):
    bins = result["sample_index"] // int(round(BIN_S / p.dt_s))
    valid = (bins >= 0) & (bins < len(CENTERS))
    curves = []
    for area in [0, 1]:
        iu = model["area"] == area
        take = valid & iu[result["unit"]]
        count = np.bincount(bins[take], minlength=len(CENTERS))
        curves.append(count / (len(model["conditions"]) * int(iu.sum()) * BIN_S))
    return curves


def describe_curve(curve, prefix):
    times = REAL_CENTERS
    values = {"baseline_minus500_0ms": times < 0,
              "early_0_200ms": (times >= 0) & (times < .2),
              "stimulus_0_500ms": (times >= 0) & (times < .5),
              "sustained_500_1000ms": times >= .5,
              "full_0_1000ms": times >= 0}
    row = {prefix + name + "_hz": float(curve[take].mean()) for name, take in values.items()}
    row[prefix + "peak_20ms_bin_0_1000ms_hz"] = float(curve[times >= 0].max())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", type=Path, default=FIT_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--conditions", type=int, default=24, choices=range(1, 97))
    parser.add_argument("--fit-label", default=None,
                        help="Display/version label; defaults to v2 for the original real_comparison directory")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    fit_manifest_path = args.fit_dir / "manifest.json"
    fit_manifest = json.loads(fit_manifest_path.read_text())
    fit_label = args.fit_label or ("v2 temporal calibration (10 ms)" if args.fit_dir.resolve() == FIT_DEFAULT.resolve()
                                   else "saved temporal calibration: " + args.fit_dir.name)
    p = Parameters(**fit_manifest["parameters"])
    fitted_end = p.end_s
    p.end_s = 1.5  # Show counterfactual tails; fit/scoring data still end at1s.
    if not np.isclose(p.start_s, -.5) or not np.isclose(p.dt_s, .001):
        raise ValueError("This 20ms display assumes saved fits starting at-.5s with1ms simulation bins")
    dependencies = [ROOT / "analysis" / name for name in
                    ["two_area_spiking.py", "simulation_real_comparison.py", "paired_area_followup.py"]]
    initial_hashes = {path.name: sha256(path) for path in dependencies}
    executable_hashes = {name: hashlib.sha256(marshal.dumps(function.__code__)).hexdigest()
                         for name, function in [("simulate", simulate), ("prepare_pair", prepare_pair),
                                                ("set_design", set_design), ("empirical_arrays", empirical_arrays)]}
    all_cases = cases()
    for case in all_cases:
        if case["case"] != "reference":
            SCHEDULES[case["case"]] = case["pulses"]
    rows, curve_rows, selected_rows, fit_records = [], [], [], []
    source_hashes, fit_hashes = {}, {}
    plot_data = []
    for pair_index, pair_names in enumerate(PAIRS):
        pair = "/".join(pair_names)
        fit_path = args.fit_dir / ("_".join(pair_names) + "_fold0_fit.npz")
        fit_hashes[fit_path.name] = sha256(fit_path)
        with np.load(fit_path) as saved:
            fitted = {key: saved[key].copy() for key in ["baseline", "gain", "offsets", "eta"]}
            fitted_times = saved["times_s"].copy()
            train_rows, test_rows = saved["train_rows"].copy(), saved["test_rows"].copy()
            test_groups = saved["test_groups"].copy()
        assert np.array_equal(test_groups, [0, 4]), "Expected fold0 held-out groups0/4"
        assert not np.intersect1d(train_rows, test_rows).size
        assert fitted["eta"].shape[1] == len(fitted_times)
        network = prepare_pair(pair_index, p, n_conditions=96)
        rng = np.random.default_rng(CONDITION_SEED + pair_index)
        chosen = np.sort(rng.choice(96, args.conditions, replace=False))
        condition_ids = np.tile(chosen, len(test_groups))
        groups = np.repeat(test_groups, len(chosen))
        model = set_design(network, fitted, condition_ids, groups, p, calibrated=True)
        assert len(model["conditions"]) == args.conditions * len(test_groups)
        provider = saved_step_response(fitted["eta"], fitted_times)
        # The fitted drive must have no effect before a newly scheduled onset.
        probe_times = np.array([-.5, -.001, 0., .001])
        np.testing.assert_array_equal(provider(probe_times, [(0., 1.017)], model["stimulus_latency_s"])[:2],
                                      np.zeros((2, len(model["labels"]))))
        sessions = [load(name) for name in pair_names]
        source_hashes.update({s["name"]: s["sha256"] for s in sessions})
        counts, _, cond, raw_group, weights = empirical_arrays(sessions)
        use = np.isin(np.arange(len(cond)), test_rows) & np.isin(cond, chosen)
        assert np.array_equal(np.unique(raw_group[use]), test_groups)
        assert not np.intersect1d(np.flatnonzero(use), train_rows).size
        real_unit_curve = weighted_curve(counts, use, weights).reshape(len(model["labels"]), 75, 2).mean(2)
        real_curves = [real_unit_curve[model["area"] == area].mean(0) for area in [0, 1]]
        known_conditions = np.unique(sessions[0]["cond"], axis=0)
        for index in chosen:
            slant, tilt, distance = known_conditions[index]
            selected_rows.append(dict(pair=pair, original_condition_index=int(index), slant=float(slant),
                                      tilt=float(tilt), FixDistance=float(distance)))
        fit_records.append(dict(pair=pair, fit_file=str(fit_path.resolve()), fit_sha256=fit_hashes[fit_path.name],
                                n_fit_training_rows=len(train_rows), n_fit_test_rows=len(test_rows),
                                n_selected_real_test_rows=int(use.sum()), n_simulated_trials=len(condition_ids),
                                test_groups=test_groups.tolist(), selected_condition_ids=chosen.tolist()))
        seed = p.seed + 10000 * pair_index + 5000  # Fold0 first held-out realization rule.
        baselines, sixteen, pair_curves = None, None, {}
        for case in all_cases:
            result = simulate(model, p, scenario="both", schedule=case["case"], seed=seed,
                              response_envelope=provider)
            curves = simulation_curves(model, result, p)
            pair_curves[case["case"]] = curves
            before = result["sample_index"] < int(round(-p.start_s / p.dt_s))
            events = np.column_stack([result[key][before] for key in ["sample_index", "trial", "unit"]])
            if baselines is None:
                baselines = events.copy()
            else:
                np.testing.assert_array_equal(events, baselines)
            if case["family"] == "fixed_40ms_width" and case["pulse_count"] == 16:
                sixteen = [result[key].copy() for key in ["sample_index", "trial", "unit"]]
            if case["family"] == "fixed_640ms_total_on" and case["pulse_count"] == 16:
                for key, expected in zip(["sample_index", "trial", "unit"], sixteen):
                    np.testing.assert_array_equal(result[key], expected)
            for area_index, name in enumerate(pair_names):
                real, curve = real_curves[area_index], curves[area_index][:75]
                row = dict(pair=pair, area=name, fit_fold=0, case=case["case"], family=case["family"],
                           stimulus_status="observed_continuous_reference" if case["case"] == "reference"
                                           else "unobserved_pulse_counterfactual",
                           pulse_count=case["pulse_count"], pulse_width_s=case["pulse_width_s"],
                           total_on_s=case["total_on_s"], model_seed=p.seed, spike_seed=seed,
                           n_units=int(np.sum(model["area"] == area_index)), n_conditions=args.conditions,
                           n_simulated_trials=len(condition_ids), n_real_test_rows=int(use.sum()),
                           hazard_cap_fraction=result["hazard_cap_fraction"],
                           **describe_curve(real, "real_"), **describe_curve(curve, "sim_"))
                for window, take in {"0_500ms": (REAL_CENTERS >= 0) & (REAL_CENTERS < .5),
                                     "0_1000ms": REAL_CENTERS >= 0}.items():
                    row["psth_rmse_to_real_continuous_" + window + "_hz"] = float(np.sqrt(np.mean((curve[take] - real[take]) ** 2)))
                rows.append(row)
                for bin_index, time in enumerate(CENTERS):
                    curve_rows.append(dict(pair=pair, area=name, case=case["case"], family=case["family"],
                                           pulse_count=case["pulse_count"], time_center_s=float(time),
                                           calibrated_simulation_hz=float(curves[area_index][bin_index]),
                                           real_continuous_test_hz=float(real[bin_index]) if bin_index < 75 else None))
            print(json.dumps({"pair": pair, "case": case["case"],
                              "RMSE_to_continuous_0_1000ms": [row["psth_rmse_to_real_continuous_0_1000ms_hz"] for row in rows[-2:]]}), flush=True)
        plot_data.append(dict(pair=pair, names=pair_names, real=real_curves, curves=pair_curves))
    write_table(args.output_dir / "summary.csv", rows)
    write_table(args.output_dir / "response_curves.csv", curve_rows)
    write_table(args.output_dir / "selected_conditions.csv", selected_rows)
    pulse_rows = [dict(case=case["case"], family=case["family"], pulse_count=case["pulse_count"],
                       total_on_s=case["total_on_s"], pulse_index=index, onset_s=onset, duration_s=duration)
                  for case in all_cases for index, (onset, duration) in enumerate(case["pulses"])]
    write_table(args.output_dir / "pulse_schedules.csv", pulse_rows)
    colors = plt.get_cmap("viridis")(np.linspace(.08, .9, len(COUNTS)))
    for family, subtitle in [("fixed_40ms_width", "40 ms per pulse; total on-time changes"),
                             ("fixed_640ms_total_on", "640 ms total on-time split among pulses")]:
        fig, axes = plt.subplots(4, 2, figsize=(13, 11), constrained_layout=True)
        for pair_index, item in enumerate(plot_data):
            for area_index, name in enumerate(item["names"]):
                ax = axes[pair_index, area_index]
                ax.plot(REAL_CENTERS, item["real"][area_index], color="black", lw=1.5, label="Real test: continuous stimulus")
                ax.plot(CENTERS, item["curves"]["reference"][area_index], color="#b04e35", ls="--", lw=1.3,
                        label="Frozen training fit: continuous reference")
                for count, color in zip(COUNTS, colors):
                    ax.plot(CENTERS, item["curves"][f"calibrated_{family}_N{count}"][area_index], color=color,
                            lw=.9, label=f"{count} pulse" + ("s" if count > 1 else ""))
                ax.axvline(0., color="gray", lw=.7)
                ax.axvline(1., color="gray", lw=.7, ls=":")
                ax.set(title=name, xlabel="Time from onset (s)", ylabel="Rate (Hz/unit)")
                ax.grid(alpha=.2)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3)
        fig.suptitle(fit_label + ": " + subtitle + "\n"
                     "Pulse superposition is an unvalidated hypothesis; only continuous stimuli were observed", fontsize=12)
        for extension in ["png", "pdf"]:
            fig.savefig(args.output_dir / f"{family}_all_areas.{extension}", dpi=170)
        plt.close(fig)
    fig, axes = plt.subplots(4, 2, figsize=(12, 10), constrained_layout=True)
    for pair_index, item in enumerate(plot_data):
        for area_index, name in enumerate(item["names"]):
            ax = axes[pair_index, area_index]
            local = [row for row in rows if row["area"] == name]
            for family, color, label in [("fixed_40ms_width", "#416986", "40 ms width"),
                                          ("fixed_640ms_total_on", "#94701d", "640 ms total on-time")]:
                selected = [row for row in local if row["family"] == family]
                for window, style in [("0_500ms", "--"), ("0_1000ms", "-")]:
                    ax.plot(COUNTS, [row[f"psth_rmse_to_real_continuous_{window}_hz"] for row in selected],
                            "o", ls=style, color=color, ms=3, label=label + " | " + window)
            reference = next(row for row in local if row["case"] == "reference")
            ax.axhline(reference["psth_rmse_to_real_continuous_0_1000ms_hz"], color="#b04e35", lw=1,
                       label="Continuous reference | 0–1000 ms")
            ax.set(title=name, xlabel="Within-trial pulses", ylabel="RMSE to real continuous (Hz/unit)",
                   xscale="log", xticks=COUNTS)
            ax.set_xticklabels(COUNTS)
            ax.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.suptitle(fit_label + ": pulse outputs versus the real continuous-stimulus response\n"
                 "These distances do not validate pulse-train predictions", fontsize=12)
    for extension in ["png", "pdf"]:
        fig.savefig(args.output_dir / f"counterfactual_distance.{extension}", dpi=170)
    plt.close(fig)
    final_hashes = {path.name: sha256(path) for path in dependencies}
    manifest = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(), script_sha256=sha256(__file__),
        fit_directory=str(args.fit_dir.resolve()), fit_manifest_sha256=sha256(fit_manifest_path),
        fit_label=fit_label,
        fit_files_sha256=fit_hashes, source_sha256=source_hashes,
        dependency_sha256_at_start=initial_hashes, dependency_sha256_at_end=final_hashes,
        executed_function_bytecode_sha256=executable_hashes,
        fitted_simulation_end_s=fitted_end, simulation_parameters=asdict(p),
        condition_selection_seed=CONDITION_SEED, n_selected_conditions=args.conditions,
        fit_fold=0, test_groups_zero_based=[0, 4], scenario="both", fit_records=fit_records,
        schedules=all_cases, n_runs=len(PAIRS) * len(all_cases), n_area_rows=len(rows),
        bin_width_s=BIN_S, scoring_window_s=[0., 1.], full_simulated_window_s=[-.5, 1.5],
        generator_inputs="saved fold0 training ETA/baseline/gain/offsets; graph reconstructed using manifest parameters; no new fit",
        real_comparator="matching selected conditions in saved fold0 test rows only; weighted group/condition-balanced PSTH",
        pulse_rule="sum saved ETA step(t-onset)-step(t-onset-duration); offset uses the same step, and timing already lives in ETA",
        evidence_status="unvalidated within-trial pulse counterfactuals from saved training fit; reference comparison is exploratory",
        checks=dict(no_training_test_row_overlap=True, no_test_rows_used_to_fit_or_change_generator=True,
                    identical_baseline_spike_events_across_schedules=True,
                    two_N16_families_identical_spike_events=True,
                    no_step_effect_before_onset=True,
                    dependency_files_unchanged=initial_hashes == final_hashes),
        limitations=["Only continuous stimuli were recorded; altered schedules have no observed pulse-train target",
                     "Linear superposition and mirrored offset responses are assumptions, not fitted adaptation/facilitation/depression",
                     "RMSE to a continuous-stimulus response is a descriptive distance, not accuracy for a different pulse stimulus",
                     "Only one saved fit fold, graph and spike realization; 24 selected conditions by default",
                     "Fold labels are export groups, not verified acquisition chronology; earlier exploratory work used the dataset",
                     "Fixed width changes total on-time; fixed total on-time changes width and all pulse counts change gaps",
                     "Last pulse responses may extend beyond the1s scoring window; simulated traces extend to1.5s",
                     "Extending saved steps beyond their last fitted time uses a constant ETA tail; tail/offset predictions are unvalidated",
                     "Cell types, E/I signs, graph and delays remain synthetic"])
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "runs": len(PAIRS) * len(all_cases),
                      "summary_rows": len(rows), "dependency_files_unchanged": initial_hashes == final_hashes}))


if __name__ == "__main__":
    main()
