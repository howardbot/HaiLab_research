"""Independent frozen-output evaluation of joint input-arrival/rise sensitivity of adaptive LIF."""
import json
from pathlib import Path

import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_validation import area_curve, population_residuals, sha, LAGS
from mechanistic_recruitment_validation import summarize
from two_area_spiking import write_table

OUT = ROOT / "results/simulation_network/mechanistic_lif_phase_rise"
PARENTS = {"previous_rise": ROOT / "results/simulation_network/mechanistic_lif_rise",
           "previous_latency": ROOT / "results/simulation_network/mechanistic_lif_latency"}


def first_peak(values, axis=-1):
    """Choose the earliest maximum, treating sub-1e-10 Hz roundoff as a tie."""
    values = np.asarray(values)
    return np.argmax(values >= np.max(values, axis=axis, keepdims=True)-1e-10, axis=axis)


def main():
    paths = sorted(OUT.glob("*_fit.npz"))
    assert len(paths) == 16, "All16 phase-rise fit outputs required"
    manifest = json.loads((OUT / "manifest.json").read_text())
    previous_manifests = {name: json.loads((directory / "manifest.json").read_text()) for name, directory in PARENTS.items()}
    metrics_rows, curves, lags, hashes = [], [], [], {}
    for path in paths:
        digest = sha(path)
        assert manifest["output_fit_sha256"][path.name] == digest
        hashes[str(path.relative_to(ROOT))] = digest
        with np.load(path) as saved:
            pair, fold = str(saved["pair"]), int(saved["fold"])
            assert str(saved["family"]) == "local_only"
            area, weights = saved["area"], saved["sim_weights"]
            real_curve = area_curve(saved["real_counts5ms"], area, saved["real_weights"])
            residual, dof = population_residuals(saved["real_counts5ms"], saved["real_conditions"],
                                                saved["real_groups"], saved["real_weights"], area)
            names = list(map(str, saved["mechanism_names"]))
            selected = int(saved["selected_mechanism_index"])
            np.testing.assert_array_equal(saved["sim_counts5ms"], saved["all_sim_counts5ms"][selected])
            cases = [(name, saved["all_sim_counts5ms"][index], bool(saved["no_eligible_candidate"])) for index, name in enumerate(names)]
            cases += [("selected", saved["sim_counts5ms"], bool(saved["no_eligible_candidate"]))]
            cases += [("legacy_coarse", saved["legacy_sim_counts5ms"], bool(saved["legacy_no_eligible_candidate"]))]
            for name, directory in PARENTS.items():
                parent_path = directory / path.name
                digest = sha(parent_path)
                assert previous_manifests[name]["output_fit_sha256"][path.name] == digest
                hashes[str(parent_path.relative_to(ROOT))] = digest
                with np.load(parent_path) as previous:
                    for key in ("area", "unit_labels", "real_counts5ms", "real_conditions", "real_groups", "real_weights",
                                "train_rows", "test_rows", "sim_conditions", "sim_groups", "sim_weights"):
                        np.testing.assert_array_equal(saved[key], previous[key])
                    cases.append((name, previous["sim_counts5ms"].copy(), bool(previous["no_eligible_candidate"])))
            for name, draws, failed in cases:
                metrics, graph_curves, sim_curve, sim_lag, real_lag = summarize(real_curve, draws, area, weights,
                    residual, dof, saved["sim_conditions"], saved["sim_groups"])
                for a, label in enumerate(("cip", "v3a")):
                    baseline = graph_curves[:, :50, a].mean(axis=1)
                    real_baseline = real_curve[:50, a].mean()
                    real_10 = real_curve[:, a].reshape(75, 2).mean(1)
                    graph_10 = graph_curves[:, :, a].reshape(2, 75, 2).mean(2)
                    # Fixed existing peak window; tie -> earliest 10 ms bin center.
                    real_peak_time = 55. + 10. * int(first_peak(real_10[30:40]))
                    graph_peak_times = 55. + 10. * first_peak(graph_10[:, 30:40], axis=1)
                    wide_real = real_10[28:35]
                    wide_graph = graph_10[:, 28:35]
                    wide_real_peak = float(wide_real.max())
                    wide_graph_peak = wide_graph.max(axis=1)
                    wide_real_time = 35. + 10. * int(first_peak(wide_real))
                    wide_graph_time = 35. + 10. * first_peak(wide_graph, axis=1)
                    early_real = float(real_curve[50:56, a].mean()-real_baseline)
                    early_graph = graph_curves[:,50:56,a].mean(axis=1)-baseline
                    metrics.update({f"{label}_real_early0_30_minus_baseline_hz": early_real,
                                    f"{label}_sim_early0_30_minus_baseline_hz": float(early_graph.mean()),
                                    f"{label}_early0_30_baseline_abs_error_hz": float(np.mean(abs(early_graph-early_real)))})
                    metrics.update({f"{label}_wide_real_peak_hz": wide_real_peak,
                                    f"{label}_wide_sim_peak_hz": float(wide_graph_peak.mean()),
                                    f"{label}_wide_peak_abs_error_hz": float(np.mean(abs(wide_graph_peak-wide_real_peak))),
                                    f"{label}_wide_real_peak_time_ms": wide_real_time,
                                    f"{label}_wide_sim_peak_time_ms": float(wide_graph_time.mean()),
                                    f"{label}_wide_peak_time_abs_error_ms": float(np.mean(abs(wide_graph_time-wide_real_time)))})
                    metrics.update({f"{label}_real_baseline_hz": float(real_baseline),
                                    f"{label}_sim_baseline_hz": float(baseline.mean()),
                                    f"{label}_baseline_abs_error_hz": float(np.mean(abs(baseline - real_baseline))),
                                    f"{label}_real_peak_time_ms": float(real_peak_time),
                                    f"{label}_sim_peak_time_ms": float(graph_peak_times.mean()),
                                    f"{label}_peak_time_abs_error_ms": float(np.mean(abs(graph_peak_times-real_peak_time)))})
                metrics_rows.append(dict(pair=pair, fold=fold, family="local_only", model=name,
                                         no_eligible_candidate=failed, **metrics))
                for t in range(150):
                    for a, label in enumerate(("CIP", "V3A")):
                        curves.append(dict(pair=pair, fold=fold, model=name, area=label, time_ms=-250 + (t + .5) * 5,
                            recorded_hz=float(real_curve[t, a]), simulated_hz=float(sim_curve[t, a]),
                            graph0_hz=float(graph_curves[0, t, a]), graph1_hz=float(graph_curves[1, t, a])))
                for j, lag in enumerate(LAGS):
                    lags.append(dict(pair=pair, fold=fold, model=name, lag_ms=int(lag * 5),
                                     recorded=float(real_lag[j]), simulated=float(sim_lag[j])))
    for name, rows in (("population_curves", curves), ("residual_lag", lags), ("independent_validation", metrics_rows)):
        write_table(OUT / f"{name}.csv", rows)
    keys = [key for key in metrics_rows[0] if key not in ("pair", "fold", "family", "model", "no_eligible_candidate")]
    summary = []
    for pair in [*sorted({row["pair"] for row in metrics_rows}), "all"]:
        for model in [*names, "selected", "legacy_coarse", *PARENTS]:
            take = [row for row in metrics_rows if row["model"] == model and (pair == "all" or row["pair"] == pair)]
            summary.append(dict(pair=pair, model=model, **{key: float(np.mean([row[key] for row in take])) for key in keys}))
    write_table(OUT / "independent_validation_summary.csv", summary)
    dependencies = [Path(__file__).with_name(name) for name in ("mechanistic_lif_validation.py",
        "mechanistic_recruitment_validation.py", "mechanistic_adaptation_validation.py", "simulation_statistics.py")]
    dependencies += [OUT / "manifest.json", *[directory / "manifest.json" for directory in PARENTS.values()]]
    hashes.update({str(path.relative_to(ROOT)): sha(path) for path in dependencies})
    payload = dict(script_sha256=sha(__file__), input_sha256=hashes,
        scope="Frozen-output checks only; no optimizer, model, graph, mechanism or hyperparameter selection.",
        scoring="10ms0–500msPSTH RMSE pergraph thenmean;10mspeak50–150 and itsbin-center time(earliestmax,1e-10Hz numericaltie tolerance); baseline−250..0;middle100–200/late200–500 minusbaseline. Absoluteerrors pergraph thenmean. Additionalwidepeak30–100ms/time withsame earliestnumericaltie rule; Peaktime is a populationdiagnostic, notindividualspikeprediction.",
        interpretation="LOCAL_ONLY allfourpairs/fourfolds. TRAINcoarsewindows ARE fitted. Maincomparison adds a−tau/tau5/10 candidates to exactcached step/rise5/rise10. New2same8coarsecalibration/initialization/budget, originalstep timingguard; mainfineTRAINPSTH vslegacycoarserules unchanged. Additional0–30ms response checks earlyinput. Isolatedlinearfilter mean-delayrationale doesnotpreserve nonlinearspikepeaks; exploratorypreviouslyviewedfolds. No empirical/syntheticcellidentitymatching.")
    (OUT / "validation_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(dict(status="complete", cases=16, metrics=len(metrics_rows))))


if __name__ == "__main__":
    main()
