"""Independent frozen-output evaluation of closure-first local LIF calibration."""
import json
from pathlib import Path

import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_validation import area_curve, population_residuals, sha, LAGS
from mechanistic_recruitment_validation import summarize
from two_area_spiking import write_table

OUT = ROOT / "results/simulation_network/mechanistic_lif_closure"
PARENTS = {"previous_recruitment": ROOT / "results/simulation_network/mechanistic_lif_recruitment",
           "previous_adaptation": ROOT / "results/simulation_network/mechanistic_lif_adaptation"}


def main():
    paths = sorted(OUT.glob("*_fit.npz"))
    assert len(paths) == 16, "All16 closure-first fit outputs required"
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
                    metrics.update({f"{label}_real_baseline_hz": float(real_baseline),
                                    f"{label}_sim_baseline_hz": float(baseline.mean()),
                                    f"{label}_baseline_abs_error_hz": float(np.mean(abs(baseline - real_baseline)))})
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
        for model in [*names, "selected", *PARENTS]:
            take = [row for row in metrics_rows if row["model"] == model and (pair == "all" or row["pair"] == pair)]
            summary.append(dict(pair=pair, model=model, **{key: float(np.mean([row[key] for row in take])) for key in keys}))
    write_table(OUT / "independent_validation_summary.csv", summary)
    dependencies = [Path(__file__).with_name(name) for name in ("mechanistic_lif_validation.py",
        "mechanistic_recruitment_validation.py", "mechanistic_adaptation_validation.py", "simulation_statistics.py")]
    dependencies += [OUT / "manifest.json", *[directory / "manifest.json" for directory in PARENTS.values()]]
    hashes.update({str(path.relative_to(ROOT)): sha(path) for path in dependencies})
    payload = dict(script_sha256=sha(__file__), input_sha256=hashes,
        scope="Frozen-output checks only; no optimizer, model, graph, mechanism or hyperparameter selection.",
        scoring="10ms0–500msPSTH RMSE pergraph thenmean;10mspeak50–150; baseline−250..0;middle100–200/late200–500 minusbaseline. Absoluteerrors pergraph thenmean.",
        interpretation="LOCAL_ONLY allfourpairs/fourfolds. TRAINcoarsewindows ARE fitted. Maincomparison is samephysicalmodels before/afterclosure-first calibration; optimizationbudget/seeds differ and are reported. Previousadaptation has4currents/differentwarmup. No empirical/syntheticcellidentitymatching.")
    (OUT / "validation_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(dict(status="complete", cases=16, metrics=len(metrics_rows))))


if __name__ == "__main__":
    main()
