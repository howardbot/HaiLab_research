"""Frozen-output comparisons of local E/I recruitment and prior local networks."""
import json
from pathlib import Path

import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_validation import (area_curve, population_residuals,
                                        lagged_correlation, covariance, sha, LAGS)
from mechanistic_adaptation_validation import transient_metrics
from two_area_spiking import write_table

OUT = ROOT / "results/simulation_network/mechanistic_lif_recruitment"
PARENT = ROOT / "results/simulation_network/mechanistic_lif_adaptation"


def summarize(real_curve, draws, area, weights, real_residual, real_dof,
              condition, group):
    generated_curves, generated_lags, generated_cov = [], [], []
    for draw in draws:
        generated_curves.append(area_curve(draw, area, weights))
        residual, dof = population_residuals(draw, condition, group, weights, area)
        generated_lags.append(lagged_correlation(residual))
        generated_cov.append(covariance(residual, dof))
    generated_curves = np.asarray(generated_curves)
    simulated_curve = generated_curves.mean(axis=0)
    real_10ms = real_curve.reshape(75, 2, 2).mean(axis=1)
    sim_10ms = generated_curves.reshape(2, 75, 2, 2).mean(axis=2)
    real_cov, real_lag = covariance(real_residual, real_dof), lagged_correlation(real_residual)
    sim_cov, sim_lag = np.mean(generated_cov, axis=0), np.mean(generated_lags, axis=0)
    metrics = dict(area_psth_rmse_hz=float(np.mean(np.sqrt(np.mean((sim_10ms[:, 25:] - real_10ms[None, 25:])**2, axis=(1, 2))))),
                   residual_lag_rmse=float(np.sqrt(np.mean((sim_lag - real_lag)**2))),
                   real_cross_covariance=float(real_cov[0, 1]), sim_cross_covariance=float(sim_cov[0, 1]),
                   cross_covariance_abs_error=float(abs(sim_cov[0, 1] - real_cov[0, 1])),
                   **transient_metrics(real_curve, generated_curves))
    # These windows participate in TRAIN fitting in the new experiment. Report
    # them explicitly, without describing them as an untouched shape statistic.
    for a, name in enumerate(("cip", "v3a")):
        actual = real_10ms[35:45, a].mean() - real_10ms[:25, a].mean()
        simulated = sim_10ms[:, 35:45, a].mean(axis=1) - sim_10ms[:, :25, a].mean(axis=1)
        metrics.update({f"{name}_real_middle_minus_baseline_hz": float(actual),
                        f"{name}_sim_middle_minus_baseline_hz": float(simulated.mean()),
                        f"{name}_middle_baseline_abs_error_hz": float(np.mean(abs(simulated - actual)))})
    return metrics, generated_curves, simulated_curve, sim_lag, real_lag


def main():
    paths = sorted(OUT.glob("*_fit.npz"))
    if len(paths) != 16:
        raise AssertionError("All16 new local_only fits are required")
    manifest = json.loads((OUT / "manifest.json").read_text())
    parent_manifest = json.loads((PARENT / "manifest.json").read_text())
    rows, curves, lags, hashes = [], [], [], {}
    for path in paths:
        digest = sha(path)
        assert manifest["output_fit_sha256"][path.name] == digest
        hashes[str(path.relative_to(ROOT))] = digest
        parent_path = PARENT / path.name
        digest = sha(parent_path)
        assert parent_manifest["output_fit_sha256"][parent_path.name] == digest
        hashes[str(parent_path.relative_to(ROOT))] = digest
        with np.load(path) as fitted, np.load(parent_path) as prior:
            pair, fold, family = str(fitted["pair"]), int(fitted["fold"]), str(fitted["family"])
            assert family == "local_only"
            area = fitted["area"]
            for key in ("area", "unit_labels", "real_counts5ms", "real_conditions", "real_groups", "real_weights",
                        "train_rows", "test_rows", "sim_conditions", "sim_groups", "sim_weights"):
                np.testing.assert_array_equal(fitted[key], prior[key])
            real_curve = area_curve(fitted["real_counts5ms"], area, fitted["real_weights"])
            real_residual, dof = population_residuals(fitted["real_counts5ms"], fitted["real_conditions"],
                fitted["real_groups"], fitted["real_weights"], area)
            names = list(map(str, fitted["mechanism_names"]))
            selected = int(fitted["selected_mechanism_index"])
            np.testing.assert_array_equal(fitted["sim_counts5ms"], fitted["all_sim_counts5ms"][selected])
            models = [(name, fitted["all_sim_counts5ms"][index]) for index, name in enumerate(names)]
            models += [("selected", fitted["sim_counts5ms"]), ("previous_selected", prior["sim_counts5ms"])]
            for model, draws in models:
                metrics, graph_curves, sim_curve, sim_lag, real_lag = summarize(real_curve, draws, area,
                    fitted["sim_weights"], real_residual, dof, fitted["sim_conditions"], fitted["sim_groups"])
                rows.append(dict(pair=pair, fold=fold, family=family, model=model,
                    no_eligible_candidate=bool(prior["no_eligible_candidate"] if model == "previous_selected" else fitted["no_eligible_candidate"]),
                    **metrics))
                for t in range(150):
                    for a, area_name in enumerate(("CIP", "V3A")):
                        curves.append(dict(pair=pair, fold=fold, family=family, model=model, area=area_name,
                            time_ms=-250 + (t + .5) * 5, recorded_hz=float(real_curve[t, a]),
                            simulated_hz=float(sim_curve[t, a]), graph0_hz=float(graph_curves[0, t, a]),
                            graph1_hz=float(graph_curves[1, t, a])))
                for j, lag in enumerate(LAGS):
                    lags.append(dict(pair=pair, fold=fold, family=family, model=model, lag_ms=int(lag * 5),
                                     recorded=float(real_lag[j]), simulated=float(sim_lag[j])))
    for name, table in (("population_curves", curves), ("residual_lag", lags), ("independent_validation", rows)):
        write_table(OUT / f"{name}.csv", table)
    metrics = [key for key in rows[0] if key not in ("pair", "fold", "family", "model", "no_eligible_candidate")]
    summary = []
    for pair in [*sorted({row["pair"] for row in rows}), "all"]:
        for model in [*names, "selected", "previous_selected"]:
            take = [row for row in rows if row["model"] == model and (pair == "all" or row["pair"] == pair)]
            summary.append(dict(pair=pair, model=model, **{key: float(np.mean([row[key] for row in take])) for key in metrics}))
    write_table(OUT / "independent_validation_summary.csv", summary)
    dependencies = [Path(__file__).with_name(name) for name in
                    ("mechanistic_lif_validation.py", "mechanistic_adaptation_validation.py", "simulation_statistics.py")]
    dependencies += [OUT / "manifest.json", PARENT / "manifest.json"]
    hashes.update({str(path.relative_to(ROOT)): sha(path) for path in dependencies})
    payload = dict(script_sha256=sha(__file__), input_sha256=hashes,
        scope="Frozen-output diagnostics only; no new parameter, graph or mechanism selection.",
        scoring="10ms0–500msPSTH RMSE pergraph thenmean; max10mspeak50–150; middle100–200/late200–500 minusbaseline−250..0, absoluteerrors pergraph thenmean.",
        fitting="NewTRAINbaseline,early50–100,middle100–200,late200–500 momentsARE fitted; finecurve/peak/covariance/lag/ISI unused forselection.",
        comparison="Allfourpairs,fourfolds,LOCAL_ONLY only. Previous selectedisfrozenlocal_only adaptation, notallarchitectureaverage; sixversusfourcurrentparams anddifferentcalibrationtargets/budget/warmupmean priorcomparisonisdescriptive. Primarymechanismcontrastisnewmatchedsixparameterrectangle.")
    (OUT / "validation_manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(dict(status="complete", fits=16, validation_rows=len(rows))))


if __name__ == "__main__":
    main()
