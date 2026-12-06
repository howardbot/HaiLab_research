"""Frozen-output timing, transient and population checks for five LIF dynamics."""
import json
from pathlib import Path

import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_validation import (area_curve, population_residuals,
                                        lagged_correlation, covariance, sha, LAGS)
from two_area_spiking import write_table

OUT = ROOT / "results/simulation_network/mechanistic_lif_adaptation"


def transient_metrics(real_curve, generated_curves):
    """10 ms peak height and late-minus-baseline, without unit identity pairing."""
    real = real_curve.reshape(75, 2, 2).mean(axis=1)
    draws = np.asarray(generated_curves).reshape(2, 75, 2, 2).mean(axis=2)
    real_peak = real[30:40].max(axis=0)
    graph_peaks = draws[:, 30:40].max(axis=1)
    simulated_peak = graph_peaks.mean(axis=0)
    real_late_baseline = real[45:75].mean(axis=0) - real[:25].mean(axis=0)
    graph_late_baseline = draws[:, 45:75].mean(axis=1) - draws[:, :25].mean(axis=1)
    simulated_late_baseline = graph_late_baseline.mean(axis=0)
    rows = {}
    for a, name in enumerate(("cip", "v3a")):
        rows.update({f"{name}_real_peak_hz": float(real_peak[a]),
                     f"{name}_sim_peak_hz": float(simulated_peak[a]),
                     f"{name}_peak_abs_error_hz": float(np.mean(abs(real_peak[a] - graph_peaks[:, a]))),
                     f"{name}_real_late_minus_baseline_hz": float(real_late_baseline[a]),
                     f"{name}_sim_late_minus_baseline_hz": float(simulated_late_baseline[a]),
                     f"{name}_late_baseline_abs_error_hz": float(np.mean(abs(real_late_baseline[a] - graph_late_baseline[:, a])))})
    return rows


def main():
    paths = sorted(OUT.glob("*_fit.npz"))
    if len(paths) != 96:
        raise AssertionError("All96 main fit outputs are required before frozen diagnostics")
    parent_manifest = json.loads((OUT / "manifest.json").read_text())
    rows, curves, lags, hashes = [], [], [], {}
    for path in paths:
        digest = sha(path)
        if parent_manifest["output_fit_sha256"][path.name] != digest:
            raise AssertionError("Input differs from completed simulation manifest")
        hashes[str(path.relative_to(ROOT))] = digest
        with np.load(path) as fitted:
            pair, fold, family = str(fitted["pair"]), int(fitted["fold"]), str(fitted["family"])
            area = fitted["area"]
            real_curve = area_curve(fitted["real_counts5ms"], area, fitted["real_weights"])
            real_residual, real_dof = population_residuals(fitted["real_counts5ms"], fitted["real_conditions"],
                fitted["real_groups"], fitted["real_weights"], area)
            real_cov, real_lag = covariance(real_residual, real_dof), lagged_correlation(real_residual)
            mechanisms = list(map(str, fitted["mechanism_names"]))
            selected = int(fitted["selected_mechanism_index"])
            np.testing.assert_array_equal(fitted["sim_counts5ms"], fitted["all_sim_counts5ms"][selected])
            np.testing.assert_array_equal(fitted["parent_counts5ms"], fitted["all_sim_counts5ms"][0])
            for index, model in [*enumerate(mechanisms), (selected, "selected")]:
                draws = fitted["all_sim_counts5ms"][index]
                generated_curves, generated_lags, generated_cov = [], [], []
                for draw in draws:
                    generated_curves.append(area_curve(draw, area, fitted["sim_weights"]))
                    residual, dof = population_residuals(draw, fitted["sim_conditions"], fitted["sim_groups"], fitted["sim_weights"], area)
                    generated_lags.append(lagged_correlation(residual))
                    generated_cov.append(covariance(residual, dof))
                simulated_curve = np.mean(generated_curves, axis=0)
                simulated_cov = np.mean(generated_cov, axis=0)
                simulated_lag = np.mean(generated_lags, axis=0)
                for t in range(150):
                    for a, name in enumerate(("CIP", "V3A")):
                        curves.append(dict(pair=pair, fold=fold, family=family, model=model, area=name,
                            time_ms=-250 + (t + .5) * 5, recorded_hz=float(real_curve[t, a]),
                            simulated_hz=float(simulated_curve[t, a]),
                            graph0_hz=float(generated_curves[0][t, a]), graph1_hz=float(generated_curves[1][t, a])))
                for j, lag in enumerate(LAGS):
                    lags.append(dict(pair=pair, fold=fold, family=family, model=model, lag_ms=int(lag * 5),
                        recorded=float(real_lag[j]), simulated=float(simulated_lag[j]),
                        graph0=float(generated_lags[0][j]), graph1=float(generated_lags[1][j])))
                simulated_10ms = np.asarray(generated_curves).reshape(2, 75, 2, 2).mean(axis=2)
                real_10ms = real_curve.reshape(75, 2, 2).mean(axis=1)
                rows.append(dict(pair=pair, fold=fold, family=family, model=model,
                    no_eligible_candidate=bool(fitted["no_eligible_candidate"]),
                    area_psth_rmse_hz=float(np.mean(np.sqrt(np.mean((simulated_10ms[:, 25:] - real_10ms[None, 25:]) ** 2, axis=(1, 2))))),
                    residual_lag_rmse=float(np.sqrt(np.mean((simulated_lag - real_lag) ** 2))),
                    real_cross_covariance=float(real_cov[0, 1]), sim_cross_covariance=float(simulated_cov[0, 1]),
                    cross_covariance_abs_error=float(abs(simulated_cov[0, 1] - real_cov[0, 1])),
                    **transient_metrics(real_curve, generated_curves)))
    for name, table in (("population_curves", curves), ("residual_lag", lags), ("independent_validation", rows)):
        write_table(OUT / f"{name}.csv", table)
    metrics = [key for key in rows[0] if key not in ("pair", "fold", "family", "model", "no_eligible_candidate")]
    summary = []
    for pair in [*sorted({row["pair"] for row in rows}), "all"]:
        for model in [*mechanisms, "selected"]:
            take = [row for row in rows if row["model"] == model and (pair == "all" or row["pair"] == pair)]
            summary.append(dict(pair=pair, model=model,
                **{key: float(np.mean([row[key] for row in take])) for key in metrics}))
    write_table(OUT / "independent_validation_summary.csv", summary)
    for name in ("mechanistic_lif_validation.py", "simulation_statistics.py"):
        path = Path(__file__).with_name(name)
        hashes[str(path.relative_to(ROOT))] = sha(path)
    hashes[str((OUT / "manifest.json").relative_to(ROOT))] = sha(OUT / "manifest.json")
    manifest = dict(script_sha256=sha(__file__), input_sha256=hashes,
        scope="Frozen-output diagnostics only. No mechanism, current, graph or hyperparameter selected here.",
        transients="Peak=max10ms area-average rate in50–150ms; simulated peak calculated pergraph then averaged. Late-baseline=200–500ms mean minus−250–0ms mean. Transient absolute errors calculated pergraph then averaged.",
        lag="Same condition+group-residual5ms correlation as mechanistic_lif_validation.py; negativeV3Aleads,positiveCIPleads.",
        averaging="Mean of two graph-specific10ms PSTH RMSEs perrecording/fold/family; pair summary averagesall6architectures,all4folds. No real/model neuron identity pairing.")
    (OUT / "validation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
