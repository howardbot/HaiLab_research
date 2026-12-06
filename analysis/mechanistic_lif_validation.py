"""Frozen-output validation of autonomous LIF responses and residual time lags."""
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_area_followup import ROOT
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals
from two_area_spiking import write_table

OUT = ROOT / "results/simulation_network/mechanistic_lif_fit"
BIN_S = .005
PRE_BINS = 50
LAGS = np.arange(-10, 11)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def area_curve(counts, area, weights):
    mean = np.einsum("r,rtu->tu", weights / weights.sum(), counts) / BIN_S
    return np.column_stack([mean[:, area == a].mean(axis=1) for a in (0, 1)])


def population_residuals(counts, condition, group, weights, area):
    post = counts[:, PRE_BINS:]
    population = np.stack([post[:, :, area == a].mean(axis=2) for a in (0, 1)], axis=-1)
    cells, c, g, w = collapse_group_condition_cells(population.reshape(len(post), -1),
                                                   condition, group, weights)
    residual = condition_group_residuals(cells, c, g, w).reshape(len(cells), post.shape[1], 2)
    dof = (len(np.unique(c)) - 1) * (len(np.unique(g)) - 1)
    if dof <= 0:
        raise ValueError("Population covariance needs repeated complete conditions")
    return residual, dof


def lagged_correlation(residual, lags=LAGS):
    values = []
    for lag in lags:
        if lag > 0:
            left, right = residual[:, :-lag, 0], residual[:, lag:, 1]
        elif lag < 0:
            left, right = residual[:, -lag:, 0], residual[:, :lag, 1]
        else:
            left, right = residual[:, :, 0], residual[:, :, 1]
        denominator = np.sqrt(np.sum(left ** 2) * np.sum(right ** 2))
        values.append(float(np.sum(left * right) / denominator) if denominator > 0 else np.nan)
    return np.array(values)


def covariance(residual, dof):
    totals = residual.sum(axis=1)
    return totals.T @ totals / dof


def main():
    paths = sorted(OUT.glob("*_fit.npz"))
    if len(paths) != 96:
        raise AssertionError(f"Expected96 pair/fold/family fits; found {len(paths)}")
    lag_rows, curve_rows, summary_rows, hashes = [], [], [], {}
    for path in paths:
        hashes[str(path.relative_to(ROOT))] = sha(path)
        with np.load(path) as fitted:
            pair, fold, family = str(fitted["pair"]), int(fitted["fold"]), str(fitted["family"])
            area = fitted["area"]
            real = fitted["real_counts5ms"]
            draws = fitted["sim_counts5ms"]
            if real.shape[1] != 150 or draws.shape[2] != 150 or len(draws) != 2:
                raise AssertionError("Expected−250–500ms counts and two independent output graphs")
            real_curve = area_curve(real, area, fitted["real_weights"])
            real_residual, real_dof = population_residuals(real, fitted["real_conditions"],
                fitted["real_groups"], fitted["real_weights"], area)
            real_lag = lagged_correlation(real_residual)
            real_cov = covariance(real_residual, real_dof)
            sim_lags, sim_curves, sim_covariances = [], [], []
            for draw in draws:
                sim_curves.append(area_curve(draw, area, fitted["sim_weights"]))
                residual, dof = population_residuals(draw, fitted["sim_conditions"],
                    fitted["sim_groups"], fitted["sim_weights"], area)
                sim_lags.append(lagged_correlation(residual))
                sim_covariances.append(covariance(residual, dof))
            sim_lag = np.mean(sim_lags, axis=0)
            sim_curve = np.mean(sim_curves, axis=0)
            sim_cov = np.mean(sim_covariances, axis=0)
            lag_rows.extend(dict(pair=pair, fold=fold, family=family, lag_ms=int(lag * 5),
                                 recorded=float(recorded), simulated=float(generated),
                                 graph0=float(sim_lags[0][j]), graph1=float(sim_lags[1][j]))
                            for j, (lag, recorded, generated) in enumerate(zip(LAGS, real_lag, sim_lag)))
            for t in range(150):
                for a, name in enumerate(("CIP", "V3A")):
                    curve_rows.append(dict(pair=pair, fold=fold, family=family, area=name,
                        time_ms=float(-250 + (t + .5) * 5), recorded_hz=float(real_curve[t, a]),
                        simulated_hz=float(sim_curve[t, a]), graph0_hz=float(sim_curves[0][t, a]),
                        graph1_hz=float(sim_curves[1][t, a])))
            summary_rows.append(dict(pair=pair, fold=fold, family=family,
                residual_lag_rmse=float(np.sqrt(np.mean((sim_lag - real_lag) ** 2))),
                recorded_cross_covariance=float(real_cov[0, 1]), simulated_cross_covariance=float(sim_cov[0, 1]),
                cross_covariance_absolute_error=float(abs(real_cov[0, 1] - sim_cov[0, 1])),
                recorded_cip_variance=float(real_cov[0, 0]), simulated_cip_variance=float(sim_cov[0, 0]),
                recorded_v3a_variance=float(real_cov[1, 1]), simulated_v3a_variance=float(sim_cov[1, 1]),
                population_psth_rmse_hz=float(np.sqrt(np.mean((sim_curve[PRE_BINS:] - real_curve[PRE_BINS:]) ** 2)))))
    for name, rows in (("residual_lag", lag_rows), ("population_curves", curve_rows), ("independent_validation", summary_rows)):
        write_table(OUT / f"{name}.csv", rows)
    families = sorted({row["family"] for row in summary_rows})
    pairs = sorted({row["pair"] for row in summary_rows})
    keys = [key for key in summary_rows[0] if key not in ("pair", "fold", "family")]
    summary = []
    for pair in [*pairs, "all"]:
        for family in families:
            rows = [row for row in summary_rows if row["family"] == family
                    and (pair == "all" or row["pair"] == pair)]
            summary.append(dict(pair=pair, family=family,
                                **{key: float(np.mean([row[key] for row in rows])) for key in keys}))
    write_table(OUT / "independent_validation_summary.csv", summary)
    for name in ("simulation_statistics.py", "paired_area_followup.py"):
        path = Path(__file__).with_name(name)
        hashes[str(path.relative_to(ROOT))] = sha(path)
    manifest = dict(script_sha256=sha(__file__), input_sha256=hashes,
        scope="Frozen selected-output diagnostics only; no fitting, family or candidate selection.",
        window="Baseline−250–0ms, response0–500ms;5ms counts. Real duplicates inverseweighted; simulation balanced96conditions×2groups.",
        residual="Per5ms timebin and area mean spikes/unit: collapse duplicates then subtract additive condition+group means separately for eachrealization.",
        lag="corr(CIP(t),V3A(t+lag)) overmatchedtimebin/residualtrialcells, lags−50..50ms in5ms steps. NegativeV3Aleads,positiveCIPleads. No directconnection interpretation.",
        averaging="Two heldout graph correlations and curves average withinfold; unpaired real/syntheticunits never compared bycellindex.")
    (OUT / "validation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
