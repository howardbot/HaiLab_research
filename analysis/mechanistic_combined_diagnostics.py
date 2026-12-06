"""Read-only calibration, pre-stimulus drift, and recording repeatability checks."""
import csv
import json
from pathlib import Path

import numpy as np

from mechanistic_lif_validation import ROOT, sha
from two_area_spiking import write_table

OUT = ROOT / "results/simulation_network/mechanistic_lif_combined"


def main():
    manifest = json.loads((OUT / "manifest.json").read_text())
    paths = sorted(OUT.glob("*_fit.npz"))
    assert len(paths) == 16
    burn, reference, hashes = [], [], {}
    baseline_errors, bracket, nonmonotonic, accepted, qp, ranks, conditions, bounds = [], [], [], [], [], [], [], []
    windows = ((-.75, -.5), (-.5, -.25), (-.25, -.125), (-.125, 0.))
    for path in paths:
        digest = sha(path)
        assert manifest["output_fit_sha256"][path.name] == digest
        hashes[str(path.relative_to(ROOT))] = digest
        with np.load(path) as s:
            pair, fold, area = str(s["pair"]), int(s["fold"]), s["area"]
            p = json.loads(str(s["parameters_json"]))
            mechanisms = json.loads(str(s["mechanism_json"]))
            baseline_errors.extend(abs(s["baseline_selected_rates"] - s["target_training_rates"][:2]).ravel())
            bracket.extend(s["baseline_bracketed"].ravel()); nonmonotonic.extend(s["baseline_nonmonotonic"].ravel())
            accepted.extend(s["visual_accepted"].ravel()); qp.extend(s["qp_success"].ravel())
            ranks.extend(s["visual_ranks"].ravel())
            singular = s["visual_singular_values"]
            conditions.extend(np.divide(singular[..., 0], singular[..., -1],
                out=np.full(singular.shape[:-1], np.inf), where=singular[..., -1]>0).ravel())
            bounds.extend(s["final_active_bounds"].tolist())
            train = np.average(s["real_train_counts"], axis=0, weights=s["real_train_weights"]) / .01
            test = np.average(s["real_counts5ms"], axis=0, weights=s["real_weights"]).reshape(75, 2, len(area)).sum(1) / .01
            train_area = np.stack([train[:, area == a].mean(1) for a in (0, 1)], axis=1)
            test_area = np.stack([test[:, area == a].mean(1) for a in (0, 1)], axis=1)
            reference.append(dict(pair=pair, fold=fold,
                train_real_to_test_real_psth_rmse_hz=float(np.sqrt(np.mean((train_area[25:] - test_area[25:]) ** 2))),
                cip_baseline_difference_hz=float(train_area[:25, 0].mean() - test_area[:25, 0].mean()),
                v3a_baseline_difference_hz=float(train_area[:25, 1].mean() - test_area[:25, 1].mean())))
            for mi, mechanism in enumerate(mechanisms):
                b, tau = mechanism["adaptation_jump_pa"], mechanism["adaptation_tau_s"]
                for gi in range(2):
                    prefix = f"mechanism{mi}_graph{gi}_full_"
                    # Integer simulation steps avoid floating-point inclusion at endpoints.
                    steps, units = s[prefix + "spike_step"], s[prefix + "spike_unit"]
                    time = p["start_s"] + steps * p["dt_s"]
                    for a, name in enumerate(("CIP", "V3A")):
                        take = area[units] == a
                        norm = len(s["sim_weights"]) * int((area == a).sum())
                        rates = []
                        for left, right in windows:
                            lo, hi = round((left-p["start_s"])/p["dt_s"]), round((right-p["start_s"])/p["dt_s"])
                            rates.append(float(np.sum(take & (steps >= lo) & (steps < hi)) / norm / (right-left)))
                        checkpoints = []
                        for point in (-.25, 0.):
                            endpoint = round((point-p["start_s"])/p["dt_s"])
                            events = take & (steps <= endpoint)
                            checkpoints.append(float(b * np.exp(-(point-time[events])/tau).sum() / norm))
                        burn.append(dict(pair=pair, fold=fold, model=mechanism["name"], graph=gi, area=name,
                            rate_minus750_minus500_hz=rates[0], rate_minus500_minus250_hz=rates[1],
                            rate_minus250_minus125_hz=rates[2], rate_minus125_zero_hz=rates[3],
                            scored_baseline_half_difference_hz=rates[3]-rates[2],
                            w_at_minus250_pa=checkpoints[0], w_at_zero_pa=checkpoints[1],
                            w_baseline_change_pa=checkpoints[1]-checkpoints[0]))
    write_table(OUT / "burnin_diagnostics.csv", burn)
    write_table(OUT / "recording_repeatability.csv", reference)
    with (OUT / "training_candidates.csv").open(newline="") as f:
        candidates = list(csv.DictReader(f))
    by_model = {}
    for name in sorted({r["mechanism"] for r in candidates}):
        rows = [r for r in candidates if r["mechanism"] == name]
        by_model[name] = {key: sum(r[key] == "True" for r in rows) for key in
                         ("baseline_closure_pass", "postmean_closure_pass", "rate_closure_pass", "fano_valid", "fano_guard_pass", "eligible", "selected")}
        take = [r for r in burn if r["model"] == name]
        by_model[name].update(mean_baseline_half_difference_hz=float(np.mean([r["scored_baseline_half_difference_hz"] for r in take])),
                             mean_abs_baseline_half_difference_hz=float(np.mean([abs(r["scored_baseline_half_difference_hz"]) for r in take])),
                             mean_baseline_w_change_pa=float(np.mean([r["w_baseline_change_pa"] for r in take])))
    finite_condition = np.asarray(conditions)[np.isfinite(conditions)]
    result = dict(status="complete", script_sha256=sha(__file__), input_sha256=hashes,
        candidates_by_model=by_model, baseline_mean_abs_error_hz=float(np.mean(baseline_errors)),
        baseline_max_abs_error_hz=float(np.max(baseline_errors)), bracketed_areas=int(sum(bracket)), total_baseline_area_solves=len(bracket),
        flagged_nonmonotonic_areas=int(sum(nonmonotonic)), qp_success=int(sum(qp)), qp_total=len(qp),
        accepted_proposals=int(sum(accepted)), jacobian_min_rank=int(min(ranks)),
        jacobian_condition_finite_median=float(np.median(finite_condition)) if len(finite_condition) else None,
        jacobian_condition_finite_max=float(max(finite_condition)) if len(finite_condition) else None,
        jacobian_infinite_condition_count=len(conditions)-len(finite_condition),
        visual_bound_hits_by_parameter=np.sum(bounds, axis=0).astype(int).tolist(),
        empirical_train_to_test_psth_rmse_hz=float(np.mean([r["train_real_to_test_real_psth_rmse_hz"] for r in reference])),
        empirical_reference_caveat="Pooled actual TRAIN mean vs actual held-out mean: descriptive repeatability reference, not a simulation, not a formal noise floor/ceiling, not used in selection.",
        drift_caveat="Fixed pre-stimulus windows; graph/trial noise can cause drift. Full generated events reconstruct all-trial area-average w; five time constants is not proof of stationarity.")
    for dep in (OUT / "manifest.json", OUT / "training_candidates.csv"):
        result["input_sha256"][str(dep.relative_to(ROOT))] = sha(dep)
    (OUT / "calibration_diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status="complete", drift_rows=len(burn), recording_reference_rows=len(reference))))


if __name__ == "__main__":
    main()
