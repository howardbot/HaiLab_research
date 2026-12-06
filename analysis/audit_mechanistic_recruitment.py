"""Independent cached-statistic and finite-difference LM audit; no simulation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import mechanistic_lif as lif
from audit_mechanistic_adaptation import sha, close, exact, rates, dispersion, fano_w1, area_curve, inverse_current

ROOT = lif.ROOT
INPUT = ROOT / "results/simulation_network/mechanistic_lif_recruitment"
PARENT = ROOT / "results/simulation_network/mechanistic_lif_fit"
OUT = ROOT / "results/mechanistic_recruitment_audit"
NAMES = ("rect_EI", "recruitment_EI", "fast_recruitment_EI")
BOUNDS = np.array([[0., 500.], [0., 500.], [0., 700.], [0., 700.], [0., 700.], [0., 700.]])
WINDOWS = ((0, 25, .25), (30, 35, .05), (35, 45, .1), (45, 75, .3))


def moments(counts, area, weights):
    mean = np.einsum("r,rtu->tu", weights / weights.sum(), counts)
    return np.array([mean[left:right, area == a].sum() / (area == a).sum() / duration
                     for left, right, duration in WINDOWS for a in (0, 1)])


def lm_audit(points, graph_rates, target, final, saved_J, saved_svd, saved_rank, saved_accept, saved_lambda, saved_bounds):
    normalizer = np.maximum(target, 5.)
    parameter, measured, damping = points[0].copy(), graph_rates[0].mean(0), 1.
    expected_roles = ["initial"]
    for iteration in range(4):
        residual = (target - measured) / normalizer
        J = np.empty((8, 6))
        first = 1 + 7 * iteration
        for column in range(6):
            step = 20. if parameter[column] + 20. <= BOUNDS[column, 1] else -20.
            perturb = parameter.copy()
            perturb[column] = np.clip(parameter[column] + step, *BOUNDS[column])
            actual_step = perturb[column] - parameter[column]
            close(perturb, points[first + column], "finite-difference point geometry", atol=1e-9)
            J[:, column] = (graph_rates[first + column].mean(0) - measured) / (normalizer * actual_step)
            expected_roles.append(f"iteration{iteration}_parameter{column}")
        gram = J.T @ J
        ridge = np.diag(np.maximum(np.diag(gram), 1e-6))
        delta = np.linalg.solve(gram + damping * ridge, J.T @ residual)
        proposal = np.clip(parameter + np.clip(delta, [-50., -50., -100., -100., -100., -100.],
                                               [50., 50., 100., 100., 100., 100.]), BOUNDS[:, 0], BOUNDS[:, 1])
        proposal_index = first + 6
        close(proposal, points[proposal_index], "LM bounded proposal", atol=1e-10)
        predicted = graph_rates[proposal_index].mean(0)
        accepted = np.mean(((predicted - target) / normalizer)**2) < np.mean(residual**2)
        close(J, saved_J[iteration], "normalized finite-difference Jacobian", atol=1e-13)
        close(np.linalg.svd(J, compute_uv=False), saved_svd[iteration], "Jacobian singular values", atol=1e-13)
        assert int(saved_rank[iteration]) == np.linalg.matrix_rank(J)
        assert bool(saved_accept[iteration]) == accepted and float(saved_lambda[iteration]) == damping
        expected_roles.append(f"iteration{iteration}_proposal")
        if accepted:
            parameter, measured, damping = proposal, predicted, damping / 2
        else:
            damping *= 2
    close(final, parameter, "accepted final six-current parameters", atol=1e-9)
    exact(saved_bounds, np.isclose(parameter, BOUNDS[:, 0]) | np.isclose(parameter, BOUNDS[:, 1]), "active current bounds")
    return expected_roles


def audit_file(path, parent_manifest):
    digest = sha(path)
    with np.load(path) as a, np.load(PARENT / path.name) as parent:
        pair, fold = str(a["pair"]), int(a["fold"])
        assert str(a["family"]) == "local_only"
        assert str(a["parent_fit_sha256"]) == parent_manifest["output_fit_sha256"][path.name]
        p = lif.Parameters(**json.loads(a["parameters_json"].item()))
        old_p = json.loads(parent["parameters_json"].item())
        assert json.loads(a["parameters_json"].item()) == old_p
        assert p.start_s == -.5 and p.end_s == .5 and p.dt_s == .0002
        exact(a["mechanism_names"], NAMES, "three-form order")
        exact(a["parameter_bounds"], BOUNDS, "current bounds")
        for key in ("train_rows", "test_rows", "train_graph_seeds", "test_graph_seeds", "calibration_seeds", "training_seeds", "test_seeds", "train_inhibitory", "test_inhibitory"):
            exact(a[key], parent[key], "ancestor graph/design mapping " + key)
        assert str(a["frozen_noise"]) == str(parent["selected_candidate"])
        assert json.loads(a["mat_sources_json"].item()) == json.loads(parent["mat_sources_json"].item())
        area = a["area"]
        for partition in ("train", "test"):
            for graph, seed in enumerate(a[partition + "_graph_seeds"]):
                network = lif.build_network(int((area == 0).sum()), int((area == 1).sum()), p, int(seed))
                exact(a[partition + "_inhibitory"][graph], network["inhibitory"], "synthetic E/I mapping")
                # The cache stores the potential graph. Simulation gates it to
                # local_only, so potential cross-area matrices may be nonzero.
                for kind in ("exc", "inh"):
                    exact(a[partition + "_weights_" + kind + "_ns"][graph], network["weights_" + kind + "_ns"], "potential graph weights")
        train, weights = a["real_train_counts"], a["real_train_weights"]
        target = moments(train, area, weights)
        original_target = rates(train, area, weights)
        real = dispersion(train, a["real_train_conditions"], a["real_train_groups"], weights, area)
        close(target, a["target_training_moments"], "eight training moments")
        close(target, a["target_training_windows"], "training windows alias")
        close(np.maximum(target, 5.), a["moment_normalizer"], "training-only scales")
        close(original_target, a["target_training_rates"], "baseline/full-post target")
        close(real["fano"], a["real_training_fano"], "real training Fano")
        increment = np.clip((inverse_current(target[2:4], p) - inverse_current(target[:2], p)) / .8, 0., 700.)
        initial = np.clip(np.r_[parent["selected_currents"][:2], increment, increment], BOUNDS[:, 0], BOUNDS[:, 1])
        close(initial, a["initial_parameters"], "matched six-current initializer")
        candidates, outer = [], []
        for index, name in enumerate(NAMES):
            close(a["calibration_points"][index, 0], initial, "same initialization for every form", atol=1e-10)
            roles = lm_audit(a["calibration_points"][index], a["calibration_rates"][index], target,
                a["all_mechanism_parameters"][index], a["calibration_jacobians"][index],
                a["calibration_singular_values"][index], a["calibration_ranks"][index],
                a["calibration_accepted"][index], a["calibration_damping"][index], a["final_active_bounds"][index])
            exact(a["calibration_roles"], roles, "29-point role ordering")
            simulated_rates, simulated_moments, losses, valid = [], [], [], True
            for graph, counts in enumerate(a["all_mechanism_train_counts"][index]):
                w = a["sim_train_weights"]
                simulated_rates.append(rates(counts, area, w))
                simulated_moments.append(moments(counts, area, w))
                generated = dispersion(counts, a["sim_train_conditions"], a["sim_train_groups"], w, area)
                close(generated["fano"], a["all_mechanism_fano"][index, graph], "train model Fano")
                close(generated["covariance"], a["all_mechanism_covariance"][index, graph], "train covariance")
                valid &= bool(np.all(np.isfinite(generated["fano"])))
                losses.append(fano_w1(real["fano"], generated["fano"], area))
            simulated_rates, simulated_moments = np.asarray(simulated_rates), np.asarray(simulated_moments)
            close(simulated_rates, a["all_mechanism_rates"][index], "train rate arrays")
            close(simulated_moments, a["all_mechanism_moments"][index], "train eight-window arrays")
            error = abs(simulated_rates.mean(0) - original_target)
            row = dict(pair=pair, fold=fold, family="local_only", mechanism=name,
                       rate_closure_pass=bool(np.all(error <= np.maximum(1., .1 * original_target))), fano_valid=valid,
                       training_fano_distance=float(np.mean(losses)),
                       training_window_rmse=float(np.sqrt(np.mean(((simulated_moments.mean(0) - target) / np.maximum(target, 5.))**2))),
                       mean_relative_rate_error=float(np.mean(error / np.maximum(original_target, 1.))))
            candidates.append(row)
        allowance = max(.2, .25 * candidates[0]["training_fano_distance"])
        for row in candidates:
            row["fano_guard_pass"] = row["training_fano_distance"] <= candidates[0]["training_fano_distance"] + allowance
            row["eligible"] = row["rate_closure_pass"] and row["fano_valid"] and row["fano_guard_pass"]
        eligible = [index for index, row in enumerate(candidates) if row["eligible"]]
        selected = min(eligible, key=lambda index: candidates[index]["training_window_rmse"]) if eligible else min(range(3), key=lambda index: candidates[index]["mean_relative_rate_error"])
        assert int(a["selected_mechanism_index"]) == selected and str(a["selected_mechanism"]) == NAMES[selected]
        assert bool(a["no_eligible_candidate"]) == (not eligible)
        for index, row in enumerate(candidates):
            row.update(selected=index == selected, no_eligible_candidate=not eligible)
        all_fine = a["all_sim_counts5ms"]
        exact(a["sim_counts5ms"], all_fine[selected], "selected arm map")
        exact(a["parent_counts5ms"], all_fine[0], "rectangular E/I arm map")
        actual = a["real_counts5ms"].reshape(len(a["real_counts5ms"]), 75, 2, len(area)).sum(2)
        real_stats = dispersion(actual, a["real_conditions"], a["real_groups"], a["real_weights"], area)
        real_curve = area_curve(actual, area, a["real_weights"])
        actual_moments = moments(actual, area, a["real_weights"])
        close(real_curve, a["real_area_psth_hz"], "outer real curve")
        close(real_stats["fano"], a["real_test_fano"], "outer real Fano")
        close(real_stats["covariance"], a["real_test_covariance"], "outer real covariance")
        for index, name in enumerate(NAMES):
            for graph in range(2):
                prefix = f"mechanism{index}_graph{graph}_"
                steps, trial, unit = [a[prefix + key] for key in ("spike_step", "spike_trial", "spike_unit")]
                times = a[prefix + "spike_time_s"]
                close(times, p.start_s + steps * p.dt_s, "endpoint spike times", atol=1e-13)
                assert np.all((times >= -.25) & (times < .5))
                assert np.all(a[prefix + "spike_pre_reset_mv"] >= p.threshold_mv)
                bin_index = (steps - round((-.25 - p.start_s) / p.dt_s)) // round(.005 / p.dt_s)
                rebuilt = np.zeros_like(all_fine[index, graph])
                np.add.at(rebuilt, (trial, bin_index, unit), 1)
                exact(rebuilt, all_fine[index, graph], "outer sparse-count reconstruction")
                count = rebuilt.reshape(192, 75, 2, len(area)).sum(2)
                stats = dispersion(count, a["sim_conditions"], a["sim_groups"], a["sim_weights"], area)
                close(stats["fano"], a["all_sim_test_fano"][index, graph], "outer Fano")
                close(stats["covariance"], a["all_sim_test_covariance"][index, graph], "outer covariance")
                curve = area_curve(count, area, a["sim_weights"])
                close(curve, a["all_sim_area_psth_hz"][index, graph], "outer model curve")
                generated_moments = moments(count, area, a["sim_weights"])
                outer.append(dict(pair=pair, fold=fold, family="local_only", model=name, graph_index=graph,
                    area_psth_rmse_hz=float(np.sqrt(np.mean((curve[25:] - real_curve[25:])**2))),
                    fano_distribution_w1=fano_w1(real_stats["fano"], stats["fano"], area),
                    heldout_window_rmse=float(np.sqrt(np.mean(((generated_moments - actual_moments) / np.maximum(target, 5.))**2)))))
                trace_time = a[prefix + "trace_times_s"]
                elapsed = np.maximum(trace_time - .05, 0.)
                S = (trace_time >= .05).astype(float)
                if index == 0:
                    qe, qi, h = np.ones_like(trace_time), np.ones_like(trace_time), S
                else:
                    tau_e = .2 if index == 1 else .08
                    qe = np.where(trace_time <= .05, 1., .2 + .8 * np.exp(-5 * elapsed / tau_e))
                    qi = np.where(trace_time <= .05, 1., .5 + .5 * np.exp(-2 * elapsed / .2))
                    h = .5 * (1 - np.exp(-elapsed / .025)) + .5 * (np.exp(-10 * elapsed) - np.exp(-40 * elapsed)) / (1 - 10 * .025)
                close(qe, a[prefix + "q_exc_trace"], "excitatory resource closed form", atol=7e-8)
                close(qi, a[prefix + "q_inh_trace"], "inhibitory resource closed form", atol=7e-8)
                close(h, a[prefix + "recruitment_trace"], "inhibitory exact-cascade closed form", atol=7e-8)
                close(S * qe, a[prefix + "exc_drive_trace"], "excitatory current profile", atol=7e-8)
                close(h, a[prefix + "inh_drive_trace"], "inhibitory current profile", atol=7e-8)
        journal = path.with_name(path.name.replace("_fit.npz", "_journal.json"))
        record = json.loads(journal.read_text())
        assert record["output_sha256"] == digest
        assert record["parent_sha256"] == parent_manifest["output_fit_sha256"][path.name]
        assert record["script_sha256"] == sha(Path(__file__).with_name("mechanistic_lif_recruitment.py"))
        assert record["protocol_sha256"] == sha(ROOT / "simulation_network/mechanistic_recruitment_protocol_zh.md")
    assert sha(path) == digest
    return dict(file=path.name, sha256=digest, pair=pair, fold=fold, selected_mechanism=NAMES[selected],
                no_eligible_candidate=not eligible, candidates=candidates, outer=outer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    parent = json.loads((PARENT / "manifest.json").read_text())
    paths = sorted(args.input_dir.glob("*_fit.npz"))
    if args.final and (len(paths) != 16 or not (args.input_dir / "manifest.json").exists()):
        raise RuntimeError("Final audit requires all16fits and completion manifest")
    records = [audit_file(path, parent) for path in paths if path.with_name(path.name.replace("_fit.npz", "_journal.json")).exists()]
    if args.final:
        manifest = json.loads((args.input_dir / "manifest.json").read_text())
        for path, digest in manifest["input_sha256"].items():
            assert sha(path) == digest
        for record in records:
            assert manifest["output_fit_sha256"][record["file"]] == record["sha256"]
        with (args.input_dir / "training_candidates.csv").open() as stream:
            csv_rows = {(r["pair"], int(r["fold"]), r["mechanism"]): r for r in csv.DictReader(stream)}
        with (args.input_dir / "outer_metrics.csv").open() as stream:
            outer_rows = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in csv.DictReader(stream)}
        assert len(csv_rows) == 48 and len(outer_rows) == 128
        for record in records:
            for row in record["candidates"]:
                actual = csv_rows[row["pair"], row["fold"], row["mechanism"]]
                for key, value in row.items():
                    if isinstance(value, bool):
                        assert (actual[key] == "True") == value
                    elif isinstance(value, (int, float)):
                        close(float(actual[key]), value, "candidate CSV " + key)
                    else:
                        assert actual[key] == value
            for row in record["outer"]:
                models = [row["model"]] + (["selected"] if row["model"] == record["selected_mechanism"] else [])
                for name in models:
                    actual = outer_rows[row["pair"], row["fold"], name, row["graph_index"]]
                    for key in ("area_psth_rmse_hz", "fano_distribution_w1", "heldout_window_rmse"):
                        close(float(actual[key]), row[key], "outer CSV " + key)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage = "final" if args.final else "partial"
    result = dict(script_sha256=sha(__file__), stage=stage, all_checks_passed=True,
        fits=len(records), candidates=3 * len(records), reconstructed_outer_realizations=6 * len(records),
        records=records, scope="Independent read-only LM point/J/SVD/rank/acceptance/damping and bounded-current reconstruction; same TRAIN rates/Fano/guards/selection and OUTER sparsecount/curve/covariance/known-input dynamics. No model simulation or parameter update.")
    (args.output_dir / f"{stage}_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("stage", "all_checks_passed", "fits", "candidates", "reconstructed_outer_realizations")}))


if __name__ == "__main__":
    main()
