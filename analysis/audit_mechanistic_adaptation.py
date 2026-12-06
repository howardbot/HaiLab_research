"""Independent read-only numerical audit of completed adaptation fit caches."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.stats import wasserstein_distance

import mechanistic_lif as lif

ROOT = lif.ROOT
INPUT = ROOT / "results/simulation_network/mechanistic_lif_adaptation"
PARENT = ROOT / "results/simulation_network/mechanistic_lif_fit"
OUT = ROOT / "results/mechanistic_adaptation_audit"
NAMES = ("rectangle", "input_depression_u1", "input_depression_u4", "intrinsic_b10", "intrinsic_b25")
RESOURCE_U = (0., 1., 4., 0., 0.)
ADAPTATION_B = (0., 0., 0., 10., 25.)
BOUNDS = np.array([[0., 500.], [0., 500.], [-200., 350.], [-200., 350.]])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(first, second, label, atol=1e-9):
    try:
        np.testing.assert_allclose(first, second, atol=atol, rtol=1e-9, equal_nan=True)
    except AssertionError as error:
        raise AssertionError(label + ": " + str(error)) from error


def exact(first, second, label):
    try:
        np.testing.assert_array_equal(first, second)
    except AssertionError as error:
        raise AssertionError(label + ": " + str(error)) from error


def rates(counts, area, weights):
    mean = np.einsum("r,rtu->tu", weights / weights.sum(), counts)
    return np.array([mean[:25, area == a].sum() / (area == a).sum() / .25 for a in (0, 1)]
                    + [mean[25:, area == a].sum() / (area == a).sum() / .5 for a in (0, 1)])


def contrast(counts, area, weights, normalization):
    mean = np.einsum("r,rtu->tu", weights / weights.sum(), counts)
    early = np.array([mean[30:40, area == a].sum() / (area == a).sum() / .1 for a in (0, 1)])
    late = np.array([mean[45:75, area == a].sum() / (area == a).sum() / .3 for a in (0, 1)])
    return (early - late) / np.maximum(normalization, 5.), early, late


def dispersion(counts, conditions, groups, weights, area):
    total = counts[:, 25:].sum(axis=1).astype(float)
    uc, ci = np.unique(conditions, return_inverse=True)
    ug, gi = np.unique(groups, return_inverse=True)
    index = gi * len(uc) + ci
    sums = np.zeros((len(ug) * len(uc), len(area)))
    np.add.at(sums, index, total * weights[:, None])
    mass = np.bincount(index, weights=weights, minlength=len(sums))
    if np.any(mass <= 0):
        raise AssertionError("Incomplete condition/group cells")
    cells = (sums / mass[:, None]).reshape(len(ug), len(uc), len(area))
    residual = cells - cells.mean(0, keepdims=True) - cells.mean(1, keepdims=True) + cells.mean((0, 1), keepdims=True)
    dof = (len(ug) - 1) * (len(uc) - 1)
    mean = cells.mean((0, 1))
    variance = (residual**2).sum((0, 1)) / dof
    fano = np.divide(variance, mean, out=np.full_like(mean, np.nan), where=mean > 0)
    population = np.stack([residual[:, :, area == a].mean(-1) for a in (0, 1)], -1).reshape(-1, 2)
    return dict(fano=fano, covariance=population.T @ population / dof, mean=mean)


def fano_w1(real, simulated, area):
    if not np.all(np.isfinite(simulated)):
        return 1e6
    return float(np.mean([wasserstein_distance(real[(area == a) & np.isfinite(real)], simulated[area == a])
                          for a in (0, 1)]))


def inverse_current(rate, p):
    rate = np.clip(rate, .05, .95 / max(p.refractory_s, 1e-5))
    integration_ms = 1000 / rate - 1000 * p.refractory_s
    equilibrium = p.threshold_mv + (p.threshold_mv - p.reset_mv) / np.expm1(
        np.minimum(integration_ms * p.leak_ns / p.capacitance_pf, 700.))
    return p.leak_ns * (equilibrium - p.rest_mv)


def initialize(target, p, index):
    absolute = inverse_current(target, p) + ADAPTATION_B[index] * .2 * target
    u = RESOURCE_U[index]
    equilibrium, tau = 1 / (1 + u), .2 / (1 + u)
    factor = (equilibrium * .45 + (1 - equilibrium) * tau * (1 - np.exp(-.45 / tau))) / .5
    return np.clip(np.r_[absolute[:2], (absolute[2:] - absolute[:2]) / factor], BOUNDS[:, 0], BOUNDS[:, 1])


def current_update(target, rates_now, current_now, p, previous=None):
    delta = inverse_current(target, p) - inverse_current(rates_now, p)
    if previous is not None:
        old_rates, old_current = previous
        total = np.r_[current_now[:2], current_now[:2] + current_now[2:]]
        old_total = np.r_[old_current[:2], old_current[:2] + old_current[2:]]
        difference = rates_now - old_rates
        slope = np.divide(total - old_total, difference, out=np.zeros(4), where=abs(difference) > .05)
        delta = np.where((slope > .25) & (slope < 20.), slope * (target - rates_now), delta)
    updated = np.r_[current_now[:2], current_now[:2] + current_now[2:]] + np.clip(.8 * delta, -50., 50.)
    return np.clip(np.r_[updated[:2], updated[2:] - updated[:2]], BOUNDS[:, 0], BOUNDS[:, 1])


def area_curve(counts, area, weights):
    mean = np.einsum("r,rtu->tu", weights / weights.sum(), counts) / .01
    return np.column_stack([mean[:, area == a].mean(1) for a in (0, 1)])


def audit_file(path, parent_manifest):
    digest = sha(path)
    with np.load(path) as a, np.load(PARENT / path.name) as old:
        pair, fold, family = str(a["pair"]), int(a["fold"]), str(a["family"])
        p = lif.Parameters(**json.loads(a["parameters_json"].item()))
        assert p.start_s == -1.25 and p.end_s == .5 and p.dt_s == .0002
        assert str(a["parent_fit_sha256"]) == parent_manifest["output_fit_sha256"][path.name]
        assert json.loads(a["mat_sources_json"].item()) == json.loads(old["mat_sources_json"].item())
        exact(a["mechanism_names"], NAMES, "five mechanism order")
        for key in ("train_rows", "test_rows", "train_graph_seeds", "test_graph_seeds", "calibration_seeds",
                    "training_seeds", "test_seeds", "train_inhibitory", "test_inhibitory",
                    "train_weights_exc_ns", "train_weights_inh_ns", "test_weights_exc_ns", "test_weights_inh_ns"):
            exact(a[key], old[key], "ancestor mapping " + key)
        assert str(a["frozen_noise"]) == str(old["selected_candidate"])
        old_p = json.loads(old["parameters_json"].item())
        current_p = json.loads(a["parameters_json"].item())
        old_p["start_s"] = -1.25
        assert old_p == current_p
        area = a["area"]
        train = a["real_train_counts"]
        rw, rc, rg = a["real_train_weights"], a["real_train_conditions"], a["real_train_groups"]
        sw, sc, sg = a["sim_train_weights"], a["sim_train_conditions"], a["sim_train_groups"]
        target = rates(train, area, rw)
        real = dispersion(train, rc, rg, rw, area)
        ctarget, early, late = contrast(train, area, rw, target[2:])
        close(target, a["target_training_rates"], "training target rates")
        close(ctarget, a["target_training_contrast"], "training contrast")
        close(early, a["target_training_early_hz"], "training early rates")
        close(late, a["target_training_late_hz"], "training late rates")
        close(target[2:], a["contrast_normalization_post_hz"], "training-only normalizer")
        close(real["fano"], a["real_training_fano"], "real training Fano")
        candidates, outer = [], []
        all_counts = a["all_mechanism_train_counts"]
        calibration_current, calibration_rate = a["calibration_currents"], a["calibration_rates"]
        for index, name in enumerate(NAMES):
            graph_rates, losses, graph_contrasts, valid = [], [], [], True
            for graph in range(2):
                counts = all_counts[index, graph]
                graph_rates.append(rates(counts, area, sw))
                generated = dispersion(counts, sc, sg, sw, area)
                close(generated["fano"], a["all_mechanism_fano"][index, graph], "candidate Fano")
                close(generated["covariance"], a["all_mechanism_covariance"][index, graph], "candidate covariance")
                valid &= bool(np.all(np.isfinite(generated["fano"])))
                losses.append(fano_w1(real["fano"], generated["fano"], area))
                graph_contrasts.append(contrast(counts, area, sw, target[2:])[0])
            graph_rates, graph_contrasts = np.asarray(graph_rates), np.asarray(graph_contrasts)
            close(graph_rates, a["all_mechanism_rates"][index], "candidate graph rates")
            close(graph_contrasts, a["all_mechanism_contrasts"][index], "candidate graph contrasts")
            measured = graph_rates.mean(0)
            error = abs(measured - target)
            currents = a["all_mechanism_currents"][index]
            close(initialize(target, p, index), calibration_current[index, 0], "mechanism-aware initialization")
            for iteration in range(2):
                previous = None if iteration == 0 else (calibration_rate[index, 0], calibration_current[index, 0])
                expected = current_update(target, calibration_rate[index, iteration], calibration_current[index, iteration], p, previous)
                close(expected, calibration_current[index, iteration + 1], "bounded current correction")
            exact(currents, calibration_current[index, -1], "final current map")
            assert np.all(currents >= BOUNDS[:, 0]) and np.all(currents <= BOUNDS[:, 1])
            row = dict(pair=pair, fold=fold, family=family, mechanism=name,
                rate_closure_pass=bool(np.all(error <= np.maximum(1., .1 * target))), fano_valid=valid,
                training_fano_distance=float(np.mean(losses)),
                contrast_rmse=float(np.sqrt(np.mean((graph_contrasts.mean(0) - ctarget)**2))),
                mean_relative_rate_error=float(np.mean(error / np.maximum(target, 1.))),
                target_contrast_cip=float(ctarget[0]), target_contrast_v3a=float(ctarget[1]),
                fit_contrast_cip=float(graph_contrasts.mean(0)[0]), fit_contrast_v3a=float(graph_contrasts.mean(0)[1]))
            for k, label in enumerate(("baseline_cip", "baseline_v3a", "post_cip", "post_v3a")):
                row["target_" + label + "_hz"], row["fit_" + label + "_hz"] = float(target[k]), float(measured[k])
            for k, label in enumerate(("baseline_cip", "baseline_v3a", "visual_cip", "visual_v3a")):
                row["current_" + label + "_pa"] = float(currents[k])
            candidates.append(row)
        allowance = max(.2, .25 * candidates[0]["training_fano_distance"])
        for row in candidates:
            row["fano_guard_pass"] = row["training_fano_distance"] <= candidates[0]["training_fano_distance"] + allowance
            row["eligible"] = row["rate_closure_pass"] and row["fano_valid"] and row["fano_guard_pass"]
        eligible = [index for index, row in enumerate(candidates) if row["eligible"]]
        selected = min(eligible, key=lambda index: candidates[index]["contrast_rmse"]) if eligible else min(range(5), key=lambda index: candidates[index]["mean_relative_rate_error"])
        assert selected == int(a["selected_mechanism_index"]) and NAMES[selected] == str(a["selected_mechanism"])
        assert bool(a["no_eligible_candidate"]) == (not eligible)
        for index, row in enumerate(candidates):
            row.update(selected=index == selected, no_eligible_candidate=not eligible)
        all_fine = a["all_sim_counts5ms"]
        exact(a["sim_counts5ms"], all_fine[selected], "selected fixed-arm counts")
        exact(a["parent_counts5ms"], all_fine[0], "newly refitted rectangle counts")
        test_real = a["real_counts5ms"].reshape(len(a["real_counts5ms"]), 75, 2, len(area)).sum(2)
        real_stats = dispersion(test_real, a["real_conditions"], a["real_groups"], a["real_weights"], area)
        close(real_stats["fano"], a["real_test_fano"], "held-out real Fano")
        close(real_stats["covariance"], a["real_test_covariance"], "held-out real covariance")
        real_curve = area_curve(test_real, area, a["real_weights"])
        close(real_curve, a["real_area_psth_hz"], "held-out real curve")
        real_c = contrast(test_real, area, a["real_weights"], target[2:])[0]
        for index, name in enumerate(NAMES):
            for graph in range(2):
                prefix = f"mechanism{index}_graph{graph}_"
                steps, trial, unit = [a[prefix + key] for key in ("spike_step", "spike_trial", "spike_unit")]
                times = a[prefix + "spike_time_s"]
                close(times, p.start_s + steps * p.dt_s, "endpoint sparse timestamps", atol=1e-13)
                assert np.all((times >= -.25) & (times < .5))
                assert np.all(a[prefix + "spike_pre_reset_mv"] >= p.threshold_mv)
                identity = trial.astype(np.int64) * len(area) + unit
                order = np.argsort(identity, kind="stable")
                same_unit_trial = identity[order][1:] == identity[order][:-1]
                assert np.all(np.diff(steps[order])[same_unit_trial]
                              >= int(np.ceil(p.refractory_s / p.dt_s - 1e-12)) + 1)
                bins = (steps - round((-.25 - p.start_s) / p.dt_s)) // round(.005 / p.dt_s)
                rebuilt = np.zeros_like(all_fine[index, graph])
                np.add.at(rebuilt, (trial, bins, unit), 1)
                exact(rebuilt, all_fine[index, graph], "all five outer sparse count reconstructions")
                counts = rebuilt.reshape(192, 75, 2, len(area)).sum(2)
                generated = dispersion(counts, a["sim_conditions"], a["sim_groups"], a["sim_weights"], area)
                close(generated["fano"], a["all_sim_test_fano"][index, graph], "outer model Fano")
                close(generated["covariance"], a["all_sim_test_covariance"][index, graph], "outer model covariance")
                curve = area_curve(counts, area, a["sim_weights"])
                close(curve, a["all_sim_area_psth_hz"][index, graph], "outer model PSTH")
                sim_c = contrast(counts, area, a["sim_weights"], target[2:])[0]
                outer.append(dict(pair=pair, fold=fold, family=family, model=name, graph_index=graph,
                    area_psth_rmse_hz=float(np.sqrt(np.mean((curve[25:] - real_curve[25:])**2))),
                    fano_distribution_w1=fano_w1(real_stats["fano"], generated["fano"], area),
                    heldout_contrast_rmse=float(np.sqrt(np.mean((sim_c - real_c)**2)))))
                trace_time = a[prefix + "trace_times_s"]
                resource = a[prefix + "resource_trace"]
                u = RESOURCE_U[index]
                elapsed = np.maximum(trace_time - .05, 0.)
                expected_q = 1 / (1 + u) + (1 - 1 / (1 + u)) * np.exp(-(1 + u) * elapsed / .2)
                close(resource, expected_q, "known-input resource trajectory", atol=6e-8)
                adaptation = a[prefix + "adaptation_trace_pa"]
                assert np.all(adaptation >= 0)
                b = ADAPTATION_B[index]
                if b == 0:
                    exact(adaptation, np.zeros_like(adaptation), "zero adaptation-current state")
                else:
                    # Earlier burn-in events are deliberately not in the sparse
                    # cache. Validate the recurrence from its first scored state
                    # onward, excluding endpoint .5 whose event is not cached.
                    selected_time = (trace_time >= -.25) & (trace_time < .5)
                    scored_time, scored_w = trace_time[selected_time], adaptation[selected_time]
                    increment = np.zeros((len(scored_time) - 1, len(area)))
                    selected_spikes = (trial == 0) & (times > scored_time[0]) & (times <= scored_time[-1])
                    event_time, event_unit = times[selected_spikes], unit[selected_spikes]
                    endpoint = np.searchsorted(scored_time, event_time, side="left")
                    contribution = b * np.exp(-(scored_time[endpoint] - event_time) / .2)
                    np.add.at(increment, (endpoint - 1, event_unit), contribution)
                    expected_w = scored_w[:-1] * np.exp(-np.diff(scored_time)[:, None] / .2) + increment
                    close(scored_w[1:], expected_w, "simulated-spike adaptation recurrence", atol=2e-4)
                assert np.all(a[prefix + "g_exc_trace_ns"] >= 0) and np.all(a[prefix + "g_inh_trace_ns"] >= 0)
        result = dict(file=path.name, sha256=digest, pair=pair, fold=fold, family=family,
                      selected_mechanism=NAMES[selected], no_eligible_candidate=not eligible,
                      candidates=candidates, outer=outer)
    if sha(path) != digest:
        raise RuntimeError("Fit file changed while audited: " + path.name)
    return result


def compare_csv(folder, audited):
    with (folder / "training_candidates.csv").open() as stream:
        rows = {(r["pair"], int(r["fold"]), r["family"], r["mechanism"]): r for r in csv.DictReader(stream)}
    assert len(rows) == 480
    with (folder / "selection.csv").open() as stream:
        choices = {(r["pair"], int(r["fold"]), r["family"]): r for r in csv.DictReader(stream)}
    assert len(choices) == 96
    with (folder / "outer_metrics.csv").open() as stream:
        outer = {(r["pair"], int(r["fold"]), r["family"], r["model"], int(r["graph_index"])): r for r in csv.DictReader(stream)}
    assert len(outer) == 1152
    for record in audited:
        key = record["pair"], record["fold"], record["family"]
        assert choices[key]["selected_mechanism"] == record["selected_mechanism"]
        assert (choices[key]["no_eligible_candidate"] == "True") == record["no_eligible_candidate"]
        for expected in record["candidates"]:
            actual = rows[*key, expected["mechanism"]]
            for column, value in expected.items():
                if isinstance(value, bool):
                    assert (actual[column] == "True") == value, (key, column)
                elif isinstance(value, (int, float)):
                    close(float(actual[column]), value, "candidate CSV " + column)
                else:
                    assert actual[column] == value
        for expected in record["outer"]:
            copies = [expected["model"]]
            if expected["model"] == record["selected_mechanism"]:
                copies.append("selected")
            for model in copies:
                actual = outer[*key, model, expected["graph_index"]]
                for column in ("area_psth_rmse_hz", "fano_distribution_w1", "heldout_contrast_rmse"):
                    close(float(actual[column]), expected[column], "outer CSV " + column)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    parent = json.loads((PARENT / "manifest.json").read_text())
    for path, digest in parent["input_sha256"].items():
        assert sha(path) == digest
    for name, digest in parent["output_fit_sha256"].items():
        assert sha(PARENT / name) == digest
    paths = sorted(args.input_dir.glob("*_fit.npz"))
    if args.final and (len(paths) != 96 or not (args.input_dir / "manifest.json").is_file()):
        raise RuntimeError("Final audit requires all96 caches and completion manifest")
    records, skipped = [], []
    for path in paths:
        try:
            records.append(audit_file(path, parent))
        except (zipfile.BadZipFile, EOFError, FileNotFoundError) as error:
            if args.final:
                raise
            skipped.append(dict(file=path.name, reason="incomplete_inflight_file", detail=str(error)))
    if args.final:
        manifest = json.loads((args.input_dir / "manifest.json").read_text())
        for path, digest in manifest["input_sha256"].items():
            assert sha(path) == digest
        for record in records:
            assert manifest["output_fit_sha256"][record["file"]] == record["sha256"]
        if "resume_source_sha256" in manifest:
            assert sha(manifest["resume_entrypoint"]) == manifest["resume_source_sha256"]
            assert sha(args.input_dir / "resume_provenance.json") == manifest["resume_provenance_sha256"]
            for filename, digest in manifest["initial_completed_fit_sha256"].items():
                assert sha(args.input_dir / filename) == digest
        compare_csv(args.input_dir, records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    phase = "final" if args.final else "partial"
    payload = dict(audit_script_sha256=sha(__file__), stage=phase, audited_files=len(records),
        audited_candidates=5 * len(records), reconstructed_outer_realizations=10 * len(records),
        all_checks_passed=True, skipped_inflight_files=skipped, records=records,
        source_sha256={str(path): sha(path) for path in [Path(__file__).with_name("mechanistic_lif_adaptation.py"),
            Path(lif.__file__), Path(__file__).with_name("mechanistic_lif_fit.py"),
            ROOT / "simulation_network/mechanistic_adaptation_protocol_zh.md"]},
        scope="Read-only independent cached-count/statistic/current/selection audit. No model simulation, parameter update, or candidate rescue. Partial files do not yet have a final adaptation source/output manifest; final audit additionally verifies that manifest and all CSV decisions.")
    (args.output_dir / f"{phase}_audit.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: payload[key] for key in ("stage", "audited_files", "audited_candidates", "reconstructed_outer_realizations", "all_checks_passed", "skipped_inflight_files")}))


if __name__ == "__main__":
    main()
