"""Forecast autonomous 200–500 ms spikes from observed counts ending at 100 ms."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT, load
from simulation_gain_persistence import persistence_profile
from simulation_joint_fit import BIN, empirical_data, generated_spikes, nested_splits, response_provider, sha256, simulated_arrays, write_table
from simulation_population_gain import covariance_error, fano_error, population_modes
from simulation_prestimulus_initialization import energy_score, expected_prestimulus, posterior, prestimulus_counts, sample_latent
from simulation_short_history import observed_grid, simulated_grid
from simulation_spike_agreement import compare, score_rows
from simulation_timing_refinement import adjust_schedule, read_csv
from simulation_unit_gain import adjusted_dispersion, trial_model
from two_area_spiking import Parameters
from two_area_spiking_history import simulate

BASE = ROOT / "results/simulation_network"
OUT = BASE / "early_initialization"
EARLY_STRENGTHS = (0., .125, .25)
METHODS = ("prior", "pre_only", "early_only", "pre_and_early")
REPLICATES = 4
SCORE_START, SCORE_STOP = 200, 500
GUARDS = dict(covariance_error=.06, fano_error=.025, unit_psth_rmse_hz=.15, relative_count_error=.01)
GRID_START = 20 + SCORE_START


def joint_posterior(pre, early, mu_pre, mu_early, base_transform, early_transform, sd, pre_strength, early_strength):
    if early_strength == 0.:
        return posterior(pre, mu_pre, base_transform, sd, pre_strength)
    ntrial, nunit = pre.shape
    observation = np.column_stack((pre, early))
    design = np.column_stack((base_transform * sd, early_transform * sd))
    temper = np.r_[np.full(nunit, pre_strength), np.full(nunit, early_strength)]
    log_mu = np.log(np.column_stack((mu_pre, mu_early))) - .5 * np.sum(design ** 2, axis=0)
    mean = np.zeros_like(pre)

    def evaluate(value):
        eta = log_mu + value @ design
        rate = np.exp(eta)
        objective = .5 * np.sum(value ** 2, axis=1) + np.sum(temper * (rate - observation * eta), axis=1)
        return rate, objective

    for _ in range(40):
        rate, objective = evaluate(mean)
        gradient = mean + ((rate - observation) * temper) @ design.T
        precision = np.eye(nunit) + np.einsum("ik,rk,jk->rij", design, rate * temper, design)
        if np.max(np.abs(gradient)) < 1e-7:
            return mean, np.linalg.cholesky(precision)
        direction = np.linalg.solve(precision, gradient[..., None])[..., 0]
        step = np.ones(ntrial)
        for _ in range(25):
            candidate = mean - step[:, None] * direction
            _, proposed = evaluate(candidate)
            accepted = proposed <= objective + 1e-10
            if accepted.all():
                mean = candidate
                break
            step[~accepted] *= .5
        else:
            raise RuntimeError("Joint count posterior line search failed")
    raise RuntimeError("Joint count posterior did not converge")


def future_counts(grid):
    future = grid[:, :, GRID_START:]
    return future.reshape(*future.shape[:2], 60, 5).sum(axis=-1).astype(float)


def future_statistics(counts, condition, group, weights, area):
    total = counts.sum(axis=2)
    result = adjusted_dispersion(total, condition, group, weights, area)
    result["curve"] = np.einsum("r,rut->ut", weights / weights.sum(), counts) / BIN
    return result


def future_scores(real, simulated):
    return dict(covariance_error=covariance_error(real["covariance"], simulated["covariance"]),
                fano_error=fano_error(real, simulated),
                unit_psth_rmse_hz=float(np.sqrt(np.mean((simulated["curve"] - real["curve"]) ** 2))),
                relative_count_error=float(abs(simulated["mean"].sum() / real["mean"].sum() - 1.)))


def count_scale(total, weights, train):
    mean = np.average(total[train], axis=0, weights=weights[train])
    return np.sqrt(np.average((total[train] - mean) ** 2, axis=0, weights=weights[train]) + 1.)


def cropped_future(spikes):
    output = []
    for trial in spikes:
        row = []
        for times in trial:
            ticks = np.rint(times * 30000).astype(np.int64)
            row.append(ticks[(ticks >= 6000) & (ticks < 15000)] / 30000.)
        output.append(row)
    return output


def run_pair(job):
    index, names, ancestor, v7_rows, out = job
    pair, tag = "/".join(names), "_".join(names)
    sessions = [load(name) for name in names]
    for session in sessions:
        if session["sha256"] != ancestor["source_sha256"][session["name"]]:
            raise ValueError(f"Recording {session['name']} differs from V11")
    data = empirical_data(sessions)
    grid, pre = observed_grid(data["spikes"]), prestimulus_counts(data["spikes"])
    early = grid[:, :, 20:120].sum(axis=2).astype(float)
    recorded_future = future_counts(grid)
    actual_totals = recorded_future.sum(axis=2)
    weights = data["weights"]
    real_spikes = cropped_future(data["spikes"])
    conditions = np.unique(sessions[0]["cond"], axis=0)
    _, slant = np.unique(conditions[:, 0], return_inverse=True)
    _, distance = np.unique(conditions[:, 2], return_inverse=True)
    composite = slant * 3 + distance
    rows, training, events, diagnostics, inner_rows, count_rows = [[] for _ in range(6)]
    totals = {method: [] for method in (*METHODS, "selected", "real_repeat")}
    input_hashes = {}
    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        directories = ("joint_fit", "unit_gain", "phase_gain", "short_history", "history_homeostasis", "slant_timing", "prestimulus_initialization")
        paths = [BASE / name / filename for name in directories]
        input_hashes[filename] = {name: sha256(path) for name, path in zip(directories, paths)}
        for key, path in zip(("v3", "v4", "v6"), paths[:3]):
            if sha256(path) != ancestor["input_fits_sha256"][filename][key]:
                raise ValueError(f"Fit ancestry differs for {filename}")
        split = nested_splits(data["groups"], fold)
        train, test = split["outer_train"], split["outer_test"]
        with np.load(paths[0]) as v3, np.load(paths[1]) as v4, np.load(paths[2]) as v6, np.load(paths[3]) as v9, np.load(paths[4]) as v10, np.load(paths[5]) as v11, np.load(paths[6]) as v13:
            if v13["v11_fit_sha256"].item() != sha256(paths[5]):
                raise ValueError("V13 fit ancestry differs")
            for fit in (v9, v10, v11, v13):
                np.testing.assert_array_equal(fit["train_rows"], np.flatnonzero(train))
            if v11["v10_fit_sha256"].item() != sha256(paths[4]) or v10["v9_fit_sha256"].item() != sha256(paths[3]):
                raise ValueError("Timing/recovery fit ancestry differs")
            params = Parameters(**json.loads(v3["parameters_json"].item()))
            candidate = {key: v3[key].item() for key in ("candidate", "gain_log_sd", "cross_scale")}
            network = {key: v3[key] for key in ("weights", "area", "labels")}
            area = network["area"]
            network["stimulus_latency_s"] = np.zeros(len(area))
            fitted = {key: v4[key] for key in ("baseline", "gain", "offsets")}
            eta, sd = v4["eta"], v4["unit_gain_log_sd"]
            base_mode, phase = v6["baseline_covariance"], v6["phase_covariance"]
            factors, kernel, rate, shape = v9["v8_timing_factors"], v10["log_recovery"], v10["rate_correction"], v11["timing_correction"]
            pre_strength = float(v13["strength"])
            if not factors.size:
                factors = None
            if not kernel.size:
                kernel = None
            if rate.size:
                factors = np.broadcast_to(rate, (3, *rate.shape)) if factors is None else factors * rate
            if shape.size:
                factors = (np.ones_like(shape) if factors is None else np.tile(factors, (4, 1, 1))) * shape
                factor_ids = composite
            else:
                factor_ids = distance
        fold_seed = params.seed + index * 10000 + fold * 100
        response = response_provider(eta)
        persistence = float(v7_rows[pair, fold, 0]["persistence"])
        base_transform = population_modes(np.eye(len(area)), area, base_mode)
        early_transform = population_modes(np.eye(len(area)), area, phase[0])

        def inference(mask, pre_info, early_info):
            mu_pre = expected_prestimulus(pre, data["cond"], data["groups"], weights, mask)
            mu_early = expected_prestimulus(early, data["cond"], data["groups"], weights, mask)
            return joint_posterior(pre, early, mu_pre, mu_early, base_transform, early_transform, sd, pre_info, early_info)

        def draw(mask, information, offset):
            pre_info, early_info, fit = information
            condition, group, weight = data["cond"][mask], data["groups"][mask], weights[mask]
            gain_seed = fold_seed + 725000 + offset
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            noise = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            mean, chol = fit
            normal = sample_latent(noise, mean[mask], chol[mask], pre_info + early_info)
            innovation = np.random.default_rng(gain_seed + 2000000).normal(size=(len(normal), 2))
            gains, times = persistence_profile(normal, innovation, area, sd, base_mode, phase, params, persistence)
            gains, times = adjust_schedule(gains, times, factors, factor_ids[condition], params)
            result = simulate(model, params, gains, times, seed=fold_seed + offset, response_envelope=response, log_recovery=kernel)
            counts = future_counts(simulated_grid(result, params, len(group), len(area)))
            statistics = future_statistics(counts, condition, group, weight, area)
            latent_second = np.average(normal ** 2, axis=0, weights=weight).mean()
            return counts.sum(axis=2), statistics, result, float(latent_second)

        inner_scale = count_scale(actual_totals, weights, split["inner_train"])
        inner_checks = []
        for strength in EARLY_STRENGTHS:
            info = pre_strength, strength, inference(split["inner_train"], pre_strength, strength)
            predictions = [draw(split["inner_validation"], info, 46000 + rep)[0] for rep in range(2)]
            inner_checks.append((strength, energy_score(predictions, actual_totals[split["inner_validation"]],
                                                       inner_scale, weights[split["inner_validation"]])))
        selected_strength = min(inner_checks, key=lambda r: r[1])[0]
        inner_rows.extend(dict(pair=pair, fold=fold, strength=s, energy_score=value, selected=s == selected_strength)
                          for s, value in inner_checks)
        info_levels = ((0., 0.), (pre_strength, 0.), (0., selected_strength), (pre_strength, selected_strength))
        information = {name: (p, e, inference(train, p, e)) for name, (p, e) in zip(METHODS, info_levels)}
        real_train = future_statistics(recorded_future[train], data["cond"][train], data["groups"][train], weights[train], area)
        full_scale = count_scale(actual_totals, weights, train)
        checks = []
        for name, info in information.items():
            generated = [draw(train, info, 48000 + rep) for rep in range(2)]
            scores = [future_scores(real_train, result[1]) for result in generated]
            checks.append(dict(candidate=name,
                count_energy_score=energy_score([r[0] for r in generated], actual_totals[train], full_scale, weights[train]),
                **{key: np.mean([r[key] for r in scores]) for key in scores[0]}))
        for row in checks:
            row["eligible"] = all(row[key] <= checks[0][key] + margin for key, margin in GUARDS.items())
        winner = min((r for r in checks if r["eligible"]), key=lambda r: r["count_energy_score"])
        choice = winner["candidate"]
        training.extend(dict(pair=pair, fold=fold, selected=r is winner, **r) for r in checks)
        np.savez_compressed(out / filename, candidate=choice, early_strength=selected_strength, pre_strength=pre_strength,
                            posterior_mean=information[choice][2][0][test],
                            precision_cholesky=information[choice][2][1][test],
                            train_rows=np.flatnonzero(train), test_rows=np.flatnonzero(test))
        real_test = future_statistics(recorded_future[test], data["cond"][test], data["groups"][test], weights[test], area)
        per_method_events = {name: [] for name in (*METHODS, "selected")}
        per_method_counts = {name: [] for name in (*METHODS, "selected")}
        for name, info in information.items():
            for realization in range(REPLICATES):
                predicted, stats, result, latent_second = draw(test, info, 5000 + realization)
                identity = dict(pair=pair, fold=fold, realization=realization, method=name)
                row = dict(identity, **future_scores(real_test, stats), latent_second_moment=latent_second,
                           population_psth_rmse_hz=float(np.mean([np.sqrt(np.mean((stats["curve"][area == a].mean(axis=0) -
                                                                                real_test["curve"][area == a].mean(axis=0)) ** 2)) for a in (0, 1)])),
                           simulated_spikes=float(weights[test] @ predicted.sum(axis=1)),
                           real_spikes=float(weights[test] @ actual_totals[test].sum(axis=1)))
                simulated = cropped_future(generated_spikes(result, len(predicted), len(area)))
                matches = compare(((real_spikes[i], synthetic, weights[i] / REPLICATES)
                                   for i, synthetic in zip(np.flatnonzero(test), simulated)), area)
                for version in ((name, "selected") if name == choice else (name,)):
                    rows.append(dict(row, method=version))
                    per_method_events[version].append(matches)
                    per_method_counts[version].append(predicted)
                    diagnostics.append(dict(identity, method=version, latent_second_moment=latent_second))
        for name in per_method_counts:
            predicted = per_method_counts[name]
            average = np.mean(predicted, axis=0)
            count_rows.append(dict(pair=pair, fold=fold, method=name,
                count_energy_score=energy_score(predicted, actual_totals[test], full_scale, weights[test]),
                count_rmse=float(np.sqrt(np.average((average - actual_totals[test]) ** 2, axis=0, weights=weights[test]).mean()))))
            pooled = np.sum(per_method_events[name], axis=(0, 1))
            totals[name].append(pooled)
            events.extend(score_rows(dict(pair=pair, fold=fold, method=name), pooled))
        first, last = np.unique(data["groups"][test])
        repeat = compare(((real_spikes[i], real_spikes[j], weights[i] * weights[j])
                          for c in range(96)
                          for i in np.flatnonzero(test & (data["groups"] == first) & (data["cond"] == c))
                          for j in np.flatnonzero(test & (data["groups"] == last) & (data["cond"] == c))), area).sum(axis=0)
        totals["real_repeat"].append(repeat)
        print(pair, fold, choice, "early strength", selected_strength, flush=True)
    return rows, training, events, diagnostics, inner_rows, count_rows, totals, input_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    if out.resolve() != OUT.resolve() and out.is_dir() and any(out.iterdir()):
        raise ValueError("Choose an empty custom output directory")
    v7_path, parent_path = [BASE / name / "manifest.json" for name in ("gain_persistence", "prestimulus_initialization")]
    ancestor, parent = [json.loads(p.read_text()) for p in (v7_path, parent_path)]
    dependencies = parent["dependency_sha256"] | {"simulation_prestimulus_initialization.py": parent["script_sha256"]}
    for filename, digest in dependencies.items():
        if sha256(ROOT / "analysis" / filename) != digest:
            raise ValueError(f"Dependency {filename} differs")
    v7_metrics = v7_path.parent / "pair_metrics.csv"
    v7_rows = {(r["pair"], int(r["fold"]), int(r["realization"])): r for r in read_csv(v7_metrics) if r["method"] == "v7"}
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, names, ancestor, v7_rows, out) for i, names in enumerate(PAIRS)]
    if args.jobs == 1:
        results = list(map(run_pair, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(run_pair, jobs))
    for i, name in enumerate(("future_metrics", "training_selection", "event_folds", "gain_diagnostics", "inner_selection", "count_metrics")):
        write_table(out / f"{name}.csv", [row for result in results for row in result[i]])
    pooled = []
    for method in (*METHODS, "selected", "real_repeat"):
        values = [np.sum(result[6][method], axis=0) for result in results]
        for pair, value in zip([*["/".join(names) for names in PAIRS], "all"], [*values, np.sum(values, axis=0)]):
            pooled.extend(score_rows(dict(pair=pair, method=method), value))
    write_table(out / "event_summary.csv", pooled)
    manifest = dict(script_sha256=sha256(__file__), dependency_sha256=dependencies,
        input_sha256={str(path.relative_to(ROOT)): sha256(path) for path in (v7_path, v7_metrics, parent_path)},
        input_fits_sha256={name: value for result in results for name, value in result[7].items()},
        origin_ms=100, score_ms=[200, 500], early_temperatures=EARLY_STRENGTHS, replicates=REPLICATES,
        guardrails=GUARDS,
        state="Working joint Poisson count observation of native Gaussian trial gain. PRE-500..0 and EARLY0..100 counts only.",
        selection="Fixed V13 pre strength. Early temperature picked on2inner-validation groups with inner4-only expectations/count scale. "
                  "Frozen V11 geometry uses outer6. Fresh outer-training future count-energy and covariance/Fano/PSTH/count guards choose among4arms.",
        observations="Both early and future counts use exact30k ticks/1ms bins. Late innovation remains independent. "
                     "The 0..20ms ramp is approximated by the fixed early-phase transform in the count likelihood.",
        dynamics="Latent gain initialization only; the model simulates its own burn-in and first200ms. Real post100 history is never supplied.",
        scope="Same-row autonomous future scoring, different window from previous0..500ms F1. Previously explored folds, one animal.")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
