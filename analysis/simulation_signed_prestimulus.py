"""Condition native V11 gains on conservative signed prestimulus predictors."""

import argparse
import json
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT, load
from simulation_gain_persistence import persistence_profile
from simulation_joint_fit import (
    BIN, CENTERS, POST, empirical_data, generated_spikes, nested_splits, response_provider, sha256,
    simulated_arrays, weighted_cdf, write_table,
)
from simulation_phase_gain import paired_results, statistics
from simulation_population_gain import population_modes
from simulation_short_history import age_statistics, history_scores, observed_grid, simulated_grid
from simulation_slant_timing import condition_curves, grouped_scores
from simulation_spike_agreement import compare, crop, score_rows
from simulation_timing_refinement import adjust_schedule, distance_curves, read_csv, timing_scores
from simulation_unit_gain import trial_model
from two_area_spiking import Parameters
from two_area_spiking_history import simulate

BASE = ROOT / "results/simulation_network"
OUT = BASE / "signed_prestimulus"
ALPHAS = (0., .5, 1.)
VARIANCE_BUDGET = .25
MIN_STABILITY = .8
SLOPE_SE_SHRINK = 1.5
REPLICATES = 4
GUARDS = dict(early_covariance_error=.05, full_covariance_error=.05, adjusted_fano_error=.025,
              absolute_rate_error=.01, unit_psth_rmse_hz=.12, short_isi_cdf_error=.002)
METHODS = ("prior", "v13", "signed_proposal")


from simulation_prestimulus_initialization import (
    energy_score, expected_prestimulus, posterior, prestimulus_counts, sample_latent,
)
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals



def symmetric_root(matrix):
    values, vectors = np.linalg.eigh(matrix)
    if np.min(values) < -1e-8:
        raise ValueError("Conditional covariance must be positive semidefinite")
    return (vectors * np.sqrt(np.maximum(values, 0.))) @ vectors.T


def signed_mapping(pre, totals, data, train, area, phase, sd, persistence):
    """Fit one conservative count slope per unit and map it to frozen native geometry."""
    weights = data["weights"]
    condition, group = data["cond"], data["groups"]
    expected = expected_prestimulus(pre, condition, group, weights, train)
    residual = pre - expected
    center = np.average(residual[train], axis=0, weights=weights[train])
    scale = np.sqrt(np.average((residual[train] - center) ** 2, axis=0, weights=weights[train]) + .25)
    features = np.clip((residual - center) / scale, -4., 4.)
    features -= np.average(features[train], axis=0, weights=weights[train])
    feature_covariance = np.einsum("r,ri,rj->ij", weights[train] / weights[train].sum(),
                                    features[train], features[train])
    nunit = pre.shape[1]
    cells, cc, gg, ww = collapse_group_condition_cells(
        np.column_stack((pre[train], totals[train])), condition[train], group[train], weights[train])

    def slope(take):
        adjusted = condition_group_residuals(cells[take], cc[take], gg[take], ww[take])
        x, y = adjusted[:, :nunit], adjusted[:, nunit:]
        xx = np.sum(x ** 2, axis=0)
        beta = np.sum(x * y, axis=0) / np.maximum(xx, .1)
        return beta, x, y, xx

    beta, x, y, xx = slope(np.ones(len(cells), dtype=bool))
    known = np.unique(gg)
    partitions = [subset for subset in combinations(known, len(known) // 2) if known[0] in subset]
    signs = []
    for subset in partitions:
        take = np.isin(gg, subset)
        signs.append((np.sign(slope(take)[0]) == np.sign(beta))
                     & (np.sign(slope(~take)[0]) == np.sign(beta)))
    stability = np.mean(signs, axis=0)
    dof = (len(np.unique(cc)) - 1) * (len(known) - 1) - 1
    se = np.sqrt(np.sum((y - x * beta) ** 2, axis=0) / (max(dof, 1) * np.maximum(xx, .1)))
    shrunk = np.where(stability >= MIN_STABILITY,
                      np.sign(beta) * np.maximum(np.abs(beta) - SLOPE_SE_SHRINK * se, 0.), 0.)
    mean_count = np.average(totals[train], axis=0, weights=weights[train])
    amplitude = shrunk * scale / np.maximum(mean_count, 1.)
    # The effective native-to-log-gain map uses the frozen phase transforms,
    # weighted by the unit's training early/total count share.
    early = data["counts"][train][:, :, (CENTERS >= 0) & (CENTERS < .15)].sum(axis=2)
    share = np.clip(np.average(early, axis=0, weights=weights[train]) / np.maximum(mean_count, .1), .05, .95)
    modes = np.column_stack((area == 0, area == 1))
    modes = modes / np.sqrt(modes.sum(axis=0))
    retained = np.eye(nunit) + (persistence - 1.) * modes @ modes.T
    early_transform = population_modes(np.eye(nunit), area, phase[0]) * sd
    late_transform = retained @ population_modes(np.eye(nunit), area, phase[1]) * sd
    effective = early_transform * share + late_transform * (1. - share)
    mapping = np.diag(amplitude) @ np.linalg.pinv(effective, rcond=.05)
    predicted_covariance = mapping.T @ feature_covariance @ mapping
    values, vectors = np.linalg.eigh(predicted_covariance)
    reduction = np.minimum(1., np.sqrt(VARIANCE_BUDGET / np.maximum(values, 1e-12)))
    mapping = mapping @ ((vectors * reduction) @ vectors.T)
    predicted_covariance = mapping.T @ feature_covariance @ mapping
    diagnostics = dict(beta=beta, shrunk_beta=shrunk, stability=stability, se=se, amplitude=amplitude)
    return features, mapping, predicted_covariance, diagnostics


def signed_sample(normal, features, mapping, covariance, alpha):
    if alpha == 0.:
        return normal
    residual_root = symmetric_root(np.eye(normal.shape[1]) - alpha ** 2 * covariance)
    return alpha * features @ mapping + normal @ residual_root


def run_pair(job):
    pair_index, names, ancestor, v7_rows, previous_metrics, previous_counts, out = job
    pair, tag = "/".join(names), "_".join(names)
    sessions = [load(name) for name in names]
    for session in sessions:
        if session["sha256"] != ancestor["source_sha256"][session["name"]]:
            raise ValueError(f"Recording {session['name']} differs from V11")
    data = empirical_data(sessions)
    pre, grid, spikes = prestimulus_counts(data["spikes"]), observed_grid(data["spikes"]), crop(data["spikes"])
    weights = data["weights"]
    conditions = np.unique(sessions[0]["cond"], axis=0)
    _, slant = np.unique(conditions[:, 0], return_inverse=True)
    _, distance = np.unique(conditions[:, 2], return_inverse=True)
    composite = slant * 3 + distance
    outputs, areas, events, training, count_rows, gain_rows, inner_rows, coefficient_rows = [[] for _ in range(8)]
    totals = {name: [] for name in (*METHODS, "selected")}
    fit_hashes = {}
    for fold in range(4):
        filename = f"{tag}_fold{fold}_fit.npz"
        paths = [BASE / directory / filename for directory in
                 ("joint_fit", "unit_gain", "phase_gain", "short_history", "history_homeostasis", "slant_timing")]
        fit_hashes[filename] = {key: sha256(path) for key, path in zip(("v3", "v4", "v6", "v9", "v10", "v11"), paths)}
        for key in ("v3", "v4", "v6"):
            if fit_hashes[filename][key] != ancestor["input_fits_sha256"][filename][key]:
                raise ValueError(f"Earlier fit {filename} differs")
        split = nested_splits(data["groups"], fold)
        train_mask, test_mask = split["outer_train"], split["outer_test"]
        with np.load(paths[0]) as v3, np.load(paths[1]) as v4, np.load(paths[2]) as v6, np.load(paths[3]) as v9, np.load(paths[4]) as v10, np.load(paths[5]) as v11:
            if (v11["v10_fit_sha256"].item() != fit_hashes[filename]["v10"]
                    or v10["v9_fit_sha256"].item() != fit_hashes[filename]["v9"]):
                raise ValueError(f"V11 fit ancestry differs for {filename}")
            for fit in (v9, v10, v11):
                np.testing.assert_array_equal(fit["train_rows"], np.flatnonzero(train_mask))
            np.testing.assert_array_equal(v6["test_rows"], np.flatnonzero(test_mask))
            params = Parameters(**json.loads(v3["parameters_json"].item()))
            candidate = {key: v3[key].item() for key in ("candidate", "gain_log_sd", "cross_scale")}
            network = {key: v3[key] for key in ("weights", "area", "labels")}
            area = network["area"]
            network["stimulus_latency_s"] = np.zeros(len(area))
            fitted = {key: v4[key] for key in ("baseline", "gain", "offsets")}
            eta, sd = v4["eta"], v4["unit_gain_log_sd"]
            baseline, phase = v6["baseline_covariance"], v6["phase_covariance"]
            factors, kernel, rate, shape = (v9["v8_timing_factors"], v10["log_recovery"],
                                            v10["rate_correction"], v11["timing_correction"])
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
        fold_seed = params.seed + 10000 * pair_index + 100 * fold
        response = response_provider(eta)
        persistence = float(v7_rows[pair, fold, 0]["persistence"])
        previous_file = BASE / "prestimulus_initialization" / filename
        with np.load(previous_file) as previous:
            if previous["v11_fit_sha256"].item() != fit_hashes[filename]["v11"]:
                raise ValueError("V13 fit ancestry differs")
            np.testing.assert_array_equal(previous["train_rows"], np.flatnonzero(train_mask))
            previous_strength = float(previous["strength"])
            expected = previous["expected_pre"]
        fit_hashes[filename]["v13"] = sha256(previous_file)
        transform = population_modes(np.eye(len(area)), area, baseline)
        legacy_posterior = posterior(pre, expected, transform, sd, previous_strength)
        observed_totals = data["counts"][:, :, POST].sum(axis=2)
        inner_fit = signed_mapping(pre, observed_totals, data, split["inner_train"], area, phase, sd, persistence)
        full_fit = signed_mapping(pre, observed_totals, data, train_mask, area, phase, sd, persistence)
        scale = np.sqrt(np.average((observed_totals[train_mask] -
                        np.average(observed_totals[train_mask], axis=0, weights=weights[train_mask])) ** 2,
                        axis=0, weights=weights[train_mask]) + 1.)
        inner_train = split["inner_train"]
        inner_center = np.average(observed_totals[inner_train], axis=0, weights=weights[inner_train])
        inner_scale = np.sqrt(np.average((observed_totals[inner_train] - inner_center) ** 2,
                                         axis=0, weights=weights[inner_train]) + 1.)

        def inputs(mask):
            target = statistics(data["counts"][mask], data["cond"][mask], data["groups"][mask], weights[mask], area)
            rates = distance_curves(data["counts"][mask], distance[data["cond"][mask]], weights[mask])
            grouped = condition_curves(data["counts"][mask], composite[data["cond"][mask]], weights[mask])
            ages = age_statistics(grid[mask], weights[mask])
            return target, rates, grouped, ages

        real_train, rates_train, grouped_train, ages_train = inputs(train_mask)

        def draw(mask, name, offset, testing=False, inner=False, alpha=1.):
            condition, group, weight = data["cond"][mask], data["groups"][mask], weights[mask]
            gain_seed = fold_seed + (725000 if testing else 1050000) + offset
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            original_normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            if name == "v13":
                mean, chol = legacy_posterior
                normal = sample_latent(original_normal, mean[mask], chol[mask], previous_strength)
            elif name == "signed_proposal":
                features, mapping, covariance, _ = inner_fit if inner else full_fit
                normal = signed_sample(original_normal, features[mask], mapping, covariance, alpha)
            else:
                normal = original_normal
            innovation = np.random.default_rng(gain_seed + 2000000).normal(size=(len(normal), 2))
            gains, times = persistence_profile(normal, innovation, area, sd, baseline, phase, params, persistence)
            gains, times = adjust_schedule(gains, times, factors, factor_ids[condition], params)
            result = simulate(model, params, gains, times, seed=fold_seed + offset, response_envelope=response, log_recovery=kernel)
            counts, first = simulated_arrays(result, len(group), len(area), params)
            stats = statistics(counts, condition, group, weight, area)
            ages = age_statistics(simulated_grid(result, params, len(group), len(area)), weight)
            rates = distance_curves(counts, distance[condition], weight)
            grouped = condition_curves(counts, composite[condition], weight)
            baseline_gain = np.exp(population_modes(normal, area, baseline) * sd - .5 * sd ** 2)
            diagnostic = dict(latent_mean=float(np.average(normal, axis=0, weights=weight).mean()),
                              latent_second_moment=float(np.average(normal ** 2, axis=0, weights=weight).mean()),
                              baseline_gain_mean=float(np.average(baseline_gain, axis=0, weights=weight).mean()))
            return counts[:, :, POST].sum(axis=2), stats, ages, rates, grouped, first, result, diagnostic

        inner_checks = []
        validation = split["inner_validation"]
        for alpha in ALPHAS:
            values = [draw(validation, "signed_proposal", 42000 + rep, inner=True, alpha=alpha)[0]
                      for rep in range(REPLICATES)]
            score = energy_score(values, observed_totals[validation], inner_scale, weights[validation])
            inner_checks.append((alpha, score))
        chosen_alpha = min(inner_checks, key=lambda x: x[1])[0]
        checks = []
        for name in METHODS:
            draws = [draw(train_mask, name, 44000 + rep, alpha=chosen_alpha) for rep in range(REPLICATES)]
            rows = [timing_scores(real_train, d[1], rates_train, d[3]) | history_scores(ages_train, d[2])
                    | grouped_scores(grouped_train, d[4]) for d in draws]
            checks.append(dict(candidate=name, alpha=chosen_alpha if name == "signed_proposal" else 0.,
                               count_energy_score=energy_score([d[0] for d in draws], observed_totals[train_mask], scale, weights[train_mask]),
                               **{key: np.mean([r[key] for r in rows]) for key in rows[0]}))
        reference = checks[1]
        for row in checks:
            row["eligible"] = all(row[key] <= reference[key] + allowance for key, allowance in GUARDS.items())
        proposal = checks[2]
        choice = ("signed_proposal" if chosen_alpha > 0. and proposal["eligible"]
                  and proposal["count_energy_score"] <= reference["count_energy_score"] else "v13")
        training.extend(dict(pair=pair, fold=fold, selected=r["candidate"] == choice,
                             inner_alpha=chosen_alpha, **r) for r in checks)
        for alpha, score in inner_checks:
            inner_rows.append(dict(pair=pair, fold=fold, alpha=alpha, count_energy_score=score,
                                   selected=alpha == chosen_alpha))
        features, mapping, covariance, coefficients = full_fit
        coefficient_rows.extend(dict(pair=pair, fold=fold, unit=label,
            **{key: float(value[u]) for key,value in coefficients.items()})
            for u,label in enumerate(network["labels"]))
        np.savez_compressed(out / filename, candidate=choice, alpha=chosen_alpha, mapping=mapping,
                            predicted_native_covariance=covariance, features=features, train_rows=np.flatnonzero(train_mask),
                            v13_fit_sha256=fit_hashes[filename]["v13"])

        actual, rates_test, grouped_test, ages_test = inputs(test_mask)
        cdf = weighted_cdf(data["first"][test_mask], weights[test_mask])
        same_row_spikes = [spikes[i] for i in np.flatnonzero(test_mask)]
        fold_events = {name: [] for name in (*METHODS, "selected")}
        heldout_counts = {name: [] for name in (*METHODS, "selected")}
        for name in METHODS:
            for rep in range(REPLICATES):
                d = draw(test_mask, name, 5000 + rep, True, alpha=chosen_alpha)
                counts, stats, ages, rates, grouped, first, result, diagnostic = d
                identity = dict(pair=pair, fold=fold, realization=rep, method=name)
                row, area_stats, _ = paired_results(actual, stats, cdf, first,
                    (data["cond"][test_mask], data["groups"][test_mask], weights[test_mask]), area, names, result, identity)
                row.update(timing_scores(actual, stats, rates_test, rates) | history_scores(ages_test, ages) | grouped_scores(grouped_test, grouped))
                if name in ("prior", "v13"):
                    prior_name = "prior" if name == "prior" else "selected"
                    old = previous_metrics[pair, fold, rep, prior_name]
                    for metric in row.keys() & old.keys() - identity.keys():
                        np.testing.assert_allclose(row[metric], float(old[metric]), rtol=0., atol=1e-11)
                simulated = crop(generated_spikes(result, len(counts), len(area)))
                matches = compare(((recorded, synthetic, .25 * w) for recorded, synthetic, w
                                   in zip(same_row_spikes, simulated, weights[test_mask])), area)
                for version in ((name, "selected") if name == choice else (name,)):
                    outputs.append(dict(row, method=version))
                    areas.extend(dict(x, method=version) for x in area_stats)
                    gain_rows.append(dict(identity, method=version, **diagnostic))
                    fold_events[version].append(matches)
                    heldout_counts[version].append(counts)
        for name in heldout_counts:
            values = heldout_counts[name]
            score = energy_score(values, observed_totals[test_mask], scale, weights[test_mask])
            average = np.mean(values, axis=0)
            count_rows.append(dict(pair=pair, fold=fold, method=name, count_energy_score=score,
                count_rmse=float(np.sqrt(np.average((average-observed_totals[test_mask])**2,axis=0,weights=weights[test_mask]).mean())),
                count_mae=float(np.average(np.abs(average-observed_totals[test_mask]),axis=0,weights=weights[test_mask]).mean())))
            total = np.sum(fold_events[name], axis=(0, 1))
            totals[name].append(total)
            events.extend(score_rows(dict(pair=pair, fold=fold, method=name), total))
        for name in ("prior", "v13"):
            old_name = "prior" if name == "prior" else "selected"
            old = previous_counts[pair, fold, old_name]
            fresh = next(r for r in count_rows if r["pair"] == pair and r["fold"] == fold and r["method"] == name)
            for metric in ("count_energy_score", "count_rmse", "count_mae"):
                np.testing.assert_allclose(fresh[metric], float(old[metric]), rtol=0., atol=1e-11)
        print(pair, fold, choice, "inner alpha", chosen_alpha, flush=True)
    return outputs, areas, events, training, count_rows, gain_rows, inner_rows, coefficient_rows, totals, fit_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1,5), default=1)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    if out.resolve() != OUT.resolve() and out.is_dir() and any(out.iterdir()):
        raise ValueError("Choose an empty custom output directory")
    parent_dir = BASE / "prestimulus_initialization"
    parent_manifest = json.loads((parent_dir / "manifest.json").read_text())
    dependencies = parent_manifest["dependency_sha256"] | {
        "simulation_prestimulus_initialization.py": parent_manifest["script_sha256"]}
    for filename, digest in dependencies.items():
        if sha256(ROOT / "analysis" / filename) != digest:
            raise ValueError(f"Dependency {filename} differs from V13")
    v7_path = BASE / "gain_persistence" / "manifest.json"
    ancestor = json.loads(v7_path.read_text())
    v7_metrics = v7_path.parent / "pair_metrics.csv"
    v7_rows = {(r["pair"],int(r["fold"]),int(r["realization"])):r
               for r in read_csv(v7_metrics) if r["method"] == "v7"}
    previous_metrics = {(r["pair"],int(r["fold"]),int(r["realization"]),r["method"]):r
                        for r in read_csv(parent_dir / "pair_metrics.csv")}
    previous_counts = {(r["pair"],int(r["fold"]),r["method"]):r
                       for r in read_csv(parent_dir / "count_metrics.csv")}
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(i,names,ancestor,v7_rows,previous_metrics,previous_counts,out) for i,names in enumerate(PAIRS)]
    if args.jobs == 1:
        results = list(map(run_pair,jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(run_pair,jobs))
    for i,name in enumerate(("pair_metrics","area_metrics","event_folds","training_selection","count_metrics",
                             "gain_diagnostics","inner_selection","coefficients")):
        write_table(out / f"{name}.csv",[r for result in results for r in result[i]])
    pooled = []
    for method in (*METHODS,"selected"):
        values = [np.sum(r[8][method],axis=0) for r in results]
        for pair,value in zip([*["/".join(names) for names in PAIRS],"all"],[*values,np.sum(values,axis=0)]):
            pooled.extend(score_rows(dict(pair=pair,method=method),value))
    old_events = {(r["pair"],r["method"],int(r["tolerance_ms"])):r for r in read_csv(parent_dir / "event_summary.csv")}
    for row in pooled:
        if row["method"] in ("prior","v13"):
            old_name = "prior" if row["method"] == "prior" else "selected"
            old = old_events[row["pair"],old_name,row["tolerance_ms"]]
            for metric in ("matched_spikes","left_spikes","right_spikes","event_f1"):
                np.testing.assert_allclose(row[metric],float(old[metric]),rtol=0.,atol=1e-9)
    write_table(out / "event_summary.csv",pooled)
    manifest = dict(script_sha256=sha256(__file__),dependency_sha256=dependencies,
        input_fits_sha256={name:value for result in results for name,value in result[9].items()},
        inputs_sha256={str(path.relative_to(ROOT)):sha256(path) for path in
            (parent_dir / "manifest.json",parent_dir / "pair_metrics.csv",parent_dir / "count_metrics.csv",
             parent_dir / "event_summary.csv",v7_path,v7_metrics)},
        alphas=ALPHAS,variance_budget=VARIANCE_BUDGET,min_stability=MIN_STABILITY,se_shrink=SLOPE_SE_SHRINK,
        guardrails=GUARDS,replicates=REPLICATES,
        fitting="Per-unit count slope after condition+block residualization and duplicate collapse; balanced-half sign stability and1.5SE shrinkage. "
                "Map self-PRE predictors to frozen native phase geometry through fixed pseudoinverse.",
        variance="Center PRE features on training only; cap eigenvalues of predicted native covariance at0.25. "
                 "Sample residual native covariance I-Cov_train(mean). This preserves first two moments on training feature distribution.",
        selection="Fit signed map and count normalization on4inner-train groups, choose alpha using4draw energy score on2inner-validation groups at42000..3. "
                  "Refit6groups, apply fresh guards at44000..3 against frozen V13; fallbackV13.",
        testing="Same real-row outcomes and original4testseeds; frozen prior/V13 metrics, count scores and pooled event totals replayed.",
        scope="Predictive surrogate state map with observed PRE only. Linearized gain mapping and non-Gaussian PRE features may change higher moments. "
              "The frozen V11 base already used all6training groups, so inner validation isolates the added correction. "
              "Previously explored folds and one animal.")
    (out / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()
