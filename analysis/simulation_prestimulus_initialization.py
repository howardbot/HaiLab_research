"""Initialize frozen V11 trial gains from observed prestimulus counts only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT, load
from simulation_gain_persistence import persistence_profile
from simulation_joint_fit import (
    BIN, POST, empirical_data, generated_spikes, nested_splits, response_provider, sha256,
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
OUT = BASE / "prestimulus_initialization"
STRENGTHS = (0., .25, .5)
REPLICATES = 4
GUARDS = dict(early_covariance_error=.05, full_covariance_error=.05, adjusted_fano_error=.025,
              absolute_rate_error=.01, unit_psth_rmse_hz=.12, short_isi_cdf_error=.002)
METHODS = ("prior", "pre_quarter", "pre_half")


def prestimulus_counts(spikes):
    counts = np.empty((len(spikes), len(spikes[0])))
    for row, trial in enumerate(spikes):
        for unit, times in enumerate(trial):
            ticks = np.rint(times * 30000).astype(np.int64)
            counts[row, unit] = np.count_nonzero((ticks >= -15000) & (ticks < 0))
    return counts


def expected_prestimulus(pre, condition, group, weights, train):
    """Training condition shrinkage and group interpolation, with no poststimulus inputs."""
    overall = np.average(pre[train], axis=0, weights=weights[train])
    conditions = []
    for c in range(96):
        take = train & (condition == c)
        mass = weights[take].sum()
        conditions.append((weights[take] @ pre[take] + 8 * overall) / (mass + 8))
    condition_mean = np.maximum(conditions, .1)
    known = np.unique(group[train])
    block = []
    for g in known:
        take = train & (group == g)
        block.append(np.average(pre[take], axis=0, weights=weights[take]))
    relative = np.clip(np.asarray(block) / np.maximum(overall, .1), .25, 4.)
    exported_groups = np.arange(int(group.max()) + 1)
    adjustment = np.column_stack([np.interp(exported_groups, known, relative[:, u]) for u in range(pre.shape[1])])
    return np.maximum(condition_mean[condition] * adjustment[group], .1)


def posterior(pre, expected, transform, sd, strength):
    """Laplace approximation for z with Poisson pre-counts and a standard normal prior."""
    ntrial, nunit = pre.shape
    if strength == 0.:
        return np.zeros_like(pre), np.broadcast_to(np.eye(nunit), (ntrial, nunit, nunit)).copy()
    design = transform * sd
    log_mu = np.log(expected) - .5 * sd ** 2
    z = np.zeros_like(pre)
    identity = np.eye(nunit)

    def evaluate(point):
        eta = log_mu + point @ design
        rate = np.exp(eta)
        value = .5 * np.sum(point ** 2, axis=1) + strength * np.sum(rate - pre * eta, axis=1)
        return rate, value

    for _ in range(40):
        rate, value = evaluate(z)
        gradient = z + strength * (rate - pre) @ design.T
        precision = identity + strength * np.einsum("ik,rk,jk->rij", design, rate, design)
        if np.max(np.abs(gradient)) < 1e-7:
            return z, np.linalg.cholesky(precision)
        direction = np.linalg.solve(precision, gradient[..., None])[..., 0]
        step = np.ones(ntrial)
        for _ in range(25):
            candidate = z - step[:, None] * direction
            _, changed = evaluate(candidate)
            good = changed <= value + 1e-10
            if good.all():
                z = candidate
                break
            step[~good] *= .5
        else:
            raise RuntimeError("Prestimulus posterior line search failed")
    raise RuntimeError("Prestimulus posterior did not converge")


def sample_latent(normal, mean, chol, strength):
    if strength == 0.:
        return normal
    residual = np.linalg.solve(chol.swapaxes(1, 2), normal[..., None])[..., 0]
    return mean + residual


def energy_score(draws, target, scale, weights):
    """Unbiased multivariate energy score on normalized per-trial count vectors."""
    normalized = np.asarray(draws) / scale
    truth = target / scale
    accuracy = np.mean(np.linalg.norm(normalized - truth, axis=2), axis=0)
    spread = np.zeros(len(target))
    for i in range(len(normalized)):
        for j in range(i):
            spread += np.linalg.norm(normalized[i] - normalized[j], axis=1)
    spread /= len(normalized) * (len(normalized) - 1)
    return float(np.average(accuracy - spread, weights=weights))


def run_pair(job):
    pair_index, names, ancestor, v7_rows, out = job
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
    outputs, areas, events, training, count_rows, gain_rows = [], [], [], [], [], []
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
        expected = expected_prestimulus(pre, data["cond"], data["groups"], weights, train_mask)
        transform = population_modes(np.eye(len(area)), area, baseline)
        laplace = {strength: posterior(pre, expected, transform, sd, strength) for strength in STRENGTHS}
        observed_totals = data["counts"][:, :, POST].sum(axis=2)
        scale = np.sqrt(np.average((observed_totals[train_mask] -
                        np.average(observed_totals[train_mask], axis=0, weights=weights[train_mask])) ** 2,
                        axis=0, weights=weights[train_mask]) + 1.)

        def inputs(mask):
            target = statistics(data["counts"][mask], data["cond"][mask], data["groups"][mask], weights[mask], area)
            rates = distance_curves(data["counts"][mask], distance[data["cond"][mask]], weights[mask])
            grouped = condition_curves(data["counts"][mask], composite[data["cond"][mask]], weights[mask])
            ages = age_statistics(grid[mask], weights[mask])
            return target, rates, grouped, ages

        real_train, rates_train, grouped_train, ages_train = inputs(train_mask)

        def draw(mask, strength, offset, testing=False):
            condition, group, weight = data["cond"][mask], data["groups"][mask], weights[mask]
            gain_seed = fold_seed + (725000 if testing else 1050000) + offset
            model = trial_model(network, fitted, condition, group, params, candidate, 0., gain_seed)
            original_normal = np.random.default_rng(gain_seed).normal(size=model["targets"].shape)
            mean, chol = laplace[strength]
            normal = sample_latent(original_normal, mean[mask], chol[mask], strength)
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

        checks = []
        for name, strength in zip(METHODS, STRENGTHS):
            draws = [draw(train_mask, strength, 40000 + rep) for rep in range(REPLICATES)]
            rows = [timing_scores(real_train, d[1], rates_train, d[3]) | history_scores(ages_train, d[2])
                    | grouped_scores(grouped_train, d[4]) for d in draws]
            checks.append(dict(candidate=name, strength=strength,
                               count_energy_score=energy_score([d[0] for d in draws], observed_totals[train_mask], scale, weights[train_mask]),
                               **{key: np.mean([r[key] for r in rows]) for key in rows[0]}))
        for row in checks:
            row["eligible"] = all(row[key] <= checks[0][key] + allowance for key, allowance in GUARDS.items())
        winner = min((r for r in checks if r["eligible"]), key=lambda r: r["count_energy_score"])
        training.extend(dict(pair=pair, fold=fold, selected=r is winner, **r) for r in checks)
        np.savez_compressed(out / filename, strength=winner["strength"], expected_pre=expected,
                            train_rows=np.flatnonzero(train_mask), test_rows=np.flatnonzero(test_mask),
                            posterior_mean=laplace[winner["strength"]][0][test_mask],
                            posterior_precision_cholesky=laplace[winner["strength"]][1][test_mask],
                            v11_fit_sha256=fit_hashes[filename]["v11"])

        actual, rates_test, grouped_test, ages_test = inputs(test_mask)
        cdf = weighted_cdf(data["first"][test_mask], weights[test_mask])
        same_row_spikes = [spikes[i] for i in np.flatnonzero(test_mask)]
        fold_events = {name: [] for name in (*METHODS, "selected")}
        heldout_counts = {name: [] for name in (*METHODS, "selected")}
        for name, strength in zip(METHODS, STRENGTHS):
            for rep in range(REPLICATES):
                d = draw(test_mask, strength, 5000 + rep, True)
                counts, stats, ages, rates, grouped, first, result, diagnostic = d
                identity = dict(pair=pair, fold=fold, realization=rep, method=name)
                row, area_stats, _ = paired_results(actual, stats, cdf, first,
                    (data["cond"][test_mask], data["groups"][test_mask], weights[test_mask]), area, names, result, identity)
                row.update(timing_scores(actual, stats, rates_test, rates) | history_scores(ages_test, ages) | grouped_scores(grouped_test, grouped))
                simulated = crop(generated_spikes(result, len(counts), len(area)))
                matches = compare(((recorded, synthetic, .25 * w) for recorded, synthetic, w
                                   in zip(same_row_spikes, simulated, weights[test_mask])), area)
                for version in ((name, "selected") if name == winner["candidate"] else (name,)):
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
        print(pair, fold, winner["candidate"], flush=True)
    return outputs, areas, events, training, count_rows, gain_rows, totals, fit_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    if out.resolve() != OUT.resolve() and out.is_dir() and any(out.iterdir()):
        raise ValueError("Choose an empty custom output directory")
    v7_path, v11_path = [BASE / folder / "manifest.json" for folder in ("gain_persistence", "slant_timing")]
    v7, v11 = [json.loads(p.read_text()) for p in (v7_path, v11_path)]
    dependencies = v11["dependency_sha256"] | {"simulation_slant_timing.py": v11["script_sha256"]}
    for filename, digest in dependencies.items():
        if sha256(ROOT / "analysis" / filename) != digest:
            raise ValueError(f"Dependency {filename} differs from V11")
    for filename, digest in v11["input_sha256"].items():
        if sha256(ROOT / filename) != digest:
            raise ValueError(f"Earlier input {filename} differs from V11")
    v7_metrics = v7_path.parent / "pair_metrics.csv"
    v7_rows = {(r["pair"], int(r["fold"]), int(r["realization"])):r
               for r in read_csv(v7_metrics) if r["method"]=="v7"}
    out.mkdir(parents=True,exist_ok=True)
    jobs=[(i,names,v7,v7_rows,out) for i,names in enumerate(PAIRS)]
    if args.jobs==1:
        results=list(map(run_pair,jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results=list(executor.map(run_pair,jobs))
    for i,name in enumerate(("pair_metrics","area_metrics","event_folds","training_selection","count_metrics","gain_diagnostics")):
        write_table(out/f"{name}.csv",[r for result in results for r in result[i]])
    pooled=[]
    for method in (*METHODS,"selected"):
        values=[np.sum(r[6][method],axis=0) for r in results]
        for pair,value in zip([*["/".join(names) for names in PAIRS],"all"],[*values,np.sum(values,axis=0)]):
            pooled.extend(score_rows(dict(pair=pair,method=method),value))
    write_table(out/"event_summary.csv",pooled)
    manifest=dict(script_sha256=sha256(__file__),dependency_sha256=dependencies,
        inputs_sha256={str(p.relative_to(ROOT)):sha256(p) for p in (v7_path,v7_metrics,v11_path)},
        input_fits_sha256={name:value for result in results for name,value in result[7].items()},
        strengths=STRENGTHS,replicates=REPLICATES,guardrails=GUARDS,
        observation="Only exact-tick PRE[-500,0) counts; Poisson likelihood with saved native latent Gaussian prior; Laplace posterior sampling.",
        pre_expectation="Training condition means shrunk by8trial equivalents and training-group pre-count ratios interpolated to test groups.",
        pairing="Actual same-row real trials and simulated trials. Duplicate rows remain separate with inverse-cell multiplicity weights. "
                "Previous cross-group event scores cannot be compared directly.",
        selection="Minimum normalized count-vector energy score from4training draws per strength, guarded against prior-sampling statistics.",
        seeds="Training spike offsets40000..40003; test5000..5003, same random noise across strengths.",
        scope="Conditional latent initialization from counts; simulated burn-in is not filtered real spike history. "
              "The working observation and Laplace approximation need not preserve prior marginal statistics on real data.")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
