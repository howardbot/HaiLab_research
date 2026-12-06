"""Autonomous statistical Bernoulli network after a 100 ms observed prefix.

The full model is the frozen distance-shaped observed-history recipe, refitted
on six training groups. Its conditional likelihood is replayed before sampling.
All units are sampled simultaneously within a bin; subsequent histories contain
only generated spikes. The independent control is the saved future-trained
pre/self/own-early state forecast. Neither arm receives real spikes after100ms.
"""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

from paired_area_followup import load
import simulation_distance_forecast as distance
import simulation_early_origin_forecast as early
import simulation_exact_clock_forecast as clock
import simulation_millisecond_calibration as calibration
import simulation_millisecond_forecast as ms
import simulation_spike_forecast as coarse
import simulation_state_forecast as state
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals

OUT = coarse.ROOT / 'results/simulation_network/autoregressive_rollout'
ORIGIN, SCORE_START, STOP = 100, 200, 500
REPLICATES = 4
MODELS = ['state_only', 'autoregressive']
TOLERANCES_MS = (1, 2, 5, 10)


def histories_at(prefix, area, post_bin):
    """All-unit counterpart of unit_histories, at one strictly causal bin."""
    units, populations = prefix
    now = ms.PRE_BINS + post_bin
    out = np.empty((len(units), len(area), 11))
    for k, (left, right) in enumerate(ms.LAGS):
        own = units[:, now-left] - units[:, now-right]
        out[:, :, k] = own
        for a in (0, 1):
            take = area == a
            total = populations[a][:, now-left] - populations[a][:, now-right]
            other = populations[1-a][:, now-left] - populations[1-a][:, now-right]
            out[:, take, 3+k] = (total[:, None] - own[:, take]) / (take.sum()-1)
            out[:, take, 6+k] = other[:, None] / (~take).sum()
    for k, (left, right) in enumerate(ms.SHORT_SELF_LAGS):
        out[:, :, 9+k] = units[:, now-left] - units[:, now-right]
    return out


def fit_full(data, counts, ages, pre, prefix, train, offset):
    """Reproduce distance.model_predictions while retaining fitted parameters."""
    area, cond, w = data['area'], data['condition'], data['weights']
    test = ~train
    nunit = len(area)
    expected = ms.count_prefix(offset, area)
    post_offset = offset[:, ms.PRE_BINS:]
    y = counts[:, ms.PRE_BINS:]
    y10 = y.reshape(len(y), coarse.N_SCORE, 10, nunit).sum(axis=2)
    states = state.state_features(y10, pre, cond, area, train, w,
                                  post_offset.reshape(96, coarse.N_SCORE, 10, nunit).sum(axis=2))
    train_w = np.repeat(w[train], ms.POST_BINS)
    scale = np.sqrt(coarse.BIN_S / ms.BIN_S)
    beta = np.empty((nunit, 15)); history_mean = np.empty((nunit, 11)); history_sd = np.empty_like(history_mean)
    state_mean = np.empty((nunit, 3)); state_sd = np.empty_like(state_mean)
    age_beta = np.empty((nunit, 5)); age_sd = np.empty((nunit, 4)); rho = np.empty(nunit)
    predictions = [None] * nunit
    for a in (0, 1):
        units = np.flatnonzero(area == a)
        train_means, test_means = [], []
        poisson_mass = np.empty((len(units), len(train_w))); adjacent_mass = np.empty_like(poisson_mass)
        for local, unit in enumerate(units):
            history = ms.unit_histories(prefix, area, unit)
            history -= ms.unit_histories(expected, area, unit)[cond]
            tr, te, history_mean[unit], history_sd[unit] = coarse.standardize_training(
                history[train].reshape(-1, 11), history[test].reshape(-1, 11), train_w)
            del history
            st, se, state_mean[unit], state_sd[unit] = coarse.standardize_training(
                states[train, unit], states[test, unit], w[train])
            tx = ms.make_1ms_design(tr.reshape(-1, ms.POST_BINS, 11), st) * scale
            ex = ms.make_1ms_design(te.reshape(-1, ms.POST_BINS, 11), se) * scale
            target = y[train, :, unit].ravel()
            logoff = np.log(post_offset[cond[train], :, unit]).ravel()
            warm, _ = coarse.poisson_fit(tx[..., :12].reshape(-1, 12), target, logoff, train_w)
            beta[unit], _ = coarse.poisson_fit(tx.reshape(-1, 14), target, logoff, train_w, initial=np.pad(warm, (0, 2)))
            tm = logoff + beta[unit, 0] + tx.reshape(-1, 14) @ beta[unit, 1:]
            em = np.log(post_offset[cond[test], :, unit]) + beta[unit, 0] + ex @ beta[unit, 1:]
            train_means.append(tm); test_means.append(em)
            lp, adj = calibration.component_log_mass(target, np.exp(tm), tm)
            poisson_mass[local], adjacent_mass[local] = np.exp(lp), adj
        mixture = calibration.fit_tail_weight(poisson_mass, adjacent_mass, train_w)
        del poisson_mass, adjacent_mass, tx, ex, tr, te
        for local, unit in enumerate(units):
            rho[unit] = mixture
            train_logit = clock.calibrated_logit(train_means[local], mixture)
            test_logit = clock.calibrated_logit(test_means[local], mixture)
            age = clock.age_ramps(ages[train, :, unit], True).reshape(-1, 4)
            mean = np.average(age, axis=0, weights=train_w)
            variance = np.average((age-mean)**2, axis=0, weights=train_w)
            age_sd[unit] = np.where(variance > 1e-20, np.sqrt(variance), 1.)
            age /= age_sd[unit]
            age_beta[unit] = clock.bernoulli_fit(age, y[train, :, unit].ravel(), train_logit, train_w)
            predictions[unit] = test_logit + age_beta[unit, 0] + (clock.age_ramps(ages[test, :, unit], True) / age_sd[unit]) @ age_beta[unit, 1:]
    fitted = dict(beta=beta, history_mean=history_mean, history_sd=history_sd,
                  state_mean=state_mean, state_sd=state_sd, age_beta=age_beta, age_sd=age_sd, rho=rho)
    return fitted, states, predictions


def rollout(fitted, area, conditions, offset, prefix_counts, origin_ages, states, seed):
    """Consume prefix-only arrays; no actual post-origin data can enter this API."""
    if prefix_counts.shape[1] != ms.PRE_BINS+ORIGIN or np.any(origin_ages <= 0):
        raise AssertionError('Prefix must stop before100ms, with strictly previous ages')
    rng = np.random.default_rng(seed)
    ntrial, _, nunit = prefix_counts.shape
    buffer = np.zeros((ntrial, ms.PRE_BINS+STOP, nunit), dtype=np.int16)
    buffer[:, :ms.PRE_BINS+ORIGIN] = prefix_counts
    prefix = ms.count_prefix(buffer, area)
    expected = ms.count_prefix(offset, area)
    zstate = (states-fitted['state_mean']) / fitted['state_sd']
    scale = np.sqrt(coarse.BIN_S/ms.BIN_S)
    last = ORIGIN*clock.TICKS_PER_BIN-origin_ages.astype(np.int64)
    generated_ticks = np.full((ntrial, STOP-ORIGIN, nunit), -1, dtype=np.int32)
    diagnostics = dict(probability_above_half=0, simulated_bins=0, maximum_log_mean=-np.inf)
    for t in range(ORIGIN, STOP):
        history = histories_at(prefix, area, t)-histories_at(expected, area, t)[conditions]
        history = (history-fitted['history_mean']) / fitted['history_sd']
        x = np.empty((ntrial, nunit, 14))
        x[:, :, :9] = history[:, :, :9]
        x[:, :, 9:12] = zstate
        if t < ms.GATE:
            x[:, :, 11] = 0.
        x[:, :, 12:] = history[:, :, 9:]
        logmean = np.log(offset[conditions, ms.PRE_BINS+t]) + fitted['beta'][:, 0] + np.einsum('ruf,uf->ru', x*scale, fitted['beta'][:, 1:])
        # Clipping exponent input only prevents overflow; occupancy is already
        # exactly saturated at its canonical probability clip at this value.
        eta = clock.calibrated_logit(np.minimum(logmean, 700.), fitted['rho'])
        ages = np.minimum(t*clock.TICKS_PER_BIN-last, clock.MAX_AGE)
        ramps = clock.age_ramps(ages, True) / fitted['age_sd']
        eta += fitted['age_beta'][:, 0] + np.einsum('ruf,uf->ru', ramps, fitted['age_beta'][:, 1:])
        probability = expit(eta)
        # All units use the completed prefix; only then are any draws appended.
        fired = rng.random(probability.shape) < probability
        phase = rng.integers(0, clock.TICKS_PER_BIN, size=probability.shape)
        ticks = t*clock.TICKS_PER_BIN+phase
        generated_ticks[:, t-ORIGIN] = np.where(fired, ticks, -1)
        last = np.where(fired, ticks, last)
        now = ms.PRE_BINS+t
        buffer[:, now] = fired
        prefix[0][:, now+1] = prefix[0][:, now]+fired
        for a in (0, 1):
            prefix[1][a][:, now+1] = prefix[1][a][:, now]+fired[:, area == a].sum(axis=1)
        diagnostics['probability_above_half'] += int((probability > .5).sum())
        diagnostics['simulated_bins'] += probability.size
        diagnostics['maximum_log_mean'] = max(diagnostics['maximum_log_mean'], float(logmean.max()))
    diagnostics['fraction_probability_above_half'] = diagnostics['probability_above_half']/diagnostics['simulated_bins']
    return buffer[:, ms.PRE_BINS+SCORE_START:], generated_ticks[:, SCORE_START-ORIGIN:], diagnostics


def saved_control(data, counts, pre, train, offset, coefficient_rows, tail_rows):
    features = early.origin_features(counts, pre, data['condition'], data['area'], train, data['weights'])
    probability = np.empty((np.count_nonzero(~train), STOP-SCORE_START, len(data['area'])))
    for u, label in enumerate(data['labels']):
        fit = coefficient_rows[label]
        z = (features[~train, u]-fit['feature_training_mean'])/fit['feature_training_sd']
        gain = fit['intercept']+z @ np.asarray(fit['standardized_coefficients'])
        logmean = np.log(offset[data['condition'][~train], ms.PRE_BINS+SCORE_START:, u])+gain[:, None]
        probability[:, :, u] = expit(clock.calibrated_logit(logmean, tail_rows[int(data['area'][u])]))
    return probability


def sample_control(probability, seed):
    rng = np.random.default_rng(seed)
    fired = rng.random(probability.shape) < probability
    phase = rng.integers(0, clock.TICKS_PER_BIN, size=probability.shape)
    ticks = np.arange(SCORE_START, STOP)[None, :, None]*clock.TICKS_PER_BIN+phase
    return fired.astype(np.int16), np.where(fired, ticks, -1).astype(np.int32)


def dispersion(totals, conditions, groups, weights, area):
    cells, cc, gg, ww = collapse_group_condition_cells(totals, conditions, groups, weights)
    residual = condition_group_residuals(cells, cc, gg, ww)
    dof = (len(np.unique(cc))-1)*(len(np.unique(gg))-1)
    mean = cells.mean(axis=0)
    fano = np.divide((residual**2).sum(axis=0)/dof, mean, out=np.full_like(mean, np.nan), where=mean > 0)
    population = np.column_stack([residual[:, area == a].mean(axis=1) for a in (0, 1)])
    return fano, population.T @ population/dof


def curve(counts, weights):
    binned = counts.reshape(len(counts), 30, 10, counts.shape[2]).sum(axis=2)
    return np.einsum('r,rtu->tu', weights/weights.sum(), binned)/.010


def energy(draws, actual, scale, weights):
    x, y = np.asarray(draws)/scale, actual/scale
    accuracy = np.linalg.norm(x-y, axis=-1).mean(axis=0)
    spread = sum(np.linalg.norm(x[i]-x[j], axis=-1) for i in range(len(x)) for j in range(i))
    spread /= len(x)*(len(x)-1)
    return float(np.average(accuracy-spread, weights=weights))


def event_match(x, y, tolerance):
    i = j = matched = 0
    while i < len(x) and j < len(y):
        if x[i] < y[j]-tolerance:
            i += 1
        elif y[j] < x[i]-tolerance:
            j += 1
        else:
            matched += 1; i += 1; j += 1
    return matched


def real_future_ticks(names, data, test):
    arrays = [[None]*len(data['area']) for _ in range(np.count_nonzero(test))]
    position = 0
    for name in names:
        session = load(name)
        for row, source in enumerate(data['source_rows'][test]):
            onset = session['ev'][118][source]
            for u, times in enumerate(session['spikes'][source]):
                ticks = np.rint((times-onset)*clock.TICK_HZ).astype(np.int64)
                arrays[row][position+u] = ticks[(ticks >= SCORE_START*30) & (ticks < STOP*30)]
        position += len(session['labels'])
    return arrays


def event_totals(actual, generated, area, weights):
    output = np.zeros((2, 3+len(TOLERANCES_MS)))
    for r, trial in enumerate(actual):
        for u, left in enumerate(trial):
            right = generated[r, :, u]; right = right[right >= 0]
            output[area[u], :3] += weights[r]*np.array([len(left), len(right), min(len(left), len(right))])
            for k, tol in enumerate(TOLERANCES_MS):
                output[area[u], 3+k] += weights[r]*event_match(left, right, tol*30)
    return output


def check_causality():
    rng = np.random.default_rng(302)
    area = np.array([0, 0, 1, 1]); n = 3
    counts = rng.binomial(1, .03, (n, 600, 4)).astype(np.int16)
    prefix = ms.count_prefix(counts, area)
    for t in (0, 99, 100, 200, 499):
        joint = histories_at(prefix, area, t)
        for u in range(4):
            np.testing.assert_array_equal(joint[:, u], ms.unit_histories(prefix, area, u)[:, t])
    fitted = dict(beta=rng.normal(0, .02, (4, 15)), history_mean=np.zeros((4, 11)), history_sd=np.ones((4, 11)),
                  state_mean=np.zeros((4, 3)), state_sd=np.ones((4, 3)), age_beta=np.zeros((4, 5)), age_sd=np.ones((4, 4)), rho=np.full(4, .01))
    states = rng.normal(size=(n, 4, 3)); off = np.full((96, 600, 4), .02); cond = np.arange(n)
    age = np.full((n, 4), 30)
    first = rollout(fitted, area, cond, off, counts[:, :200], age, states, 93)
    changed = counts.copy(); changed[:, 200:] = 1-changed[:, 200:]
    second = rollout(fitted, area, cond, off, changed[:, :200], age, states, 93)
    np.testing.assert_array_equal(first[0], second[0]); np.testing.assert_array_equal(first[1], second[1])
    # A spike in the final observed bin changes the age at100ms, never using a
    # spike exactly at100ms. This is already checked by exact_clock.grid_for_unit.
    ticks = np.array([2999, 3000])
    _, ages, _ = clock.grid_for_unit(ticks)
    assert ages[100] == 1
    clock.check_clock(); ms.check_boundaries()


def process_pair(job):
    pair_index, names, out = job
    pair = '/'.join(names)
    data = coarse.paired_counts(names)
    counts, ages, pre, _ = clock.exact_recordings(names, data)
    prefix = ms.count_prefix(counts, data['area'])
    values = np.unique(load(names[0])['cond'], axis=0)
    _, ids = np.unique(values[:, 2], return_inverse=True)
    with (distance.OUT/'fold_metrics.csv').open() as f:
        old = {(int(r['fold']), r['window']): r for r in csv.DictReader(f) if r['pair'] == pair and r['level'] == 'pair' and r['distance'] == 'all' and r['model'] == distance.MODELS[-1]}
    saved_coefficients = json.loads((early.OUT/'coefficients.json').read_text())
    with (early.OUT/'tail_fits.csv').open() as f:
        saved_tails = list(csv.DictReader(f))
    with (early.OUT/'fold_metrics.csv').open() as f:
        control_ref = {int(r['fold']): r for r in csv.DictReader(f) if r['pair'] == pair and r['level'] == 'pair' and r['model'] == early.NEW_MODELS[-1]}
    metrics, events, replays, diagnostics = [], [], [], []
    for fold, groups in enumerate(coarse.FOLDS):
        test = np.isin(data['group'], groups); train = ~test
        offset = distance.distance_offset(counts[train], data['condition'][train], data['weights'][train], ids,
                                         ms.offset_1ms(counts[train], data['condition'][train], data['weights'][train]))
        fitted, states, prediction = fit_full(data, counts, ages, pre, prefix, train, offset)
        for window, bins in clock.WINDOWS.items():
            actual = counts[test, ms.PRE_BINS:][:, bins]
            wbin = np.repeat(data['weights'][test], actual.shape[1])
            total = coarse.sum_metrics([clock.occupancy_metrics(actual[:, :, u].ravel(), prediction[u][:, bins].ravel(), wbin) for u in range(len(data['area']))])
            replays.append(distance.replay_check(old[fold, window], total, dict(pair=pair, fold=fold, model='full_observed_history', window=window)))
        coef = {r['unit']: r for r in saved_coefficients if r['pair'] == pair and r['fold'] == fold and r['model'] == early.NEW_MODELS[-1]}
        tails = {int(r['population']): float(r['poisson_mixture_weight']) for r in saved_tails if r['pair'] == pair and int(r['fold']) == fold and r['model'] == early.NEW_MODELS[-1]}
        probability = saved_control(data, counts, pre, train, offset, coef, tails)
        actual = counts[test, ms.PRE_BINS+SCORE_START:]
        w, cond, group, area = data['weights'][test], data['condition'][test], data['group'][test], data['area']
        control_metric = coarse.sum_metrics([clock.occupancy_metrics(actual[:, :, u].ravel(), np.log(probability[:, :, u]/(1-probability[:, :, u])).ravel(), np.repeat(w, STOP-SCORE_START)) for u in range(len(area))])
        # Reconstructing a logit through probability costs final-bit roundoff.
        delta = abs(control_metric['log_likelihood_nats']-float(control_ref[fold]['log_likelihood_nats']))
        if delta > 1e-8:
            raise AssertionError('Independent state control failed saved forecast replay')
        replays.append(dict(pair=pair, fold=fold, model='state_control', window='200_to_500ms', absolute_score_difference_nats=delta,
                            observed_spikes=control_metric['observed_spikes'], weighted_bins=control_metric['weighted_bins']))
        original = counts[test].copy(); changed = original.copy(); changed[:, ms.PRE_BINS+ORIGIN:] += 7
        # New feature computation ignores all responses at/after origin.
        check_counts = counts.copy(); check_counts[test, ms.PRE_BINS+ORIGIN:] += 7
        state_changed = state.state_features(check_counts[:, ms.PRE_BINS:].reshape(len(counts), 50, 10, len(area)).sum(2), pre,
                                             data['condition'], area, train, data['weights'], offset[:, ms.PRE_BINS:].reshape(96, 50, 10, len(area)).sum(2))
        np.testing.assert_array_equal(states[test], state_changed[test])
        scale = np.sqrt(np.average((counts[train, ms.PRE_BINS+SCORE_START:].sum(1)-np.average(counts[train, ms.PRE_BINS+SCORE_START:].sum(1), axis=0, weights=data['weights'][train]))**2, axis=0, weights=data['weights'][train])+1.)
        train_segments = counts[train, ms.PRE_BINS+SCORE_START:].reshape(np.count_nonzero(train), 6, 50, len(area)).sum(2).reshape(np.count_nonzero(train), -1)
        segment_scale = np.sqrt(np.average((train_segments-np.average(train_segments, axis=0, weights=data['weights'][train]))**2, axis=0, weights=data['weights'][train])+1.)
        real_fano, real_cov = dispersion(actual.sum(1), cond, group, w, area)
        actual_ticks = real_future_ticks(names, data, test)
        model_draws = {m: [] for m in MODELS}; model_ticks = {m: [] for m in MODELS}
        for rep in range(REPLICATES):
            seed = 1800000+10000*pair_index+100*fold+rep
            generated, ticks, diag = rollout(fitted, area, cond, offset, original[:, :ms.PRE_BINS+ORIGIN], ages[test, ORIGIN], states[test], seed)
            if rep == 0:
                alternative = rollout(fitted, area, cond, offset, changed[:, :ms.PRE_BINS+ORIGIN], ages[test, ORIGIN], state_changed[test], seed)
                np.testing.assert_array_equal(generated, alternative[0]); np.testing.assert_array_equal(ticks, alternative[1])
            diagnostics.append(dict(pair=pair, fold=fold, realization=rep, **diag))
            model_draws['autoregressive'].append(generated); model_ticks['autoregressive'].append(ticks)
            cg, ct = sample_control(probability, seed)
            model_draws['state_only'].append(cg); model_ticks['state_only'].append(ct)
        for model in MODELS:
            checks = []
            for rep, (generated, ticks) in enumerate(zip(model_draws[model], model_ticks[model])):
                sf, sc = dispersion(generated.sum(1), cond, group, w, area)
                sd = np.sqrt(np.maximum(np.diag(real_cov), .05)); cov_error = (sc-real_cov)/(sd[:, None]*sd[None, :])
                checks.append(dict(unit_psth_rmse_hz=float(np.sqrt(np.mean((curve(generated, w)-curve(actual, w))**2))),
                                   adjusted_fano_mae=float(np.nanmean(abs(sf-real_fano))), covariance_error=float(np.linalg.norm(cov_error)),
                                   mean_rate_hz=float(np.average(generated.sum(1).mean(axis=1), weights=w)/.3),
                                   real_mean_rate_hz=float(np.average(actual.sum(1).mean(axis=1), weights=w)/.3),
                                   simulated_adjusted_fano=float(np.nanmean(sf)), real_adjusted_fano=float(np.nanmean(real_fano)),
                                   simulated_cip_variance=float(sc[0, 0]), simulated_v3a_variance=float(sc[1, 1]), simulated_cross_covariance=float(sc[0, 1]),
                                   real_cip_variance=float(real_cov[0, 0]), real_v3a_variance=float(real_cov[1, 1]), real_cross_covariance=float(real_cov[0, 1])))
                score = event_totals(actual_ticks, ticks, area, w)/REPLICATES
                for a in (0, 1):
                    events.append(dict(pair=pair, fold=fold, model=model, realization=rep, area=int(a), **{f'component{k}': float(v) for k, v in enumerate(score[a])}))
            totals = [x.sum(1) for x in model_draws[model]]
            segments = [x.reshape(len(x), 6, 50, len(area)).sum(2).reshape(len(x), -1) for x in model_draws[model]]
            metric = dict(pair=pair, fold=fold, model=model, count_energy_score=energy(totals, actual.sum(1), scale, w),
                          sequence_50ms_energy_score=energy(segments, actual.reshape(len(actual), 6, 50, len(area)).sum(2).reshape(len(actual), -1), segment_scale, w))
            metric.update({k: float(np.mean([c[k] for c in checks])) for k in checks[0]})
            metrics.append(metric)
        np.savez_compressed(out/f'{"_".join(names)}_fold{fold}_fit.npz', **fitted, train_rows=data['source_rows'][train], test_rows=data['source_rows'][test],
                            offset=offset, actual_future_counts=actual, autoregressive_counts=np.asarray(model_draws['autoregressive']),
                            state_only_counts=np.asarray(model_draws['state_only']), conditions=cond, groups=group, weights=w,
                            observed_prefix=original[:, :ms.PRE_BINS+ORIGIN], observed_origin_ages=ages[test, ORIGIN])
        print(json.dumps(dict(pair=pair, fold=fold, count_energy={r['model']: r['count_energy_score'] for r in metrics[-2:]})), flush=True)
    return dict(metrics=metrics, events=events, replays=replays, diagnostics=diagnostics, sources=data['sources'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    check_causality()
    source_paths = [Path(m.__file__) for m in (distance, early, clock, calibration, ms, coarse, state)]
    source_paths += [distance.OUT/name for name in ('manifest.json', 'fold_metrics.csv')]
    source_paths += [early.OUT/name for name in ('manifest.json', 'coefficients.json', 'tail_fits.csv', 'fold_metrics.csv')]
    hashes = {str(p): coarse.sha256(p) for p in source_paths}
    previous = json.loads((distance.OUT/'manifest.json').read_text())
    if previous['script_sha256'] != hashes[str(Path(distance.__file__))]:
        raise AssertionError('Distance source differs from saved run')
    for m in (clock, calibration, ms, coarse, state):
        path = str(Path(m.__file__))
        if previous['input_sha256'][path] != hashes[path]:
            raise AssertionError('Distance dependency differs from saved run')
    early_manifest = json.loads((early.OUT/'manifest.json').read_text())
    if early_manifest['script_sha256'] != hashes[str(Path(early.__file__))]:
        raise AssertionError('Early-origin source differs from saved control')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, tuple(names), args.output_dir) for i, names in enumerate(coarse.PAIRS)]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as executor:
            results = list(executor.map(process_pair, jobs))
    else:
        results = [process_pair(job) for job in jobs]
    metrics = [r for result in results for r in result['metrics']]
    events = [r for result in results for r in result['events']]
    replays = [r for result in results for r in result['replays']]
    diagnostics = [r for result in results for r in result['diagnostics']]
    summary = []
    for pair in [*('/'.join(x) for x in coarse.PAIRS), 'all']:
        for model in MODELS:
            selected = [r for r in metrics if (pair == 'all' or r['pair'] == pair) and r['model'] == model]
            numeric = [k for k in selected[0] if k not in ('pair', 'fold', 'model')]
            summary.append(dict(pair=pair, model=model, **{k: float(np.mean([r[k] for r in selected])) for k in numeric}))
    event_rows = []
    for pair in [*('/'.join(x) for x in coarse.PAIRS), 'all']:
        for model in MODELS:
            selected = [r for r in events if (pair == 'all' or r['pair'] == pair) and r['model'] == model]
            totals = np.array([[r[f'component{k}'] for k in range(7)] for r in selected]).sum(axis=0)
            left, right, ceiling = totals[:3]
            for k, tolerance in enumerate(TOLERANCES_MS):
                match = totals[3+k]
                event_rows.append(dict(pair=pair, model=model, tolerance_ms=tolerance, matched_spikes=match, real_spikes=left,
                                       generated_spikes=right, event_f1=2*match/(left+right), count_ceiling=2*ceiling/(left+right), timing_efficiency=match/ceiling))
    for path in source_paths:
        if hashes[str(path)] != coarse.sha256(path):
            raise AssertionError('An input changed during rollout')
    sources = {k: v for result in results for k, v in result['sources'].items()}
    if sources != previous['mat_sha256']:
        raise AssertionError('MAT source ancestry differs')
    for name, rows in [('summary', summary), ('fold_metrics', metrics), ('event_summary', event_rows), ('event_components', events), ('replay_checks', replays), ('rollout_diagnostics', diagnostics)]:
        coarse.write_table(args.output_dir/f'{name}.csv', rows)
    manifest = dict(script_sha256=coarse.sha256(__file__), input_sha256=hashes, mat_sha256=sources,
                    origin_s=.1, score_window_s=[.2, .5], bin_s=.001, generated_spike_phase='Uniform integer30kHz tick within the sampled1ms bin; exact age uses the resulting generated timestamp',
                    training='Full frozen distance-shaped14-feature Poisson mean, perarea mixture and exact-age Bernoulli correction refitted on six training groups. Fixed penalties and feature scales reproduce saved observed-history log scores exactly.',
                    control='Saved independently sampled plus_early_own_area state-only forecast; same distance offset, pre500self/own and completedearly0–100self/own; gain and mixture fit200–500trainingresponses. Saved pointwise score replay within1e-8nats.',
                    generation='Actual counts[-100,100) and exact strictly-prior age at100 initialize history; pre500 and completedearly states remain observed. Starting100ms, all units sampled jointly conditional on completed bins, and only generated own/other/self histories and exact ages feed later steps. Original early feature gate remains200ms.',
                    selection='No rollout tuning, seed selection, test calibration or arm selection. Four predeclared seeds per pair/fold. Numerical Bernoulli bound permits at most one generated spike/unit/ms; no added biological refractory constraint or rate repair.',
                    metrics='All200–500ms same actual heldout rows with inverse cell-multiplicity weights. Unbiased four-draw normalized count energy and six50ms sequence energy;10ms unit PSTH RMSE; withinfold identical condition+group residual Fano/covariance; maximal one-to-one event coincidence±1/2/5/10ms. Statistics scored separately per realization then averaged. Summary metrics average folds/pairs; event counts pool weighted spikes.',
                    scope='Exploratory functional statistical network. Teacher-forced training need not remain calibrated during autonomous rollout; failures are reported without test-based repair. Coefficients do not identify biological connections, and event coincidence does not establish exact event-time prediction.',
                    checks=dict(observed_history_full_replay_exact=True, control_pointwise_replay=True, generated_history_matches_training_design=True, post100_perturbation_invariance=True, strict_prefix_age=True),
                    rows=dict(folds=len(metrics), events=len(event_rows), replay=len(replays)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete', output=str(args.output_dir), summary=summary[-2:]), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
