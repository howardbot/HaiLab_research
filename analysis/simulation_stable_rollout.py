"""Training-only bounded history shrinkage for cached Bernoulli network rollouts."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

import simulation_autoregressive_rollout as ar

OUT = ar.coarse.ROOT/'results/simulation_network/stable_rollout'
STRENGTHS = (0., .25, .5)
PROBE_REPS = 2
TRAIN_REPS = 2
GUARDS = dict(relative_rate_error=.03, unit_psth_rmse_hz=.5,
              adjusted_fano_mae=.15, covariance_error=.15)


def parameters(cached, strength, correction=None):
    fit = {key: cached[key].copy() for key in ('beta', 'history_mean', 'history_sd', 'state_mean', 'state_sd', 'age_beta', 'age_sd', 'rho')}
    fit['beta'][:, 1:10] *= strength
    if correction is not None:
        # One bounded adjustment at the POISSON log-mean stage. The subsequent
        # mixture and exact-age stages are unchanged; count equality is not assumed.
        fit['beta'][:, 0] += correction
    return fit


def control_probabilities(data, counts, pre, train, offset, mask, coefficients, tails):
    features = ar.early.origin_features(counts, pre, data['condition'], data['area'], train, data['weights'])
    p = np.empty((np.count_nonzero(mask), 300, len(data['area'])))
    for u, label in enumerate(data['labels']):
        fit = coefficients[label]
        z = (features[mask, u]-fit['feature_training_mean'])/fit['feature_training_sd']
        gain = fit['intercept']+z @ np.asarray(fit['standardized_coefficients'])
        eta = np.log(offset[data['condition'][mask], 300:, u])+gain[:, None]
        p[:, :, u] = expit(ar.clock.calibrated_logit(eta, tails[int(data['area'][u])]))
    return p


def statistics(draws, actual, condition, group, weight, area, scale, segment_scale):
    rf, rc = ar.dispersion(actual.sum(1), condition, group, weight, area)
    sd = np.sqrt(np.maximum(np.diag(rc), .05))
    future_mean = float(np.average(actual.sum(1).mean(axis=1), weights=weight)/.3)
    checks = []
    for x in draws:
        sf, sc = ar.dispersion(x.sum(1), condition, group, weight, area)
        rate = float(np.average(x.sum(1).mean(axis=1), weights=weight)/.3)
        checks.append(dict(unit_psth_rmse_hz=float(np.sqrt(np.mean((ar.curve(x, weight)-ar.curve(actual, weight))**2))),
                           adjusted_fano_mae=float(np.nanmean(abs(sf-rf))),
                           covariance_error=float(np.linalg.norm((sc-rc)/(sd[:, None]*sd[None, :]))),
                           relative_rate_error=abs(rate-future_mean)/max(future_mean, 1.),
                           mean_rate_hz=rate, real_mean_rate_hz=future_mean,
                           simulated_adjusted_fano=float(np.nanmean(sf)), real_adjusted_fano=float(np.nanmean(rf)),
                           simulated_cip_variance=float(sc[0, 0]), simulated_v3a_variance=float(sc[1, 1]), simulated_cross_covariance=float(sc[0, 1]),
                           real_cip_variance=float(rc[0, 0]), real_v3a_variance=float(rc[1, 1]), real_cross_covariance=float(rc[0, 1])))
    segment = lambda x: x.reshape(len(x), 6, 50, len(area)).sum(2).reshape(len(x), -1)
    result = dict(count_energy_score=ar.energy([x.sum(1) for x in draws], actual.sum(1), scale, weight),
                  sequence_50ms_energy_score=ar.energy([segment(x) for x in draws], segment(actual), segment_scale, weight))
    result.update({k: float(np.mean([c[k] for c in checks])) for k in checks[0]})
    return result


def scales(actual, weight):
    total = actual.sum(1)
    segment = actual.reshape(len(actual), 6, 50, actual.shape[2]).sum(2).reshape(len(actual), -1)
    def scale(x):
        center = np.average(x, axis=0, weights=weight)
        return np.sqrt(np.average((x-center)**2, axis=0, weights=weight)+1.)
    return scale(total), scale(segment)


def check_parameter_map():
    keys = dict(beta=np.arange(60.).reshape(4, 15), history_mean=np.ones((4, 11)), history_sd=np.ones((4, 11)),
                state_mean=np.ones((4, 3)), state_sd=np.ones((4, 3)), age_beta=np.ones((4, 5)), age_sd=np.ones((4, 4)), rho=np.ones(4)*.1)
    shifted = parameters(keys, .25, np.ones(4)*.1)
    np.testing.assert_array_equal(shifted['beta'][:, 1:10], keys['beta'][:, 1:10]*.25)
    np.testing.assert_array_equal(shifted['beta'][:, 10:], keys['beta'][:, 10:])
    for key in keys:
        if key != 'beta':
            np.testing.assert_array_equal(shifted[key], keys[key])
    np.testing.assert_array_equal(keys['beta'], np.arange(60.).reshape(4, 15))
    ar.check_causality()


def process_pair(job):
    pair_index, names, out = job
    pair = '/'.join(names)
    data = ar.coarse.paired_counts(names)
    counts, ages, pre, _ = ar.clock.exact_recordings(names, data)
    with (ar.OUT/'fold_metrics.csv').open() as f:
        old_metrics = {(int(r['fold']), r['model']): r for r in csv.DictReader(f) if r['pair'] == pair}
    with (ar.OUT/'event_components.csv').open() as f:
        old_events = [r for r in csv.DictReader(f) if r['pair'] == pair]
    coefficients_all = json.loads((ar.early.OUT/'coefficients.json').read_text())
    with (ar.early.OUT/'tail_fits.csv').open() as f:
        tails_all = list(csv.DictReader(f))
    metrics, events, training, diagnostics, replays = [], [], [], [], []
    for fold, heldout in enumerate(ar.coarse.FOLDS):
        path = ar.OUT/f'{"_".join(names)}_fold{fold}_fit.npz'
        with np.load(path) as source:
            cached = {k: source[k].copy() for k in source.files}
        test = np.isin(data['group'], heldout); train = ~test
        np.testing.assert_array_equal(cached['train_rows'], data['source_rows'][train])
        np.testing.assert_array_equal(cached['test_rows'], data['source_rows'][test])
        offset = cached['offset']; area = data['area']; nunit = len(area)
        states = ar.state.state_features(counts[:, 100:].reshape(len(counts), 50, 10, nunit).sum(2), pre,
                                         data['condition'], area, train, data['weights'], offset[:, 100:].reshape(96, 50, 10, nunit).sum(2))
        coefficients = {r['unit']: r for r in coefficients_all if r['pair'] == pair and r['fold'] == fold and r['model'] == ar.early.NEW_MODELS[-1]}
        tails = {int(r['population']): float(r['poisson_mixture_weight']) for r in tails_all if r['pair'] == pair and int(r['fold']) == fold and r['model'] == ar.early.NEW_MODELS[-1]}
        ptrain = control_probabilities(data, counts, pre, train, offset, train, coefficients, tails)
        ptest = control_probabilities(data, counts, pre, train, offset, test, coefficients, tails)
        wt, ct, gt = data['weights'][train], data['condition'][train], data['group'][train]
        realtrain = counts[train, 300:]
        scale, segment_scale = scales(realtrain, wt)
        probe_seed = lambda rep: 2100000+10000*pair_index+100*fold+rep
        guard_seed = lambda rep: 2200000+10000*pair_index+100*fold+rep
        def draw(fit, mask, seed):
            return ar.rollout(fit, area, data['condition'][mask], offset, counts[mask, :200], ages[mask, 100], states[mask], seed)
        control_train = [ar.sample_control(ptrain, guard_seed(rep))[0] for rep in range(TRAIN_REPS)]
        baseline = statistics(control_train, realtrain, ct, gt, wt, area, scale, segment_scale)
        candidates = [dict(arm='state_only', strength=-1., eligible=True, combined_energy_ratio=2., **baseline)]
        corrections = []
        for strength in STRENGTHS:
            fit = parameters(cached, strength)
            probe = [draw(fit, train, probe_seed(rep))[0] for rep in range(PROBE_REPS)]
            predicted = np.mean([np.average(x.sum(1), axis=0, weights=wt) for x in probe], axis=0)
            target = np.average(realtrain.sum(1), axis=0, weights=wt)
            correction = np.clip(np.log((target+.1)/(predicted+.1)), -.25, .25)
            corrections.append(correction)
            fit = parameters(cached, strength, correction)
            fresh = [draw(fit, train, guard_seed(rep))[0] for rep in range(TRAIN_REPS)]
            score = statistics(fresh, realtrain, ct, gt, wt, area, scale, segment_scale)
            eligible = all(score[k] <= baseline[k]+allowance for k, allowance in GUARDS.items())
            combined = score['count_energy_score']/baseline['count_energy_score']+score['sequence_50ms_energy_score']/baseline['sequence_50ms_energy_score']
            candidates.append(dict(arm=f'history_{strength:g}', strength=strength, eligible=eligible,
                                   combined_energy_ratio=combined, maximum_abs_intercept_correction=float(abs(correction).max()), **score))
        selected = min((r for r in candidates if r['eligible']), key=lambda r: r['combined_energy_ratio'])
        for r in candidates:
            training.append(dict(pair=pair, fold=fold, selected=r is selected, **r))
        strength = selected['strength']
        if strength >= 0:
            selected_fit = parameters(cached, strength, corrections[STRENGTHS.index(strength)])
        else:
            selected_fit = None
        # The two original references are exact cached draws with the same four
        # fixed outer seeds; no new test outcomes influence selection.
        for reference, old_name in (('state_only', 'state_only'), ('undamped', 'autoregressive')):
            row = old_metrics[fold, old_name]
            metrics.append(dict(pair=pair, fold=fold, model=reference, selected_arm='', selected_strength='',
                                **{k: float(v) for k, v in row.items() if k not in ('pair', 'fold', 'model')}))
            for e in old_events:
                if int(e['fold']) == fold and e['model'] == old_name:
                    events.append(dict(pair=pair, fold=fold, model=reference, realization=int(e['realization']), area=int(e['area']),
                                       **{f'component{k}': float(e[f'component{k}']) for k in range(7)}))
        w, cond, group = data['weights'][test], data['condition'][test], data['group'][test]
        realtest = counts[test, 300:]
        actual_ticks = ar.real_future_ticks(names, data, test)
        changed = counts.copy(); changed[test, 200:] += 17
        changed_states = ar.state.state_features(changed[:, 100:].reshape(len(counts), 50, 10, nunit).sum(2), pre,
                                                data['condition'], area, train, data['weights'], offset[:, 100:].reshape(96, 50, 10, nunit).sum(2))
        np.testing.assert_array_equal(states[test], changed_states[test])
        chosen_draws = []
        for rep in range(ar.REPLICATES):
            seed = 1800000+10000*pair_index+100*fold+rep
            control, control_ticks = ar.sample_control(ptest, seed)
            np.testing.assert_array_equal(control, cached['state_only_counts'][rep])
            if selected_fit is not None:
                generated, ticks, diag = draw(selected_fit, test, seed)
                if rep == 0:
                    altered = ar.rollout(selected_fit, area, cond, offset, changed[test, :200], ages[test, 100], changed_states[test], seed)
                    np.testing.assert_array_equal(generated, altered[0]); np.testing.assert_array_equal(ticks, altered[1])
            else:
                generated, ticks = control, control_ticks
                diag = dict(fraction_probability_above_half=float((ptest > .5).mean()), maximum_log_mean=0.)
            diagnostics.append(dict(pair=pair, fold=fold, realization=rep, arm=selected['arm'], **diag))
            chosen_draws.append(generated)
            score = ar.event_totals(actual_ticks, ticks, area, w)/ar.REPLICATES
            for a in (0, 1):
                events.append(dict(pair=pair, fold=fold, model='selected', realization=rep, area=a,
                                   **{f'component{k}': float(v) for k, v in enumerate(score[a])}))
        score = statistics(chosen_draws, realtest, cond, group, w, area, scale, segment_scale)
        metrics.append(dict(pair=pair, fold=fold, model='selected', selected_arm=selected['arm'], selected_strength=strength, **score))
        replays.append(dict(pair=pair, fold=fold, cached_state_draws_exact=True, suffix_perturbation_invariant=True,
                            cached_parent_sha256=ar.coarse.sha256(path)))
        np.savez_compressed(out/f'{"_".join(names)}_fold{fold}_fit.npz', strengths=np.asarray(STRENGTHS),
                            poisson_intercept_correction=np.asarray(corrections), selected_strength=strength,
                            scale=scale, segment_scale=segment_scale, train_rows=cached['train_rows'], test_rows=cached['test_rows'],
                            selected_counts=np.asarray(chosen_draws), actual_future_counts=realtest, weights=w, conditions=cond, groups=group,
                            parent_fit_sha256=ar.coarse.sha256(path), **({} if selected_fit is None else selected_fit))
        print(json.dumps(dict(pair=pair, fold=fold, selected=selected['arm'], train_combined=selected['combined_energy_ratio'],
                              test_count_energy=score['count_energy_score'], test_sequence_energy=score['sequence_50ms_energy_score'])), flush=True)
    return dict(metrics=metrics, events=events, training=training, diagnostics=diagnostics, replays=replays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    check_parameter_map()
    paths = [Path(ar.__file__), Path(ar.early.__file__), ar.OUT/'manifest.json', ar.OUT/'fold_metrics.csv', ar.OUT/'event_components.csv']
    paths += [ar.OUT/f'{"_".join(names)}_fold{fold}_fit.npz' for names in ar.coarse.PAIRS for fold in range(4)]
    paths += [ar.early.OUT/name for name in ('manifest.json', 'coefficients.json', 'tail_fits.csv')]
    hashes = {str(path): ar.coarse.sha256(path) for path in paths}
    parent = json.loads((ar.OUT/'manifest.json').read_text())
    if parent['script_sha256'] != ar.coarse.sha256(ar.__file__):
        raise AssertionError('Cached rollout source changed')
    for name, digest in parent['input_sha256'].items():
        if ar.coarse.sha256(name) != digest:
            raise AssertionError('A parent input changed')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, tuple(names), args.output_dir) for i, names in enumerate(ar.coarse.PAIRS)]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as executor:
            results = list(executor.map(process_pair, jobs))
    else:
        results = [process_pair(job) for job in jobs]
    metrics = [r for result in results for r in result['metrics']]
    events = [r for result in results for r in result['events']]
    summary, event_rows = [], []
    for pair in [*('/'.join(x) for x in ar.coarse.PAIRS), 'all']:
        for model in ('state_only', 'undamped', 'selected'):
            rows = [r for r in metrics if (pair == 'all' or r['pair'] == pair) and r['model'] == model]
            keys = ('count_energy_score', 'sequence_50ms_energy_score', 'unit_psth_rmse_hz', 'adjusted_fano_mae', 'covariance_error', 'mean_rate_hz', 'real_mean_rate_hz', 'simulated_adjusted_fano', 'real_adjusted_fano')
            summary.append(dict(pair=pair, model=model, **{k: float(np.mean([r[k] for r in rows])) for k in keys}))
            erows = [r for r in events if (pair == 'all' or r['pair'] == pair) and r['model'] == model]
            total = np.array([[r[f'component{k}'] for k in range(7)] for r in erows]).sum(axis=0)
            left, right, ceiling = total[:3]
            for k, tol in enumerate(ar.TOLERANCES_MS):
                matched = total[3+k]
                event_rows.append(dict(pair=pair, model=model, tolerance_ms=tol, matched_spikes=matched, real_spikes=left,
                                       generated_spikes=right, event_f1=2*matched/(left+right), count_ceiling=2*ceiling/(left+right), timing_efficiency=matched/ceiling))
    for path in paths:
        if ar.coarse.sha256(path) != hashes[str(path)]:
            raise AssertionError('An input changed during stable rollout')
    for name, rows in [('summary', summary), ('fold_metrics', metrics), ('event_summary', event_rows), ('event_components', events),
                       ('training_candidates', [r for result in results for r in result['training']]),
                       ('diagnostics', [r for result in results for r in result['diagnostics']]),
                       ('replay_checks', [r for result in results for r in result['replays']])]:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        ar.coarse.write_table(args.output_dir/f'{name}.csv',
                              [{key: row.get(key, '') for key in fields} for row in rows])
    manifest = dict(script_sha256=ar.coarse.sha256(__file__), input_sha256=hashes, mat_sha256=parent['mat_sha256'], strengths=STRENGTHS,
                    train_probe_replicates=PROBE_REPS, train_selection_replicates=TRAIN_REPS, outer_replicates=ar.REPLICATES,
                    parameter_map='Only beta[:,1:10], the nine ordinary0–10/10–30/30–100ms self/own/other standardized contributions, are scaled. All expected-history offsets, scales, pre/early, two fastself lags, mixture and exactage stay fixed. Strength0 remains target-autoregressive via fastself/age.',
                    intercept='For eachstrength two paired training-prefix draws estimate one unitwise correction clip(log((realtrainingfuturemean+.1)/(simtrainingfuturemean+.1)),±.25), added to POISSON logmean intercept, not finalBernoullilogit. No iteration; no assumption it exactly restores counts.',
                    selection='On two fresh paired TRAIN seeds2200000+10000pair+100fold+rep, minimize totalcountenergy/controltotalenergy +6x50mssequenceenergy/controlsequenceenergy. Statecontrol is a fixed eligible candidate atscore2. Guard allowances relative tostatecontrol are '+str(GUARDS)+'. All targets and normalization use200–500ms of six outertraininggroups. Cached model parameters were fit on these same six; this is training-only tuning, not nested validation.',
                    probe_seeds='2100000+10000pair+100fold+rep', outer_seeds='Exact original1800000+10000pair+100fold+rep; only selected candidate evaluated. Undamped and independentcontrol reuse matched cached draws/events.',
                    testing='Fixed100ms origin, actualprefix only, allunitjoint1ms draws, no actualspikes at/after100. Score200–500ms same rows/weights. No test arm/seed selection or rate cap/repair. Retain all failedparentresults.',
                    summary='Foldmetric means, eventspikecounts pooled; count and sequence energy reported separately.',
                    scope='Exploratory functional statistical network; damped histories do not infer biological strengths. Training selection may be optimistic; outer outcomes remain unused in fitting/selection.',
                    checks=dict(coefficient_map=True, parent_provenance=True, state_draws_replay_exact=True, test_suffix_perturbation_invariant=True),
                    rows=dict(fold_metrics=len(metrics), training_candidates=sum(len(r['training']) for r in results)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete', output=str(args.output_dir), summary=summary[-3:])), flush=True)


if __name__ == '__main__':
    main()
