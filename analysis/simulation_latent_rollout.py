"""Training-only latent trial innovations added to frozen stable future rollouts."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

import simulation_autoregressive_rollout as ar
import simulation_stable_rollout as stable

OUT = ar.coarse.ROOT/'results/simulation_network/latent_rollout'
ALPHAS = (0., .5, 1.)  # Covariance strengths, not log-amplitude strengths.
ARMS = ('parent', 'alpha_half', 'alpha_full')
MAX_SD = .45
GUARDS = dict(relative_rate_error=.03, unit_psth_rmse_hz=.5,
              adjusted_fano_mae=.15, covariance_error=.15)
FIT_KEYS = ('beta', 'history_mean', 'history_sd', 'state_mean', 'state_sd', 'age_beta', 'age_sd', 'rho')


def count_covariance(totals, condition, groups, weights):
    values, c, g, w = ar.collapse_group_condition_cells(totals, condition, groups, weights)
    residual = ar.condition_group_residuals(values, c, g, w)
    dof = (len(np.unique(c))-1)*(len(np.unique(g))-1)
    return residual.T @ residual/dof


def latent_shape(real, baseline_draws, conditions, groups, weights, area):
    """Compare separate draw covariances under the identical nuisance operator."""
    real_covariance = count_covariance(real.sum(1), conditions, groups, weights)
    simulated_covariances = np.array([count_covariance(x.sum(1), conditions, groups, weights) for x in baseline_draws])
    conditional_mean = np.mean([x.sum(1) for x in baseline_draws], axis=0)
    denominator = np.einsum('r,ru,rv->uv', weights/weights.sum(), conditional_mean, conditional_mean)
    missing = (real_covariance-simulated_covariances.mean(axis=0))/np.maximum(denominator, .25)
    variance = np.clip(.75*np.maximum(np.diag(missing), 0.), 0., MAX_SD**2)
    fractions = np.zeros(2)
    for a in (0, 1):
        units = np.flatnonzero(area == a)
        left, right = np.triu_indices(len(units), 1)
        u, v = units[left], units[right]
        product = np.sqrt(variance[u]*variance[v])
        fractions[a] = np.clip(np.sum(.5*missing[u, v]*product)/max(np.sum(product**2), 1e-12), 0., .7)
    shared_loading = np.sqrt(variance*fractions[area])
    own, other = np.flatnonzero(area == 0), np.flatnonzero(area == 1)
    product = shared_loading[own, None]*shared_loading[other][None]
    rho = float(np.clip(np.sum(.5*missing[np.ix_(own, other)]*product)/max(np.sum(product**2), 1e-12), -.8, .8))
    area_covariance = np.array([[1., rho], [rho, 1.]])
    private_variance = np.maximum(variance-shared_loading**2, 0.)
    covariance = np.diag(private_variance)+shared_loading[:, None]*shared_loading[None]*area_covariance[area[:, None], area[None, :]]
    np.testing.assert_allclose(np.diag(covariance), variance, atol=1e-14)
    if np.linalg.eigvalsh(covariance).min() < -1e-12:
        raise AssertionError('Latent covariance must be PSD')
    return dict(covariance=covariance, variance=variance, private_variance=private_variance,
                shared_loading=shared_loading, area_covariance=area_covariance, shared_fractions=fractions,
                real_count_covariance=real_covariance, baseline_count_covariances=simulated_covariances,
                missing_normalized_covariance=missing, conditional_mean=conditional_mean,
                normalization_denominator=denominator)


def sample_gain(shape, area, ntrial, seed, alpha):
    if alpha == 0.:
        return None
    rng = np.random.default_rng(seed+32000000)
    private = rng.normal(size=(ntrial, len(area)))*np.sqrt(shape['private_variance'])
    modes = rng.normal(size=(ntrial, 2)) @ np.linalg.cholesky(shape['area_covariance']).T
    normal = private+modes[:, area]*shape['shared_loading']
    return np.sqrt(alpha)*normal-.5*alpha*shape['variance']


def network_rollout(fitted, area, conditions, offset, prefix_counts, origin_ages, states, seed, log_gain):
    if log_gain is None:
        return ar.rollout(fitted, area, conditions, offset, prefix_counts, origin_ages, states, seed)
    if prefix_counts.shape[1] != 200 or np.any(origin_ages <= 0):
        raise AssertionError('Only a strictly prior100ms observed prefix is permitted')
    rng = np.random.default_rng(seed)
    ntrial, _, nunit = prefix_counts.shape
    buffer = np.zeros((ntrial, 600, nunit), dtype=np.int16)
    buffer[:, :200] = prefix_counts
    prefix, expected = ar.ms.count_prefix(buffer, area), ar.ms.count_prefix(offset, area)
    zstate = (states-fitted['state_mean'])/fitted['state_sd']
    scale = np.sqrt(ar.coarse.BIN_S/ar.ms.BIN_S)
    last = 3000-origin_ages.astype(np.int64)
    generated_ticks = np.full((ntrial, 400, nunit), -1, dtype=np.int32)
    maximum_log_mean, above, bins = -np.inf, 0, 0
    for t in range(100, 500):
        history = ar.histories_at(prefix, area, t)-ar.histories_at(expected, area, t)[conditions]
        history = (history-fitted['history_mean'])/fitted['history_sd']
        x = np.empty((ntrial, nunit, 14)); x[:, :, :9] = history[:, :, :9]
        x[:, :, 9:12] = zstate
        if t < 200:
            x[:, :, 11] = 0.
        x[:, :, 12:] = history[:, :, 9:]
        mean = np.log(offset[conditions, 100+t])+fitted['beta'][:, 0]+np.einsum('ruf,uf->ru', x*scale, fitted['beta'][:, 1:])+log_gain
        eta = ar.clock.calibrated_logit(np.minimum(mean, 700.), fitted['rho'])
        ages = np.minimum(t*30-last, ar.clock.MAX_AGE)
        ramps = ar.clock.age_ramps(ages, True)/fitted['age_sd']
        eta += fitted['age_beta'][:, 0]+np.einsum('ruf,uf->ru', ramps, fitted['age_beta'][:, 1:])
        probability = expit(eta)
        fired = rng.random(probability.shape) < probability
        phase = rng.integers(0, 30, size=probability.shape)
        ticks = t*30+phase
        generated_ticks[:, t-100] = np.where(fired, ticks, -1)
        last = np.where(fired, ticks, last)
        now = 100+t; buffer[:, now] = fired
        prefix[0][:, now+1] = prefix[0][:, now]+fired
        for a in (0, 1):
            prefix[1][a][:, now+1] = prefix[1][a][:, now]+fired[:, area == a].sum(axis=1)
        maximum_log_mean = max(maximum_log_mean, float(mean.max()))
        above += int((probability > .5).sum()); bins += probability.size
    return buffer[:, 300:], generated_ticks[:, 100:], dict(maximum_log_mean=maximum_log_mean, fraction_probability_above_half=above/bins)


def state_log_mean(data, counts, pre, train, offset, mask, coefficients, tails):
    features = ar.early.origin_features(counts, pre, data['condition'], data['area'], train, data['weights'])
    mean = np.empty((np.count_nonzero(mask), 300, len(data['area'])))
    rho = np.empty(len(data['area']))
    for u, label in enumerate(data['labels']):
        f = coefficients[label]
        z = (features[mask, u]-f['feature_training_mean'])/f['feature_training_sd']
        gain = f['intercept']+z @ np.asarray(f['standardized_coefficients'])
        mean[:, :, u] = np.log(offset[data['condition'][mask], 300:, u])+gain[:, None]
        rho[u] = tails[int(data['area'][u])]
    return mean, rho


def diagnostic(draws, real, weights):
    actual = real.sum(1); cut = np.quantile(actual, .95, axis=0)
    rw = weights[:, None]/weights.sum()/actual.shape[1]
    return dict(real_zero_count_fraction=float(np.sum(rw*(actual == 0))),
                generated_zero_count_fraction=float(np.mean([np.sum(rw*(x.sum(1) == 0)) for x in draws])),
                real_above95_fraction=float(np.sum(rw*(actual > cut))),
                generated_above95_fraction=float(np.mean([np.sum(rw*(x.sum(1) > cut)) for x in draws])),
                real_mean_unit_95th_count=float(cut.mean()),
                generated_mean_unit_95th_count=float(np.mean([np.quantile(x.sum(1), .95, axis=0).mean() for x in draws])))


def checks():
    ar.check_causality()
    rng = np.random.default_rng(17); area = np.array([0, 0, 1, 1])
    cond = np.tile(np.arange(4), 3); group = np.repeat(np.arange(3), 4); w = np.ones(12)
    real = rng.poisson(.03, (12, 300, 4)); draws = [rng.poisson(.02, (12, 300, 4)) for _ in range(4)]
    shape = latent_shape(real, draws, cond, group, w, area)
    assert shape['variance'].max() <= MAX_SD**2
    assert np.linalg.eigvalsh(shape['covariance']).min() >= -1e-12
    assert sample_gain(shape, area, 2, 5, 0.) is None
    normal = sample_gain(shape, area, 150000, 6, 1.)
    np.testing.assert_allclose(np.cov(normal, rowvar=False), shape['covariance'], atol=.003)
    np.testing.assert_allclose(np.exp(normal).mean(0), 1., atol=.004)
    # Nonzero-gain engine must be identical to the parent when passed zero gain.
    fit = dict(beta=rng.normal(0,.03,(4,15)),history_mean=np.zeros((4,11)),history_sd=np.ones((4,11)),
               state_mean=np.zeros((4,3)),state_sd=np.ones((4,3)),age_beta=np.zeros((4,5)),age_sd=np.ones((4,4)),rho=np.ones(4)*.01)
    prefix = rng.binomial(1,.03,(2,200,4)).astype(np.int16); offset=np.full((96,600,4),.02)
    args=(fit,area,np.arange(2),offset,prefix,np.full((2,4),30),np.zeros((2,4,3)),93)
    first = ar.rollout(*args); second = network_rollout(*args,np.zeros((2,4)))
    np.testing.assert_array_equal(first[0], second[0]); np.testing.assert_array_equal(first[1], second[1])


def process_pair(job):
    pair_index, names, out = job; pair = '/'.join(names)
    data = ar.coarse.paired_counts(names)
    counts, ages, pre, _ = ar.clock.exact_recordings(names, data)
    coefficients_all = json.loads((ar.early.OUT/'coefficients.json').read_text())
    with (ar.early.OUT/'tail_fits.csv').open() as f:
        tails_all = list(csv.DictReader(f))
    with (stable.OUT/'fold_metrics.csv').open() as f:
        parent_metrics = {int(r['fold']): r for r in csv.DictReader(f) if r['pair'] == pair and r['model'] == 'selected'}
    outputs, events, training, diagnostics, replays = [], [], [], [], []
    for fold, heldout in enumerate(ar.coarse.FOLDS):
        filename = f'{"_".join(names)}_fold{fold}_fit.npz'
        with np.load(stable.OUT/filename) as s, np.load(ar.OUT/filename) as a:
            parent = {k:s[k].copy() for k in s.files}; original = {k:a[k].copy() for k in a.files}
        test = np.isin(data['group'],heldout); train = ~test
        np.testing.assert_array_equal(parent['train_rows'],data['source_rows'][train])
        np.testing.assert_array_equal(parent['test_rows'],data['source_rows'][test])
        offset=original['offset'];area=data['area'];nunit=len(area)
        fitted = {k:parent[k].copy() for k in FIT_KEYS} if float(parent['selected_strength']) >= 0 else None
        states=ar.state.state_features(counts[:,100:].reshape(len(counts),50,10,nunit).sum(2),pre,data['condition'],area,train,data['weights'],offset[:,100:].reshape(96,50,10,nunit).sum(2))
        coefficients={r['unit']:r for r in coefficients_all if r['pair']==pair and r['fold']==fold and r['model']==ar.early.NEW_MODELS[-1]}
        tails={int(r['population']):float(r['poisson_mixture_weight']) for r in tails_all if r['pair']==pair and int(r['fold'])==fold and r['model']==ar.early.NEW_MODELS[-1]}
        train_mean,rho=state_log_mean(data,counts,pre,train,offset,train,coefficients,tails)
        test_mean,_=state_log_mean(data,counts,pre,train,offset,test,coefficients,tails)
        shape=None
        def draw(mask, seed, alpha=0., correction=None, altered=None):
            n=np.count_nonzero(mask);gain=sample_gain(shape,area,n,seed,alpha) if alpha else None
            if gain is not None and correction is not None:
                gain=gain+correction
            if fitted is None:
                logmean=train_mean if np.array_equal(mask,train) else test_mean
                if gain is None:
                    p=expit(ar.clock.calibrated_logit(logmean,rho))
                else:
                    p=expit(ar.clock.calibrated_logit(np.minimum(logmean+gain[:,None],700.),rho))
                c,t=ar.sample_control(p,seed)
                return c,t,dict(fraction_probability_above_half=float((p>.5).mean()),maximum_log_mean=float(logmean.max()+(0. if gain is None else gain.max())))
            source=counts if altered is None else altered
            return network_rollout(fitted,area,data['condition'][mask],offset,source[mask,:200],ages[mask,100],states[mask],seed,gain)
        wt,ct,gt=data['weights'][train],data['condition'][train],data['group'][train]
        realtrain=counts[train,300:]; scale,segment_scale=stable.scales(realtrain,wt)
        seedbase=10000*pair_index+100*fold
        fitting_draws=[draw(train,2500000+seedbase+rep)[0] for rep in range(4)]
        shape=latent_shape(realtrain,fitting_draws,ct,gt,wt,area)
        parent_mean=np.mean([np.average(x.sum(1),axis=0,weights=wt) for x in fitting_draws],axis=0)
        correction_by_alpha={0.:np.zeros(nunit)}
        candidate_draws={0.:[draw(train,2800000+seedbase+rep)[0] for rep in range(4)]}
        for alpha in ALPHAS[1:]:
            probe=[draw(train,2700000+seedbase+rep,alpha)[0] for rep in range(2)]
            simulated=np.mean([np.average(x.sum(1),axis=0,weights=wt) for x in probe],axis=0)
            correction=np.clip(np.log((parent_mean+.1)/(simulated+.1)),-.20,.20)
            correction_by_alpha[alpha]=correction
            candidate_draws[alpha]=[draw(train,2800000+seedbase+rep,alpha,correction)[0] for rep in range(4)]
        scores={alpha:stable.statistics(candidate_draws[alpha],realtrain,ct,gt,wt,area,scale,segment_scale) for alpha in ALPHAS}
        baseline=scores[0.]; candidates=[]
        for alpha in ALPHAS:
            score=scores[alpha]
            eligible=all(score[k]<=baseline[k]+allowance for k,allowance in GUARDS.items())
            combined=score['count_energy_score']/baseline['count_energy_score']+score['sequence_50ms_energy_score']/baseline['sequence_50ms_energy_score']
            candidates.append(dict(alpha=alpha,eligible=eligible,combined_energy_ratio=combined,
                                   correction_bound_hits=int((abs(correction_by_alpha[alpha])>=.20-1e-12).sum()),
                                   maximum_absolute_correction=float(abs(correction_by_alpha[alpha]).max()),**score))
        winner=min((r for r in candidates if r['eligible']),key=lambda r:r['combined_energy_ratio'])
        chosen=winner['alpha']
        for r in candidates:
            training.append(dict(pair=pair,fold=fold,selected=r is winner,**r))
        w,cond,group=data['weights'][test],data['condition'][test],data['group'][test]
        actual=counts[test,300:];actual_ticks=ar.real_future_ticks(names,data,test)
        changed=counts.copy();changed[test,200:]+=19
        changed_states=ar.state.state_features(changed[:,100:].reshape(len(counts),50,10,nunit).sum(2),pre,data['condition'],area,train,data['weights'],offset[:,100:].reshape(96,50,10,nunit).sum(2))
        np.testing.assert_array_equal(states[test],changed_states[test])
        np.testing.assert_array_equal(test_mean,state_log_mean(data,changed,pre,train,offset,test,coefficients,tails)[0])
        all_draws={};all_ticks={}
        for alpha,arm in zip(ALPHAS,ARMS):
            draws=[];ticks=[]
            for rep in range(ar.REPLICATES):
                seed=1800000+seedbase+rep
                c,t,d=draw(test,seed,alpha,correction_by_alpha[alpha])
                if alpha==0.:
                    np.testing.assert_array_equal(c,parent['selected_counts'][rep])
                if rep==0 and alpha>0:
                    cc,tt,_=draw(test,seed,alpha,correction_by_alpha[alpha],altered=changed)
                    np.testing.assert_array_equal(c,cc);np.testing.assert_array_equal(t,tt)
                draws.append(c);ticks.append(t)
                diagnostics.append(dict(pair=pair,fold=fold,arm=arm,realization=rep,**d))
            all_draws[alpha]=draws;all_ticks[alpha]=ticks
        for alpha,arm in [*zip(ALPHAS,ARMS),(chosen,'selected')]:
            score=stable.statistics(all_draws[alpha],actual,cond,group,w,area,scale,segment_scale)
            outputs.append(dict(pair=pair,fold=fold,model=arm,alpha=alpha,**score))
            diagnostics.append(dict(pair=pair,fold=fold,arm=arm,realization='all',**diagnostic(all_draws[alpha],actual,w)))
            for rep,ticks in enumerate(all_ticks[alpha]):
                score=ar.event_totals(actual_ticks,ticks,area,w)/ar.REPLICATES
                for a in (0,1):
                    events.append(dict(pair=pair,fold=fold,model=arm,realization=rep,area=a,**{f'component{k}':float(v) for k,v in enumerate(score[a])}))
        zero=[r for r in outputs if r['fold']==fold and r['model']=='parent'][-1]
        for key in ('count_energy_score','sequence_50ms_energy_score','unit_psth_rmse_hz','adjusted_fano_mae','covariance_error'):
            if zero[key]!=float(parent_metrics[fold][key]):
                raise AssertionError('Zero-strength metric did not replay exactly: '+key)
        replays.append(dict(pair=pair,fold=fold,zero_draws_exact=True,zero_metrics_exact=True,suffix_invariant=True,
                            parent_sha256=ar.coarse.sha256(stable.OUT/filename)))
        np.savez_compressed(out/filename,**shape,alphas=np.asarray(ALPHAS),corrections=np.array([correction_by_alpha[a] for a in ALPHAS]),selected_alpha=chosen,
                            selected_counts=np.asarray(all_draws[chosen]),actual_future_counts=actual,weights=w,conditions=cond,groups=group,
                            alpha_half_counts=np.asarray(all_draws[.5]),alpha_full_counts=np.asarray(all_draws[1.]),parent_counts=parent['selected_counts'],
                            train_rows=parent['train_rows'],test_rows=parent['test_rows'],parent_sha256=ar.coarse.sha256(stable.OUT/filename))
        print(json.dumps(dict(pair=pair,fold=fold,selected_alpha=chosen,variance_max=float(shape['variance'].max()),rho=float(shape['area_covariance'][0,1]))),flush=True)
    return dict(outputs=outputs,events=events,training=training,diagnostics=diagnostics,replays=replays)


def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    ar.coarse.write_table(path,[{k:r.get(k,'') for k in fields} for r in rows])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();checks()
    modules=(ar,stable,ar.distance,ar.early,ar.clock,ar.calibration,ar.ms,ar.coarse,ar.state)
    paths=[Path(m.__file__) for m in modules]
    paths += [stable.OUT/name for name in ('manifest.json','fold_metrics.csv')]
    paths += [ar.early.OUT/name for name in ('manifest.json','coefficients.json','tail_fits.csv')]
    paths += [directory/f'{"_".join(names)}_fold{fold}_fit.npz' for directory in (ar.OUT,stable.OUT) for names in ar.coarse.PAIRS for fold in range(4)]
    hashes={str(p):ar.coarse.sha256(p) for p in paths}
    parent=json.loads((stable.OUT/'manifest.json').read_text())
    if parent['script_sha256']!=ar.coarse.sha256(stable.__file__):raise AssertionError('Stable source changed')
    for path,digest in parent['input_sha256'].items():
        if ar.coarse.sha256(path)!=digest:raise AssertionError('Stable ancestor changed')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    jobs=[(i,tuple(names),args.output_dir) for i,names in enumerate(ar.coarse.PAIRS)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,2)) as pool:results=list(pool.map(process_pair,jobs))
    else:results=[process_pair(job) for job in jobs]
    metrics=[r for x in results for r in x['outputs']];events=[r for x in results for r in x['events']]
    summary=[];event_rows=[]
    keys=('count_energy_score','sequence_50ms_energy_score','unit_psth_rmse_hz','adjusted_fano_mae','covariance_error','mean_rate_hz','real_mean_rate_hz','simulated_adjusted_fano','real_adjusted_fano')
    for pair in [*('/'.join(n) for n in ar.coarse.PAIRS),'all']:
        for arm in (*ARMS,'selected'):
            rows=[r for r in metrics if (pair=='all' or r['pair']==pair) and r['model']==arm]
            summary.append(dict(pair=pair,model=arm,**{k:float(np.mean([r[k] for r in rows])) for k in keys}))
            erows=[r for r in events if (pair=='all' or r['pair']==pair) and r['model']==arm]
            total=np.array([[r[f'component{k}'] for k in range(7)] for r in erows]).sum(0)
            left,right,ceiling=total[:3]
            for k,tol in enumerate(ar.TOLERANCES_MS):
                match=total[3+k]
                event_rows.append(dict(pair=pair,model=arm,tolerance_ms=tol,matched_spikes=match,real_spikes=left,generated_spikes=right,
                                       event_f1=2*match/(left+right),count_ceiling=2*ceiling/(left+right),timing_efficiency=match/ceiling))
    for p in paths:
        if hashes[str(p)]!=ar.coarse.sha256(p):raise AssertionError('Input changed during run')
    tables={'summary':summary,'fold_metrics':metrics,'event_summary':event_rows,'event_components':events,
            'training_candidates':[r for x in results for r in x['training']],
            'diagnostics':[r for x in results for r in x['diagnostics']],
            'replay_checks':[r for x in results for r in x['replays']]}
    for name,rows in tables.items():write(args.output_dir/f'{name}.csv',rows)
    manifest=dict(script_sha256=ar.coarse.sha256(__file__),input_sha256=hashes,mat_sha256=parent['mat_sha256'],alphas=ALPHAS,origin_s=.1,score_window_s=[.2,.5],
                  shape='Four training parent draws; real minus MEAN of separately condition+group residualized count covariance perdraw. Divide by average conditionalMCmean outerproducts (floor.25). Positive diagonal shrunk.75,capped.45². Withinareaoffdiagonal LS shrunk.5 gives sharedfractions in[0,.7]; signedcrossareaLS shrunk.5 gives rho in[-.8,.8]. Unitprivate variance equals totalbudget minus area contribution. PSD byconstruction.',
                  innovation='New independentGaussian private+2area trial state sampled at100ms. Alpha is COVARIANCE strength: sqrt(alpha)*z−.5alpha*variance added toPoissonlogmean. Mean-one latentmultiplier does notguarantee preservedoutputmean underoccupancy/feedback.',
                  correction='Two trainingprobes/alpha at2700000+10000pair+100fold+rep fit one Poissonintercept correction clip±.20 towardthefourdrawPARENTtrainingmean, not realmean. Zero bypasses gains/corrections andcalls exactparentengine.',
                  selection='Freshfourtrainingdraws at2800000+10000pair+100fold+rep; minimize totalcountenergy/zero +6x50mssequenceenergy/zero withguardallowances '+str(GUARDS)+'. Ties retainzero. Cachedparentandlatent fitting use samesix outertraininggroups; training-only tuning, notnestedvalidation.',
                  fitting_seeds='2500000+10000pair+100fold+rep,fourdraws',outer_seeds='Original1800000+10000pair+100fold+rep,fourdraws; allfixedalphas andselected reported',
                  causality='Actualprefix ends strictlybefore100ms; only pre/early states remain observed. Statefallback uses savedoriginstate coefficients/mixture; network uses its own spikes after100. Independentlatent RNG seed=spikeseed+32000000; gainzero bypasses thisRNG. Noactualfutureinputs.',
                  interpretation='Exploratory functional statistical network. Moment deficit includes conditional mean misspecification and finiteMC error. Added innovations improve potential distributional spread, not alignment to an unknown realized trial. Fixedheldoutfolds previously explored; no test tuning here.',
                  metrics='Identicalheldoutrows/weights, future200–500 only. Eachrealization scoredseparately forPSTH/Fano/covariance; fourdrawunbiasedenergy; one-to-oneeventcoincidence. Summary averagespair/folds; eventcounts poolspikes.',
                  checks=dict(PSD_and_budget=True,latent_covariance_sampling=True,mean_one_gain_sampling=True,zero_engine_exact=True,zero_cached_draws_and_metrics_exact=True,suffix_invariance=True),
                  rows=dict(folds=len(metrics),train_candidates=sum(len(r['training']) for r in results)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',summary=summary[-4:])),flush=True)


if __name__=='__main__':main()
