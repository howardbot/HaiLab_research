"""Training-only soft exact-age correction of frozen latent future rollouts."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

import simulation_latent_rollout as latent
ar = latent.ar
stable = latent.stable
OUT = ar.coarse.ROOT/'results/simulation_network/refractory_rollout'
STRENGTHS = (0., .5, 1.)
ARMS = ('parent', 'half_recovery', 'full_recovery')
AGE_EDGES = np.array([30, 60, 120, 240, 600])
PRIOR_RISK = 200.
KERNEL_BOUND = np.log(2.)
GUARDS = dict(relative_rate_error=.015, unit_psth_rmse_hz=.25,
              adjusted_fano_mae=.05, covariance_error=.05)


def age_statistics(counts, ages, weights):
    """Weighted risk bins and occupied bins, unit x six50ms strata x six ages."""
    if counts.shape != ages.shape or counts.shape[1] != 300 or np.any(ages <= 0):
        raise AssertionError('Expected future counts and strictly positive prior ages')
    nunit = counts.shape[2]
    risk = np.zeros((nunit, 6, 6)); events = np.zeros_like(risk)
    category = np.searchsorted(AGE_EDGES, ages, side='right')
    for time in range(6):
        select = slice(time*50, (time+1)*50)
        for age in range(6):
            at_risk = category[:, select] == age
            risk[:, time, age] = np.einsum('r,rtu->u', weights, at_risk)
            events[:, time, age] = np.einsum('r,rtu->u', weights, at_risk*counts[:, select])
    return dict(risk=risk, events=events)


def mean_age_statistics(values):
    return {key:np.mean([v[key] for v in values],axis=0) for key in ('risk','events')}


def paired_contrasts(real, simulated, area):
    """Use identical exposure weights and shrinkage for both sides of a contrast.

    Separate area priors can confound unequal unit/age exposure composition with
    recovery. Common harmonic exposures guarantee zero difference whenever the
    two sides have the same unit/time/age event probabilities.
    """
    harmonic = real['risk']*simulated['risk']/(real['risk']+simulated['risk']+1.)
    raw_real = np.divide(real['events'],real['risk'],out=np.zeros_like(real['risk']),where=real['risk']>0)
    raw_sim = np.divide(simulated['events'],simulated['risk'],out=np.zeros_like(simulated['risk']),where=simulated['risk']>0)
    reliability = harmonic/(harmonic+PRIOR_RISK)
    real_probability = np.empty_like(harmonic)
    sim_probability = np.empty_like(harmonic)
    for a in (0, 1):
        units = area == a
        denominator = harmonic[units].sum(0)
        for raw,probability in ((raw_real,real_probability),(raw_sim,sim_probability)):
            pooled = np.divide((harmonic[units]*raw[units]).sum(0),denominator,
                               out=np.full_like(denominator,.5),where=denominator>0)
            probability[units] = reliability[units]*raw[units]+(1.-reliability[units])*pooled
    real_eta = logit(np.clip(real_probability,1e-12,1.-1e-12))
    sim_eta = logit(np.clip(sim_probability,1e-12,1.-1e-12))
    weights = harmonic*(harmonic[:, :, -1:]>0)
    return real_eta-real_eta[:, :, -1:],sim_eta-sim_eta[:, :, -1:],weights


def fit_kernel(real, simulated, area):
    real_contrast,sim_contrast,weight = paired_contrasts(real,simulated,area)
    difference = real_contrast-sim_contrast
    kernel = np.divide((weight*difference).sum(1),weight.sum(1),out=np.zeros((len(area),6)),where=weight.sum(1)>0)
    kernel = np.clip(kernel,-KERNEL_BOUND,KERNEL_BOUND)
    kernel[:, -1] = 0.
    return kernel


def hazard_error(real, simulated, area):
    real_contrast,sim_contrast,paired_weight = paired_contrasts(real,simulated,area)
    difference = (real_contrast-sim_contrast)[:,:,:-1]
    weights = real['risk'][:,:,:-1]*(paired_weight[:,:,:-1]>0)
    return float(np.sqrt(np.sum(weights*difference**2)/max(weights.sum(),1.)))


def network_draw(fitted, area, conditions, offset, prefix_counts, origin_ages, states, seed, gain, kernel, correction):
    """Same all-unit simultaneous updates as latent parent; adds final-logit age term."""
    rng = np.random.default_rng(seed)
    ntrial,_,nunit=prefix_counts.shape
    buffer=np.zeros((ntrial,600,nunit),dtype=np.int16);buffer[:,:200]=prefix_counts
    prefix=ar.ms.count_prefix(buffer,area);expected=ar.ms.count_prefix(offset,area)
    zstate=(states-fitted['state_mean'])/fitted['state_sd']
    scale=np.sqrt(ar.coarse.BIN_S/ar.ms.BIN_S)
    last=3000-origin_ages.astype(np.int64)
    ticks_out=np.full((ntrial,400,nunit),-1,dtype=np.int32)
    age_out=np.empty((ntrial,300,nunit),dtype=np.int16)
    maximum=-np.inf;above=0;bins=0
    for t in range(100,500):
        history=ar.histories_at(prefix,area,t)-ar.histories_at(expected,area,t)[conditions]
        history=(history-fitted['history_mean'])/fitted['history_sd']
        x=np.empty((ntrial,nunit,14));x[:,:,:9]=history[:,:,:9];x[:,:,9:12]=zstate
        if t<200:x[:,:,11]=0.
        x[:,:,12:]=history[:,:,9:]
        mean=np.log(offset[conditions,100+t])+fitted['beta'][:,0]+np.einsum('ruf,uf->ru',x*scale,fitted['beta'][:,1:])+gain+correction
        eta=ar.clock.calibrated_logit(np.minimum(mean,700.),fitted['rho'])
        age=np.minimum(t*30-last,ar.clock.MAX_AGE)
        if np.any(age<=0):raise AssertionError('Only strictly previous spikes may set age')
        eta+=fitted['age_beta'][:,0]+np.einsum('ruf,uf->ru',ar.clock.age_ramps(age,True)/fitted['age_sd'],fitted['age_beta'][:,1:])
        eta+=kernel[np.arange(nunit)[None],np.searchsorted(AGE_EDGES,age,side='right')]
        p=expit(eta);fired=rng.random(p.shape)<p
        phase=rng.integers(0,30,size=p.shape);ticks=t*30+phase
        ticks_out[:,t-100]=np.where(fired,ticks,-1);last=np.where(fired,ticks,last)
        now=100+t;buffer[:,now]=fired
        prefix[0][:,now+1]=prefix[0][:,now]+fired
        for a in (0,1):prefix[1][a][:,now+1]=prefix[1][a][:,now]+fired[:,area==a].sum(1)
        if t>=200:age_out[:,t-200]=age
        maximum=max(maximum,float(mean.max()));above+=int((p>.5).sum());bins+=p.size
    return buffer[:,300:],ticks_out[:,100:],age_out,dict(maximum_log_mean=maximum,fraction_probability_above_half=above/bins)


def state_draw(logmean, rho, origin_ages, seed, gain, kernel, correction):
    """Warm100–200 separately; preserve the parent's future uniforms/phases."""
    rng=np.random.default_rng(seed)
    ntrial,_,nunit=logmean.shape
    uniform=rng.random((ntrial,300,nunit));phase=rng.integers(0,30,size=uniform.shape)
    warm=np.random.default_rng(seed+41000000)
    warm_uniform=warm.random((ntrial,100,nunit));warm_phase=warm.integers(0,30,size=warm_uniform.shape)
    last=3000-origin_ages.astype(np.int64)
    counts=np.empty((ntrial,300,nunit),dtype=np.int16);ticks_out=np.full_like(counts,-1,dtype=np.int32)
    ages=np.empty_like(counts,dtype=np.int16);above=0;bins=0
    for t in range(100,500):
        mean=logmean[:,t-100]+gain+correction
        eta=ar.clock.calibrated_logit(np.minimum(mean,700.),rho)
        age=np.minimum(t*30-last,ar.clock.MAX_AGE)
        if np.any(age<=0):raise AssertionError('State branch used noncausal age')
        eta+=kernel[np.arange(nunit)[None],np.searchsorted(AGE_EDGES,age,side='right')]
        p=expit(eta)
        u,ph=(warm_uniform[:,t-100],warm_phase[:,t-100]) if t<200 else (uniform[:,t-200],phase[:,t-200])
        fired=u<p;ticks=t*30+ph;last=np.where(fired,ticks,last)
        if t>=200:
            counts[:,t-200]=fired;ticks_out[:,t-200]=np.where(fired,ticks,-1);ages[:,t-200]=age
        above+=int((p>.5).sum());bins+=p.size
    return counts,ticks_out,ages,dict(maximum_log_mean=float(logmean.max()+gain.max()+correction.max()),fraction_probability_above_half=above/bins)


def state_mean(data, counts, pre, train, offset, mask, coefficients, tails):
    features=ar.early.origin_features(counts,pre,data['condition'],data['area'],train,data['weights'])
    mean=np.empty((np.count_nonzero(mask),400,len(data['area'])));rho=np.empty(len(data['area']))
    for u,label in enumerate(data['labels']):
        f=coefficients[label];z=(features[mask,u]-f['feature_training_mean'])/f['feature_training_sd']
        gain=f['intercept']+z@np.asarray(f['standardized_coefficients'])
        mean[:,:,u]=np.log(offset[data['condition'][mask],200:,u])+gain[:,None]
        rho[u]=tails[int(data['area'][u])]
    return mean,rho


def checks():
    rng=np.random.default_rng(62);area=np.array([0,0,1,1])
    counts=rng.binomial(1,.02,(2,300,4));ages=rng.integers(1,601,(2,300,4));w=np.array([1.,.5])
    summary=age_statistics(counts,ages,w)
    np.testing.assert_allclose(summary['risk'].sum(),w.sum()*300*4)
    np.testing.assert_allclose(summary['events'].sum(),np.einsum('r,rtu->',w,counts))
    np.testing.assert_array_equal(fit_kernel(summary,summary,area),0.)
    assert hazard_error(summary,summary,area)==0.
    # Equal conditional hazards must remain a null even if exposure composition
    # differs sharply by unit, time and age across the two sides.
    common_probability=rng.uniform(.001,.2,(4,6,6))
    risk_real=rng.uniform(20.,3000.,(4,6,6))
    risk_sim=rng.uniform(20.,3000.,(4,6,6))
    matched_real=dict(risk=risk_real,events=risk_real*common_probability)
    matched_sim=dict(risk=risk_sim,events=risk_sim*common_probability)
    np.testing.assert_allclose(fit_kernel(matched_real,matched_sim,area),0.,atol=1e-12)
    assert hazard_error(matched_real,matched_sim,area)<1e-12
    np.testing.assert_array_equal(np.searchsorted(AGE_EDGES,[1,29,30,59,60,119,120,239,240,599,600],side='right'),[0,0,1,1,2,2,3,3,4,4,5])
    logmean=np.full((2,400,4),np.log(.02));gain=rng.normal(0,.05,(2,4));zero=np.zeros((4,6));correction=np.zeros(4)
    c,t,age,_=state_draw(logmean,np.ones(4)*.01,np.ones((2,4),int)*30,93,gain,zero,correction)
    p=expit(ar.clock.calibrated_logit(logmean[:,100:]+gain[:,None],np.ones(4)*.01))
    reference=ar.sample_control(p,93)
    np.testing.assert_array_equal(c,reference[0]);np.testing.assert_array_equal(t,reference[1]);assert np.all(age>0)
    fit=dict(beta=rng.normal(0,.03,(4,15)),history_mean=np.zeros((4,11)),history_sd=np.ones((4,11)),state_mean=np.zeros((4,3)),state_sd=np.ones((4,3)),age_beta=np.zeros((4,5)),age_sd=np.ones((4,4)),rho=np.ones(4)*.01)
    prefix=rng.binomial(1,.03,(2,200,4)).astype(np.int16);offset=np.full((96,600,4),.02)
    args=(fit,area,np.arange(2),offset,prefix,np.full((2,4),30),np.zeros((2,4,3)),93,gain)
    first=latent.network_rollout(*args);second=network_draw(*args,zero,correction)
    np.testing.assert_array_equal(first[0],second[0]);np.testing.assert_array_equal(first[1],second[1])


def process_pair(job):
    pair_index,names,out=job;pair='/'.join(names)
    data=ar.coarse.paired_counts(names);counts,ages,pre,_=ar.clock.exact_recordings(names,data)
    coefficients_all=json.loads((ar.early.OUT/'coefficients.json').read_text())
    with (ar.early.OUT/'tail_fits.csv').open() as f:tails_all=list(csv.DictReader(f))
    with (latent.OUT/'fold_metrics.csv').open() as f:parent_metrics={int(r['fold']):r for r in csv.DictReader(f) if r['pair']==pair and r['model']=='selected'}
    metrics=[];events=[];training=[];replays=[];diagnostics=[]
    for fold,heldout in enumerate(ar.coarse.FOLDS):
        filename=f'{"_".join(names)}_fold{fold}_fit.npz'
        with np.load(latent.OUT/filename) as l,np.load(stable.OUT/filename) as s,np.load(ar.OUT/filename) as a:
            parent={k:l[k].copy() for k in l.files};stablefit={k:s[k].copy() for k in s.files};original={k:a[k].copy() for k in a.files}
        test=np.isin(data['group'],heldout);train=~test;area=data['area'];nunit=len(area);offset=original['offset']
        np.testing.assert_array_equal(parent['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(parent['test_rows'],data['source_rows'][test])
        fitted={k:stablefit[k].copy() for k in latent.FIT_KEYS} if float(stablefit['selected_strength'])>=0 else None
        alpha=float(parent['selected_alpha']);basecorrection=parent['corrections'][latent.ALPHAS.index(alpha)]
        states=ar.state.state_features(counts[:,100:].reshape(len(counts),50,10,nunit).sum(2),pre,data['condition'],area,train,data['weights'],offset[:,100:].reshape(96,50,10,nunit).sum(2))
        coefficients={r['unit']:r for r in coefficients_all if r['pair']==pair and r['fold']==fold and r['model']==ar.early.NEW_MODELS[-1]}
        tails={int(r['population']):float(r['poisson_mixture_weight']) for r in tails_all if r['pair']==pair and int(r['fold'])==fold and r['model']==ar.early.NEW_MODELS[-1]}
        train_mean,rho=state_mean(data,counts,pre,train,offset,train,coefficients,tails)
        test_mean,_=state_mean(data,counts,pre,train,offset,test,coefficients,tails)
        zero=np.zeros((nunit,6));kernel=zero
        def draw(mask,seed,strength=0.,correction=None,altered=None):
            gain=latent.sample_gain(parent,area,np.count_nonzero(mask),seed,alpha)
            if gain is None:gain=np.zeros((np.count_nonzero(mask),nunit))
            else:gain=gain+basecorrection
            extra=np.zeros(nunit) if correction is None else correction
            source=counts if altered is None else altered
            mean=train_mean if np.array_equal(mask,train) else test_mean
            if fitted is None:
                result=state_draw(mean,rho,ages[mask,100],seed,gain,kernel*strength,extra)
                if strength==0.:
                    # Delegate zero's forecast and RNG to the exact frozen parent.
                    p=expit(ar.clock.calibrated_logit(mean[:,100:]+gain[:,None],rho))
                    c,t=ar.sample_control(p,seed)
                    np.testing.assert_array_equal(result[0],c);np.testing.assert_array_equal(result[1],t)
                    return c,t,result[2],result[3]
                return result
            result=network_draw(fitted,area,data['condition'][mask],offset,source[mask,:200],ages[mask,100],states[mask],seed,gain,kernel*strength,extra)
            if strength==0.:
                original_gain=None if alpha==0. else gain
                c,t,_=latent.network_rollout(fitted,area,data['condition'][mask],offset,source[mask,:200],ages[mask,100],states[mask],seed,original_gain)
                np.testing.assert_array_equal(result[0],c);np.testing.assert_array_equal(result[1],t)
                return c,t,result[2],result[3]
            return result
        wt,ct,gt=data['weights'][train],data['condition'][train],data['group'][train]
        realtrain=counts[train,300:];real_age=age_statistics(realtrain,ages[train,200:],wt)
        scale,segment_scale=stable.scales(realtrain,wt);seedbase=10000*pair_index+100*fold
        fitting=[draw(train,3100000+seedbase+rep) for rep in range(4)]
        reference_age=mean_age_statistics([age_statistics(x[0],x[2],wt) for x in fitting])
        kernel=fit_kernel(real_age,reference_age,area)
        target_mean=np.mean([np.average(x[0].sum(1),axis=0,weights=wt) for x in fitting],axis=0)
        corrections={0.:np.zeros(nunit)}
        candidate_draws={0.:[draw(train,3300000+seedbase+rep) for rep in range(4)]}
        for strength in STRENGTHS[1:]:
            probe=[draw(train,3200000+seedbase+rep,strength) for rep in range(2)]
            simulated=np.mean([np.average(x[0].sum(1),axis=0,weights=wt) for x in probe],axis=0)
            correction=np.clip(np.log((target_mean+.1)/(simulated+.1)),-.15,.15)
            corrections[strength]=correction
            candidate_draws[strength]=[draw(train,3300000+seedbase+rep,strength,correction) for rep in range(4)]
        scores={};candidates=[]
        for strength in STRENGTHS:
            values=candidate_draws[strength]
            score=stable.statistics([x[0] for x in values],realtrain,ct,gt,wt,area,scale,segment_scale)
            simulated=mean_age_statistics([age_statistics(x[0],x[2],wt) for x in values])
            score['short_hazard_error']=hazard_error(real_age,simulated,area)
            scores[strength]=score
        baseline=scores[0.]
        for strength in STRENGTHS:
            score=scores[strength]
            eligible=all(score[k]<=baseline[k]+v for k,v in GUARDS.items())
            eligible=eligible and score['short_hazard_error']<=baseline['short_hazard_error']+1e-12
            eligible=eligible and score['count_energy_score']<=baseline['count_energy_score']*1.005
            eligible=eligible and score['sequence_50ms_energy_score']<=baseline['sequence_50ms_energy_score']*1.005
            objective=score['count_energy_score']/baseline['count_energy_score']+score['sequence_50ms_energy_score']/baseline['sequence_50ms_energy_score']+score['short_hazard_error']/max(baseline['short_hazard_error'],.05)
            candidates.append(dict(strength=strength,eligible=eligible,objective=objective,correction_bound_hits=int((abs(corrections[strength])>=.15-1e-12).sum()),**score))
        winner=min((r for r in candidates if r['eligible']),key=lambda r:r['objective']);chosen=winner['strength']
        for row in candidates:training.append(dict(pair=pair,fold=fold,selected=row is winner,**row))
        w,cond,group=data['weights'][test],data['condition'][test],data['group'][test]
        actual=counts[test,300:];actual_ticks=ar.real_future_ticks(names,data,test)
        actual_grid=np.full(actual.shape,-1,dtype=np.int32)
        for r,trial in enumerate(actual_ticks):
            for u,ticks in enumerate(trial):actual_grid[r,ticks//30-200,u]=ticks
        actual_age=age_statistics(actual,ages[test,200:],w)
        changed=counts.copy();changed[test,200:]+=23
        changed_states=ar.state.state_features(changed[:,100:].reshape(len(counts),50,10,nunit).sum(2),pre,data['condition'],area,train,data['weights'],offset[:,100:].reshape(96,50,10,nunit).sum(2))
        np.testing.assert_array_equal(states[test],changed_states[test])
        np.testing.assert_array_equal(test_mean,state_mean(data,changed,pre,train,offset,test,coefficients,tails)[0])
        draws_by_strength={};ticks_by_strength={};ages_by_strength={}
        for strength,arm in zip(STRENGTHS,ARMS):
            values=[]
            for rep in range(4):
                seed=1800000+seedbase+rep;value=draw(test,seed,strength,corrections[strength]);values.append(value)
                if strength==0.:np.testing.assert_array_equal(value[0],parent['selected_counts'][rep])
                if rep==0 and strength>0:
                    alternate=draw(test,seed,strength,corrections[strength],altered=changed)
                    np.testing.assert_array_equal(value[0],alternate[0]);np.testing.assert_array_equal(value[1],alternate[1])
                diagnostics.append(dict(pair=pair,fold=fold,arm=arm,realization=rep,**value[3]))
            draws_by_strength[strength]=[v[0] for v in values];ticks_by_strength[strength]=[v[1] for v in values];ages_by_strength[strength]=[v[2] for v in values]
        for strength,arm in [*zip(STRENGTHS,ARMS),(chosen,'selected')]:
            ds=draws_by_strength[strength];ts=ticks_by_strength[strength]
            score=stable.statistics(ds,actual,cond,group,w,area,scale,segment_scale)
            simulated_age=mean_age_statistics([age_statistics(c,a,w) for c,a in zip(ds,ages_by_strength[strength])])
            score['short_hazard_error']=hazard_error(actual_age,simulated_age,area)
            metrics.append(dict(pair=pair,fold=fold,model=arm,strength=strength,**score))
            for rep,ticks in enumerate(ts):
                totals=ar.event_totals(actual_ticks,ticks,area,w)/4
                for a in (0,1):events.append(dict(pair=pair,fold=fold,model=arm,realization=rep,area=a,**{f'component{k}':float(v) for k,v in enumerate(totals[a])}))
        replay=[r for r in metrics if r['fold']==fold and r['model']=='parent'][-1]
        for key in ('count_energy_score','sequence_50ms_energy_score','unit_psth_rmse_hz','adjusted_fano_mae','covariance_error'):
            if replay[key]!=float(parent_metrics[fold][key]):raise AssertionError('Frozen latent zero metric changed')
        replays.append(dict(pair=pair,fold=fold,zero_counts_exact=True,zero_metrics_exact=True,suffix_invariant=True,parent_sha256=ar.coarse.sha256(latent.OUT/filename)))
        np.savez_compressed(out/filename,kernel=kernel,strengths=np.asarray(STRENGTHS),corrections=np.array([corrections[s] for s in STRENGTHS]),selected_strength=chosen,
                            selected_counts=np.asarray(draws_by_strength[chosen]),parent_counts=parent['selected_counts'],actual_future_counts=actual,weights=w,conditions=cond,groups=group,
                            selected_ticks=np.asarray(ticks_by_strength[chosen]),parent_ticks=np.asarray(ticks_by_strength[0.]),actual_future_tick_grid=actual_grid,
                            half_recovery_counts=np.asarray(draws_by_strength[.5]),full_recovery_counts=np.asarray(draws_by_strength[1.]),
                            half_recovery_ticks=np.asarray(ticks_by_strength[.5]),full_recovery_ticks=np.asarray(ticks_by_strength[1.]),
                            train_rows=parent['train_rows'],test_rows=parent['test_rows'],real_training_risk=real_age['risk'],real_training_events=real_age['events'],
                            parent_training_risk=reference_age['risk'],parent_training_events=reference_age['events'],parent_sha256=ar.coarse.sha256(latent.OUT/filename))
        print(json.dumps(dict(pair=pair,fold=fold,selected_strength=chosen,training_hazard_parent=baseline['short_hazard_error'],training_hazard_selected=scores[chosen]['short_hazard_error'])),flush=True)
    return dict(metrics=metrics,events=events,training=training,diagnostics=diagnostics,replays=replays)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();checks()
    modules=(latent,ar,stable,ar.distance,ar.early,ar.clock,ar.calibration,ar.ms,ar.coarse,ar.state)
    paths=[Path(m.__file__) for m in modules]
    paths += [latent.OUT/name for name in ('manifest.json','fold_metrics.csv')]
    paths += [ar.early.OUT/name for name in ('coefficients.json','tail_fits.csv')]
    paths += [directory/f'{"_".join(names)}_fold{fold}_fit.npz' for directory in (ar.OUT,stable.OUT,latent.OUT) for names in ar.coarse.PAIRS for fold in range(4)]
    hashes={str(p):ar.coarse.sha256(p) for p in paths};parent=json.loads((latent.OUT/'manifest.json').read_text())
    if parent['script_sha256']!=ar.coarse.sha256(latent.__file__):raise AssertionError('Latent source differs from frozen run')
    for path,digest in parent['input_sha256'].items():
        if ar.coarse.sha256(path)!=digest:raise AssertionError('Latent ancestor changed')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    jobs=[(i,tuple(names),args.output_dir) for i,names in enumerate(ar.coarse.PAIRS)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,2)) as pool:results=list(pool.map(process_pair,jobs))
    else:results=[process_pair(job) for job in jobs]
    metrics=[r for x in results for r in x['metrics']];events=[r for x in results for r in x['events']]
    summary=[];event_rows=[]
    keys=('count_energy_score','sequence_50ms_energy_score','unit_psth_rmse_hz','adjusted_fano_mae','covariance_error','mean_rate_hz','real_mean_rate_hz','simulated_adjusted_fano','real_adjusted_fano','short_hazard_error')
    for pair in [*('/'.join(n) for n in ar.coarse.PAIRS),'all']:
        for arm in (*ARMS,'selected'):
            rows=[r for r in metrics if (pair=='all' or r['pair']==pair) and r['model']==arm]
            summary.append(dict(pair=pair,model=arm,**{k:float(np.mean([r[k] for r in rows])) for k in keys}))
            selected=[r for r in events if (pair=='all' or r['pair']==pair) and r['model']==arm]
            total=np.array([[r[f'component{k}'] for k in range(7)] for r in selected]).sum(0);left,right,ceiling=total[:3]
            for k,tol in enumerate(ar.TOLERANCES_MS):
                match=total[3+k];event_rows.append(dict(pair=pair,model=arm,tolerance_ms=tol,matched_spikes=match,real_spikes=left,generated_spikes=right,event_f1=2*match/(left+right),count_ceiling=2*ceiling/(left+right),timing_efficiency=match/ceiling))
    for path in paths:
        if hashes[str(path)]!=ar.coarse.sha256(path):raise AssertionError('Frozen ancestor changed during run')
    tables={'summary':summary,'fold_metrics':metrics,'event_summary':event_rows,'event_components':events,'training_candidates':[r for x in results for r in x['training']],
            'diagnostics':[r for x in results for r in x['diagnostics']],'replay_checks':[r for x in results for r in x['replays']]}
    for name,rows in tables.items():latent.write(args.output_dir/f'{name}.csv',rows)
    manifest=dict(script_sha256=ar.coarse.sha256(__file__),input_sha256=hashes,mat_sha256=parent['mat_sha256'],strengths=STRENGTHS,origin_s=.1,score_window_s=[.2,.5],age_edges_ticks=AGE_EDGES.tolist(),kernel_bound=KERNEL_BOUND,
                  risk='Exact age atbinleft from strictlyprior30kHz spike; ageclasses<1,1–2,2–4,4–8,8–20,>=20ms. Current outcome isnext1ms binoccupancy. Leftedgeage<1ms doesnot imply physiologicalISI<1ms; nohardcutoff orpostfilter.',
                  fitting='Fourfreshfrozenlatenttrainingrollouts at3100000+10000pair+100fold+rep. Weightedrisk/eventarrays unit×six50ms×sixages. Rawp=events/risk. CommonH=realrisk*simrisk/(realrisk+simrisk+1); area/time/age qside=sumunit(H*rawpside)/sumunitH, emptyq=.5. Commonlambda=H/(H+200); pside=lambda*rawpside+(1-lambda)*qside, cliponlyafter. Contrastlogodds tosameunit/time>=20ms. Poolreal−simcontrast overtime withH,maskingmissingpairedage/referenceexposure; bound±log2,>=20referencezero. Thispairedexposurematchingreplacesfailedindependentsidepriors archivedunderfailed_protocol_area_prior.',
                  dynamics='Addstrength*kernel atFINAL calibratedBernoullilogit afteroldagecorrection inbothnetwork/statefallback. Actualprefixendsbefore100; newhistory isgenerated. Statefallback extends frozenoriginstate gain+knownoffsetto100–200, warmupRNG=seed+41000000; futureuniforms/phases useexactoriginalbulk300binRNG. Noactualageat200 enterssimulation.',
                  compensation='TwoTRAINprobes at3200000+10000pair+100fold+rep; onePoissoninterceptcorrectionclip±.15 towardfourdrawfrozenPARENTtrainingmean. Latentshape/selectedalpha/latentmeancomp stayfixed. Zero directlydelegatesparentforecasts and independentlychecksnewtraceenginezero counts/ticks.',
                  selection='FourfreshTRAINdraws at3300000+10000pair+100fold+rep. Objective=countenergy/parent+6x50mssequenceenergy/parent+shorthazarderror/max(parenterror,.05). Hazarderror real-short-risk-weightedRMSE ofpairedarea-shrunklogoddscontrastdifferences acrossunit/time/shortages,maskingmissingpairedage/referenceexposures. Eligible ifhazarderror<=parent; countenergy andsequenceenergy each<=parent*1.005; additionalallowances '+str(GUARDS)+'. Tiesretainzero. Training-only tuning onsamesixgroupsusedforancestors,notnestedvalidation.',
                  testing='Allfixedarms+selected onoriginalfourouterseeds1800000+10000pair+100fold+rep, sameactualrows andweights; nofutureinput/testchoice. PerrealizationPSTH/Fano/cov thenaverage; eventcounts pooled. Softrecovery mayimprovedistributionwithoutimprovingrealizationcoincidence.',
                  scope='Exploratory statisticalrecovery family. Area/phase-stratified riskcontrast isaworkingcalibration,notbiophysicalrefractorymeasurement; frozenfoldspreviouslyexplored. Noancestralfilechanges.',
                  checks=dict(age_boundaries_and_risk=True,zero_kernel_state_and_network_exact=True,equal_hazard_unequal_exposure_null=True,zero_parent_cached_draws_and_metrics_exact=True,strict_age_positive=True,suffix_invariance=True),rows=dict(folds=len(metrics),training_candidates=sum(len(x['training']) for x in results)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',summary=summary[-4:])),flush=True)


if __name__=='__main__':main()
