"""Causal occupied-bin phase recovery atop the immutable refractory parent."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.optimize import brentq

import simulation_refractory_rollout as recovery
latent=recovery.latent
ar=recovery.ar
stable=recovery.stable
OUT=ar.coarse.ROOT/'results/simulation_network/phase_rollout'
STRENGTHS=(0.,.5,1.)
ARMS=('parent','half_phase','full_phase')
LOWER_LOG_THETA=-12.
AREA_PRIOR=40.
CDF_THRESHOLDS=np.array([30,60,150,300,600])
GUARDS=dict(relative_rate_error=.015,unit_psth_rmse_hz=.25,adjusted_fano_mae=.05,covariance_error=.05)


def phase_probabilities(age_ticks,logtheta,strength):
    age=np.asarray(age_ticks)
    if np.any(age<=0):raise ValueError('Phase requires strictly preceding positive age')
    young=age[...,None]+np.arange(30)<30
    weights=np.exp(strength*np.asarray(logtheta)[...,None]*young)
    return weights/weights.sum(axis=-1,keepdims=True)


def sample_phase(age_ticks,logtheta,strength,u):
    """Inverse conditional phase CDF; u is continuous on[0,1), not a30point grid."""
    age=np.asarray(age_ticks);u=np.asarray(u)
    if np.any(age<=0) or np.any(u<0) or np.any(u>=1):raise ValueError('Invalid age or continuous phase uniform')
    n=np.clip(30-age,0,29)
    theta=np.exp(strength*np.asarray(logtheta));denominator=n*theta+(30-n)
    threshold=n*theta/denominator
    early=np.floor(u*denominator/theta)
    late=n+np.floor((u-threshold)*denominator)
    return np.clip(np.where(u<threshold,early,late),0,29).astype(np.int16)


def coupled_phase(age_ticks,logtheta,strength,parent_phase,jitter):
    if strength==0.:return np.asarray(parent_phase).copy()
    # A valid jitter just below1 can round (29+jitter)/30 to1 in float64.
    u=np.minimum((np.asarray(parent_phase)+np.asarray(jitter))/30.,np.nextafter(1.,0.))
    phase=sample_phase(age_ticks,logtheta,strength,u)
    # Exact uniform-null/old-age identity avoids roundoff at category boundaries.
    return np.where((np.asarray(age_ticks)>=30)|(np.asarray(logtheta)==0.),parent_phase,phase).astype(np.int16)


def bounded_mle(age,short,weights,prior_logtheta=None):
    age=np.asarray(age,float);short=np.asarray(short,float);weights=np.asarray(weights,float)
    if not(len(age)==len(short)==len(weights)) or np.any((age<1)|(age>=30)):
        raise ValueError('Only occupied bins with left ages1..29 enter fitting')
    offset=np.log((30-age)/age)
    def gradient(beta):
        value=float(weights@(expit(beta+offset)-short))
        if prior_logtheta is not None:value+=AREA_PRIOR*(expit(beta)-expit(prior_logtheta))
        return value
    if not weights.sum():return 0. if prior_logtheta is None else float(prior_logtheta)
    if gradient(0.)<=1e-12:return 0.
    if gradient(LOWER_LOG_THETA)>=0.:return LOWER_LOG_THETA
    return float(brentq(gradient,LOWER_LOG_THETA,0.,xtol=1e-13))


def fit_phase_parameters(young_leftage,is_short,weight,area):
    area_beta=np.zeros(2);unit_beta=np.zeros(len(area))
    for a in (0,1):
        indices=np.flatnonzero(area==a)
        age=np.concatenate([young_leftage[u] for u in indices])
        short=np.concatenate([is_short[u] for u in indices])
        weights=np.concatenate([weight[u] for u in indices])
        area_beta[a]=bounded_mle(age,short,weights)
    for u in range(len(area)):
        unit_beta[u]=bounded_mle(young_leftage[u],is_short[u],weight[u],area_beta[area[u]])
    return dict(logtheta=unit_beta,area_logtheta=area_beta,
                young_occupied_mass=np.array([np.sum(x) for x in weight]),
                short_event_mass=np.array([np.asarray(y)@np.asarray(w) for y,w in zip(is_short,weight)]))


def actual_ticks_grid(names,data,mask):
    ticks=ar.real_future_ticks(names,data,mask)
    grid=np.full((np.count_nonzero(mask),300,len(data['area'])),-1,dtype=np.int32)
    for r,trial in enumerate(ticks):
        for u,values in enumerate(trial):grid[r,values//30-200,u]=values
    return grid,ticks


def phase_training_samples(counts,ages,grid,weights):
    left=[];short=[];mass=[]
    for u in range(counts.shape[2]):
        choose=(counts[:,:,u]>0)&(ages[:,:,u]<30)
        age=ages[:,:,u][choose]
        phases=(grid[:,:,u]%30)[choose]
        left.append(age.astype(float));short.append((age+phases<30).astype(float))
        mass.append(np.broadcast_to(weights[:,None],choose.shape)[choose].astype(float))
    return left,short,mass


def interval_cdf(ticks,weights):
    counts=np.zeros(len(CDF_THRESHOLDS));total=0.
    for r in range(len(ticks)):
        for u in range(ticks.shape[2]):
            values=ticks[r,:,u];values=values[values>=0]
            gaps=np.diff(values)
            total+=weights[r]*len(gaps)
            counts+=weights[r]*np.array([(gaps<threshold).sum() for threshold in CDF_THRESHOLDS])
    return counts/max(total,1.),counts,total


def network_draw(fitted,area,conditions,offset,prefix_counts,origin_ages,states,seed,gain,kernel,correction,logtheta,strength):
    if strength==0.:
        return recovery.network_draw(fitted,area,conditions,offset,prefix_counts,origin_ages,states,seed,gain,kernel,correction)
    rng=np.random.default_rng(seed);phase_rng=np.random.default_rng(seed+52000000)
    ntrial,_,nunit=prefix_counts.shape
    buffer=np.zeros((ntrial,600,nunit),dtype=np.int16);buffer[:,:200]=prefix_counts
    prefix=ar.ms.count_prefix(buffer,area);expected=ar.ms.count_prefix(offset,area)
    zstate=(states-fitted['state_mean'])/fitted['state_sd'];scale=np.sqrt(ar.coarse.BIN_S/ar.ms.BIN_S)
    last=3000-origin_ages.astype(np.int64);ticks_out=np.full((ntrial,400,nunit),-1,dtype=np.int32)
    age_out=np.empty((ntrial,300,nunit),dtype=np.int16);maximum=-np.inf;above=0;bins=0
    for t in range(100,500):
        history=ar.histories_at(prefix,area,t)-ar.histories_at(expected,area,t)[conditions]
        history=(history-fitted['history_mean'])/fitted['history_sd']
        x=np.empty((ntrial,nunit,14));x[:,:,:9]=history[:,:,:9];x[:,:,9:12]=zstate
        if t<200:x[:,:,11]=0.
        x[:,:,12:]=history[:,:,9:]
        mean=np.log(offset[conditions,100+t])+fitted['beta'][:,0]+np.einsum('ruf,uf->ru',x*scale,fitted['beta'][:,1:])+gain+correction
        eta=ar.clock.calibrated_logit(np.minimum(mean,700.),fitted['rho'])
        age=np.minimum(t*30-last,ar.clock.MAX_AGE)
        if np.any(age<=0):raise AssertionError('Strictly preceding exactage required')
        eta+=fitted['age_beta'][:,0]+np.einsum('ruf,uf->ru',ar.clock.age_ramps(age,True)/fitted['age_sd'],fitted['age_beta'][:,1:])
        eta+=kernel[np.arange(nunit)[None],np.searchsorted(recovery.AGE_EDGES,age,side='right')]
        p=expit(eta);fired=rng.random(p.shape)<p
        original_phase=rng.integers(0,30,size=p.shape)
        phase=coupled_phase(age,logtheta,strength,original_phase,phase_rng.random(p.shape))
        ticks=t*30+phase;ticks_out[:,t-100]=np.where(fired,ticks,-1);last=np.where(fired,ticks,last)
        now=100+t;buffer[:,now]=fired
        prefix[0][:,now+1]=prefix[0][:,now]+fired
        for a in (0,1):prefix[1][a][:,now+1]=prefix[1][a][:,now]+fired[:,area==a].sum(1)
        if t>=200:age_out[:,t-200]=age
        maximum=max(maximum,float(mean.max()));above+=int((p>.5).sum());bins+=p.size
    return buffer[:,300:],ticks_out[:,100:],age_out,dict(maximum_log_mean=maximum,fraction_probability_above_half=above/bins)


def state_draw(logmean,rho,origin_ages,seed,gain,kernel,correction,logtheta,strength):
    if strength==0.:return recovery.state_draw(logmean,rho,origin_ages,seed,gain,kernel,correction)
    rng=np.random.default_rng(seed);phase_rng=np.random.default_rng(seed+52000000)
    ntrial,_,nunit=logmean.shape
    uniform=rng.random((ntrial,300,nunit));phase=rng.integers(0,30,size=uniform.shape)
    warm=np.random.default_rng(seed+41000000)
    warm_uniform=warm.random((ntrial,100,nunit));warm_phase=warm.integers(0,30,size=warm_uniform.shape)
    last=3000-origin_ages.astype(np.int64);counts=np.empty((ntrial,300,nunit),dtype=np.int16)
    ticks_out=np.full_like(counts,-1,dtype=np.int32);ages=np.empty_like(counts,dtype=np.int16);above=0;bins=0
    for t in range(100,500):
        mean=logmean[:,t-100]+gain+correction;eta=ar.clock.calibrated_logit(np.minimum(mean,700.),rho)
        age=np.minimum(t*30-last,ar.clock.MAX_AGE)
        if np.any(age<=0):raise AssertionError('State phase used noncausal age')
        eta+=kernel[np.arange(nunit)[None],np.searchsorted(recovery.AGE_EDGES,age,side='right')]
        p=expit(eta)
        u,ph=(warm_uniform[:,t-100],warm_phase[:,t-100]) if t<200 else (uniform[:,t-200],phase[:,t-200])
        fired=u<p;ph=coupled_phase(age,logtheta,strength,ph,phase_rng.random(p.shape));ticks=t*30+ph;last=np.where(fired,ticks,last)
        if t>=200:counts[:,t-200]=fired;ticks_out[:,t-200]=np.where(fired,ticks,-1);ages[:,t-200]=age
        above+=int((p>.5).sum());bins+=p.size
    return counts,ticks_out,ages,dict(maximum_log_mean=float(logmean.max()+gain.max()+correction.max()),fraction_probability_above_half=above/bins)


def checks():
    rng=np.random.default_rng(101);area=np.array([0,0,1,1])
    age=np.array([[1,15,29,30],[600,3,20,25]])
    original=rng.integers(0,30,size=age.shape);jitter=rng.random(age.shape)
    np.testing.assert_array_equal(coupled_phase(age,np.zeros(4),1.,original,jitter),original)
    edge=coupled_phase(np.ones((1,4),int),np.array([-12.,-2.,-.5,0.]),1.,
                       np.full((1,4),29),np.full((1,4),np.nextafter(1.,0.)))
    np.testing.assert_array_equal(edge,29)
    q=phase_probabilities(age,np.array([-12.,-2.,-.5,0.]),1.)
    np.testing.assert_allclose(q.sum(-1),1.);assert np.all(q>0)
    ages=[np.repeat(np.arange(1,30),2) for _ in range(4)];w=[np.ones(58) for _ in range(4)]
    y=[(30-a)/30 for a in ages]
    fitted=fit_phase_parameters(ages,y,w,area)
    np.testing.assert_array_equal(fitted['logtheta'],0.)
    assert bounded_mle(np.array([15]),np.array([0]),np.ones(1))==LOWER_LOG_THETA
    assert bounded_mle(np.array([15]),np.array([1]),np.ones(1))==0.
    assert bounded_mle(np.array([]),np.array([]),np.array([]))==0.
    n=150000;left=np.full((n,1),15);theta=np.array([-12.]);u=(rng.integers(0,30,(n,1))+rng.random((n,1)))/30
    sampled=sample_phase(left,theta,1.,u);expected=expit(-12.)
    assert abs(np.mean(sampled<15)-expected)<5*np.sqrt(expected/n)+1/n
    # Continuous-u inversion agrees with an independently accumulated categorical CDF.
    left=rng.integers(1,601,(30,4));beta=np.array([-12.,-2.,-.5,0.]);u=rng.random(left.shape)
    cdf=np.cumsum(phase_probabilities(left,beta,.5),axis=-1)
    brute=(u[...,None]>=cdf).sum(-1)
    np.testing.assert_array_equal(sample_phase(left,beta,.5,u),brute)


def process_pair(job):
    pair_index,names,out=job;pair='/'.join(names)
    data=ar.coarse.paired_counts(names);counts,ages,pre,_=ar.clock.exact_recordings(names,data)
    coefficients_all=json.loads((ar.early.OUT/'coefficients.json').read_text())
    with (ar.early.OUT/'tail_fits.csv').open() as f:tails_all=list(csv.DictReader(f))
    with (recovery.OUT/'fold_metrics.csv').open() as f:parent_metrics={int(r['fold']):r for r in csv.DictReader(f) if r['pair']==pair and r['model']=='selected'}
    metrics=[];events=[];training=[];replays=[];diagnostics=[]
    for fold,heldout in enumerate(ar.coarse.FOLDS):
        filename=f'{"_".join(names)}_fold{fold}_fit.npz'
        with np.load(recovery.OUT/filename) as r,np.load(latent.OUT/filename) as l,np.load(stable.OUT/filename) as s,np.load(ar.OUT/filename) as a:
            parent={k:r[k].copy() for k in r.files};latentfit={k:l[k].copy() for k in l.files};stablefit={k:s[k].copy() for k in s.files};original={k:a[k].copy() for k in a.files}
        test=np.isin(data['group'],heldout);train=~test;area=data['area'];nunit=len(area);offset=original['offset']
        np.testing.assert_array_equal(parent['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(parent['test_rows'],data['source_rows'][test])
        fitted={k:stablefit[k].copy() for k in latent.FIT_KEYS} if float(stablefit['selected_strength'])>=0 else None
        alpha=float(latentfit['selected_alpha']);latent_correction=latentfit['corrections'][latent.ALPHAS.index(alpha)]
        recovery_strength=float(parent['selected_strength']);kernel=parent['kernel']*recovery_strength
        recovery_correction=parent['corrections'][recovery.STRENGTHS.index(recovery_strength)]
        states=ar.state.state_features(counts[:,100:].reshape(len(counts),50,10,nunit).sum(2),pre,data['condition'],area,train,data['weights'],offset[:,100:].reshape(96,50,10,nunit).sum(2))
        coefficients={r['unit']:r for r in coefficients_all if r['pair']==pair and r['fold']==fold and r['model']==ar.early.NEW_MODELS[-1]}
        tails={int(r['population']):float(r['poisson_mixture_weight']) for r in tails_all if r['pair']==pair and int(r['fold'])==fold and r['model']==ar.early.NEW_MODELS[-1]}
        train_mean,rho=recovery.state_mean(data,counts,pre,train,offset,train,coefficients,tails)
        test_mean,_=recovery.state_mean(data,counts,pre,train,offset,test,coefficients,tails)
        realtrain=counts[train,300:];train_grid,_=actual_ticks_grid(names,data,train)
        phase_samples=phase_training_samples(realtrain,ages[train,200:],train_grid,data['weights'][train])
        phasefit=fit_phase_parameters(*phase_samples,area)
        def draw(mask,seed,strength=0.,altered=None):
            gain=latent.sample_gain(latentfit,area,np.count_nonzero(mask),seed,alpha)
            gain=np.zeros((np.count_nonzero(mask),nunit)) if gain is None else gain+latent_correction
            mean=train_mean if np.array_equal(mask,train) else test_mean
            source=counts if altered is None else altered
            if fitted is None:return state_draw(mean,rho,ages[mask,100],seed,gain,kernel,recovery_correction,phasefit['logtheta'],strength)
            return network_draw(fitted,area,data['condition'][mask],offset,source[mask,:200],ages[mask,100],states[mask],seed,gain,kernel,recovery_correction,phasefit['logtheta'],strength)
        wt,ct,gt=data['weights'][train],data['condition'][train],data['group'][train]
        scale,segment_scale=stable.scales(realtrain,wt);real_cdf=interval_cdf(train_grid,wt)[0];seedbase=10000*pair_index+100*fold
        train_draws={strength:[draw(train,3500000+seedbase+rep,strength) for rep in range(4)] for strength in STRENGTHS}
        scores={}
        for strength in STRENGTHS:
            values=train_draws[strength];score=stable.statistics([x[0] for x in values],realtrain,ct,gt,wt,area,scale,segment_scale)
            generated=np.mean([interval_cdf(x[1],wt)[0] for x in values],axis=0)
            score.update(physical_isi_cdf_error=float(np.mean(abs(generated-real_cdf))),sub1ms_cdf_error=float(abs(generated[0]-real_cdf[0])))
            scores[strength]=score
        baseline=scores[0.];candidates=[]
        for strength in STRENGTHS:
            score=scores[strength];eligible=all(score[k]<=baseline[k]+v for k,v in GUARDS.items())
            eligible=eligible and score['count_energy_score']<=baseline['count_energy_score']*1.005
            eligible=eligible and score['sequence_50ms_energy_score']<=baseline['sequence_50ms_energy_score']*1.005
            eligible=eligible and score['sub1ms_cdf_error']<=baseline['sub1ms_cdf_error']+1e-12
            objective=score['count_energy_score']/baseline['count_energy_score']+score['sequence_50ms_energy_score']/baseline['sequence_50ms_energy_score']+score['physical_isi_cdf_error']/max(baseline['physical_isi_cdf_error'],1e-4)
            candidates.append(dict(strength=strength,eligible=eligible,objective=objective,**score))
        winner=min((r for r in candidates if r['eligible']),key=lambda r:r['objective']);chosen=winner['strength']
        for row in candidates:training.append(dict(pair=pair,fold=fold,selected=row is winner,**row))
        w,cond,group=data['weights'][test],data['condition'][test],data['group'][test];actual=counts[test,300:]
        actual_grid,actual_ticks=actual_ticks_grid(names,data,test);actual_cdf=interval_cdf(actual_grid,w)[0]
        changed=counts.copy();changed[test,200:]+=31
        changed_states=ar.state.state_features(changed[:,100:].reshape(len(counts),50,10,nunit).sum(2),pre,data['condition'],area,train,data['weights'],offset[:,100:].reshape(96,50,10,nunit).sum(2))
        np.testing.assert_array_equal(states[test],changed_states[test]);np.testing.assert_array_equal(test_mean,recovery.state_mean(data,changed,pre,train,offset,test,coefficients,tails)[0])
        by_strength={}
        for strength,arm in zip(STRENGTHS,ARMS):
            values=[]
            for rep in range(4):
                seed=1800000+seedbase+rep;value=draw(test,seed,strength);values.append(value)
                if strength==0.:
                    np.testing.assert_array_equal(value[0],parent['selected_counts'][rep]);np.testing.assert_array_equal(value[1],parent['selected_ticks'][rep])
                if rep==0 and strength>0:
                    alternate=draw(test,seed,strength,altered=changed);np.testing.assert_array_equal(value[0],alternate[0]);np.testing.assert_array_equal(value[1],alternate[1])
                diagnostics.append(dict(pair=pair,fold=fold,arm=arm,realization=rep,**value[3]))
            by_strength[strength]=values
        for strength,arm in [*zip(STRENGTHS,ARMS),(chosen,'selected')]:
            values=by_strength[strength];score=stable.statistics([x[0] for x in values],actual,cond,group,w,area,scale,segment_scale)
            generated=np.mean([interval_cdf(x[1],w)[0] for x in values],axis=0)
            score.update(physical_isi_cdf_error=float(np.mean(abs(generated-actual_cdf))),sub1ms_cdf_error=float(abs(generated[0]-actual_cdf[0])))
            metrics.append(dict(pair=pair,fold=fold,model=arm,strength=strength,**score))
            for rep,value in enumerate(values):
                total=ar.event_totals(actual_ticks,value[1],area,w)/4
                for a in (0,1):events.append(dict(pair=pair,fold=fold,model=arm,realization=rep,area=a,**{f'component{k}':float(v) for k,v in enumerate(total[a])}))
        zero=[r for r in metrics if r['fold']==fold and r['model']=='parent'][-1]
        for key in ('count_energy_score','sequence_50ms_energy_score','unit_psth_rmse_hz','adjusted_fano_mae','covariance_error'):
            if zero[key]!=float(parent_metrics[fold][key]):raise AssertionError('Phase-zero parent metric changed')
        replays.append(dict(pair=pair,fold=fold,zero_counts_ticks_metrics_exact=True,suffix_invariant=True,parent_sha256=ar.coarse.sha256(recovery.OUT/filename)))
        np.savez_compressed(out/filename,**phasefit,strengths=np.asarray(STRENGTHS),selected_strength=chosen,
                            selected_counts=np.array([x[0] for x in by_strength[chosen]]),parent_counts=parent['selected_counts'],actual_future_counts=actual,
                            selected_ticks=np.array([x[1] for x in by_strength[chosen]]),parent_ticks=parent['selected_ticks'],actual_future_tick_grid=actual_grid,
                            selected_ages=np.array([x[2] for x in by_strength[chosen]]),parent_ages=np.array([x[2] for x in by_strength[0.]]),actual_ages=ages[test,200:],
                            half_phase_counts=np.array([x[0] for x in by_strength[.5]]),full_phase_counts=np.array([x[0] for x in by_strength[1.]]),
                            half_phase_ticks=np.array([x[1] for x in by_strength[.5]]),full_phase_ticks=np.array([x[1] for x in by_strength[1.]]),
                            weights=w,conditions=cond,groups=group,train_rows=parent['train_rows'],test_rows=parent['test_rows'],parent_sha256=ar.coarse.sha256(recovery.OUT/filename))
        print(json.dumps(dict(pair=pair,fold=fold,selected_strength=chosen,area_logtheta=phasefit['area_logtheta'].tolist(),training_CDF_parent=baseline['physical_isi_cdf_error'],training_CDF_selected=scores[chosen]['physical_isi_cdf_error'])),flush=True)
    return dict(metrics=metrics,events=events,training=training,replays=replays,diagnostics=diagnostics)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();checks()
    modules=(recovery,latent,ar,stable,ar.distance,ar.early,ar.clock,ar.calibration,ar.ms,ar.coarse,ar.state)
    paths=[Path(m.__file__) for m in modules]
    paths += [recovery.OUT/name for name in ('manifest.json','fold_metrics.csv')]
    paths += [ar.early.OUT/name for name in ('coefficients.json','tail_fits.csv')]
    paths += [directory/f'{"_".join(names)}_fold{fold}_fit.npz' for directory in (ar.OUT,stable.OUT,latent.OUT,recovery.OUT) for names in ar.coarse.PAIRS for fold in range(4)]
    hashes={str(p):ar.coarse.sha256(p) for p in paths};parent=json.loads((recovery.OUT/'manifest.json').read_text())
    if parent['script_sha256']!=ar.coarse.sha256(recovery.__file__):raise AssertionError('Refractory source differs from saved run')
    for path,digest in parent['input_sha256'].items():
        if ar.coarse.sha256(path)!=digest:raise AssertionError('Refractory ancestor changed')
    args.output_dir.mkdir(parents=True,exist_ok=True);jobs=[(i,tuple(names),args.output_dir) for i,names in enumerate(ar.coarse.PAIRS)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,2)) as pool:results=list(pool.map(process_pair,jobs))
    else:results=[process_pair(job) for job in jobs]
    metrics=[r for x in results for r in x['metrics']];events=[r for x in results for r in x['events']];summary=[];event_rows=[]
    keys=('count_energy_score','sequence_50ms_energy_score','unit_psth_rmse_hz','adjusted_fano_mae','covariance_error','mean_rate_hz','real_mean_rate_hz','simulated_adjusted_fano','real_adjusted_fano','physical_isi_cdf_error','sub1ms_cdf_error')
    for pair in [*('/'.join(n) for n in ar.coarse.PAIRS),'all']:
        for arm in (*ARMS,'selected'):
            rows=[r for r in metrics if (pair=='all' or r['pair']==pair) and r['model']==arm];summary.append(dict(pair=pair,model=arm,**{k:float(np.mean([r[k] for r in rows])) for k in keys}))
            chosen=[r for r in events if (pair=='all' or r['pair']==pair) and r['model']==arm]
            total=np.array([[r[f'component{k}'] for k in range(7)] for r in chosen]).sum(0);left,right,ceiling=total[:3]
            for k,tol in enumerate(ar.TOLERANCES_MS):
                match=total[3+k];event_rows.append(dict(pair=pair,model=arm,tolerance_ms=tol,matched_spikes=match,real_spikes=left,generated_spikes=right,event_f1=2*match/(left+right),count_ceiling=2*ceiling/(left+right),timing_efficiency=match/ceiling))
    for path in paths:
        if hashes[str(path)]!=ar.coarse.sha256(path):raise AssertionError('Frozen input changed during phase run')
    tables={'summary':summary,'fold_metrics':metrics,'event_summary':event_rows,'event_components':events,'training_candidates':[r for x in results for r in x['training']],
            'replay_checks':[r for x in results for r in x['replays']],'diagnostics':[r for x in results for r in x['diagnostics']]}
    for name,rows in tables.items():latent.write(args.output_dir/f'{name}.csv',rows)
    manifest=dict(script_sha256=ar.coarse.sha256(__file__),input_sha256=hashes,mat_sha256=parent['mat_sha256'],strengths=STRENGTHS,origin_s=.1,score_window_s=[.2,.5],
                  phase_law='Given currentbinoccupied and strictlypriorleftage a>0ticks, q(j|a) proportional exp(strength*logtheta*I[a+j<30]),j0..29. Pempty=1−p,Pphasej=p*qj with unchanged parent occupancy formula. Noeventdeletion/posthocretiming/hardrefractory. Newtick updatesfutureexactage andthusfutureoccupancy.',
                  fitting='TRAIN occupied200–500ms bins withstrictpriorleftage1..29; shortindicator=(leftage+actualphase<30). Area conditionalMLE beta in[-12,0] withoffsetlog((30−a)/a). UnitMLE adds40pseudooccupiedyoungbins atage15 withyoungfractionlogistic(betaarea). Convexscore solvedbounded; noareaobservations→betaarea0; emptyunit→areabeta. Positivefloor exp(-12).',
                  randomness='Preserveallparentoccupancyuniforms/integerphases. Continuousphaseuniform U=(parentintegerphase+independentjitter)/30, jitterRNG seed+52000000, fullshapeeverybin includingempty/oldages. Inverseq; beta0 orage>=30 returnsparentphaseexact. Strength0 delegatesparentengine andbypassesnewphaseRNG. Existingstate100–200separatewarmup unchanged.',
                  selection='FreshfourTRAINdraws/arm at3500000+10000pair+100fold+rep. Objective=countenergy/parent+6x50mssequenceenergy/parent+meanphysicalISI CDFerror/max(parentCDFerror,1e-4), strictthresholds1/2/5/10/20ms. Eligibleifsub1msCDFerror<=parent; eachenergy<=parent*1.005; allowances '+str(GUARDS)+'. Tiesretainzero. No new meancompensation. Training-only tuning,notnestedvalidation.',
                  testing='Allfixedarms+selected samefouroriginalouterseeds1800000+10000pair+100fold+rep;actualprefixendsbefore100,score200–500only, sameactualrows/weights. ExactzeroCOUNT/TICK/metricreplay andpost100suffixinvariance checked. Allancestorfiles byteidentical.',
                  scope='Exploratoryjointoccupancy/phase law, notinference ofbiophysicalrefractoryboundary. Positivefloor permitsraretrue<1ms events. Betterintervalstatistics neednotmatchactualrealizationtimes. Fixedouterfoldspreviouslyexplored.',
                  checks=dict(phase_normalization_and_positive_mass=True,continuous_inverseCDF=True,uniformnull_exact=True,MLE_bounds_and_expected_null=True,zero_parent_counts_ticks_metrics=True,suffix_invariance=True),rows=dict(folds=len(metrics),training_candidates=sum(len(x['training']) for x in results)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',summary=summary[-4:])),flush=True)


if __name__=='__main__':main()
