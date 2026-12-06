"""Training-only low-dimensional DC calibration of six conductance-LIF families.

No recorded spike prefix, response template, condition tuning, per-trial real
count/gain or empirical phase correction enters this autonomous simulator.
Candidate selection uses only training marginal Fano distributions and rate
closure. PSTH, cross-area covariance, lag and ISI are held-out evaluations.
"""
import argparse
import csv
from dataclasses import asdict,replace
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

import mechanistic_lif as lif
import simulation_spike_forecast as coarse
import simulation_exact_clock_forecast as clock
import simulation_statistics as descriptive
import paired_area_followup as paired
from paired_area_followup import load
from simulation_statistics import collapse_group_condition_cells,condition_group_residuals

OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_fit'
CANDIDATES=tuple(dict(candidate=f'noise{int(sd)}_tau{int(tau*1000)}',noise_sd_pa=sd,noise_tau_s=tau)
                 for sd in (20.,60.) for tau in (.020,.200))
FAMILIES=tuple(lif.FAMILIES)
BIN_S=.010
PRE_BINS=25
N_BINS=75
VISUAL_PULSES=((.05,1.017),)
CURRENT_BOUNDS=np.array([[0.,500.],[0.,500.],[-200.,350.],[-200.,350.]])
TRAIN_GRAPH_OFFSETS=(1000000,2000000)
TEST_GRAPH_OFFSETS=(3000000,4000000)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def real_data(names):
    design=coarse.paired_counts(names)
    ntrial=len(design['group']);nunit=len(design['area'])
    fine_counts=np.zeros((ntrial,2*N_BINS,nunit),dtype=np.int16)
    isi_numerators=np.zeros((ntrial,nunit,5));isi_denominators=np.zeros((ntrial,nunit))
    units=[];offset=0;max_error=0.
    for name in names:
        session=load(name)
        if session['sha256']!=design['sources'][name]:raise AssertionError('Recording changed')
        onsets=session['ev'][118][design['source_rows']]
        if np.any(onsets-.25<session['ev'][111][design['source_rows']]-1e-9) or np.any(onsets+.5>session['ev'][112][design['source_rows']]+1e-9):
            raise ValueError('Scored recording window is incomplete')
        for row,source in enumerate(design['source_rows']):
            for u,times in enumerate(session['spikes'][source]):
                relative=(times-onsets[row])*clock.TICK_HZ;ticks=np.rint(relative).astype(np.int64)
                max_error=max(max_error,float(np.max(abs(relative-ticks),initial=0.)))
                selected=ticks[(ticks>=-7500)&(ticks<15000)]
                fine_counts[row,:,offset+u]=np.bincount((selected+7500)//150,minlength=2*N_BINS)
                post=ticks[(ticks>=0)&(ticks<15000)];gaps=np.diff(post)
                isi_denominators[row,offset+u]=len(gaps)
                isi_numerators[row,offset+u]=[(gaps<x).sum() for x in (30,60,150,300,600)]
        units.extend(session['name']+':'+x for x in session['labels']);offset+=len(session['labels'])
    if max_error>1e-4:raise ValueError('Expected exact30kHz clock')
    counts=fine_counts.reshape(ntrial,N_BINS,2,nunit).sum(2)
    return dict(**design,binned_counts=counts,fine_counts5ms=fine_counts,isi_numerators=isi_numerators,
                isi_denominators=isi_denominators,unit_labels=np.asarray(units),max_tick_error=max_error)


def simulated_counts(result,p,nunit,bin_s=BIN_S):
    n_bins=round(.75/bin_s)
    counts=np.zeros((int(result['n_trials']),n_bins,nunit),dtype=np.int16)
    first=round((-.25-p.start_s)/p.dt_s);width=round(bin_s/p.dt_s)
    bins=(result['spike_step']-first)//width
    include=(bins>=0)&(bins<n_bins)
    np.add.at(counts,(result['spike_trial'][include],bins[include],result['spike_unit'][include]),1)
    return counts


def area_rates(counts,area,weights=None):
    w=np.ones(len(counts)) if weights is None else np.asarray(weights)
    mean=np.einsum('r,rtu->tu',w/w.sum(),counts)
    baseline=np.array([mean[:PRE_BINS,area==a].sum()/np.count_nonzero(area==a)/.25 for a in (0,1)])
    post=np.array([mean[PRE_BINS:,area==a].sum()/np.count_nonzero(area==a)/.5 for a in (0,1)])
    return np.r_[baseline,post]


def rate_to_current(rate,p):
    """Constant-current uncoupled LIF inverse, an initialization—not data fitting."""
    rate=np.clip(np.asarray(rate,float),.05,.95/max(p.refractory_s,1e-5))
    interval_ms=1000./rate-p.refractory_s*1000.
    tau_ms=p.capacitance_pf/p.leak_ns
    equilibrium=p.threshold_mv+(p.threshold_mv-p.reset_mv)/np.expm1(np.minimum(interval_ms/tau_ms,700.))
    return p.leak_ns*(equilibrium-p.rest_mv)


def current_network(network,currents):
    changed=dict(network)
    changed['baseline_current_pa']=np.asarray(currents[:2])[network['area']]
    changed['visual_current_pa']=np.asarray(currents[2:])[network['area']]
    return changed


def calibrate_currents(networks,p,family,target,noise_seeds,n_trials=24):
    """Four DC parameters; initial evaluation and exactly two bounded corrections."""
    absolute=rate_to_current(target,p)
    currents=np.r_[absolute[:2],absolute[2:]-absolute[:2]]
    currents=np.clip(currents,CURRENT_BOUNDS[:,0],CURRENT_BOUNDS[:,1])
    history=[]
    for iteration in range(3):
        predictions=[]
        for network,seed in zip(networks,noise_seeds):
            model=current_network(network,currents)
            result=lif.simulate(model,p,family,VISUAL_PULSES,n_trials,seed)
            predictions.append(area_rates(simulated_counts(result,p,len(network['area'])),network['area']))
        measured=np.mean(predictions,axis=0)
        history.append(dict(iteration=iteration,currents=currents.copy(),rates=measured.copy(),rates_per_graph=np.asarray(predictions)))
        if iteration==2:break
        inverse_delta=rate_to_current(target,p)-rate_to_current(measured,p)
        if iteration==1:
            old=history[-2]
            old_total=np.r_[old['currents'][:2],old['currents'][:2]+old['currents'][2:]]
            total=np.r_[currents[:2],currents[:2]+currents[2:]]
            delta_rate=measured-old['rates']
            slope=np.divide(total-old_total,delta_rate,out=np.zeros(4),where=abs(delta_rate)>.05)
            valid=(slope>.25)&(slope<20.)
            inverse_delta=np.where(valid,slope*(target-measured),inverse_delta)
        delta=np.clip(.8*inverse_delta,-50.,50.)
        total=np.r_[currents[:2],currents[:2]+currents[2:]]+delta
        currents=np.r_[total[:2],total[2:]-total[:2]]
        currents=np.clip(currents,CURRENT_BOUNDS[:,0],CURRENT_BOUNDS[:,1])
    return currents,history


def dispersion(counts,condition,groups,weights,area):
    totals=counts[:,PRE_BINS:].sum(1).astype(float)
    cells,c,g,w=collapse_group_condition_cells(totals,condition,groups,weights)
    residual=condition_group_residuals(cells,c,g,w)
    dof=(len(np.unique(c))-1)*(len(np.unique(g))-1)
    mean=cells.mean(0)
    variance=(residual**2).sum(0)/dof
    fano=np.divide(variance,mean,out=np.full_like(mean,np.nan),where=mean>0)
    population=np.column_stack([residual[:,area==a].mean(1) for a in (0,1)])
    covariance=population.T@population/dof
    return dict(fano=fano,covariance=covariance,unit_mean_count=mean)


def fano_distance(actual,simulated,area):
    """Area-wise distribution distance; no empirical/synthetic unit pairing."""
    values=[]
    for a in (0,1):
        real=actual['fano'][area==a];sim=simulated['fano'][area==a]
        if np.any(~np.isfinite(sim)):return 1e6
        real=real[np.isfinite(real)]
        values.append(float(wasserstein_distance(real,sim)) if len(real) and len(sim) else 1e6)
    return float(np.mean(values))


def choose_candidate(rows):
    eligible=[r for r in rows if r['rate_closure_pass'] and r.get('fano_valid',True)]
    if eligible:return min(eligible,key=lambda r:r['training_fano_distance']),False
    return min(rows,key=lambda r:r['mean_relative_rate_error']),True


def target_statistics(data,train):
    """Every fitted empirical target is indexed by the supplied training mask."""
    return dict(rates=area_rates(data['binned_counts'][train],data['area'],data['weights'][train]),
                dispersion=dispersion(data['binned_counts'][train],data['condition'][train],data['group'][train],data['weights'][train],data['area']))


def area_curves(counts,area,weights):
    mean=np.einsum('r,rtu->tu',weights/weights.sum(),counts)/BIN_S
    return np.column_stack([mean[:,area==a].mean(1) for a in (0,1)])


def simulated_isi(result,area):
    numerators=np.zeros((2,5));denominators=np.zeros(2)
    for row in range(int(result['n_trials'])):
        for unit,a in enumerate(area):
            times=result['spike_time_s'][(result['spike_trial']==row)&(result['spike_unit']==unit)]
            gaps=np.diff(times[(times>=0)&(times<.5)])
            denominators[a]+=len(gaps)
            numerators[a]+=[(gaps<value-1e-12).sum() for value in (.001,.002,.005,.010,.020)]
    return numerators,denominators


def real_isi(data,mask):
    numerator=np.einsum('r,ruk->uk',data['weights'][mask],data['isi_numerators'][mask])
    denominator=np.einsum('r,ru->u',data['weights'][mask],data['isi_denominators'][mask])
    return np.array([numerator[data['area']==a].sum(0) for a in (0,1)]),np.array([denominator[data['area']==a].sum() for a in (0,1)])


def evaluation(actual_counts,sim_counts,area,real_condition,real_groups,real_weights,sim_condition,sim_groups,sim_weights,actual_isi,generated_isi):
    real=dispersion(actual_counts,real_condition,real_groups,real_weights,area)
    sim=dispersion(sim_counts,sim_condition,sim_groups,sim_weights,area)
    real_curve=area_curves(actual_counts,area,real_weights);sim_curve=area_curves(sim_counts,area,sim_weights)
    real_rates=area_rates(actual_counts,area,real_weights);sim_rates=area_rates(sim_counts,area,sim_weights)
    sd=np.sqrt(np.maximum(np.diag(real['covariance']),.05))
    error=(sim['covariance']-real['covariance'])/(sd[:,None]*sd[None,:])
    real_cdf=np.divide(actual_isi[0],actual_isi[1][:,None],out=np.zeros((2,5)),where=actual_isi[1][:,None]>0)
    sim_cdf=np.divide(generated_isi[0],generated_isi[1][:,None],out=np.zeros((2,5)),where=generated_isi[1][:,None]>0)
    covariance_r=lambda c:float(c[0,1]/np.sqrt(c[0,0]*c[1,1])) if c[0,0]>0 and c[1,1]>0 else 0.
    row=dict(area_psth_rmse_hz=float(np.sqrt(np.mean((real_curve[PRE_BINS:]-sim_curve[PRE_BINS:])**2))),
             covariance_error=float(np.linalg.norm(error)),fano_distribution_w1=fano_distance(real,sim,area),
             isi_cdf_mae=float(np.mean(abs(real_cdf-sim_cdf))),
             real_cross_r=covariance_r(real['covariance']),sim_cross_r=covariance_r(sim['covariance']),
             simulated_fano_valid_units=int(np.isfinite(sim['fano']).sum()),real_fano_valid_units=int(np.isfinite(real['fano']).sum()))
    for a,name in enumerate(('cip','v3a')):
        row.update({f'{name}_psth_rmse_hz':float(np.sqrt(np.mean((real_curve[PRE_BINS:,a]-sim_curve[PRE_BINS:,a])**2))),
                    f'{name}_baseline_rate_real':float(real_rates[a]),f'{name}_baseline_rate_sim':float(sim_rates[a]),
                    f'{name}_post_rate_real':float(real_rates[a+2]),f'{name}_post_rate_sim':float(sim_rates[a+2]),
                    f'{name}_fano_real_median':float(np.nanmedian(real['fano'][area==a])),
                    f'{name}_fano_sim_median':float(np.nanmedian(sim['fano'][area==a])),
                    f'{name}_unit_mean_rate_w1':float(wasserstein_distance(real['unit_mean_count'][area==a]/.5,sim['unit_mean_count'][area==a]/.5)),
                    f'{name}_population_variance_real':float(real['covariance'][a,a]),f'{name}_population_variance_sim':float(sim['covariance'][a,a])})
    row['cross_covariance_real']=float(real['covariance'][0,1]);row['cross_covariance_sim']=float(sim['covariance'][0,1])
    return row,real,sim,real_curve,sim_curve


def process_job(job):
    pair_index,fold,out=job
    names=coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    data=real_data(names);area=data['area'];sizes=tuple(int((area==a).sum()) for a in (0,1))
    test=np.isin(data['group'],coarse.FOLDS[fold]);train=~test
    target=target_statistics(data,train)
    train_groups=np.unique(data['group'][train]);test_groups=np.unique(data['group'][test])
    train_condition=np.tile(np.arange(96),6);train_group=np.repeat(train_groups,96);train_weights=np.ones(576)
    test_condition=np.tile(np.arange(96),2);test_group=np.repeat(test_groups,96);test_weights=np.ones(192)
    np.testing.assert_allclose([data['weights'][train].sum(),data['weights'][test].sum()],[576.,192.])
    pbase=replace(lif.Parameters(),dt_s=.0002,start_s=-.5,end_s=.5,record_every_n=25,seed=20261113)
    pair_seed=pbase.seed+100*pair_index
    train_graph_seeds=np.array([pair_seed+x for x in TRAIN_GRAPH_OFFSETS])
    test_graph_seeds=np.array([pair_seed+x for x in TEST_GRAPH_OFFSETS])
    networks=[lif.build_network(*sizes,pbase,seed=int(seed)) for seed in train_graph_seeds]
    outer_networks=[lif.build_network(*sizes,pbase,seed=int(seed)) for seed in test_graph_seeds]
    calibration_seeds=np.array([pair_seed+5000000+fold*100+i for i in range(2)])
    training_seeds=np.array([pair_seed+6000000+fold*100+i for i in range(2)])
    test_seeds=np.array([pair_seed+7000000+fold*100+i for i in range(2)])
    candidate_rows=[];outer_rows=[];family_summaries=[]
    actual_isi=real_isi(data,test)
    for family in FAMILIES:
        fits=[];rows=[]
        for candidate in CANDIDATES:
            p=replace(pbase,noise_sd_pa=candidate['noise_sd_pa'],noise_tau_s=candidate['noise_tau_s'])
            currents,history=calibrate_currents(networks,p,family,target['rates'],calibration_seeds,n_trials=24)
            generated=[];rates=[];statistics=[];losses=[]
            for network,seed in zip(networks,training_seeds):
                result=lif.simulate(current_network(network,currents),p,family,VISUAL_PULSES,576,int(seed))
                counts=simulated_counts(result,p,len(area));generated.append(counts)
                rates.append(area_rates(counts,area,train_weights))
                stats=dispersion(counts,train_condition,train_group,train_weights,area);statistics.append(stats)
                losses.append(fano_distance(target['dispersion'],stats,area))
            mean_rates=np.mean(rates,axis=0);absolute_error=abs(mean_rates-target['rates'])
            rate_closure=bool(np.all(absolute_error<=np.maximum(1.,.1*target['rates'])))
            fano_valid=bool(all(np.all(np.isfinite(s['fano'])) for s in statistics))
            row=dict(pair=pair,fold=fold,family=family,**candidate,rate_closure_pass=rate_closure,fano_valid=fano_valid,
                     mean_relative_rate_error=float(np.mean(absolute_error/np.maximum(target['rates'],1.))),
                     training_fano_distance=float(np.mean(losses)),
                     simulated_fano_valid_units=int(min(np.isfinite(s['fano']).sum() for s in statistics)),
                     real_fano_valid_units=int(np.isfinite(target['dispersion']['fano']).sum()))
            for k,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):
                row[f'target_{label}_hz']=float(target['rates'][k]);row[f'fit_{label}_hz']=float(mean_rates[k])
            for k,label in enumerate(('baseline_cip','baseline_v3a','visual_cip','visual_v3a')):
                row[f'current_{label}_pa']=float(currents[k])
            rows.append(row)
            fits.append(dict(parameters=p,currents=currents,history=history,counts=np.asarray(generated),
                             rates=np.asarray(rates),fano=np.asarray([s['fano'] for s in statistics]),
                             covariance=np.asarray([s['covariance'] for s in statistics])))
        winner,no_eligible=choose_candidate(rows);selected=rows.index(winner);fit=fits[selected];p=fit['parameters']
        for index,row in enumerate(rows):candidate_rows.append(dict(**row,selected=index==selected,no_eligible_candidate=no_eligible))
        generated=[];fine_generated=[];results=[];curves=[];fanos=[];covariances=[]
        for graph_index,(network,seed) in enumerate(zip(outer_networks,test_seeds)):
            model=current_network(network,fit['currents'])
            result=lif.simulate(model,p,family,VISUAL_PULSES,192,int(seed));results.append(result)
            counts=simulated_counts(result,p,len(area));generated.append(counts)
            fine_generated.append(simulated_counts(result,p,len(area),bin_s=.005))
            isi=simulated_isi(result,area)
            metric,actual_stats,sim_stats,real_curve,sim_curve=evaluation(data['binned_counts'][test],counts,area,
                data['condition'][test],data['group'][test],data['weights'][test],test_condition,test_group,test_weights,actual_isi,isi)
            outer_rows.append(dict(pair=pair,fold=fold,family=family,graph_index=graph_index,graph_seed=int(test_graph_seeds[graph_index]),
                                   simulation_seed=int(seed),selected_candidate=winner['candidate'],no_eligible_candidate=no_eligible,**metric))
            curves.append(sim_curve);fanos.append(sim_stats['fano']);covariances.append(sim_stats['covariance'])
        filename=f'{tag}_fold{fold}_{family}_fit.npz'
        spike_arrays={}
        trace_arrays={}
        for graph_index,result in enumerate(results):
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                spike_arrays[f'graph{graph_index}_{key}']=result[key]
            for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa'):
                trace_arrays[f'graph{graph_index}_{key}']=result[key]
        np.savez_compressed(out/filename,pair=pair,fold=fold,family=family,area=area,unit_labels=data['unit_labels'],
            real_counts5ms=data['fine_counts5ms'][test],sim_counts5ms=np.asarray(fine_generated),
            real_conditions=data['condition'][test],real_groups=data['group'][test],real_weights=data['weights'][test],
            sim_conditions=test_condition,sim_groups=test_group,sim_weights=test_weights,
            real_train_counts=data['binned_counts'][train],sim_train_counts=fit['counts'],
            real_train_conditions=data['condition'][train],real_train_groups=data['group'][train],real_train_weights=data['weights'][train],
            sim_train_conditions=train_condition,sim_train_groups=train_group,sim_train_weights=train_weights,
            all_candidate_train_counts=np.asarray([f['counts'] for f in fits]),
            all_candidate_currents=np.asarray([f['currents'] for f in fits]),all_candidate_rates=np.asarray([f['rates'] for f in fits]),
            all_candidate_fano=np.asarray([f['fano'] for f in fits]),all_candidate_covariance=np.asarray([f['covariance'] for f in fits]),
            calibration_currents=np.asarray([[h['currents'] for h in f['history']] for f in fits]),
            calibration_rates=np.asarray([[h['rates'] for h in f['history']] for f in fits]),
            selected_candidate=winner['candidate'],selected_candidate_index=selected,no_eligible_candidate=no_eligible,
            selected_currents=fit['currents'],target_training_rates=target['rates'],real_training_fano=target['dispersion']['fano'],
            real_test_fano=actual_stats['fano'],sim_test_fano=np.asarray(fanos),real_test_covariance=actual_stats['covariance'],sim_test_covariance=np.asarray(covariances),
            real_area_psth_hz=real_curve,sim_area_psth_hz=np.asarray(curves),psth_centers_s=-.25+(np.arange(N_BINS)+.5)*BIN_S,
            train_rows=data['source_rows'][train],test_rows=data['source_rows'][test],
            train_graph_seeds=train_graph_seeds,test_graph_seeds=test_graph_seeds,calibration_seeds=calibration_seeds,training_seeds=training_seeds,test_seeds=test_seeds,
            train_inhibitory=np.asarray([n['inhibitory'] for n in networks]),test_inhibitory=np.asarray([n['inhibitory'] for n in outer_networks]),
            train_weights_exc_ns=np.asarray([lif.active_weights(n,family)[0] for n in networks]),
            train_weights_inh_ns=np.asarray([lif.active_weights(n,family)[1] for n in networks]),
            test_weights_exc_ns=np.asarray([lif.active_weights(n,family)[0] for n in outer_networks]),
            test_weights_inh_ns=np.asarray([lif.active_weights(n,family)[1] for n in outer_networks]),
            readout_indices=np.arange(len(area)),parameters_json=json.dumps(asdict(p),sort_keys=True),candidate_json=json.dumps(CANDIDATES),
            score_start_s=-.25,bin_s=.005,train_bin_s=BIN_S,visual_arrival_s=.05,visual_duration_s=1.017,
            mat_sources_json=json.dumps(data['sources'],sort_keys=True),**spike_arrays,**trace_arrays)
        family_summaries.append(dict(pair=pair,fold=fold,family=family,selected_candidate=winner['candidate'],
                                     no_eligible_candidate=no_eligible,rate_closure_pass=winner['rate_closure_pass'],
                                     fano_valid=winner['fano_valid'],training_fano_distance=winner['training_fano_distance'],
                                     mean_relative_rate_error=winner['mean_relative_rate_error']))
        print(json.dumps(family_summaries[-1]),flush=True)
    return dict(candidate_rows=candidate_rows,outer_rows=outer_rows,family_summaries=family_summaries,sources=data['sources'],max_tick_error=data['max_tick_error'])


def checks():
    p=replace(lif.Parameters(),dt_s=.0002,start_s=-.5,end_s=.5)
    rate=np.array([5.,10.,20.,40.]);current=rate_to_current(rate,p)
    equilibrium=p.rest_mv+current/p.leak_ns
    time_ms=(p.capacitance_pf/p.leak_ns)*np.log((equilibrium-p.reset_mv)/(equilibrium-p.threshold_mv))+p.refractory_s*1000.
    np.testing.assert_allclose(1000./time_ms,rate,rtol=1e-10)
    assert len(CANDIDATES)==4 and len(FAMILIES)==6
    counts=np.zeros((192,75,4));counts[:,0]=1.;counts[:,25]=2.
    np.testing.assert_allclose(area_rates(counts,np.array([0,0,1,1])),[4.,4.,4.,4.])
    rows=[dict(rate_closure_pass=True,fano_valid=True,training_fano_distance=2.,mean_relative_rate_error=.1),
          dict(rate_closure_pass=False,fano_valid=True,training_fano_distance=0.,mean_relative_rate_error=.2)]
    assert choose_candidate(rows)[0] is rows[0]
    invalid=dict(fano=np.array([1.,np.nan,1.,1.]));valid=dict(fano=np.ones(4))
    assert fano_distance(valid,invalid,np.array([0,0,1,1]))==1e6


def write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=2);args=parser.parse_args();checks()
    protocol=lif.ROOT/'simulation_network/mechanistic_fit_protocol_zh.md'
    modules=(lif,coarse,clock,descriptive,paired)
    sources=[Path(m.__file__) for m in modules]+[protocol,Path(__file__)]
    hashes={str(path):sha(path) for path in sources}
    args.output_dir.mkdir(parents=True,exist_ok=True)
    jobs=[(pair_index,fold,args.output_dir) for pair_index in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,2)) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[r for result in results for r in result['candidate_rows']]
    outer=[r for result in results for r in result['outer_rows']]
    choices=[r for result in results for r in result['family_summaries']]
    write(args.output_dir/'training_candidates.csv',candidates);write(args.output_dir/'outer_metrics.csv',outer);write(args.output_dir/'selection.csv',choices)
    summary=[]
    nonmetrics={'pair','fold','family','graph_index','graph_seed','simulation_seed','selected_candidate','no_eligible_candidate'}
    keys=[k for k in outer[0] if k not in nonmetrics]
    for pair in [*('/'.join(n) for n in coarse.PAIRS),'all']:
        for family in FAMILIES:
            rows=[r for r in outer if (pair=='all' or r['pair']==pair) and r['family']==family]
            summary.append(dict(pair=pair,family=family,no_eligible_fit_fraction=float(np.mean([r['no_eligible_candidate'] for r in rows])),
                                **{k:float(np.mean([r[k] for r in rows])) for k in keys}))
    write(args.output_dir/'summary.csv',summary)
    for path in sources:
        if hashes[str(path)]!=sha(path):raise AssertionError('Frozen source/protocol changed during fit')
    mat_sources={name:digest for result in results for name,digest in result['sources'].items()}
    outputs={p.name:sha(p) for p in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=sha(__file__),input_sha256=hashes,mat_sha256=mat_sources,output_fit_sha256=outputs,
                  max_clock_residual_ticks=max(r['max_tick_error'] for r in results),families=FAMILIES,candidates=CANDIDATES,
                  physical_model='Exact immutablemechanistic_lif.simulate conductanceLIF. dt.2ms,simulate−.5..+.5s;scorebaseline−.25..0,response0..500ms. KnownrectangularvisualcurrentarrivesCOMMON50ms andlasts1.017s; noempiricalresponsekernel,spikeprefix,trialgain,conditiontuningorphasecorrection.',
                  fitting='Eachfamily/candidatefourcurrents baselineCIP/V3A andvisualincrementCIP/V3A. AnalyticuncoupledLIFinitialization thenexactlytwo.8dampedcorrections from24synthetictrials×2fixedgraphs. Pass1inverse-rate difference;pass2usespositivebounded(.25,20)pA/Hz common-seedsecantifavailable,otherwiseinverse. Baseline/postTOTALstepcap±50pA; visualincrementcanchange100pA. Baselinebounds0..500pA,visual−200..350pA.',
                  selection='FinalTRAIN96conditions×6groupstrials576 pergraph; fourTRAINarea baseline/post rates needallabserrors<=max(1Hz,.1target). GeneratedundefinedFano invalidatescandidate; neverdropSIMsilentunits. Amongvalidrate-closedcandidates choosemeanpergraph/perareaFanoWassersteindistance. Ifnoneeligiblechooselowestmeanrelative-rate-errorandflagfailure. No PSTH/crosscovariance/ISI/lagusedinselection.',
                  graph_policy='Twofixedtraininggraphs andtwoDISTINCTfixedoutergraphs perpair; samegraphs/noiseseedsandbudgetallfamilies/candidates. Graphseedneverchosenbyfit. Identicalunderlyingpotentialgraph types gatedbysixarchitectureflags. MarginalOUvariancepreservedforsharedf.35;crossweight.6nS/localweights.8/3.2nSfixed.',
                  scoring='Fourcomplete-groupouterfolds; realduplicatecellrowsretaininverseweights. Real/modelsamecondition+groupresidualoperator with96×6train and96×2test. Simlabelsdefinebalancedcells,notempiricaltrialstate. Differentreal/modelrowcounts areexplicit. SyntheticunitsarenotpairedtoempiricalunitIDs; areaPSTH+unitstatisticaldistributionsonly.',
                  caveats='Exploratoryalready-usedfolds,oneanimal. Condition-pooledfit,not96conditiontuning. Rateclosurefailuresreportedwithoutmanualrepair. Fixedsmallnetwork=Nobserved,notcompletecortex; E/I synthetic. Fittedmeans/Fanodo notvalidateuniquestructure. UnusedheldoutPSTH/covariance/lag/ISIprovidechecks; syntheticmodel-recoveryandnewstimuli stillneeded.',
                  rows=dict(candidates=len(candidates),outer=len(outer),choices=len(choices),fit_files=len(outputs)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',fits=len(outputs),output=str(args.output_dir))),flush=True)


if __name__=='__main__':main()
