"""Autonomous input-depression versus intrinsic-adaptation conductance LIF.

Adds two explicit physical state families to the immutable rectangular-drive
LIF core. Calibration uses area rates and two coarse training response windows;
no empirical PSTH, real spike prefix, trial gains or phase repairs are inputs.
"""
import argparse
import csv
from dataclasses import asdict,dataclass
from dataclasses import replace
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import mechanistic_lif as lif
import mechanistic_lif_fit as fit

OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_adaptation'


@dataclass(frozen=True)
class Mechanism:
    name: str='rectangle'
    depression_tau_s: float=.2
    depression_u: float=0.
    adaptation_tau_s: float=.2
    adaptation_jump_pa: float=0.


MECHANISMS=(Mechanism(),Mechanism('input_depression_u1',depression_u=1.),
            Mechanism('input_depression_u4',depression_u=4.),
            Mechanism('intrinsic_b10',adaptation_jump_pa=10.),Mechanism('intrinsic_b25',adaptation_jump_pa=25.))


def resource_step(resource,stimulus,dt_s,tau_s,u):
    """Exact tau*dq/dt=1-q-u*S*q under constant known nonnegative stimulus S."""
    if tau_s<=0 or dt_s<=0 or u<0 or np.any(np.asarray(stimulus)<0):raise ValueError('Invalid resource parameters')
    rate=1.+u*np.asarray(stimulus)
    equilibrium=1./rate
    return equilibrium+(np.asarray(resource)-equilibrium)*np.exp(-rate*dt_s/tau_s)


def adaptation_step(current_pa,fired,dt_s,tau_s,jump_pa):
    """Decay across the step, then add b at each simulated END-step spike."""
    if tau_s<=0 or dt_s<=0 or jump_pa<0:raise ValueError('Invalid adaptation parameters')
    return np.asarray(current_pa)*np.exp(-dt_s/tau_s)+jump_pa*np.asarray(fired)


def simulate(network,p,family='local_only',pulses=((0.,.15),),n_trials=24,seed=None,mechanism=Mechanism()):
    if mechanism.depression_u==0. and mechanism.adaptation_jump_pa==0.:
        result=lif.simulate(network,p,family,pulses,n_trials,seed)
        result['resource_trace']=np.ones(len(result['trace_times_s']),dtype=np.float32)
        result['adaptation_trace_pa']=np.zeros_like(result['voltage_trace_mv'])
        result['final_adaptation_pa']=np.zeros_like(result['final_voltage_mv'])
        result['final_resource']=np.asarray(1.)
        return result
    lif.validate(p)
    if family not in lif.FAMILIES or n_trials<1:raise ValueError('Invalid family or trial count')
    nunit=len(network['area']);rng=np.random.default_rng(p.seed if seed is None else seed)
    nsteps=round((p.end_s-p.start_s)/p.dt_s);times=p.start_s+np.arange(nsteps)*p.dt_s
    envelope=lif.pulse_envelope(times,pulses)
    exc_weights,inh_weights=lif.active_weights(network,family)
    if exc_weights.shape!=(3,nunit,nunit) or inh_weights.shape!=exc_weights.shape:raise ValueError('Weight dimensions')
    if np.any(exc_weights<0) or np.any(inh_weights<0):raise ValueError('Positive conductance magnitudes required')
    if np.any(exc_weights[:,:,network['inhibitory']]) or np.any(inh_weights[:,:,~network['inhibitory']]) or np.any(inh_weights[1:]):
        raise ValueError('Dale source signs/crossE constraint')
    delays=np.rint(np.array([p.local_delay_s,p.feedforward_delay_s,p.feedback_delay_s])/p.dt_s).astype(int)
    ring_size=int(delays.max())+2;emitted=np.zeros((ring_size,n_trials,nunit),bool)
    voltage=np.full((n_trials,nunit),p.initial_voltage_mv,dtype=float);ge=np.zeros_like(voltage);gi=np.zeros_like(voltage)
    adaptation=np.zeros_like(voltage);resource=1.
    ref_until=np.full((n_trials,nunit),-1,dtype=int);ref_steps=int(np.ceil(p.refractory_s/p.dt_s-1e-12))
    private=rng.normal(size=voltage.shape);common=rng.normal(size=(n_trials,1))
    rho=np.exp(-p.dt_s/p.noise_tau_s);innovation=np.sqrt(1.-rho**2)
    shared=p.shared_fraction if lif.FAMILIES[family]['shared'] else 0.
    ge_decay=np.exp(-p.dt_s/p.exc_tau_s);gi_decay=np.exp(-p.dt_s/p.inh_tau_s)
    spike_trial=[];spike_unit=[];spike_step=[];spike_pre_reset=[]
    trace_time=[];trace_v=[];trace_ge=[];trace_gi=[];trace_current=[];trace_visual=[];trace_private=[];trace_common=[];trace_resource=[];trace_adaptation=[]
    for k,time in enumerate(times):
        for channel,delay in enumerate(delays):
            source=emitted[(k-delay)%ring_size]
            if np.any(exc_weights[channel]):ge+=source@exc_weights[channel].T
            if np.any(inh_weights[channel]):gi+=source@inh_weights[channel].T
        private=rho*private+innovation*rng.normal(size=private.shape)
        common=rho*common+innovation*rng.normal(size=common.shape)
        independent_current=p.noise_sd_pa*np.sqrt(1.-shared)*private
        common_current=np.broadcast_to(p.noise_sd_pa*np.sqrt(shared)*common,voltage.shape)
        visual=np.asarray(network['visual_current_pa'])*envelope[k]*resource
        current=np.asarray(network['baseline_current_pa'])+visual+independent_current+common_current-adaptation
        if k%p.record_every_n==0:
            trace_time.append(time);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
            trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_private.append(independent_current[0].copy());trace_common.append(common_current[0].copy())
            trace_resource.append(resource);trace_adaptation.append(adaptation[0].copy())
        candidate=lif.voltage_step(voltage,ge,gi,current,p);held=k<ref_until;candidate[held]=p.reset_mv
        fired=(candidate>=p.threshold_mv)&~held
        if np.any(fired):
            tr,un=np.nonzero(fired);spike_trial.append(tr.astype(np.int32));spike_unit.append(un.astype(np.int16))
            spike_step.append(np.full(len(tr),k+1,dtype=np.int32));spike_pre_reset.append(candidate[fired].copy())
        candidate[fired]=p.reset_mv;ref_until[fired]=k+1+ref_steps;voltage=candidate
        emitted[(k+1)%ring_size]=fired;ge*=ge_decay;gi*=gi_decay
        resource=float(resource_step(resource,envelope[k],p.dt_s,mechanism.depression_tau_s,mechanism.depression_u))
        adaptation=adaptation_step(adaptation,fired,p.dt_s,mechanism.adaptation_tau_s,mechanism.adaptation_jump_pa)
        if not(np.all(np.isfinite(voltage)) and np.all(np.isfinite(adaptation)) and 0.<=resource<=1.+1e-12):raise FloatingPointError('Invalid physical state')
    trace_time.append(p.end_s);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
    trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_private.append(independent_current[0].copy());trace_common.append(common_current[0].copy())
    trace_resource.append(resource);trace_adaptation.append(adaptation[0].copy())
    concatenate=lambda values,dtype:np.concatenate(values).astype(dtype) if values else np.array([],dtype=dtype)
    st=concatenate(spike_step,np.int32)
    return dict(spike_time_s=p.start_s+st*p.dt_s,spike_step=st,spike_trial=concatenate(spike_trial,np.int32),spike_unit=concatenate(spike_unit,np.int16),
                spike_pre_reset_mv=concatenate(spike_pre_reset,float),trace_times_s=np.asarray(trace_time),voltage_trace_mv=np.asarray(trace_v,dtype=np.float32),
                g_exc_trace_ns=np.asarray(trace_ge,dtype=np.float32),g_inh_trace_ns=np.asarray(trace_gi,dtype=np.float32),current_trace_pa=np.asarray(trace_current,dtype=np.float32),
                visual_current_trace_pa=np.asarray(trace_visual,dtype=np.float32),private_current_trace_pa=np.asarray(trace_private,dtype=np.float32),common_current_trace_pa=np.asarray(trace_common,dtype=np.float32),
                resource_trace=np.asarray(trace_resource,dtype=np.float32),adaptation_trace_pa=np.asarray(trace_adaptation,dtype=np.float32),
                final_voltage_mv=voltage,final_g_exc_ns=ge,final_g_inh_ns=gi,final_adaptation_pa=adaptation,final_resource=np.asarray(resource),
                active_weights_exc_ns=exc_weights,active_weights_inh_ns=inh_weights,n_trials=np.asarray(n_trials),simulation_seed=np.asarray(p.seed if seed is None else seed))


def contrast_target(data,train):
    """Only two coarse response-window moments beyond the original rate fit."""
    counts=data['binned_counts'][train];weights=data['weights'][train];area=data['area']
    early=np.einsum('r,rtu->u',weights/weights.sum(),counts[:,30:40])/.1
    late=np.einsum('r,rtu->u',weights/weights.sum(),counts[:,45:75])/.3
    post=np.einsum('r,rtu->u',weights/weights.sum(),counts[:,25:75])/.5
    early=np.array([early[area==a].mean() for a in (0,1)])
    late=np.array([late[area==a].mean() for a in (0,1)])
    post=np.array([post[area==a].mean() for a in (0,1)])
    return dict(early_hz=early,late_hz=late,post_hz=post,normalized_contrast=(early-late)/np.maximum(post,5.))


def simulated_contrast(counts,area,normalization_post):
    early=counts[:,30:40].sum(1).mean(0)/.1;late=counts[:,45:75].sum(1).mean(0)/.3
    early=np.array([early[area==a].mean() for a in (0,1)]);late=np.array([late[area==a].mean() for a in (0,1)])
    return (early-late)/np.maximum(normalization_post,5.)


def calibrate_currents(networks,p,family,target,noise_seeds,mechanism,n_trials=24):
    currents=mechanism_initializer(target,p,mechanism);history=[]
    for iteration in range(3):
        predictions=[]
        for network,seed in zip(networks,noise_seeds):
            result=simulate(fit.current_network(network,currents),p,family,fit.VISUAL_PULSES,n_trials,int(seed),mechanism)
            predictions.append(fit.area_rates(fit.simulated_counts(result,p,len(network['area'])),network['area']))
        measured=np.mean(predictions,axis=0)
        history.append(dict(iteration=iteration,currents=currents.copy(),rates=measured.copy(),rates_per_graph=np.asarray(predictions)))
        if iteration==2:break
        delta=fit.rate_to_current(target,p)-fit.rate_to_current(measured,p)
        if iteration==1:
            old=history[-2];old_total=np.r_[old['currents'][:2],old['currents'][:2]+old['currents'][2:]]
            total=np.r_[currents[:2],currents[:2]+currents[2:]];delta_rate=measured-old['rates']
            slope=np.divide(total-old_total,delta_rate,out=np.zeros(4),where=abs(delta_rate)>.05)
            delta=np.where((slope>.25)&(slope<20.),slope*(target-measured),delta)
        total=np.r_[currents[:2],currents[:2]+currents[2:]]+np.clip(.8*delta,-50.,50.)
        currents=np.r_[total[:2],total[2:]-total[:2]];currents=np.clip(currents,fit.CURRENT_BOUNDS[:,0],fit.CURRENT_BOUNDS[:,1])
    return currents,history


def mean_visual_resource(mechanism,arrival_s=.05,score_duration_s=.5):
    duration=max(score_duration_s-arrival_s,0.)
    equilibrium=1./(1.+mechanism.depression_u)
    tau_eff=mechanism.depression_tau_s/(1.+mechanism.depression_u)
    integral=equilibrium*duration+(1.-equilibrium)*tau_eff*(-np.expm1(-duration/tau_eff))
    return integral/score_duration_s


def mechanism_initializer(target,p,mechanism):
    absolute=fit.rate_to_current(target,p)+mechanism.adaptation_jump_pa*mechanism.adaptation_tau_s*np.asarray(target)
    factor=mean_visual_resource(mechanism)
    currents=np.r_[absolute[:2],(absolute[2:]-absolute[:2])/max(factor,1e-6)]
    return np.clip(currents,fit.CURRENT_BOUNDS[:,0],fit.CURRENT_BOUNDS[:,1])


def choose_mechanism(rows):
    parent=rows[0];allowance=max(.2,.25*parent['training_fano_distance'])
    for row in rows:
        row['fano_guard_pass']=row['training_fano_distance']<=parent['training_fano_distance']+allowance
        row['eligible']=row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass']
    eligible=[r for r in rows if r['eligible']]
    if eligible:return min(eligible,key=lambda r:r['contrast_rmse']),False
    return min(rows,key=lambda r:r['mean_relative_rate_error']),True


def checks():
    q=resource_step(1.,1.,.1,.2,4.)
    np.testing.assert_allclose(q,.2+.8*np.exp(-2.5))
    a=resource_step(resource_step(1.,1.,.05,.2,4.),1.,.05,.2,4.)
    np.testing.assert_allclose(a,q)
    assert resource_step(q,0.,.1,.2,4.)>q
    np.testing.assert_allclose(adaptation_step(np.array([10.]),np.array([True]),.1,.2,25.),10*np.exp(-.5)+25)


def process_job(job):
    pair_index,fold,out=job
    names=fit.coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    data=fit.real_data(names);area=data['area'];sizes=tuple(int((area==a).sum()) for a in (0,1))
    ancestor_manifest=json.loads((fit.OUT/'manifest.json').read_text())
    if any(ancestor_manifest['mat_sha256'][name]!=digest for name,digest in data['sources'].items()):
        raise AssertionError('Recording differs from parent training data')
    test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    target=fit.target_statistics(data,train);contrast=contrast_target(data,train)
    train_groups=np.unique(data['group'][train]);test_groups=np.unique(data['group'][test])
    train_condition=np.tile(np.arange(96),6);train_group=np.repeat(train_groups,96);train_weights=np.ones(576)
    test_condition=np.tile(np.arange(96),2);test_group=np.repeat(test_groups,96);test_weights=np.ones(192)
    actual_isi=fit.real_isi(data,test)
    candidate_rows=[];outer_rows=[];choice_rows=[]
    for family in fit.FAMILIES:
        ancestor_path=fit.OUT/f'{tag}_fold{fold}_{family}_fit.npz'
        with np.load(ancestor_path) as old:
            p=replace(lif.Parameters(**json.loads(old['parameters_json'].item())),start_s=-1.25)
            graph_seeds=old['train_graph_seeds'].copy();outer_graph_seeds=old['test_graph_seeds'].copy()
            calibration_seeds=old['calibration_seeds'].copy();training_seeds=old['training_seeds'].copy();test_seeds=old['test_seeds'].copy()
            frozen_noise=old['selected_candidate'].item()
            np.testing.assert_array_equal(old['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(old['test_rows'],data['source_rows'][test])
        networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in graph_seeds]
        outer_networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in outer_graph_seeds]
        fits=[];rows=[]
        for mechanism in MECHANISMS:
            currents,history=calibrate_currents(networks,p,family,target['rates'],calibration_seeds,mechanism,n_trials=24)
            generated=[];rates=[];stats=[];contrasts=[]
            for network,seed in zip(networks,training_seeds):
                result=simulate(fit.current_network(network,currents),p,family,fit.VISUAL_PULSES,576,int(seed),mechanism)
                counts=fit.simulated_counts(result,p,len(area));generated.append(counts);rates.append(fit.area_rates(counts,area,train_weights))
                stats.append(fit.dispersion(counts,train_condition,train_group,train_weights,area))
                contrasts.append(simulated_contrast(counts,area,contrast['post_hz']))
            measured=np.mean(rates,axis=0);error=abs(measured-target['rates'])
            fano_valid=bool(all(np.all(np.isfinite(s['fano'])) for s in stats))
            w1=float(np.mean([fit.fano_distance(target['dispersion'],s,area) for s in stats]))
            simulated_c=np.mean(contrasts,axis=0)
            row=dict(pair=pair,fold=fold,family=family,mechanism=mechanism.name,frozen_noise=frozen_noise,
                     rate_closure_pass=bool(np.all(error<=np.maximum(1.,.1*target['rates']))),fano_valid=fano_valid,
                     training_fano_distance=w1,contrast_rmse=float(np.sqrt(np.mean((simulated_c-contrast['normalized_contrast'])**2))),
                     mean_relative_rate_error=float(np.mean(error/np.maximum(target['rates'],1.))),
                     target_contrast_cip=float(contrast['normalized_contrast'][0]),target_contrast_v3a=float(contrast['normalized_contrast'][1]),
                     fit_contrast_cip=float(simulated_c[0]),fit_contrast_v3a=float(simulated_c[1]))
            for k,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):
                row[f'target_{label}_hz']=float(target['rates'][k]);row[f'fit_{label}_hz']=float(measured[k])
            for k,label in enumerate(('baseline_cip','baseline_v3a','visual_cip','visual_v3a')):row[f'current_{label}_pa']=float(currents[k])
            rows.append(row);fits.append(dict(currents=currents,history=history,counts=np.asarray(generated),rates=np.asarray(rates),
                                             fano=np.asarray([s['fano'] for s in stats]),covariance=np.asarray([s['covariance'] for s in stats]),contrasts=np.asarray(contrasts)))
        winner,failed=choose_mechanism(rows);selected=rows.index(winner)
        for index,row in enumerate(rows):candidate_rows.append(dict(**row,selected=index==selected,no_eligible_candidate=failed))
        all_fine=[];all_results=[];all_curves=[];all_fano=[];all_covariance=[];all_metrics=[]
        for index,mechanism in enumerate(MECHANISMS):
            fine=[];results=[];curves=[];fanos=[];covariances=[];metrics=[]
            for graph_index,(network,seed) in enumerate(zip(outer_networks,test_seeds)):
                result=simulate(fit.current_network(network,fits[index]['currents']),p,family,fit.VISUAL_PULSES,192,int(seed),mechanism)
                results.append(result);counts=fit.simulated_counts(result,p,len(area));fine.append(fit.simulated_counts(result,p,len(area),bin_s=.005))
                metric,actual_stats,sim_stats,real_curve,sim_curve=fit.evaluation(data['binned_counts'][test],counts,area,
                    data['condition'][test],data['group'][test],data['weights'][test],test_condition,test_group,test_weights,actual_isi,fit.simulated_isi(result,area))
                real_c=contrast_target(data,test)
                simulated_c=simulated_contrast(counts,area,contrast['post_hz'])
                # Holdout contrast uses TRAIN normalization for both actual and model.
                heldout_real_c=(real_c['early_hz']-real_c['late_hz'])/np.maximum(contrast['post_hz'],5.)
                metric.update(heldout_contrast_rmse=float(np.sqrt(np.mean((simulated_c-heldout_real_c)**2))),
                              heldout_contrast_real_cip=float(heldout_real_c[0]),heldout_contrast_real_v3a=float(heldout_real_c[1]),
                              heldout_contrast_sim_cip=float(simulated_c[0]),heldout_contrast_sim_v3a=float(simulated_c[1]))
                outer_rows.append(dict(pair=pair,fold=fold,family=family,mechanism=mechanism.name,model=mechanism.name,
                                       selected=index==selected,graph_index=graph_index,graph_seed=int(outer_graph_seeds[graph_index]),
                                       frozen_noise=frozen_noise,no_eligible_candidate=failed,**metric))
                if index==selected:
                    outer_rows.append(dict(pair=pair,fold=fold,family=family,mechanism=mechanism.name,model='selected',selected=True,
                                           graph_index=graph_index,graph_seed=int(outer_graph_seeds[graph_index]),
                                           frozen_noise=frozen_noise,no_eligible_candidate=failed,**metric))
                curves.append(sim_curve);fanos.append(sim_stats['fano']);covariances.append(sim_stats['covariance']);metrics.append(metric)
            all_fine.append(fine);all_results.append(results);all_curves.append(curves);all_fano.append(fanos);all_covariance.append(covariances);all_metrics.append(metrics)
        filename=f'{tag}_fold{fold}_{family}_fit.npz'
        spike_arrays={};trace_arrays={}
        for index,results in enumerate(all_results):
            for graph_index,result in enumerate(results):
                # Retain exact spikes in the common scoredbaseline+response window.
                keep=(result['spike_time_s']>=-.25)&(result['spike_time_s']<.5)
                for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                    spike_arrays[f'mechanism{index}_graph{graph_index}_{key}']=result[key][keep]
                for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','resource_trace','adaptation_trace_pa'):
                    trace_arrays[f'mechanism{index}_graph{graph_index}_{key}']=result[key]
        chosen_metrics=all_metrics[selected]
        np.savez_compressed(out/filename,pair=pair,fold=fold,family=family,area=area,unit_labels=data['unit_labels'],
            mechanism_names=np.array([m.name for m in MECHANISMS]),mechanism_json=json.dumps([asdict(m) for m in MECHANISMS]),
            selected_mechanism=winner['mechanism'],selected_mechanism_index=selected,no_eligible_candidate=failed,frozen_noise=frozen_noise,
            all_sim_counts5ms=np.asarray(all_fine),sim_counts5ms=np.asarray(all_fine[selected]),parent_counts5ms=np.asarray(all_fine[0]),
            real_counts5ms=data['fine_counts5ms'][test],real_conditions=data['condition'][test],real_groups=data['group'][test],real_weights=data['weights'][test],
            sim_conditions=test_condition,sim_groups=test_group,sim_weights=test_weights,
            all_mechanism_train_counts=np.asarray([f['counts'] for f in fits]),real_train_counts=data['binned_counts'][train],
            real_train_conditions=data['condition'][train],real_train_groups=data['group'][train],real_train_weights=data['weights'][train],
            sim_train_conditions=train_condition,sim_train_groups=train_group,sim_train_weights=train_weights,
            all_mechanism_currents=np.asarray([f['currents'] for f in fits]),all_mechanism_rates=np.asarray([f['rates'] for f in fits]),
            all_mechanism_fano=np.asarray([f['fano'] for f in fits]),all_mechanism_covariance=np.asarray([f['covariance'] for f in fits]),
            all_mechanism_contrasts=np.asarray([f['contrasts'] for f in fits]),
            calibration_currents=np.asarray([[h['currents'] for h in f['history']] for f in fits]),calibration_rates=np.asarray([[h['rates'] for h in f['history']] for f in fits]),
            target_training_rates=target['rates'],target_training_contrast=contrast['normalized_contrast'],target_training_early_hz=contrast['early_hz'],
            target_training_late_hz=contrast['late_hz'],contrast_normalization_post_hz=contrast['post_hz'],real_training_fano=target['dispersion']['fano'],
            real_test_fano=actual_stats['fano'],all_sim_test_fano=np.asarray(all_fano),real_test_covariance=actual_stats['covariance'],all_sim_test_covariance=np.asarray(all_covariance),
            real_area_psth_hz=real_curve,all_sim_area_psth_hz=np.asarray(all_curves),sim_area_psth_hz=np.asarray(all_curves[selected]),
            psth_centers_s=-.25+(np.arange(fit.N_BINS)+.5)*fit.BIN_S,train_rows=data['source_rows'][train],test_rows=data['source_rows'][test],
            train_graph_seeds=graph_seeds,test_graph_seeds=outer_graph_seeds,calibration_seeds=calibration_seeds,training_seeds=training_seeds,test_seeds=test_seeds,
            train_inhibitory=np.asarray([n['inhibitory'] for n in networks]),test_inhibitory=np.asarray([n['inhibitory'] for n in outer_networks]),
            train_weights_exc_ns=np.asarray([lif.active_weights(n,family)[0] for n in networks]),train_weights_inh_ns=np.asarray([lif.active_weights(n,family)[1] for n in networks]),
            test_weights_exc_ns=np.asarray([lif.active_weights(n,family)[0] for n in outer_networks]),test_weights_inh_ns=np.asarray([lif.active_weights(n,family)[1] for n in outer_networks]),
            parameters_json=json.dumps(asdict(p),sort_keys=True),readout_indices=np.arange(len(area)),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
            parent_fit_sha256=fit.sha(ancestor_path),mat_sources_json=json.dumps(data['sources'],sort_keys=True),**spike_arrays,**trace_arrays)
        choice=dict(pair=pair,fold=fold,family=family,selected_mechanism=winner['mechanism'],frozen_noise=frozen_noise,
                    no_eligible_candidate=failed,rate_closure_pass=winner['rate_closure_pass'],fano_valid=winner['fano_valid'],
                    fano_guard_pass=winner['fano_guard_pass'],training_fano_distance=winner['training_fano_distance'],
                    training_contrast_rmse=winner['contrast_rmse'],mean_relative_rate_error=winner['mean_relative_rate_error'])
        choice_rows.append(choice);print(json.dumps(choice),flush=True)
    return dict(candidates=candidate_rows,outer=outer_rows,choices=choice_rows,sources=data['sources'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args();checks()
    protocol=lif.ROOT/'simulation_network/mechanistic_adaptation_protocol_zh.md'
    paths=[Path(__file__),Path(lif.__file__),Path(fit.__file__),protocol,fit.OUT/'manifest.json']
    paths += [fit.OUT/f'{"_".join(names)}_fold{fold}_{family}_fit.npz' for names in fit.coarse.PAIRS for fold in range(4) for family in fit.FAMILIES]
    hashes={str(p):fit.sha(p) for p in paths}
    ancestor=json.loads((fit.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(fit.__file__):raise AssertionError('Parentfit source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Parentdependency changed')
    for filename,digest in ancestor['output_fit_sha256'].items():
        if hashes[str(fit.OUT/filename)]!=digest:raise AssertionError('Parent fit artifact changed')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    jobs=[(pair_index,fold,args.output_dir) for pair_index in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,3)) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[r for result in results for r in result['candidates']];outer=[r for result in results for r in result['outer']];choices=[r for result in results for r in result['choices']]
    fit.write(args.output_dir/'training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    summary=[]
    excluded={'pair','fold','family','mechanism','model','selected','graph_index','graph_seed','frozen_noise','no_eligible_candidate'}
    keys=[k for k in outer[0] if k not in excluded]
    for pair in [*('/'.join(n) for n in fit.coarse.PAIRS),'all']:
        for family in fit.FAMILIES:
            for model in [m.name for m in MECHANISMS]+['selected']:
                rows=[r for r in outer if (pair=='all' or r['pair']==pair) and r['family']==family and r['model']==model]
                summary.append(dict(pair=pair,family=family,model=model,no_eligible_fit_fraction=float(np.mean([r['no_eligible_candidate'] for r in rows])),
                                    **{k:float(np.mean([r[k] for r in rows])) for k in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for path in paths:
        if hashes[str(path)]!=fit.sha(path):raise AssertionError('Frozen source/protocol/ancestor changed during adaptation run')
    output_hashes={p.name:fit.sha(p) for p in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=output_hashes,
        mat_sha256={name:digest for result in results for name,digest in result['sources'].items()},mechanisms=[asdict(m) for m in MECHANISMS],
        physical_core='ImmutableconductanceLIFsameDale/voltage/threshold/reset/delay/OUphysics,clonednewintegratoronlyforphysicalq/wstates. Zeroqdepletion/wjump delegatesoriginalcoreexactlyatSAMEnewparameters. NoempiricalPSTH/prefix/trialgains/phasefilters.',
        dynamics='Inputresource τdq/dt=1−q−uS q,τ=.2,u1/4,exactconstantSstep;qstarts1,notresetatpulseonsets,Ivisual=A*S*q. Intrinsicwdecaysτ=.2s,jumps10/25pA atSIMULATEDendstepspikes,andis subtractedfromcurrentnextstep; allE/Iunits,wdecaysduringrefractory. Resourceiscommonknownstimulusstate,intrinsicwtrial/unitstate.',
        burnin='All5start−1.25end.5,scorebaseline−.25..0/post0..500. Onefullsecond(5adaptationtimeconstants)unscored; w0initialisindependentofrealspikes. Noiseσ/τfrozenfromparentTRAIN-selectedcandidate; nooldspiketracecacheused,newrectanglephysicssamplenotexpectedoldstart−.5identity.',
        initialization='UncoupledfIinverse+intrinsicmeanfield bτr forbaseline/postTOTAL. Visualincrementdividedbyknownmean(S*q)over0..500withcommon50msarrival: rectangle.9;depressionanalyticintegral. Samezero-simulationcalculation forallmechanisms; clippingphysicalbaseline0..500,visual−200..350. Mechanism-awareinitializationapproximateunderrecurrence/noise.',
        calibration='All5same3evaluations×2fixedgraphs×24trials=initial+2.8dampedboundedphysicalbaseline/postTOTALcorrections. Pass2positiveboundedsecantfallbackanalyticfI. Noextraevalorrescue. FullTRAIN576draws×2graphs scoreall5.',
        selection='CoarseTRAINcontrast c=(rate50–150−rate200–500)/max(TRAINpostmean,5Hz)perarea. ChooseRMSE(csim−creal),subjectall4rateerrors<=max(1Hz,.1target),finiteSIMFano,andTRAINFanodistributionW1<=newrectangleW1+max(.2,.25rectangleW1). Tieparentorder. Ifnoneeligiblechooseleastmeanrelative-rateerrorandflag,notbestcontrast. FinePSTH/covariance/lag/ISIunusedinselection. Thetwo coarsecontrasts ARE fitted,notindependentteststatistics.',
        evaluation='All5fixedmechanisms+TRAINselected on2freshgraphseeds×192trials each,96pair/fold/familycells. Sameancestorgraphs/noiseseeds;knownrectangularinputcommon50ms. Syntheticreadoutsnotempiricalunitidentities. Dataall8completegroups4outerfolds+duplicateweights. Real/model5msdesign/weightsseparate. Noouterparametersorgraphselection.',
        scope='Exploratorymechanisticcompetitionatfixedglobalstrengths/frozennoise/smallN. Inputresourceisphenomenologicaldepressionofexternaldrive,notfullvesiclereleasemodel. Intrinsicwspikeadaptationanddepressioncanbothproduceonsetdecline; matchedcurvealonecannotidentifymechanism. Fixedouterfoldspreviouslyexplored. Allcalibrationfailureflagsretained.',
        rows=dict(candidate_rows=len(candidates),outer_rows=len(outer),choices=len(choices),fits=len(output_hashes)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',fits=len(output_hashes),output=str(args.output_dir))),flush=True)


if __name__=='__main__':main()
