"""Matched six-current E/I recruitment mechanisms in autonomous conductance LIF."""
import argparse
import csv
from dataclasses import asdict,dataclass,replace
from functools import lru_cache
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import mechanistic_lif as lif
import mechanistic_lif_fit as fit

OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_recruitment'
PROTOCOL=lif.ROOT/'simulation_network/mechanistic_recruitment_protocol_zh.md'
PARAMETER_NAMES=('baseline_cip','baseline_v3a','visual_exc_cip','visual_exc_v3a','visual_inh_cip','visual_inh_v3a')
BOUNDS=np.array([[0.,500.],[0.,500.],[0.,700.],[0.,700.],[0.,700.],[0.,700.]])
WINDOWS=((0,25,.25),(30,35,.05),(35,45,.1),(45,75,.3))


@dataclass(frozen=True)
class Mechanism:
    name: str='rect_EI'
    exc_tau_s: float=.2
    exc_u: float=0.
    inh_tau_s: float=.2
    inh_u: float=0.
    recruitment_tau_s: float=.025
    filtered_inhibition: bool=False


MECHANISMS=(Mechanism(),Mechanism('recruitment_EI',exc_u=4.,inh_u=1.,filtered_inhibition=True),
            Mechanism('fast_recruitment_EI',exc_tau_s=.08,exc_u=4.,inh_u=1.,filtered_inhibition=True))


def resource_step(q,S,dt,tau,u):
    if tau<=0 or dt<=0 or u<0 or np.any(np.asarray(S)<0):raise ValueError('Invalid resource parameters')
    equilibrium=1./(1.+u*np.asarray(S))
    return equilibrium+(np.asarray(q)-equilibrium)*np.exp(-(1.+u*np.asarray(S))*dt/tau)


def cascade_step(q,h,S,dt,tau_q,u,tau_h):
    """Exact exponential resource-to-lowpass cascade for constant known S."""
    if tau_q<=0 or tau_h<=0 or dt<=0 or u<0 or np.any(np.asarray(S)<0):raise ValueError('Invalid cascade parameters')
    a=(1.+u*np.asarray(S))/tau_q;equilibrium=1./(1.+u*np.asarray(S));b=1./tau_h
    qa=np.exp(-a*dt);hb=np.exp(-b*dt);denominator=1.-a*tau_h
    near=abs(denominator)<1e-9
    coefficient=np.divide(qa-hb,denominator,out=np.zeros_like(np.asarray(qa,dtype=float)),where=~near)
    coefficient=np.where(near,(dt/tau_h)*hb,coefficient)
    return equilibrium+(np.asarray(q)-equilibrium)*qa,np.asarray(h)*hb+S*(equilibrium*(1.-hb)+(np.asarray(q)-equilibrium)*coefficient)


def current_network(network,parameters):
    model=dict(network);area=network['area'];inhibitory=network['inhibitory']
    model['baseline_current_pa']=np.asarray(parameters[:2])[area]
    exc=np.asarray(parameters[2:4])[area];inh=np.asarray(parameters[4:6])[area]
    model['visual_current_exc_pa']=exc;model['visual_current_inh_pa']=inh
    model['visual_current_pa']=np.where(inhibitory,inh,exc)
    return model


@lru_cache(maxsize=32)
def input_profiles(p,pulses,mechanism):
    nsteps=round((p.end_s-p.start_s)/p.dt_s);times=p.start_s+np.arange(nsteps+1)*p.dt_s
    S=lif.pulse_envelope(times,pulses)
    qe=np.ones(nsteps+1);qi=np.ones(nsteps+1);h=np.zeros(nsteps+1)
    if not mechanism.filtered_inhibition:
        h[:]=S
        return dict(times=times,stimulus=S,q_exc=qe,q_inh=qi,recruitment=h,exc_drive=S,inh_drive=S)
    for k in range(nsteps):
        qe[k+1]=resource_step(qe[k],S[k],p.dt_s,mechanism.exc_tau_s,mechanism.exc_u)
        qi[k+1],h[k+1]=cascade_step(qi[k],h[k],S[k],p.dt_s,mechanism.inh_tau_s,mechanism.inh_u,mechanism.recruitment_tau_s)
    return dict(times=times,stimulus=S,q_exc=qe,q_inh=qi,recruitment=h,exc_drive=S*qe,inh_drive=h)


def simulate(network,p,pulses=fit.VISUAL_PULSES,n_trials=24,seed=None,mechanism=Mechanism()):
    """Local recurrent LIF with independent visual currents to model E/I classes."""
    pulses=tuple(tuple(x) for x in pulses)
    profile=input_profiles(p,pulses,mechanism)
    if not mechanism.filtered_inhibition:
        result=lif.simulate(network,p,'local_only',pulses,n_trials,seed)
        take=np.r_[np.arange(0,len(profile['times'])-1,p.record_every_n),len(profile['times'])-1]
        result.update(q_exc_trace=profile['q_exc'][take].astype(np.float32),q_inh_trace=profile['q_inh'][take].astype(np.float32),
                      recruitment_trace=profile['recruitment'][take].astype(np.float32),
                      exc_drive_trace=profile['exc_drive'][take].astype(np.float32),inh_drive_trace=profile['inh_drive'][take].astype(np.float32))
        return result
    lif.validate(p)
    if n_trials<1:raise ValueError('Positive trial count required')
    nunit=len(network['area']);rng=np.random.default_rng(p.seed if seed is None else seed)
    nsteps=len(profile['times'])-1;weights_exc,weights_inh=lif.active_weights(network,'local_only')
    if weights_exc.shape!=(3,nunit,nunit) or weights_inh.shape!=weights_exc.shape:raise ValueError('Invalid conductance dimensions')
    if np.any(weights_exc<0) or np.any(weights_inh<0):raise ValueError('Conductances must be nonnegative')
    if np.any(weights_exc[:,:,network['inhibitory']]) or np.any(weights_inh[:,:,~network['inhibitory']]):raise ValueError('Dale constraint')
    delays=np.rint(np.array([p.local_delay_s,p.feedforward_delay_s,p.feedback_delay_s])/p.dt_s).astype(int)
    ring_size=int(delays.max())+2;emitted=np.zeros((ring_size,n_trials,nunit),bool)
    voltage=np.full((n_trials,nunit),p.initial_voltage_mv);ge=np.zeros_like(voltage);gi=np.zeros_like(voltage)
    ref_until=np.full((n_trials,nunit),-1,dtype=int);ref_steps=int(np.ceil(p.refractory_s/p.dt_s-1e-12))
    private=rng.normal(size=voltage.shape);common=rng.normal(size=(n_trials,1))
    rho=np.exp(-p.dt_s/p.noise_tau_s);innovation=np.sqrt(1.-rho**2)
    ge_decay=np.exp(-p.dt_s/p.exc_tau_s);gi_decay=np.exp(-p.dt_s/p.inh_tau_s)
    trial_out=[];unit_out=[];step_out=[];pre_reset=[]
    trace_time=[];trace_v=[];trace_ge=[];trace_gi=[];trace_current=[];trace_visual=[]
    exc=network['visual_current_exc_pa'];inh=network['visual_current_inh_pa'];is_inh=network['inhibitory']
    for k in range(nsteps):
        for channel,delay in enumerate(delays):
            source=emitted[(k-delay)%ring_size]
            if np.any(weights_exc[channel]):ge+=source@weights_exc[channel].T
            if np.any(weights_inh[channel]):gi+=source@weights_inh[channel].T
        private=rho*private+innovation*rng.normal(size=private.shape)
        common=rho*common+innovation*rng.normal(size=common.shape) # retain exact parent RNG schedule
        visual=np.where(is_inh,inh*profile['inh_drive'][k],exc*profile['exc_drive'][k])
        current=network['baseline_current_pa']+visual+p.noise_sd_pa*private
        if k%p.record_every_n==0:
            trace_time.append(profile['times'][k]);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
            trace_current.append(current[0].copy());trace_visual.append(visual.copy())
        candidate=lif.voltage_step(voltage,ge,gi,current,p);held=k<ref_until;candidate[held]=p.reset_mv
        fired=(candidate>=p.threshold_mv)&~held
        if np.any(fired):
            tr,un=np.nonzero(fired);trial_out.append(tr.astype(np.int32));unit_out.append(un.astype(np.int16));step_out.append(np.full(len(tr),k+1,dtype=np.int32));pre_reset.append(candidate[fired].copy())
        candidate[fired]=p.reset_mv;ref_until[fired]=k+1+ref_steps;voltage=candidate
        emitted[(k+1)%ring_size]=fired;ge*=ge_decay;gi*=gi_decay
        if not np.all(np.isfinite(voltage)):raise FloatingPointError('Nonfinite voltage')
    trace_time.append(p.end_s);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy());trace_current.append(current[0].copy());trace_visual.append(visual.copy())
    concatenate=lambda x,dtype:np.concatenate(x).astype(dtype) if x else np.array([],dtype=dtype)
    st=concatenate(step_out,np.int32);take=np.r_[np.arange(0,nsteps,p.record_every_n),nsteps]
    return dict(spike_time_s=p.start_s+st*p.dt_s,spike_step=st,spike_trial=concatenate(trial_out,np.int32),spike_unit=concatenate(unit_out,np.int16),spike_pre_reset_mv=concatenate(pre_reset,float),
                trace_times_s=np.asarray(trace_time),voltage_trace_mv=np.asarray(trace_v,dtype=np.float32),g_exc_trace_ns=np.asarray(trace_ge,dtype=np.float32),g_inh_trace_ns=np.asarray(trace_gi,dtype=np.float32),
                current_trace_pa=np.asarray(trace_current,dtype=np.float32),visual_current_trace_pa=np.asarray(trace_visual,dtype=np.float32),
                q_exc_trace=profile['q_exc'][take].astype(np.float32),q_inh_trace=profile['q_inh'][take].astype(np.float32),recruitment_trace=profile['recruitment'][take].astype(np.float32),
                exc_drive_trace=profile['exc_drive'][take].astype(np.float32),inh_drive_trace=profile['inh_drive'][take].astype(np.float32),
                final_voltage_mv=voltage,final_g_exc_ns=ge,final_g_inh_ns=gi,active_weights_exc_ns=weights_exc,active_weights_inh_ns=weights_inh,n_trials=np.asarray(n_trials),simulation_seed=np.asarray(p.seed if seed is None else seed))


def window_moments(counts,area,weights=None):
    weights=np.ones(len(counts)) if weights is None else weights
    curve=np.einsum('r,rtu->tu',weights/np.sum(weights),counts)
    result=[]
    for left,right,duration in WINDOWS:
        rate=curve[left:right].sum(0)/duration
        result.extend([rate[area==a].mean() for a in (0,1)])
    return np.asarray(result)


def initial_parameters(parent_baseline,target,p):
    baseline=np.asarray(parent_baseline).copy()
    increment=np.clip((fit.rate_to_current(target[2:4],p)-fit.rate_to_current(target[:2],p))/.8,0.,700.)
    return np.clip(np.r_[baseline,increment,increment],BOUNDS[:,0],BOUNDS[:,1])


def calibrate(networks,p,target,noise_seeds,mechanism,initial,n_trials=24):
    """Fixed29points: one initial, then4x(six finite differences+one proposal)."""
    normalizer=np.maximum(target,5.);parameters=np.asarray(initial,float).copy();damping=1.
    points=[];rates_log=[];roles=[];jacobians=[];singular=[];accepted=[];lambdas=[]
    def evaluate(value,role):
        generated=[]
        for network,seed in zip(networks,noise_seeds):
            result=simulate(current_network(network,value),p,fit.VISUAL_PULSES,n_trials,int(seed),mechanism)
            generated.append(window_moments(fit.simulated_counts(result,p,len(network['area'])),network['area']))
        rates=np.asarray(generated);points.append(value.copy());rates_log.append(rates);roles.append(role)
        return rates.mean(0)
    measured=evaluate(parameters,'initial')
    for iteration in range(4):
        residual=(target-measured)/normalizer;J=np.empty((8,6))
        for k in range(6):
            step=20. if parameters[k]+20.<=BOUNDS[k,1] else -20.
            value=parameters.copy();value[k]=np.clip(value[k]+step,BOUNDS[k,0],BOUNDS[k,1]);actual_step=value[k]-parameters[k]
            perturbed=evaluate(value,f'iteration{iteration}_parameter{k}')
            J[:,k]=(perturbed-measured)/(normalizer*actual_step)
        gram=J.T@J;regularizer=np.diag(np.maximum(np.diag(gram),1e-6))
        delta=np.linalg.solve(gram+damping*regularizer,J.T@residual)
        delta=np.clip(delta,-np.array([50.,50.,100.,100.,100.,100.]),np.array([50.,50.,100.,100.,100.,100.]))
        proposal=np.clip(parameters+delta,BOUNDS[:,0],BOUNDS[:,1]);predicted=evaluate(proposal,f'iteration{iteration}_proposal')
        better=np.mean(((predicted-target)/normalizer)**2)<np.mean(residual**2)
        jacobians.append(J);singular.append(np.linalg.svd(J,compute_uv=False));accepted.append(better);lambdas.append(damping)
        if better:parameters=proposal;measured=predicted;damping*=.5
        else:damping*=2.
    assert len(points)==29
    return parameters,dict(points=np.asarray(points),rates=np.asarray(rates_log),roles=np.asarray(roles),jacobians=np.asarray(jacobians),
                           singular_values=np.asarray(singular),jacobian_ranks=np.asarray([np.linalg.matrix_rank(x) for x in jacobians]),
                           accepted=np.asarray(accepted),damping=np.asarray(lambdas),final_rates=measured,
                           final_active_bounds=(np.isclose(parameters,BOUNDS[:,0])|np.isclose(parameters,BOUNDS[:,1])))


def choose(rows):
    eligible=[r for r in rows if r['eligible']]
    if eligible:return min(eligible,key=lambda r:r['training_window_rmse']),False
    return min(rows,key=lambda r:r['mean_relative_rate_error']),True


def checks():
    q,h=cascade_step(1.,0.,1.,.1,.2,1.,.025)
    q2,h2=cascade_step(*cascade_step(1.,0.,1.,.05,.2,1.,.025),1.,.05,.2,1.,.025)
    np.testing.assert_allclose([q,h],[q2,h2],rtol=1e-12,atol=1e-12)
    qe,he=cascade_step(.7,.2,1.,.01,.05,1.,.025)
    expected=.2*np.exp(-.4)+.5*(1-np.exp(-.4))+.2*.4*np.exp(-.4)
    np.testing.assert_allclose(he,expected,rtol=1e-12)
    assert 0<q<1 and 0<h<1


def process_job(job):
    pair_index,fold,out=job;names=fit.coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    data=fit.real_data(names);area=data['area'];sizes=tuple(int((area==a).sum()) for a in (0,1))
    test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    parent_path=fit.OUT/f'{tag}_fold{fold}_local_only_fit.npz'
    ancestor=json.loads((fit.OUT/'manifest.json').read_text())
    if any(ancestor['mat_sha256'][k]!=v for k,v in data['sources'].items()):raise AssertionError('Recording changed')
    if fit.sha(parent_path)!=ancestor['output_fit_sha256'][parent_path.name]:raise AssertionError('Parent artifact changed')
    filename=f'{tag}_fold{fold}_local_only_fit.npz';output_path=out/filename
    journal_path=out/f'{tag}_fold{fold}_local_only_journal.json'
    if output_path.exists() or journal_path.exists():
        if not(output_path.exists() and journal_path.exists()):raise AssertionError('Partial case preserved; explicit recovery required')
        cached=json.loads(journal_path.read_text())
        if cached['script_sha256']!=fit.sha(__file__) or cached['protocol_sha256']!=fit.sha(PROTOCOL) or cached['parent_sha256']!=fit.sha(parent_path):
            raise AssertionError('Existing case provenance differs')
        if cached['output_sha256']!=fit.sha(output_path):raise AssertionError('Existing case output changed')
        print(json.dumps(dict(status='reused_complete_case',pair=pair,fold=fold)),flush=True)
        return cached['result']
    with np.load(parent_path) as old:
        p=replace(lif.Parameters(**json.loads(old['parameters_json'].item())),start_s=-.5,end_s=.5)
        graph_seeds=old['train_graph_seeds'].copy();outer_graph_seeds=old['test_graph_seeds'].copy()
        calibration_seeds=old['calibration_seeds'].copy();training_seeds=old['training_seeds'].copy();test_seeds=old['test_seeds'].copy()
        frozen_noise=old['selected_candidate'].item();parent_baseline=old['selected_currents'][:2].copy()
        np.testing.assert_array_equal(old['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(old['test_rows'],data['source_rows'][test])
    networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in graph_seeds]
    outer_networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in outer_graph_seeds]
    train_condition=np.tile(np.arange(96),6);train_group=np.repeat(np.unique(data['group'][train]),96);train_weights=np.ones(576)
    test_condition=np.tile(np.arange(96),2);test_group=np.repeat(np.unique(data['group'][test]),96);test_weights=np.ones(192)
    target=window_moments(data['binned_counts'][train],area,data['weights'][train]);normalizer=np.maximum(target,5.)
    original_target=fit.target_statistics(data,train);initial=initial_parameters(parent_baseline,target,p)
    fits=[];rows=[]
    for mechanism in MECHANISMS:
        parameters,history=calibrate(networks,p,target,calibration_seeds,mechanism,initial,n_trials=24)
        generated=[];rates=[];moments=[];stats=[]
        for network,seed in zip(networks,training_seeds):
            result=simulate(current_network(network,parameters),p,fit.VISUAL_PULSES,576,int(seed),mechanism)
            counts=fit.simulated_counts(result,p,len(area));generated.append(counts);rates.append(fit.area_rates(counts,area,train_weights));moments.append(window_moments(counts,area,train_weights))
            stats.append(fit.dispersion(counts,train_condition,train_group,train_weights,area))
        measured=np.mean(rates,axis=0);error=abs(measured-original_target['rates'])
        w1=float(np.mean([fit.fano_distance(original_target['dispersion'],s,area) for s in stats]))
        row=dict(pair=pair,fold=fold,family='local_only',mechanism=mechanism.name,frozen_noise=frozen_noise,
                 rate_closure_pass=bool(np.all(error<=np.maximum(1.,.1*original_target['rates']))),
                 fano_valid=bool(all(np.all(np.isfinite(s['fano'])) for s in stats)),training_fano_distance=w1,
                 training_window_rmse=float(np.sqrt(np.mean(((np.mean(moments,axis=0)-target)/normalizer)**2))),
                 mean_relative_rate_error=float(np.mean(error/np.maximum(original_target['rates'],1.))))
        for k,label in enumerate(PARAMETER_NAMES):row[f'current_{label}_pa']=float(parameters[k])
        for k,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):
            row[f'target_{label}_hz']=float(original_target['rates'][k]);row[f'fit_{label}_hz']=float(measured[k])
        rows.append(row);fits.append(dict(parameters=parameters,history=history,counts=np.asarray(generated),rates=np.asarray(rates),moments=np.asarray(moments),
                                         fano=np.array([s['fano'] for s in stats]),covariance=np.array([s['covariance'] for s in stats])))
    parent_w1=rows[0]['training_fano_distance'];allowance=max(.2,.25*parent_w1)
    for row in rows:
        row['fano_guard_pass']=row['training_fano_distance']<=parent_w1+allowance
        row['eligible']=row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass']
    winner,failed=choose(rows);selected=rows.index(winner)
    candidate_rows=[dict(**row,selected=i==selected,no_eligible_candidate=failed) for i,row in enumerate(rows)]
    outer_rows=[];all_fine=[];all_results=[];all_curves=[];all_fanos=[];all_covariance=[]
    actual_isi=fit.real_isi(data,test);actual_moments=window_moments(data['binned_counts'][test],area,data['weights'][test])
    for i,mechanism in enumerate(MECHANISMS):
        fine=[];results=[];curves=[];fanos=[];covariances=[]
        for graph,(network,seed) in enumerate(zip(outer_networks,test_seeds)):
            result=simulate(current_network(network,fits[i]['parameters']),p,fit.VISUAL_PULSES,192,int(seed),mechanism)
            results.append(result);counts=fit.simulated_counts(result,p,len(area));fine.append(fit.simulated_counts(result,p,len(area),.005))
            metric,real_stats,sim_stats,real_curve,sim_curve=fit.evaluation(data['binned_counts'][test],counts,area,data['condition'][test],data['group'][test],data['weights'][test],
                test_condition,test_group,test_weights,actual_isi,fit.simulated_isi(result,area))
            generated_moments=window_moments(counts,area,test_weights)
            metric['heldout_window_rmse']=float(np.sqrt(np.mean(((generated_moments-actual_moments)/normalizer)**2)))
            posttarget=original_target['rates'][2:]
            actual_contrast=(actual_moments[2:4]-actual_moments[6:8])/np.maximum(posttarget,5.)
            sim_contrast=(generated_moments[2:4]-generated_moments[6:8])/np.maximum(posttarget,5.)
            metric['heldout_early_late_contrast_rmse']=float(np.sqrt(np.mean((sim_contrast-actual_contrast)**2)))
            outer_rows.append(dict(pair=pair,fold=fold,family='local_only',mechanism=mechanism.name,model=mechanism.name,graph_index=graph,
                                   graph_seed=int(outer_graph_seeds[graph]),no_eligible_candidate=failed,**metric))
            if i==selected:outer_rows.append(dict(pair=pair,fold=fold,family='local_only',mechanism=mechanism.name,model='selected',graph_index=graph,
                                                  graph_seed=int(outer_graph_seeds[graph]),no_eligible_candidate=failed,**metric))
            curves.append(sim_curve);fanos.append(sim_stats['fano']);covariances.append(sim_stats['covariance'])
        all_fine.append(fine);all_results.append(results);all_curves.append(curves);all_fanos.append(fanos);all_covariance.append(covariances)
    coverage=[]
    for network in networks+outer_networks:
        wi=network['weights_inh_ns'][0];E=~network['inhibitory'];values=[]
        for a in (0,1):
            choose_units=E&(network['area']==a)
            values.append(float(np.mean(wi[choose_units].sum(1)==0.)))
        coverage.append(values)
    spike_arrays={};trace_arrays={}
    for i,results in enumerate(all_results):
        for graph,result in enumerate(results):
            keep=(result['spike_time_s']>=-.25)&(result['spike_time_s']<.5)
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):spike_arrays[f'mechanism{i}_graph{graph}_{key}']=result[key][keep]
            for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace'):
                trace_arrays[f'mechanism{i}_graph{graph}_{key}']=result[key]
    np.savez_compressed(out/filename,pair=pair,fold=fold,family='local_only',area=area,unit_labels=data['unit_labels'],
        mechanism_names=np.array([m.name for m in MECHANISMS]),mechanism_json=json.dumps([asdict(m) for m in MECHANISMS]),
        parameter_names=np.array(PARAMETER_NAMES),parameter_bounds=BOUNDS,all_mechanism_parameters=np.array([f['parameters'] for f in fits]),
        selected_mechanism=winner['mechanism'],selected_mechanism_index=selected,no_eligible_candidate=failed,frozen_noise=frozen_noise,
        all_sim_counts5ms=np.asarray(all_fine),sim_counts5ms=np.asarray(all_fine[selected]),parent_counts5ms=np.asarray(all_fine[0]),
        real_counts5ms=data['fine_counts5ms'][test],real_conditions=data['condition'][test],real_groups=data['group'][test],real_weights=data['weights'][test],
        sim_conditions=test_condition,sim_groups=test_group,sim_weights=test_weights,all_mechanism_train_counts=np.array([f['counts'] for f in fits]),
        real_train_counts=data['binned_counts'][train],real_train_conditions=data['condition'][train],real_train_groups=data['group'][train],real_train_weights=data['weights'][train],
        sim_train_conditions=train_condition,sim_train_groups=train_group,sim_train_weights=train_weights,
        target_training_moments=target,target_training_windows=target,moment_normalizer=normalizer,target_training_rates=original_target['rates'],initial_parameters=initial,
        all_mechanism_rates=np.array([f['rates'] for f in fits]),all_mechanism_moments=np.array([f['moments'] for f in fits]),
        all_mechanism_fano=np.array([f['fano'] for f in fits]),all_mechanism_covariance=np.array([f['covariance'] for f in fits]),
        calibration_points=np.array([f['history']['points'] for f in fits]),calibration_rates=np.array([f['history']['rates'] for f in fits]),
        calibration_roles=fits[0]['history']['roles'],calibration_jacobians=np.array([f['history']['jacobians'] for f in fits]),
        calibration_singular_values=np.array([f['history']['singular_values'] for f in fits]),calibration_ranks=np.array([f['history']['jacobian_ranks'] for f in fits]),
        calibration_accepted=np.array([f['history']['accepted'] for f in fits]),calibration_damping=np.array([f['history']['damping'] for f in fits]),
        final_active_bounds=np.array([f['history']['final_active_bounds'] for f in fits]),
        real_area_psth_hz=real_curve,all_sim_area_psth_hz=np.asarray(all_curves),sim_area_psth_hz=np.asarray(all_curves[selected]),
        real_test_fano=real_stats['fano'],all_sim_test_fano=np.asarray(all_fanos),real_test_covariance=real_stats['covariance'],all_sim_test_covariance=np.asarray(all_covariance),
        real_training_fano=original_target['dispersion']['fano'],psth_centers_s=-.25+(np.arange(75)+.5)*.01,
        zero_inhibitory_afferent_fraction=np.array(coverage),train_graph_seeds=graph_seeds,test_graph_seeds=outer_graph_seeds,
        calibration_seeds=calibration_seeds,training_seeds=training_seeds,test_seeds=test_seeds,
        train_inhibitory=np.asarray([n['inhibitory'] for n in networks]),test_inhibitory=np.asarray([n['inhibitory'] for n in outer_networks]),
        train_weights_exc_ns=np.asarray([n['weights_exc_ns'] for n in networks]),train_weights_inh_ns=np.asarray([n['weights_inh_ns'] for n in networks]),
        test_weights_exc_ns=np.asarray([n['weights_exc_ns'] for n in outer_networks]),test_weights_inh_ns=np.asarray([n['weights_inh_ns'] for n in outer_networks]),
        train_rows=data['source_rows'][train],test_rows=data['source_rows'][test],readout_indices=np.arange(len(area)),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
        parameters_json=json.dumps(asdict(p),sort_keys=True),parent_fit_sha256=fit.sha(parent_path),mat_sources_json=json.dumps(data['sources'],sort_keys=True),**spike_arrays,**trace_arrays)
    choice=dict(pair=pair,fold=fold,family='local_only',selected_mechanism=winner['mechanism'],frozen_noise=frozen_noise,no_eligible_candidate=failed,
                training_window_rmse=winner['training_window_rmse'],mean_relative_rate_error=winner['mean_relative_rate_error'],
                rate_closure_pass=winner['rate_closure_pass'],fano_guard_pass=winner['fano_guard_pass'],fano_valid=winner['fano_valid'])
    result=dict(candidates=candidate_rows,outer=outer_rows,choice=choice,sources=data['sources'])
    journal_path.write_text(json.dumps(dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),
        parent_sha256=fit.sha(parent_path),output_sha256=fit.sha(output_path),result=result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(choice),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args();checks()
    paths=[Path(__file__),Path(lif.__file__),Path(fit.__file__),PROTOCOL,fit.OUT/'manifest.json']
    paths += [fit.OUT/f'{"_".join(names)}_fold{fold}_local_only_fit.npz' for names in fit.coarse.PAIRS for fold in range(4)]
    hashes={str(p):fit.sha(p) for p in paths};ancestor=json.loads((fit.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(fit.__file__):raise AssertionError('Parentfit source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Ancestor dependency changed')
    for names in fit.coarse.PAIRS:
        for fold in range(4):
            filename=f'{"_".join(names)}_fold{fold}_local_only_fit.npz'
            if hashes[str(fit.OUT/filename)]!=ancestor['output_fit_sha256'][filename]:raise AssertionError('Parentfitartifactchanged')
    args.output_dir.mkdir(parents=True,exist_ok=True);jobs=[(pair,fold,args.output_dir) for pair in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,3)) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[r for x in results for r in x['candidates']];outer=[r for x in results for r in x['outer']];choices=[x['choice'] for x in results]
    fit.write(args.output_dir/'training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    summary=[];excluded={'pair','fold','family','mechanism','model','graph_index','graph_seed','no_eligible_candidate'}
    keys=[k for k in outer[0] if k not in excluded]
    for pair in [*('/'.join(n) for n in fit.coarse.PAIRS),'all']:
        for model in [m.name for m in MECHANISMS]+['selected']:
            rows=[r for r in outer if (pair=='all' or r['pair']==pair) and r['model']==model]
            summary.append(dict(pair=pair,model=model,no_eligible_fit_fraction=float(np.mean([r['no_eligible_candidate'] for r in rows])),**{k:float(np.mean([r[k] for r in rows])) for k in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for p in paths:
        if hashes[str(p)]!=fit.sha(p):raise AssertionError('Frozen ancestor/source/protocol changed')
    output_hashes={p.name:fit.sha(p) for p in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=output_hashes,mechanisms=[asdict(m) for m in MECHANISMS],
        mat_sha256={k:v for x in results for k,v in x['sources'].items()},parameter_names=PARAMETER_NAMES,bounds=BOUNDS.tolist(),
        scope='ExploratoryLOCAL_ONLY16pair/foldmechanismtest; notallsixarchitecturecomparison. SamefixedlocalgraphsandTRAINselectednoiseasoldfit; graphcoverageunchanged. ExtraE/Iamplitudesmatchedinall3forms,norealcelltyping/PSTH/prefix/gaininput.',
        physical='SameconductanceLIF/Dale/delays/thresholdreset/ref withsixinputcurrents. Edrive=A_E*S*qE; Idrive=A_I*h. qresourceτdq=1−q−uS q; hlowpassesS*qI exactexponentialcascadeincludingequal-ratecorner. qE/qIstart1,h0 andneverresetonpulse. Rectq1,h=S. No w/adaptationcurrents. Commonknownarrival50ms;noempiricalinterareadelay.',
        timing='Allformsdt.2ms,start−.5,end.5;250msunscoredburnbeforebaseline−.25..0. Resource/filteroff-equilibriumstatesexactatstart;OUstationary. NewmatchedrectEIprimarycontrol; earlierlongburnadaptationroundonlysecondary.',
        initialization='SAMEinitial6parameters forallforms: two baselinecurrentsfromparentTRAINlocal_onlyfit, bothE/Ivisualamplitudeswithinarea=max(0,(fI(TRAINearly50–100)−fI(TRAINbaseline))/.8),clip700. .8isfixedgaincompensation,notoptimized. All6thereafterfitindependentlysubjectbounds.',
        calibration='Fixed29parameterpoints×2graphs×24trials permechanism: initialthen4iterations each6finite-differenceperturbs20pA(inwardatupperbound)+1proposal. Jof8moments normalizedmax(TRAINtarget,5Hz). δ=(JᵀJ+λdiag(max(diagJᵀJ,1e−6)))⁻¹Jᵀresidual,λinit1,stepcap50base/100visual;acceptstrictMSEimprovementthenλhalf,elserejectandλdouble;noextraretries. Allpoints/rates/J/SVD/rank/accepted/bounds saved.',
        targets='EightTRAINarea-windowrates:baseline−250–0,early50–100,middle100–200,late200–500ms. Middlecalledmiddle,noguaranteedtrough. NormalizerTRAINmax(rate,5). ThesecompletecoarsewindowtargetsAREfitted; finerPSTH/covariance/lag/ISInotinoptimization.',
        selection='Full576TRAINtrials×2graphs all3. ChooseeightmomentRMSE amongcandidateswith4baseline/post0–500 rateerrors<=max(1Hz,.1target),allSIMFanofinite,areaFanodistributionW1<=newrectEIW1+max(.2,.25rectW1). Tiesfixedrect-firstorder. Ifnoneeligibleleastmeanrelative4rateerrorfallback+flag; norescue.',
        evaluation='All3fixedforms+TRAINselected evaluated2newoutergraphs×192trialseach, all4pairs4folds. Realduplicateweights+samecondition/groupnuisanceoperator,modelsbalancedlabelsnotrealstate; noempiricalunitindexpairing. Graphseednotchosenbyfit; preservedzero-I-afferentEfractionsreported.',
        caveats='E/Iinputstrengthsnonuniqueunderpartialobservations,Jacobianranksandboundsdo notproveglobalidentifiability. FixedglobalresourceconstantsandsamebaselineE/Iperarea restrictclass. Existingouterfoldspreviouslyexplored; nouniquesynapticmechanism/architectureclaim.',
        rows=dict(candidates=len(candidates),outer=len(outer),choices=len(choices),fits=len(output_hashes)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',fits=len(output_hashes))),flush=True)


if __name__=='__main__':main()
