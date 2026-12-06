"""Causal upstream visual-input rise in autonomous adaptive recruitment LIF.

The deterministic rise state is a physical input hypothesis, never a filter on
emitted spikes. Every ancestor source/output remains immutable.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_lif_latency as latency
noise=latency.noise
combined=latency.combined
closure=latency.closure
recruitment=latency.recruitment
fit=latency.fit
lif=latency.lif
OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_rise'
PROTOCOL=lif.ROOT/'simulation_network/mechanistic_rise_protocol_zh.md'
RISE_TAU_S=np.array([0.,.005,.010])
MODEL_NAMES=('step','rise5','rise10')
PEAK_TIE_HZ=1e-10


def rise_step(value,command,dt_s,tau_s):
    if dt_s<=0 or tau_s<=0 or np.any(np.asarray(command)<0):raise ValueError('Invalid rise parameters')
    return np.asarray(command)+(np.asarray(value)-command)*np.exp(-dt_s/tau_s)


@lru_cache(maxsize=64)
def input_profiles(p,pulses,mechanism,rise_tau_s):
    """Exact r, midpoint-frozen-r exact q/h substep; second-order state profile.

    Membrane input samples START r*qE and START h, preserving the existing
    first-order held-current LIF convention. The joint coupled ODE is not exact.
    """
    if rise_tau_s<0 or not np.isfinite(rise_tau_s):raise ValueError('Invalid rise constant')
    if rise_tau_s==0.:
        original=recruitment.input_profiles(p,pulses,mechanism)
        return dict(original,rise=original['stimulus'].copy(),rise_mid=original['stimulus'][:-1].copy())
    nsteps=round((p.end_s-p.start_s)/p.dt_s);times=p.start_s+np.arange(nsteps+1)*p.dt_s
    command=lif.pulse_envelope(times,pulses);r=np.zeros(nsteps+1);qe=np.ones(nsteps+1);qi=np.ones(nsteps+1);h=np.zeros(nsteps+1);mid=np.empty(nsteps)
    for k in range(nsteps):
        mid[k]=rise_step(r[k],command[k],p.dt_s/2.,rise_tau_s)
        qe[k+1]=recruitment.resource_step(qe[k],mid[k],p.dt_s,mechanism.exc_tau_s,mechanism.exc_u)
        qi[k+1],h[k+1]=recruitment.cascade_step(qi[k],h[k],mid[k],p.dt_s,mechanism.inh_tau_s,mechanism.inh_u,mechanism.recruitment_tau_s)
        r[k+1]=rise_step(r[k],command[k],p.dt_s,rise_tau_s)
    if not(np.all(np.isfinite(r)) and np.all(qe>=0) and np.all(qe<=1.+1e-12) and np.all(qi>=0) and np.all(qi<=1.+1e-12) and np.all(h>=-1e-12)):raise FloatingPointError('Invalid input state')
    return dict(times=times,stimulus=command,rise=r,rise_mid=mid,q_exc=qe,q_inh=qi,recruitment=h,exc_drive=r*qe,inh_drive=h)


def simulate(network,p,pulses=fit.VISUAL_PULSES,n_trials=24,seed=None,mechanism=combined.MECHANISMS[3],rise_tau_s=0.):
    """Physical local LIF; membrane freezes START-step w and exact q/h drives."""
    if mechanism.adaptation_tau_s<=0 or mechanism.adaptation_jump_pa<0:raise ValueError('Invalid adaptation parameters')
    pulses=tuple(tuple(value) for value in pulses)
    if rise_tau_s<0 or not np.isfinite(rise_tau_s):raise ValueError('Invalid rise constant')
    if rise_tau_s==0.:
        result=combined.simulate(network,p,pulses,n_trials,seed,mechanism)
        original=recruitment.input_profiles(p,pulses,mechanism)
        take=np.r_[np.arange(0,len(original['times'])-1,p.record_every_n),len(original['times'])-1]
        result['rise_trace']=original['stimulus'][take].astype(np.float32)
        result['final_rise']=np.asarray(original['stimulus'][-1])
        result['final_q_exc']=np.asarray(original['q_exc'][-1]);result['final_q_inh']=np.asarray(original['q_inh'][-1]);result['final_recruitment']=np.asarray(original['recruitment'][-1])
        return result
    lif.validate(p)
    if n_trials<1:raise ValueError('Positive trial count required')
    pulses=tuple(tuple(x) for x in pulses);profile=input_profiles(p,pulses,mechanism,rise_tau_s)
    nunit=len(network['area']);rng=np.random.default_rng(p.seed if seed is None else seed)
    nsteps=len(profile['times'])-1;weights_exc,weights_inh=lif.active_weights(network,'local_only')
    if weights_exc.shape!=(3,nunit,nunit) or weights_inh.shape!=weights_exc.shape:raise ValueError('Invalid conductance dimensions')
    if np.any(weights_exc<0) or np.any(weights_inh<0):raise ValueError('Conductances must be nonnegative')
    if np.any(weights_exc[:,:,network['inhibitory']]) or np.any(weights_inh[:,:,~network['inhibitory']]):raise ValueError('Dale constraint')
    delays=np.rint(np.array([p.local_delay_s,p.feedforward_delay_s,p.feedback_delay_s])/p.dt_s).astype(int)
    ring_size=int(delays.max())+2;emitted=np.zeros((ring_size,n_trials,nunit),bool)
    voltage=np.full((n_trials,nunit),p.initial_voltage_mv);ge=np.zeros_like(voltage);gi=np.zeros_like(voltage);adaptation=np.zeros_like(voltage)
    ref_until=np.full((n_trials,nunit),-1,dtype=int);ref_steps=int(np.ceil(p.refractory_s/p.dt_s-1e-12))
    private=rng.normal(size=voltage.shape);common=rng.normal(size=(n_trials,1))
    rho=np.exp(-p.dt_s/p.noise_tau_s);innovation=np.sqrt(1.-rho**2)
    ge_decay=np.exp(-p.dt_s/p.exc_tau_s);gi_decay=np.exp(-p.dt_s/p.inh_tau_s)
    trial_out=[];unit_out=[];step_out=[];pre_reset=[]
    trace_time=[];trace_v=[];trace_ge=[];trace_gi=[];trace_current=[];trace_visual=[];trace_w=[]
    exc=network['visual_current_exc_pa'];inh=network['visual_current_inh_pa'];is_inh=network['inhibitory']
    for k in range(nsteps):
        for channel,delay in enumerate(delays):
            source=emitted[(k-delay)%ring_size]
            if np.any(weights_exc[channel]):ge+=source@weights_exc[channel].T
            if np.any(weights_inh[channel]):gi+=source@weights_inh[channel].T
        private=rho*private+innovation*rng.normal(size=private.shape)
        common=rho*common+innovation*rng.normal(size=common.shape)
        visual=np.where(is_inh,inh*profile['inh_drive'][k],exc*profile['exc_drive'][k])
        current=network['baseline_current_pa']+visual+p.noise_sd_pa*private-adaptation
        if k%p.record_every_n==0:
            trace_time.append(profile['times'][k]);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
            trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_w.append(adaptation[0].copy())
        candidate=lif.voltage_step(voltage,ge,gi,current,p);held=k<ref_until;candidate[held]=p.reset_mv
        fired=(candidate>=p.threshold_mv)&~held
        if np.any(fired):
            tr,un=np.nonzero(fired);trial_out.append(tr.astype(np.int32));unit_out.append(un.astype(np.int16));step_out.append(np.full(len(tr),k+1,dtype=np.int32));pre_reset.append(candidate[fired].copy())
        candidate[fired]=p.reset_mv;ref_until[fired]=k+1+ref_steps;voltage=candidate
        emitted[(k+1)%ring_size]=fired;ge*=ge_decay;gi*=gi_decay
        adaptation=combined.adaptation_step(adaptation,fired,p.dt_s,mechanism.adaptation_tau_s,mechanism.adaptation_jump_pa)
        if not(np.all(np.isfinite(voltage)) and np.all(np.isfinite(adaptation))):raise FloatingPointError('Nonfinite physical state')
    trace_time.append(p.end_s);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
    trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_w.append(adaptation[0].copy())
    concatenate=lambda x,dtype:np.concatenate(x).astype(dtype) if x else np.array([],dtype=dtype)
    st=concatenate(step_out,np.int32);take=np.r_[np.arange(0,nsteps,p.record_every_n),nsteps]
    return dict(spike_time_s=p.start_s+st*p.dt_s,spike_step=st,spike_trial=concatenate(trial_out,np.int32),spike_unit=concatenate(unit_out,np.int16),spike_pre_reset_mv=concatenate(pre_reset,float),
        trace_times_s=np.asarray(trace_time),voltage_trace_mv=np.asarray(trace_v,dtype=np.float32),g_exc_trace_ns=np.asarray(trace_ge,dtype=np.float32),g_inh_trace_ns=np.asarray(trace_gi,dtype=np.float32),
        current_trace_pa=np.asarray(trace_current,dtype=np.float32),visual_current_trace_pa=np.asarray(trace_visual,dtype=np.float32),adaptation_trace_pa=np.asarray(trace_w,dtype=np.float32),
        rise_trace=profile['rise'][take].astype(np.float32),q_exc_trace=profile['q_exc'][take].astype(np.float32),q_inh_trace=profile['q_inh'][take].astype(np.float32),recruitment_trace=profile['recruitment'][take].astype(np.float32),
        exc_drive_trace=profile['exc_drive'][take].astype(np.float32),inh_drive_trace=profile['inh_drive'][take].astype(np.float32),
        final_rise=np.asarray(profile['rise'][-1]),final_q_exc=np.asarray(profile['q_exc'][-1]),final_q_inh=np.asarray(profile['q_inh'][-1]),final_recruitment=np.asarray(profile['recruitment'][-1]),final_voltage_mv=voltage,final_g_exc_ns=ge,final_g_inh_ns=gi,final_adaptation_pa=adaptation,
        active_weights_exc_ns=weights_exc,active_weights_inh_ns=weights_inh,n_trials=np.asarray(n_trials),simulation_seed=np.asarray(p.seed if seed is None else seed))



def visual_calibration(networks,p,target_shape,target_mean,seeds,mechanism,baseline,initial_visual,arrival_s,baseline_reference,rise_tau_s):
    normalizer=np.maximum(target_shape,5.);visual=np.clip(np.asarray(initial_visual),0.,700.)
    points=[];moments_log=[];rates_log=[];roles=[];keys_log=[];jacobians=[];mean_jacobians=[];singular=[];accepted=[];damping_log=[];qp=[]
    damping=1.;pulses=latency.pulses_for_arrival(arrival_s);latency.verify_arrival(p,arrival_s,mechanism)
    def evaluate(value,role):
        counts=[];moments=[];rates=[]
        for graph,(network,seed) in enumerate(zip(networks,seeds)):
            result=simulate(recruitment.current_network(network,np.r_[baseline,value]),p,pulses,576,int(seed),mechanism,rise_tau_s)
            generated=fit.simulated_counts(result,p,len(network['area']))
            np.testing.assert_array_equal(generated[:,:25],baseline_reference[graph])
            counts.append(generated);moments.append(latency.shape_moments(generated,network['area']));rates.append(fit.area_rates(generated,network['area']))
        points.append(value.copy());moments_log.append(np.asarray(moments));rates_log.append(np.asarray(rates));roles.append(role)
        averaged=np.mean(moments,axis=0);averaged_rates=np.mean(rates,axis=0)
        shape=float(np.mean(((averaged-target_shape)/normalizer)**2));key=closure.score_key(averaged_rates[2:],target_mean,shape);keys_log.append(key)
        return dict(counts=np.asarray(counts),moments=np.asarray(moments),rates=np.asarray(rates),mean_moments=averaged,mean_rates=averaged_rates,key=key,point_index=len(points)-1)
    current=evaluate(visual,'initial')
    for iteration in range(4):
        J=np.empty((8,4));mean_J=np.empty((2,4))
        for k in range(4):
            step=20. if visual[k]+20.<=700. else -20.;value=visual.copy();value[k]=np.clip(value[k]+step,0.,700.);actual_step=value[k]-visual[k]
            measured=evaluate(value,f'iteration{iteration}_parameter{k}')
            J[:,k]=(measured['mean_moments']-current['mean_moments'])/(normalizer*actual_step)
            mean_J[:,k]=(measured['mean_rates'][2:]-current['mean_rates'][2:])/actual_step
        residual=(target_shape-current['mean_moments'])/normalizer
        delta,qp_result=closure.constrained_step(visual,J,mean_J,residual,current['mean_rates'][2:],target_mean,damping)
        proposal=np.clip(visual+delta,0.,700.);value=evaluate(proposal,f'iteration{iteration}_proposal');better=closure.lex_accept(current['key'],value['key'])
        jacobians.append(J);mean_jacobians.append(mean_J);singular.append(np.linalg.svd(J,compute_uv=False));accepted.append(better);damping_log.append(damping);qp.append(qp_result)
        if better:visual=proposal;current=value;damping*=.5
        else:damping*=2.
    assert len(points)==21
    return np.r_[baseline,visual],current,dict(points=np.asarray(points),moments=np.asarray(moments_log),rates=np.asarray(rates_log),roles=np.asarray(roles),
        jacobians=np.asarray(jacobians),mean_jacobians=np.asarray(mean_jacobians),singular_values=np.asarray(singular),jacobian_ranks=np.asarray([np.linalg.matrix_rank(x) for x in jacobians]),
        accepted=np.asarray(accepted),damping=np.asarray(damping_log),qp_success=np.array([r['qp_success'] for r in qp]),qp_status=np.array([r['qp_status'] for r in qp]),qp_iterations=np.array([r['qp_iterations'] for r in qp]),
        qp_messages=np.array([r['qp_message'] for r in qp]),linear_constraint_low=np.array([r['linear_constraint_low'] for r in qp]),linear_constraint_high=np.array([r['linear_constraint_high'] for r in qp]),proposed_linear_means=np.array([r['proposed_linear_means'] for r in qp]),
        point_keys=np.asarray(keys_log),final_point_index=current['point_index'],final_key=np.asarray(current['key']),final_active_bounds=(np.isclose(visual,0.)|np.isclose(visual,700.)))



def peak_times_ms(curve):
    """Earliest numerical maximum in the seven10ms bins35..95ms."""
    wide=np.asarray(curve)[28:35]
    if wide.shape[0]!=7 or not np.all(np.isfinite(wide)):raise ValueError('Invalid peak curve')
    near=wide>=wide.max(axis=0)-PEAK_TIE_HZ
    return 35.+10.*np.argmax(near,axis=0)


def training_statistics(actual_counts,sim_counts,area,real_weights):
    """TRAIN curve/peak distances; score each graph BEFORE averaging."""
    real=fit.area_curves(actual_counts,area,real_weights)
    generated=np.array([fit.area_curves(counts,area,np.ones(len(counts))) for counts in sim_counts])
    real_peak=peak_times_ms(real);peaks=np.array([peak_times_ms(curve) for curve in generated]);errors=abs(peaks-real_peak)
    return dict(psth_rmse_hz=float(np.mean(np.sqrt(np.mean((generated[:,25:]-real[None,25:])**2,axis=(1,2))))),
        peak_timing_mae_ms=float(errors.mean()),peak_timing_errors_ms=errors,peak_times_ms=peaks,real_peak_times_ms=real_peak,
        real_area_psth_hz=real,sim_area_psth_hz=generated,
        peak_heights_hz=np.max(generated[:,28:35],axis=1),real_peak_heights_hz=np.max(real[28:35],axis=0))


def choose_models(rows):
    """Primary fine-curve/timing selection and OLD coarse-only counterfactual."""
    step_peak=rows[0]['training_peak_timing_mae_ms']
    for row in rows:
        row['base_eligible']=bool(row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass'])
        row['peak_timing_guard_pass']=bool(row['training_peak_timing_mae_ms']<=step_peak+1e-10)
        row['eligible']=row['base_eligible'] and row['peak_timing_guard_pass']
    eligible=[row for row in rows if row['eligible']]
    primary=min(eligible,key=lambda row:row['training_psth_rmse_hz']) if eligible else min(rows,key=lambda row:(row['postmean_violation'],row['mean_relative_rate_error'],row['training_window_rmse']))
    oldrows=[dict(row,eligible=row['base_eligible']) for row in rows]
    legacy,legacy_failed=closure.choose(oldrows)
    return rows.index(primary),not bool(eligible),next(index for index,row in enumerate(rows) if row['mechanism']==legacy['mechanism']),legacy_failed


def profile_numerics():
    """Prespecified data-free single/double-pulse continuous-ODE reference."""
    from scipy.integrate import solve_ivp
    reports=[];mechanism=combined.MECHANISMS[3]
    for label,segments,pulses in (
        ('single',((0.,.1,1.),(.1,.5,0.)),((0.,.1),)),
        ('double',((0.,.1,1.),(.1,.15,0.),(.15,.25,1.),(.25,.5,0.)),((0.,.1),(.15,.1)))):
        for tau in (.005,.010):
            errors=[]
            for dt in (.0002,.0001,.00005):
                p=replace(lif.Parameters(),dt_s=dt,start_s=0.,end_s=.5)
                profile=input_profiles(p,pulses,mechanism,tau);times=profile['times'];actual=np.column_stack([profile[k] for k in ('rise','q_exc','q_inh','recruitment')])
                expected=np.empty_like(actual);initial=np.array([0.,1.,1.,0.])
                for left,right,command in segments:
                    def ode(_,v):
                        r,qe,qi,h=v
                        return [(command-r)/tau,(1.-qe-4.*r*qe)/.2,(1.-qi-r*qi)/.2,(r*qi-h)/.025]
                    reference=solve_ivp(ode,(left,right),initial,rtol=1e-11,atol=1e-13,dense_output=True)
                    mask=(times>=left-1e-12)&(times<=right+1e-12);expected[mask]=reference.sol(times[mask]).T;initial=reference.y[:,-1]
                drive=np.column_stack([profile['exc_drive'],profile['inh_drive']]);reference_drive=np.column_stack([expected[:,0]*expected[:,1],expected[:,3]])
                state_error=np.max(abs(actual-expected),axis=0);drive_error=np.max(abs(drive-reference_drive),axis=0);errors.append(np.r_[state_error[1:],drive_error])
                reports.append(dict(schedule=label,tau_s=tau,dt_s=dt,max_abs_state_error=state_error.tolist(),max_abs_drive_error=drive_error.tolist(),
                    held_start_integrals=np.sum(np.column_stack([profile['stimulus'][:-1],profile['rise'][:-1],profile['exc_drive'][:-1],profile['inh_drive'][:-1]]),axis=0).tolist(),
                    integration_dt_s=dt))
                reports[-1]['held_start_integrals']=(np.asarray(reports[-1]['held_start_integrals'])*dt).tolist()
                if max(np.r_[state_error[1:],drive_error])>=.01:raise AssertionError('Input profile exceeds frozen0.01 reference error')
            if not(np.all(errors[1]<errors[0]) and np.all(errors[2]<errors[1])):raise AssertionError('Input profile fails prespecified step-halving convergence')
    return dict(method='ContinuousODE solve_ivp rtol1e-11/atol1e-13 piecewiseconstantcommands; exactr/midpointfrozenr q/h. Stateorder r/qE/qI/h;driveorder rqE/h; integralorderS/r/rqE/h usingmembraneheldSTART values. No neuraldata or fitoutputs.',reports=reports)


def process_job(job):
    pair_index,fold,out=job;names=fit.coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    path=latency.OUT/f'{tag}_fold{fold}_local_only_fit.npz';ancestor=json.loads((latency.OUT/'manifest.json').read_text())
    if fit.sha(path)!=ancestor['output_fit_sha256'][path.name]:raise AssertionError('Parent artifact changed')
    output=out/path.name;journal=out/path.name.replace('_fit.npz','_journal.json')
    if output.exists() or journal.exists():
        if not(output.exists() and journal.exists()):raise AssertionError('Partial case preserved; explicit recovery required')
        previous=json.loads(journal.read_text())
        if any(previous[k]!=v for k,v in dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output)).items()):raise AssertionError('Existing case provenance differs')
        print(json.dumps(dict(status='reused_complete_case',pair=pair,fold=fold)),flush=True);return previous['result']
    with np.load(path) as parent:old={key:parent[key].copy() for key in parent.files}
    parent_journal=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
    if parent_journal['output_sha256']!=fit.sha(path) or parent_journal['script_sha256']!=ancestor['script_sha256'] or parent_journal['protocol_sha256']!=ancestor['input_sha256'][str(latency.PROTOCOL)]:raise AssertionError('Parent journal provenance differs')
    selected_parent=int(old['selected_mechanism_index']);source_name=old['mechanism_names'][selected_parent].item();arrival=float(old['arrival_s'][selected_parent])
    p=lif.Parameters(**json.loads(old['model_parameters_json'][selected_parent].item()));mechanism=combined.Mechanism(**json.loads(old['mechanism_json'].item())[selected_parent])
    if mechanism.adaptation_jump_pa!=25.:raise AssertionError('Unexpected conditional parent mechanism')
    baseline=old['all_mechanism_parameters'][selected_parent,:2].copy();baseline_reference=old['all_mechanism_train_counts'][selected_parent,:,:,:25].copy()
    original_path=closure.OUT/path.name;original_manifest=json.loads((closure.OUT/'manifest.json').read_text())
    if fit.sha(original_path)!=original_manifest['output_fit_sha256'][path.name]:raise AssertionError('Closure warmstart artifact changed')
    with np.load(original_path) as original:warmstart=original['all_mechanism_parameters'][1,2:].copy()
    data=fit.real_data(names);area=data['area'];sizes=tuple(int((area==a).sum()) for a in (0,1));test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    if any(ancestor['mat_sha256'][key]!=value for key,value in data['sources'].items()):raise AssertionError('Recording changed')
    np.testing.assert_array_equal(old['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(old['test_rows'],data['source_rows'][test])
    networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in old['train_graph_seeds']];outer_networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in old['test_graph_seeds']]
    target_shape=latency.shape_moments(data['binned_counts'][train],area,data['weights'][train]);target_rates=old['target_training_rates'];target_moments=np.r_[target_rates[:2],target_shape]
    real_stats=fit.dispersion(old['real_train_counts'],old['real_train_conditions'],old['real_train_groups'],old['real_train_weights'],area)
    fits=[];rows=[]
    for index,rise_tau in enumerate(RISE_TAU_S):
        parameters,current,history=visual_calibration(networks,p,target_shape,target_rates[2:],old['training_seeds'],mechanism,baseline,warmstart,arrival,baseline_reference,rise_tau)
        stats=[fit.dispersion(counts,old['sim_train_conditions'],old['sim_train_groups'],old['sim_train_weights'],area) for counts in current['counts']]
        w1=float(np.mean([fit.fano_distance(real_stats,s,area) for s in stats]));error=abs(current['mean_rates']-target_rates)
        row=dict(pair=pair,fold=fold,family='local_only',mechanism=MODEL_NAMES[index],arrival_s=float(arrival),rise_tau_s=float(rise_tau),conditional_parent=source_name,
            frozen_noise=old['frozen_noise'].item(),noise_gain=float(old['model_noise_gain'][selected_parent]),noise_sd_pa=p.noise_sd_pa,
            baseline_closure_pass=bool(np.all(error[:2]<=closure.rate_band(target_rates[:2]))),postmean_closure_pass=bool(np.all(error[2:]<=closure.rate_band(target_rates[2:]))),
            rate_closure_pass=bool(np.all(error<=closure.rate_band(target_rates))),fano_valid=bool(all(np.isfinite(s['fano']).all() for s in stats)),training_fano_distance=w1,
            training_window_rmse=float(np.sqrt(current['key'][2])),postmean_violation=float(current['key'][0]),mean_relative_rate_error=float(np.mean(error/np.maximum(target_rates,1.))))
        for j,label in enumerate(recruitment.PARAMETER_NAMES):row[f'current_{label}_pa']=float(parameters[j])
        for j,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):row[f'target_{label}_hz']=float(target_rates[j]);row[f'fit_{label}_hz']=float(current['mean_rates'][j])
        training=training_statistics(old['real_train_counts'],current['counts'],area,old['real_train_weights'])
        row['training_psth_rmse_hz']=training['psth_rmse_hz'];row['training_peak_timing_mae_ms']=training['peak_timing_mae_ms']
        rows.append(row);fits.append(dict(parameters=parameters,current=current,history=history,training=training,fano=np.array([s['fano'] for s in stats]),covariance=np.array([s['covariance'] for s in stats])))
    guard_reference=float(old['guard_reference_fano_w1']);allowance=max(.2,.25*guard_reference)
    for row in rows:
        row['fano_guard_pass']=row['training_fano_distance']<=guard_reference+allowance;row['eligible']=row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass']
    selected,failed,legacy_selected,legacy_failed=choose_models(rows);winner=rows[selected]
    candidates=[dict(row,selected=index==selected,legacy_selected=index==legacy_selected,no_eligible_candidate=failed,legacy_no_eligible_candidate=legacy_failed) for index,row in enumerate(rows)]
    actual_isi=fit.real_isi(data,test);actual_shape=latency.shape_moments(data['binned_counts'][test],area,data['weights'][test]);actual_moments=np.r_[fit.area_rates(data['binned_counts'][test],area,data['weights'][test])[:2],actual_shape]
    all_results=[];all_fine=[];all_curves=[];all_fano=[];all_cov=[];outer=[]
    for index,rise_tau in enumerate(RISE_TAU_S):
        results=[];fine=[];curves=[];fanos=[];cov=[]
        for graph,(network,seed) in enumerate(zip(outer_networks,old['test_seeds'])):
            result=simulate(recruitment.current_network(network,fits[index]['parameters']),p,latency.pulses_for_arrival(arrival),192,int(seed),mechanism,rise_tau)
            counts=fit.simulated_counts(result,p,len(area));results.append(result);fine.append(fit.simulated_counts(result,p,len(area),.005))
            metric,_,sim_stats,real_curve,sim_curve=fit.evaluation(data['binned_counts'][test],counts,area,data['condition'][test],data['group'][test],data['weights'][test],old['sim_conditions'],old['sim_groups'],old['sim_weights'],actual_isi,fit.simulated_isi(result,area))
            shape=latency.shape_moments(counts,area);moments=np.r_[fit.area_rates(counts,area)[:2],shape]
            metric['heldout_window_rmse']=float(np.sqrt(np.mean(((moments-actual_moments)/np.maximum(target_moments,5.))**2)))
            metric['heldout_postwindow_rmse']=float(np.sqrt(np.mean(((shape-actual_shape)/np.maximum(target_shape,5.))**2)))
            metric['heldout_legacy_postwindow_rmse']=float(np.sqrt(np.mean(((shape[2:]-actual_shape[2:])/np.maximum(target_shape[2:],5.))**2)))
            metric['heldout_onset_rmse']=float(np.sqrt(np.mean(((shape[:2]-actual_shape[:2])/np.maximum(target_shape[:2],5.))**2)))
            real_contrast=(actual_shape[2:4]-actual_shape[6:8])/np.maximum(target_rates[2:],5.);sim_contrast=(shape[2:4]-shape[6:8])/np.maximum(target_rates[2:],5.)
            metric['heldout_early_late_contrast_rmse']=float(np.sqrt(np.mean((sim_contrast-real_contrast)**2)))
            context=dict(pair=pair,fold=fold,family='local_only',mechanism=MODEL_NAMES[index],arrival_s=float(arrival),rise_tau_s=float(rise_tau),conditional_parent=source_name,graph_index=graph,graph_seed=int(old['test_graph_seeds'][graph]),no_eligible_candidate=failed)
            outer.append(dict(context,model=MODEL_NAMES[index],**metric))
            if index==selected:outer.append(dict(context,model='selected',**metric))
            if index==legacy_selected:outer.append(dict(context,model='legacy_coarse',no_eligible_candidate=legacy_failed,**metric))
            curves.append(sim_curve);fanos.append(sim_stats['fano']);cov.append(sim_stats['covariance'])
        all_results.append(results);all_fine.append(fine);all_curves.append(curves);all_fano.append(fanos);all_cov.append(cov)
    # Exact common-prefix across candidates: all amplitude/driving differences
    # are off before the earliest35ms arrival. Current trace at35 is excluded.
    for graph in range(2):
        reference=all_results[0][graph]
        for index in range(1,3):
            result=all_results[index][graph]
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                np.testing.assert_array_equal(reference[key][reference['spike_time_s']<arrival-1e-12],result[key][result['spike_time_s']<arrival-1e-12])
            before=reference['trace_times_s']<arrival-1e-12
            for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','adaptation_trace_pa'):
                np.testing.assert_array_equal(reference[key][before],result[key][before])
    spike_arrays={};trace_arrays={}
    for index,results in enumerate(all_results):
        for graph,result in enumerate(results):
            keep=(result['spike_time_s']>=-.25)&(result['spike_time_s']<.5)
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                spike_arrays[f'mechanism{index}_graph{graph}_{key}']=result[key][keep];spike_arrays[f'mechanism{index}_graph{graph}_full_{key}']=result[key]
            for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace','adaptation_trace_pa','final_adaptation_pa','rise_trace','final_rise','final_q_exc','final_q_inh','final_recruitment'):
                trace_arrays[f'mechanism{index}_graph{graph}_{key}']=result[key]
    shared_keys=('real_counts5ms','real_conditions','real_groups','real_weights','sim_conditions','sim_groups','sim_weights','real_train_counts','real_train_conditions','real_train_groups','real_train_weights','sim_train_conditions','sim_train_groups','sim_train_weights','real_training_fano','real_test_fano','real_test_covariance','zero_inhibitory_afferent_fraction','train_graph_seeds','test_graph_seeds','training_seeds','test_seeds','train_inhibitory','test_inhibitory','train_weights_exc_ns','train_weights_inh_ns','test_weights_exc_ns','test_weights_inh_ns','train_rows','test_rows','readout_indices','psth_centers_s')
    arrays={key:old[key] for key in shared_keys}
    arrays.update(pair=pair,fold=fold,family='local_only',area=area,unit_labels=data['unit_labels'],mechanism_names=np.array(MODEL_NAMES),mechanism_json=json.dumps([asdict(mechanism)]*3),
        parameter_names=np.array(recruitment.PARAMETER_NAMES),parameter_bounds=recruitment.BOUNDS,all_mechanism_parameters=np.array([f['parameters'] for f in fits]),
        selected_mechanism=winner['mechanism'],selected_mechanism_index=selected,selected_arrival_s=arrival,arrival_s=np.repeat(arrival,3),rise_tau_s=RISE_TAU_S,selected_rise_tau_s=float(RISE_TAU_S[selected]),visual_duration_s=latency.VISUAL_DURATION_S,
        legacy_selected_mechanism=MODEL_NAMES[legacy_selected],legacy_selected_mechanism_index=legacy_selected,legacy_no_eligible_candidate=legacy_failed,legacy_sim_counts5ms=np.asarray(all_fine[legacy_selected]),
        pulses_json=np.array([json.dumps(latency.pulses_for_arrival(arrival))]*3),input_first_step=np.repeat(latency.verify_arrival(p,arrival,mechanism),3),
        no_eligible_candidate=failed,frozen_noise=old['frozen_noise'],conditional_parent_index=selected_parent,conditional_parent_name=source_name,conditional_parent_noise_gain=old['model_noise_gain'][selected_parent],conditional_parent_noise_sd_pa=p.noise_sd_pa,
        model_noise_gain=np.repeat(old['model_noise_gain'][selected_parent],3),model_noise_sd_pa=np.repeat(p.noise_sd_pa,3),model_parameters_json=np.array([json.dumps(asdict(p),sort_keys=True)]*3),
        parameters_json=json.dumps(asdict(p),sort_keys=True),baseline_parameters=baseline,baseline_train_counts=baseline_reference,visual_warmstarts=np.tile(warmstart,(3,1)),guard_reference_fano_w1=guard_reference,
        all_sim_counts5ms=np.asarray(all_fine),sim_counts5ms=np.asarray(all_fine[selected]),parent_counts5ms=np.asarray(all_fine[0]),historical_parent_counts5ms=old['all_sim_counts5ms'][selected_parent],
        all_mechanism_train_counts=np.array([f['current']['counts'] for f in fits]),all_mechanism_rates=np.array([f['current']['rates'] for f in fits]),
        all_mechanism_moments=np.array([np.concatenate([f['current']['rates'][:,:2],f['current']['moments']],axis=1) for f in fits]),
        all_mechanism_fano=np.array([f['fano'] for f in fits]),all_mechanism_covariance=np.array([f['covariance'] for f in fits]),
        target_training_moments=target_moments,target_training_windows=target_moments,target_training_shape=target_shape,target_training_rates=target_rates,moment_normalizer=np.maximum(target_moments,5.),shape_normalizer=np.maximum(target_shape,5.),legacy_target_training_moments=old['target_training_windows'],
        training_real_area_psth_hz=fits[0]['training']['real_area_psth_hz'],all_training_area_psth_hz=np.array([f['training']['sim_area_psth_hz'] for f in fits]),
        training_real_peak_times_ms=fits[0]['training']['real_peak_times_ms'],all_training_peak_times_ms=np.array([f['training']['peak_times_ms'] for f in fits]),
        all_training_peak_timing_errors_ms=np.array([f['training']['peak_timing_errors_ms'] for f in fits]),
        all_training_psth_rmse_hz=np.array([f['training']['psth_rmse_hz'] for f in fits]),all_training_peak_timing_mae_ms=np.array([f['training']['peak_timing_mae_ms'] for f in fits]),
        all_training_peak_heights_hz=np.array([f['training']['peak_heights_hz'] for f in fits]),training_real_peak_heights_hz=fits[0]['training']['real_peak_heights_hz'],
        all_sim_test_fano=np.array(all_fano),all_sim_test_covariance=np.array(all_cov),real_area_psth_hz=real_curve,all_sim_area_psth_hz=np.asarray(all_curves),sim_area_psth_hz=np.asarray(all_curves[selected]),historical_parent_area_psth_hz=old['all_sim_area_psth_hz'][selected_parent],
        score_start_s=-.25,bin_s=.005,train_bin_s=.01,parent_latency_fit_sha256=fit.sha(path),original_closure_fit_sha256=fit.sha(original_path),mat_sources_json=json.dumps(data['sources'],sort_keys=True),**spike_arrays,**trace_arrays)
    for key in ('points','moments','rates','roles','jacobians','mean_jacobians','singular_values','jacobian_ranks','accepted','damping','qp_success','qp_status','qp_iterations','qp_messages','linear_constraint_low','linear_constraint_high','proposed_linear_means','point_keys','final_point_index','final_key','final_active_bounds'):
        arrays[f'visual_{key}']=np.array([f['history'][key] for f in fits])
    profiles=[input_profiles(p,latency.pulses_for_arrival(arrival),mechanism,float(tau)) for tau in RISE_TAU_S]
    arrays['input_times_s']=profiles[0]['times']
    for key in ('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive'):
        arrays[f'all_input_{key}']=np.array([profile[key] for profile in profiles])
    arrays['input_integral_names']=np.array(['command','rise','exc_drive','inh_drive'])
    arrays['all_input_integrals_s']=np.array([[np.sum(profile[key][:-1])*p.dt_s for key in ('stimulus','rise','exc_drive','inh_drive')] for profile in profiles])
    arrays['all_input_rise_mid']=np.array([profile['rise_mid'] for profile in profiles])
    np.savez_compressed(output,**arrays)
    choice=dict(pair=pair,fold=fold,family='local_only',selected_mechanism=winner['mechanism'],selected_arrival_s=arrival,selected_rise_tau_s=float(RISE_TAU_S[selected]),legacy_selected_mechanism=MODEL_NAMES[legacy_selected],legacy_no_eligible_candidate=legacy_failed,conditional_parent=source_name,frozen_noise=winner['frozen_noise'],noise_gain=winner['noise_gain'],noise_sd_pa=p.noise_sd_pa,no_eligible_candidate=failed,
        **{key:winner[key] for key in ('baseline_closure_pass','postmean_closure_pass','rate_closure_pass','fano_guard_pass','fano_valid','training_window_rmse','training_psth_rmse_hz','training_peak_timing_mae_ms','peak_timing_guard_pass','postmean_violation','mean_relative_rate_error')})
    result=dict(candidates=candidates,outer=outer,choice=choice,sources=data['sources'])
    journal.write_text(json.dumps(dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(path),output_sha256=fit.sha(output),result=result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(choice),flush=True);return result




def checks():
    assert MODEL_NAMES==('step','rise5','rise10')
    p=lif.Parameters(dt_s=.0002,start_s=-1.25,end_s=.5)
    for value in (.035,.040,.045):latency.verify_arrival(p,value,combined.MECHANISMS[3])
    np.testing.assert_allclose(rise_step(0.,1.,.005,.005),1.-np.exp(-1.))
    curve=np.zeros((75,2));curve[29]=10.;curve[30]=10.+5e-11
    np.testing.assert_array_equal(peak_times_ms(curve),[45.,45.])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();checks();numerics=profile_numerics()
    paths=[Path(__file__),Path(latency.__file__),Path(noise.__file__),Path(combined.__file__),Path(closure.__file__),Path(recruitment.__file__),Path(lif.__file__),Path(fit.__file__),PROTOCOL,latency.OUT/'manifest.json',closure.OUT/'manifest.json']
    paths += [directory/f'{"_".join(names)}_fold{fold}_local_only_fit.npz' for directory in (latency.OUT,closure.OUT) for names in fit.coarse.PAIRS for fold in range(4)]
    paths += [latency.OUT/f'{"_".join(names)}_fold{fold}_local_only_journal.json' for names in fit.coarse.PAIRS for fold in range(4)]
    hashes={str(path):fit.sha(path) for path in paths};ancestor=json.loads((latency.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(latency.__file__):raise AssertionError('Latency source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Ancestor dependency changed')
    for filename,digest in ancestor['output_fit_sha256'].items():
        if hashes[str(latency.OUT/filename)]!=digest:raise AssertionError('Latency artifact changed')
    original=json.loads((closure.OUT/'manifest.json').read_text())
    for filename,digest in original['output_fit_sha256'].items():
        if hashes[str(closure.OUT/filename)]!=digest:raise AssertionError('Closure artifact changed')
    args.output_dir.mkdir(parents=True,exist_ok=True);provenance=dict(script_sha256=fit.sha(__file__),input_sha256=hashes)
    provenance_path=args.output_dir/'execution_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text())!=provenance:raise AssertionError('Existing execution provenance differs')
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    (args.output_dir/'profile_numerics.json').write_text(json.dumps(numerics,indent=2,allow_nan=False)+'\n')
    jobs=[(pair,fold,args.output_dir) for pair in range(4) for fold in range(4)];started=time.perf_counter()
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,6)) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[r for result in results for r in result['candidates']];outer=[r for result in results for r in result['outer']];choices=[r['choice'] for r in results]
    fit.write(args.output_dir/'training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    excluded={'pair','fold','family','mechanism','model','conditional_parent','graph_index','graph_seed','no_eligible_candidate'};keys=[key for key in outer[0] if key not in excluded];summary=[]
    for pair in [*('/'.join(names) for names in fit.coarse.PAIRS),'all']:
        for model in [*MODEL_NAMES,'selected','legacy_coarse']:
            rows=[r for r in outer if (pair=='all' or r['pair']==pair) and r['model']==model]
            summary.append(dict(pair=pair,model=model,no_eligible_fit_fraction=float(np.mean([r['no_eligible_candidate'] for r in rows])),**{key:float(np.mean([r[key] for r in rows])) for key in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for path in paths:
        if hashes[str(path)]!=fit.sha(path):raise AssertionError('Frozen source/protocol/ancestor changed')
    outputs={path.name:fit.sha(path) for path in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=outputs,mat_sha256={key:value for result in results for key,value in result['sources'].items()},
        profile_numerics_sha256=fit.sha(args.output_dir/'profile_numerics.json'),model_names=MODEL_NAMES,rise_tau_s=RISE_TAU_S.tolist(),
        physical='FrozenLIF/OU/graphs/types/delays/refractory/generatedw;eachpriorTRAINlatencywinnernoise/mechanism/arrival/ownbaselinefixed. NEWupstreamr withtau0/5/10ms;exactr,midpointfrozenr forqE/qI/h exactsubstep,START r*qE/h forLIF. NoOFFSgating,statesnotpulsereset. Noobservedspikes/PSTHinput/outputfilter/retiming. tau0directfrozencombinedengine.',
        numerical='PrelaunchdatafreecontinuousODEoracle single/doublepulse(dt.2/.1/.05ms)state/driveerror<.01anddecreasing;profileapproxsecondorder,notexactjointLIFsystem. ProfileintegralsS/r/rqE/h savedwithoutchargecompensation. Allouterfullburnin events/r/q/h/w/finalstates saved.',
        baseline='ExactownpriorTRAINbaselinecurrent/576trialpre0counts reusedALL21pointseacharm; nofitrebaseline. Allthreeouterstrictprearrival events/states identical.',
        calibration='AllthreeSAMEoriginalclosureTRAINrecruit4visualwarmstart,21full576×2graphpoints(initial+4x4FD20pA+proposal),pairedseeds/baseline/bounds/trust/8coarsewindowtargets unchanged. OriginalclosureQP8×4/halfpostmeanband/SLSQP/actuallex/dampingrules. FinePSTHdoesnotenterphysicaldriveorcalibrationproposal.',
        primary_selection='Original4TRAINrateclosure/finiteFano/frozenparentrectW1guard PLUS TRAINwide30-100ms10mspeaktimingMAE≤NEWstepMAE+1e-10ms. Peaksineachgraph/areauseearliestbinwithin1e-10Hz ofmax; nointerpolation. EligibleminimumFULL0-500TRAINareaPSTHRMSE(eachgraphthenmean),tiestep/rise5/rise10. Noneeligibleoriginalclosurelexpostviolation→fourrateerror→coarse8RMSEflagfallback.',
        legacy_selection='SECONDARYcounterfactualOLDbase(rate/Fano)-onlyeligibilityandmincoarse8RMSE, IGNOREnewpeaktimingguard. Savedlegacyindex/legacy_sim_counts5ms/legacyfailed andlegacy_coarseCSVrows;neverselectedbyouterresult.',
        evaluation='All3fixedarms192trials×2outergraphs×16cases=96physicalrealizations. Primaryandlegacyreferencesnotextradraws;CSV160rows. Same30kHzrealclock/weights/groups/conditions/N/readout asparent. FineTRAINPSTHisnowmodelselectiontarget;outerfinecurve/cov/ISI/historyremainoutcomesonpreviouslyexploredfolds.',
        caveats='Hypothesisafterexploredouterpeakmismatch; notindependentconfirmation. DeterministicinputriseandnewTRAINselectorbothchanged;fixedarmsandlegacycounterfactualseparateeffects. Similarfitsnotmeasuredreceptortau/inputlatency/connectivityidentification.',
        elapsed_seconds=time.perf_counter()-started,rows=dict(candidates=len(candidates),outer=len(outer),choices=len(choices),fits=len(outputs)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',fits=len(outputs))),flush=True)


if __name__=='__main__':main()
