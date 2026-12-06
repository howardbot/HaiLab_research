"""Intrinsic biphasic feedback in the frozen conductance LIF architecture.

The active simulation mirrors the frozen factorial integration loop so that
previous outputs and sources remain reproducible. No random stream is added.
"""

import numpy as np

import mechanistic_lif_factorial as parent
from mechanistic_lif_factorial import CHANNEL_NAMES, POOL_SIZE, _blocks, combined, lif, regional


FAST_TAU_S = .008
SLOW_TAU_S = .080


def compensating_jump(fast_jump_pa, dt_s):
    """Return the slow jump with equal infinite START-sampled current area."""
    if not np.isfinite([fast_jump_pa, dt_s]).all() or fast_jump_pa < 0 or dt_s <= 0:
        raise ValueError('A finite nonnegative jump and positive time step are required')
    return fast_jump_pa * np.expm1(-dt_s / SLOW_TAU_S) / np.expm1(-dt_s / FAST_TAU_S)


def feedback_units(network):
    """Only synthetic excitatory units in the observed circuit receive current."""
    return np.flatnonzero(~np.asarray(network['inhibitory'])[:network['n_observed']])


def feedback_records(network, fast_jump, slow_jump, fast_trace, slow_trace, fast_final, slow_final):
    return dict(feedback_fast_trace_pa=fast_trace, feedback_slow_trace_pa=slow_trace,
                feedback_fast_final_pa=fast_final, feedback_slow_final_pa=slow_final,
                feedback_enabled_units=feedback_units(network), feedback_jump_pa=np.asarray(fast_jump),
                feedback_slow_jump_pa=np.asarray(slow_jump), feedback_fast_tau_s=np.asarray(FAST_TAU_S),
                feedback_slow_tau_s=np.asarray(SLOW_TAU_S))


def simulate(network,p,pulses_by_area,n_trials=24,seed=None,
             mechanism=combined.MECHANISMS[3],tau_by_area=(0.,0.),
             condition_gain_by_trial_area=None,state_fraction=0.,state_cross_fraction=.5,state_tau_s=.2,
             feedback_jump_pa=0.):
    """Add fixed biphasic feedback to eligible cells after their own spikes."""
    slow_jump = compensating_jump(feedback_jump_pa, p.dt_s)
    if feedback_jump_pa == 0.:
        result = parent.simulate(network, p, pulses_by_area, n_trials, seed,
                                 mechanism, tau_by_area, condition_gain_by_trial_area,
                                 state_fraction, state_cross_fraction, state_tau_s)
        zero_trace = np.zeros_like(result['voltage_trace_mv'], dtype=float)
        zero_final = np.zeros_like(result['final_voltage_mv'], dtype=float)
        return dict(result, **feedback_records(network, feedback_jump_pa, slow_jump,
                    zero_trace, zero_trace.copy(), zero_final, zero_final.copy()))
    lif.validate(p)
    if n_trials<1 or mechanism.adaptation_tau_s<=0 or mechanism.adaptation_jump_pa<0:raise ValueError('Invalid simulation settings')
    nobs=network['n_observed'];n=len(network['area']);nh=n-nobs
    if not np.isfinite([state_fraction,state_cross_fraction,state_tau_s]).all() or not 0<=state_fraction<=1 or not 0<=state_cross_fraction<=1 or state_tau_s<=0:raise ValueError('Invalid shared-state allocation')
    gain=np.ones((n_trials,2)) if condition_gain_by_trial_area is None else np.asarray(condition_gain_by_trial_area,float)
    if gain.shape!=(n_trials,2) or not np.isfinite(gain).all() or np.any(gain<.5-1e-12) or np.any(gain>1.5+1e-12):raise ValueError('Trial×2 bounded condition gains required')
    unit_gain=np.column_stack((gain[:,network['observed_area']],np.repeat(gain[:,0,None],4,axis=1),np.repeat(gain[:,1,None],4,axis=1),np.ones((n_trials,8)),np.repeat(gain.mean(1)[:,None],4,axis=1)))
    state_region=np.r_[network['observed_area'],np.repeat([0,1,0,1,2],POOL_SIZE)]
    exc=network['active_weights_exc_ns'];inh=network['active_weights_inh_ns'];is_inh=network['inhibitory']
    if exc.shape!=(len(CHANNEL_NAMES),n,n) or inh.shape!=exc.shape:raise ValueError('Invalid route dimensions')
    if np.any(exc<0) or np.any(inh<0) or np.any(exc[:,:,is_inh]) or np.any(inh[:,:,~is_inh]):raise ValueError('Dale constraint')
    cross=network['observed_area'][:,None]!=network['observed_area'][None,:]
    if np.any(exc[:,:nobs,:nobs][:,cross]) or np.any(inh[:,:nobs,:nobs][:,cross]):raise ValueError('Recorded-to-recorded cross edges forbidden')
    delays=np.rint(network['channel_delays_s']/p.dt_s).astype(int)
    if np.any(delays<1) or not np.allclose(delays*p.dt_s,network['channel_delays_s'],atol=1e-12,rtol=0):raise ValueError('Every delay must be positive on-grid')
    profile=regional.vector_profiles(p,pulses_by_area,mechanism,tau_by_area);times=profile['times'];nsteps=len(times)-1
    nsource=np.r_[network['observed_area'],np.repeat([0,1,-1,-1,2],POOL_SIZE)]
    edrive=np.column_stack([profile['exc_drive'],profile['exc_drive'].mean(1),np.zeros(len(times))])
    idrive=np.column_stack([profile['inh_drive'],profile['inh_drive'].mean(1),np.zeros(len(times))])
    # -1 indexes the zero-drive column for the two relay pools.
    ring_size=int(delays.max())+2;emitted=np.zeros((ring_size,n_trials,n),bool)
    voltage=np.full((n_trials,n),p.initial_voltage_mv);ge=np.zeros_like(voltage);gi=np.zeros_like(voltage);w=np.zeros_like(voltage)
    targets_with_feedback = feedback_units(network)
    # The two state matrices cover only the targeted synthetic cells.
    fast_state = np.zeros((n_trials, len(targets_with_feedback)))
    slow_state = np.zeros_like(fast_state)
    fast_decay = np.exp(-p.dt_s / FAST_TAU_S)
    slow_decay = np.exp(-p.dt_s / SLOW_TAU_S)
    fast_trace = []
    slow_trace = []
    ref_until=np.full((n_trials,n),-1,dtype=int);ref_steps=int(np.ceil(p.refractory_s/p.dt_s-1e-12))
    actual_seed=int(p.seed if seed is None else seed);rng=np.random.default_rng(actual_seed);hidden_rng=np.random.default_rng(actual_seed+82000001)
    private=rng.normal(size=(n_trials,nobs));common=rng.normal(size=(n_trials,1));hidden=hidden_rng.normal(size=(n_trials,nh))
    rho=np.exp(-p.dt_s/p.noise_tau_s);innovation=np.sqrt(1-rho*rho)
    state_rng=np.random.default_rng(actual_seed+84000001)
    state_global=state_rng.normal(size=(n_trials,1));state_regional=state_rng.normal(size=(n_trials,3))
    state_rho=np.exp(-p.dt_s/state_tau_s);state_innovation=np.sqrt(1-state_rho*state_rho)
    state_global_history=[];state_regional_history=[];noise_history=[];private_noise_history=[]
    ge_decay=np.exp(-p.dt_s/p.exc_tau_s);gi_decay=np.exp(-p.dt_s/p.inh_tau_s)
    blocks=_blocks(exc,inh,nobs);delivered=np.zeros((len(CHANNEL_NAMES),n))
    tr_out=[];un_out=[];step_out=[];pre_reset=[]
    trace_time=[];trace_v=[];trace_ge=[];trace_gi=[];trace_current=[];trace_visual=[];trace_w=[]
    for k in range(nsteps):
        for c,targets,sources,we,wi in blocks:
            arrivals=emitted[(k-delays[c])%ring_size]
            if c==0:
                # Exact same observed block operations as frozen regional engine.
                if np.any(we):ge[:,:nobs]+=arrivals[:,:nobs]@we.T
                if np.any(wi):gi[:,:nobs]+=arrivals[:,:nobs]@wi.T
            else:
                signal=arrivals[:,sources]
                if np.any(we):
                    incoming=signal@we.T;ge[:,targets]+=incoming;delivered[c,targets]+=incoming.sum(0)
                if np.any(wi):
                    incoming=signal@wi.T;gi[:,targets]+=incoming;delivered[c,targets]+=incoming.sum(0)
        private=rho*private+innovation*rng.normal(size=private.shape)
        common=rho*common+innovation*rng.normal(size=common.shape)
        hidden=rho*hidden+innovation*hidden_rng.normal(size=hidden.shape)
        visual=np.where(is_inh,network['visual_current_inh_pa']*idrive[k,nsource],network['visual_current_exc_pa']*edrive[k,nsource])
        visual=visual[None,:]*unit_gain
        raw_private_noise=np.concatenate((private,hidden),axis=1)
        noise=raw_private_noise
        state_global=state_rho*state_global+state_innovation*state_rng.normal(size=state_global.shape)
        state_regional=state_rho*state_regional+state_innovation*state_rng.normal(size=state_regional.shape)
        if state_fraction>0:
            noise=(np.sqrt(1-state_fraction)*noise
                +np.sqrt(state_fraction*(1-state_cross_fraction))*state_regional[:,state_region]
                +np.sqrt(state_fraction*state_cross_fraction)*state_global)
        current=network['baseline_current_pa']+visual+p.noise_sd_pa*noise-w
        current[:, targets_with_feedback] += fast_state - slow_state
        if k%p.record_every_n==0:
            fast_trace.append(fast_state[0].copy())
            slow_trace.append(slow_state[0].copy())
            trace_time.append(times[k]);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
            trace_current.append(current[0].copy());trace_visual.append(visual[0].copy());trace_w.append(w[0].copy())
            state_global_history.append(state_global[0].copy());state_regional_history.append(state_regional[0].copy());noise_history.append(noise[0].copy());private_noise_history.append(raw_private_noise[0].copy())
        candidate=lif.voltage_step(voltage,ge,gi,current,p);held=k<ref_until;candidate[held]=p.reset_mv
        fired=(candidate>=p.threshold_mv)&~held
        if fired.any():
            tr,un=np.nonzero(fired);tr_out.append(tr.astype(np.int32));un_out.append(un.astype(np.int16));step_out.append(np.full(len(tr),k+1,np.int32));pre_reset.append(candidate[fired].copy())
        candidate[fired]=p.reset_mv;ref_until[fired]=k+1+ref_steps;voltage=candidate
        emitted[(k+1)%ring_size]=fired;ge*=ge_decay;gi*=gi_decay
        w=combined.adaptation_step(w,fired,p.dt_s,mechanism.adaptation_tau_s,mechanism.adaptation_jump_pa)
        # END spikes affect the next START step. Refractory cells retain both states.
        feedback_spikes = fired[:, targets_with_feedback]
        fast_state *= fast_decay
        slow_state *= slow_decay
        fast_state += feedback_jump_pa * feedback_spikes
        slow_state += slow_jump * feedback_spikes
        if not(np.all(np.isfinite(voltage)) and np.all(np.isfinite(w))):raise FloatingPointError('Nonfinite hidden/observed state')
    fast_trace.append(fast_state[0].copy())
    slow_trace.append(slow_state[0].copy())
    trace_time.append(p.end_s);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
    trace_current.append(current[0].copy());trace_visual.append(visual[0].copy());trace_w.append(w[0].copy())
    state_global_history.append(state_global[0].copy());state_regional_history.append(state_regional[0].copy());noise_history.append(noise[0].copy());private_noise_history.append(raw_private_noise[0].copy())
    cat=lambda values,dtype:np.concatenate(values).astype(dtype) if values else np.array([],dtype=dtype)
    steps=cat(step_out,np.int32);take=np.r_[np.arange(0,nsteps,p.record_every_n),nsteps]
    def expand(active):
        active = np.asarray(active, dtype=float)
        all_units = np.zeros((*active.shape[:-1], n))
        all_units[..., targets_with_feedback] = active
        return all_units

    feedback = feedback_records(network, feedback_jump_pa, slow_jump,
                                expand(fast_trace), expand(slow_trace),
                                expand(fast_state), expand(slow_state))
    return dict(spike_time_s=p.start_s+steps*p.dt_s,spike_step=steps,spike_trial=cat(tr_out,np.int32),
                spike_unit=cat(un_out,np.int16),spike_pre_reset_mv=cat(pre_reset,float),
                trace_times_s=np.asarray(trace_time),voltage_trace_mv=np.asarray(trace_v,np.float32),
                g_exc_trace_ns=np.asarray(trace_ge,np.float32),g_inh_trace_ns=np.asarray(trace_gi,np.float32),
                current_trace_pa=np.asarray(trace_current,np.float32),visual_current_trace_pa=np.asarray(trace_visual,np.float32),
                adaptation_trace_pa=np.asarray(trace_w,np.float32),final_voltage_mv=voltage,final_g_exc_ns=ge,final_g_inh_ns=gi,final_adaptation_pa=w,
                rise_trace=profile['rise'][take].astype(np.float32),q_exc_trace=profile['q_exc'][take].astype(np.float32),
                q_inh_trace=profile['q_inh'][take].astype(np.float32),recruitment_trace=profile['recruitment'][take].astype(np.float32),
                exc_drive_trace=profile['exc_drive'][take].astype(np.float32),inh_drive_trace=profile['inh_drive'][take].astype(np.float32),
                state_global_trace=np.asarray(state_global_history),state_regional_trace=np.asarray(state_regional_history),noise_trace=np.asarray(noise_history),private_noise_trace=np.asarray(private_noise_history),
                final_state_global=state_global,final_state_regional=state_regional,final_observed_private=private,final_hidden_private=hidden,final_noise=noise,
                condition_gains=gain,state_fraction=np.asarray(state_fraction),state_cross_fraction=np.asarray(state_cross_fraction),state_tau_s=np.asarray(state_tau_s),
                delivered_conductance_ns=delivered,n_trials=np.asarray(n_trials),simulation_seed=np.asarray(actual_seed), **feedback)
