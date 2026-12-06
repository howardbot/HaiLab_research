"""Factorial known-condition input and autonomous shared-state conductance LIF.

All interareal outputs originate in unobserved model projection cells. No edge
asserts a monosynaptic connection between two recorded neurons. The zero-output
arm preserves the frozen regional observed circuit and its random stream.
"""
from dataclasses import asdict
import json

import numpy as np

import mechanistic_lif_regional as regional

lif=regional.lif
fit=regional.fit
combined=regional.combined
FAMILIES=('local','shared','direct_ff','direct_fb','direct_bidir',
          'relay_ff','relay_fb','relay_bidir')
POOL_NAMES=('projection_cip','projection_v3a','relay_ff','relay_fb','common')
POOL_SIZE=4
# Channel0 is the parent's observed local graph; channel1 is hidden local.
# FF/FB indirect legs have equal SUM of explicit delays to their direct arm.
CHANNEL_NAMES=('observed_local','latent_local','direct_ff','direct_fb',
               'ff_to_relay','ff_from_relay','fb_to_relay','fb_from_relay',
               'common_to_cip','common_to_v3a')
DELAYS_S=np.array([.002,.002,.006,.010,.003,.003,.005,.005,.006,.010])
STRENGTHS_NS=(.6,2.4)


def build_network(parent_network,p,seed=None,hidden_currents=None):
    """Append five four-cell pools, preserving every observed index and edge."""
    nobs=len(parent_network['area'])
    if np.any(~np.isin(parent_network['area'],[0,1])):
        raise ValueError('Parent must have two observed areas only')
    graph_seed=int(parent_network['graph_seed'] if seed is None else seed)
    rng=np.random.default_rng(graph_seed+81000001)
    hidden_area=np.repeat([0,1,2,3,4],POOL_SIZE)
    area=np.r_[parent_network['area'],hidden_area]
    inhibitory=np.r_[parent_network['inhibitory'],np.tile([False,False,False,True],5)]
    n=len(area);pools=[np.arange(nobs+k*POOL_SIZE,nobs+(k+1)*POOL_SIZE) for k in range(5)]
    exc=np.zeros((len(CHANNEL_NAMES),n,n));inh=np.zeros_like(exc)
    original_exc,original_inh=lif.active_weights(parent_network,'local_only')
    exc[0,:nobs,:nobs]=original_exc[0];inh[0,:nobs,:nobs]=original_inh[0]

    def add(channel,targets,sources,probability,exc_weight,inh_weight=0.):
        targets=np.asarray(targets,int);sources=np.asarray(sources,int)
        mask=rng.random((len(targets),len(sources)))<probability
        mask&=targets[:,None]!=sources[None,:]
        exc[channel][np.ix_(targets,sources)]=mask*(~inhibitory[sources])[None,:]*exc_weight
        inh[channel][np.ix_(targets,sources)]=mask*inhibitory[sources][None,:]*inh_weight

    # Each pool has its own synthetic E/I microcircuit. Recorded cells drive
    # only their own area's hidden projectors, which do not feed back locally.
    for pool in pools:add(1,pool,pool,p.local_probability,p.local_exc_ns,p.local_inh_ns)
    for a in (0,1):
        add(1,pools[a],np.flatnonzero(parent_network['area']==a),p.local_probability,p.local_exc_ns,p.local_inh_ns)
    # Masks and normalization are fixed once per graph, never selected by fit.
    # Divide long-range weights by three potential E sources: strength is a
    # population conductance budget, not a measured unit-pair synaptic weight.
    for channel,source,target in ((2,pools[1][:3],np.flatnonzero(parent_network['area']==0)),
                                  (3,pools[0][:3],np.flatnonzero(parent_network['area']==1)),
                                  (4,pools[1][:3],pools[2]),
                                  (5,pools[2][:3],np.flatnonzero(parent_network['area']==0)),
                                  (6,pools[0][:3],pools[3]),
                                  (7,pools[3][:3],np.flatnonzero(parent_network['area']==1)),
                                  (8,pools[4][:3],np.flatnonzero(parent_network['area']==0)),
                                  (9,pools[4][:3],np.flatnonzero(parent_network['area']==1))):
        add(channel,target,source,.65,1./3.)
    # Relay masks exist in every graph. In relay arms BOTH serial legs use the
    # same candidate budget; unused relay input legs use a fixed weak budget.
    currents=np.array(hidden_currents if hidden_currents is not None else
                      [p.baseline_current_pa,p.baseline_current_pa,
                       p.visual_current_pa,p.visual_current_pa,
                       p.visual_current_pa,p.visual_current_pa],float)
    if currents.shape!=(6,):raise ValueError('Six frozen hidden-drive currents required')
    labels=np.r_[parent_network['labels'],np.array([f'hidden_{name}_{j}' for name in POOL_NAMES for j in range(POOL_SIZE)])]
    return dict(area=area,inhibitory=inhibitory,n_observed=nobs,
                observed_area=parent_network['area'].copy(),readout_indices=np.arange(nobs),
                observed_counts=np.bincount(parent_network['area'],minlength=2),
                labels=labels,hidden_pool_indices=np.asarray(pools),hidden_currents=currents,
                graph_seed=graph_seed,weights_exc_ns=exc,weights_inh_ns=inh,
                channel_delays_s=DELAYS_S.copy(),channel_names=np.asarray(CHANNEL_NAMES))


def configure(network,currents6,family,strength_ns):
    if family not in FAMILIES:raise ValueError('Unknown topology')
    if not np.isfinite(strength_ns) or strength_ns<0:raise ValueError('Nonnegative coupling required')
    currents=np.asarray(currents6,float)
    if currents.shape!=(6,) or np.any(~np.isfinite(currents)):raise ValueError('Six finite observed currents required')
    changed=dict(network);exc=network['weights_exc_ns'].copy();inh=network['weights_inh_ns'].copy()
    active={0,1,4,6}
    if family=='shared':active|={8,9}
    if family in ('direct_ff','direct_bidir'):active.add(2)
    if family in ('direct_fb','direct_bidir'):active.add(3)
    if family in ('relay_ff','relay_bidir'):active.add(5)
    if family in ('relay_fb','relay_bidir'):active.add(7)
    for c in range(2,len(CHANNEL_NAMES)):
        if c not in active:exc[c]=0.;inh[c]=0.
        elif c in (4,6):
            enabled=(c==4 and family in ('relay_ff','relay_bidir')) or (c==6 and family in ('relay_fb','relay_bidir'))
            budget=strength_ns if enabled else STRENGTHS_NS[0]
            exc[c]*=budget;inh[c]*=budget
        else:exc[c]*=strength_ns;inh[c]*=strength_ns
    nobs=network['n_observed'];area=network['observed_area'];pools=network['hidden_pool_indices'];frozen=network['hidden_currents']
    base=np.zeros(len(network['area']));visual_e=base.copy();visual_i=base.copy()
    base[:nobs]=currents[:2][area];visual_e[:nobs]=currents[2:4][area];visual_i[:nobs]=currents[4:6][area]
    for a in (0,1):
        base[pools[a]]=frozen[a];visual_e[pools[a]]=frozen[2+a];visual_i[pools[a]]=frozen[4+a]
    # Relays have autonomous background input but no direct visual drive.
    base[pools[2]]=base[pools[3]]=float(np.mean(frozen[:2]))
    base[pools[4]]=float(np.mean(frozen[:2]));visual_e[pools[4]]=float(np.mean(frozen[2:4]));visual_i[pools[4]]=float(np.mean(frozen[4:6]))
    changed.update(active_weights_exc_ns=exc,active_weights_inh_ns=inh,baseline_current_pa=base,
                   visual_current_exc_pa=visual_e,visual_current_inh_pa=visual_i,
                   family=family,strength_ns=float(strength_ns),observed_currents=currents.copy())
    return changed


def _blocks(exc,inh,nobs):
    """Keep parent's observed matrix product shape/order; compact hidden blocks."""
    answer=[]
    for c in range(len(exc)):
        if c==0:
            answer.append((c,np.arange(nobs),np.arange(nobs),exc[c,:nobs,:nobs],inh[c,:nobs,:nobs]));continue
        mask=(exc[c]>0)|(inh[c]>0)
        if not mask.any():continue
        targets=np.flatnonzero(mask.any(1));sources=np.flatnonzero(mask.any(0))
        answer.append((c,targets,sources,exc[c][np.ix_(targets,sources)],inh[c][np.ix_(targets,sources)]))
    return answer


def simulate(network,p,pulses_by_area,n_trials=24,seed=None,
             mechanism=combined.MECHANISMS[3],tau_by_area=(0.,0.),
             condition_gain_by_trial_area=None,state_fraction=0.,state_cross_fraction=.5,state_tau_s=.2):
    """Generate all observed AND hidden events using membrane thresholds."""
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
        if k%p.record_every_n==0:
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
        if not(np.all(np.isfinite(voltage)) and np.all(np.isfinite(w))):raise FloatingPointError('Nonfinite hidden/observed state')
    trace_time.append(p.end_s);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
    trace_current.append(current[0].copy());trace_visual.append(visual[0].copy());trace_w.append(w[0].copy())
    state_global_history.append(state_global[0].copy());state_regional_history.append(state_regional[0].copy());noise_history.append(noise[0].copy());private_noise_history.append(raw_private_noise[0].copy())
    cat=lambda values,dtype:np.concatenate(values).astype(dtype) if values else np.array([],dtype=dtype)
    steps=cat(step_out,np.int32);take=np.r_[np.arange(0,nsteps,p.record_every_n),nsteps]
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
                delivered_conductance_ns=delivered,n_trials=np.asarray(n_trials),simulation_seed=np.asarray(actual_seed))


def observed_result(result,network):
    """Fixed readout only; latent events remain available in the full result."""
    nobs=network['n_observed'];take=result['spike_unit']<nobs;answer=dict(result)
    for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):answer[key]=result[key][take]
    for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa'):answer[key]=result[key][:,:nobs]
    for key in ('final_voltage_mv','final_g_exc_ns','final_g_inh_ns','final_adaptation_pa'):answer[key]=result[key][:,:nobs]
    return answer
