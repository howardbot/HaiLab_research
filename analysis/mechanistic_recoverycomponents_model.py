"""Latch reset-clamp and absolute refractory durations independently after each spike."""

import numpy as np

import mechanistic_marginalburst_model as marginal
from mechanistic_aftercurrentstategate_state import VisualStateAftercurrent
from mechanistic_resourcerecovery_model import RESOURCE_RETAINED, RESOURCE_TAU_S, ResourceAftercurrent
from mechanistic_inputrecovery_model import (
    INPUT_BACKGROUND_TAU_S, INPUT_FAST_TAU_S, INPUT_REFERENCE_MV, INPUT_THRESHOLD_PA, SynapticRecoveryGate,
)
from mechanistic_clockrefine_model import ARCHIVED_REFRACTORY_S, COARSE_DT_S, FINE_DT_S, CoupledInnovations
from mechanistic_recoveryvoltage_model import (
    RESET_CLAMP_S, RECOVERY_CONDUCTANCE_NS, RECOVERY_DECAY_S, RECOVERY_REVERSAL_MV,
    recovery_voltage_step,
)
from mechanistic_historyrecovery_model import (
    AVAILABILITY_RETAINED, AVAILABILITY_TAU_S, AVAILABILITY_THRESHOLD, VoltageRecoveryHistory,
)
from mechanistic_dualplateau_model import (
    ACTIVITY_TAU_S, AXIAL_NS, BAP_JUMP_NS, BAP_TAU_S, CHANNEL_NAMES, DRIVE_SCALE,
    DRIVE_THRESHOLD, FAST_TAU_S, NAP_MAX_NS, PLATEAU_ACTIVITY_FLOOR,
    PLATEAU_BASE_STRENGTH, PLATEAU_DECAY_S, PLATEAU_DRIVE_MIN, PLATEAU_DRIVE_SCALE,
    PLATEAU_MAX_NS, PLATEAU_READY_THRESHOLD, PLATEAU_RECOVERY_S, PLATEAU_RISE_S,
    POOL_SIZE, READINESS_TAU_S, READINESS_THRESHOLD, RECRUITMENT_MIN,
    RECRUITMENT_TAU_S, SLOW_TAU_S, _blocks, activation, combined, compensating_jump,
    dendrite_step, facilitation, feedback_records, feedback_units, lif,
    plateau_activation, regional,
)


from mechanistic_phasicinterneuron_model import (
    PHASIC_DRIVE_SCALE, PHASIC_DRIVE_THRESHOLD, PHASIC_IN_TAU_S, PHASIC_MAX_PA,
    PHASIC_MIN_PA, PHASIC_OUT_TAU_S, PHASIC_READY_TAU_S, PHASIC_READY_THRESHOLD,
)


def simulate(network,p,pulses_by_area,n_trials=24,seed=None,
             mechanism=combined.MECHANISMS[3],tau_by_area=(0.,0.),
             condition_gain_by_trial_area=None,state_fraction=0.,state_cross_fraction=.5,state_tau_s=.2,
             feedback_jump_pa=0., dendritic_mode='marginalburst', *, aftercurrent_peak_pa=None,
             recovery_scope='off', recovery_history=False, recovery_input=False, resource_aftercurrent=False,
             earlier_waveform=None, state_threshold=.50, refractory_steps_by_unit=None, refractory_window_threshold=.50,
             shorten_clamp=False, shorten_refractory=False):
    """Use the visual state at spike launch to select both clocks through recovery."""
    if recovery_scope not in ('off', 'e', 'ei'):
        raise ValueError('Recovery scope must be off, e (observed E) or ei (all observed)')
    if recovery_history and recovery_scope == 'off':
        raise ValueError('The history gate requires enabled recovery units')
    if recovery_input and (recovery_history or recovery_scope != 'e'):
        raise ValueError('The input gate is defined for the observed E recovery branch')
    if dendritic_mode != 'marginalburst':
        raise ValueError('The coupled clock comparison requires the marginalburst mechanism')
    if p.dt_s not in (COARSE_DT_S, FINE_DT_S):
        raise ValueError('The coupled clock supports 0.1 and 0.2 ms steps')
    subdivisions = round(COARSE_DT_S / p.dt_s)
    peak_pa = marginal.CURRENT_PEAK_PA if aftercurrent_peak_pa is None else float(aftercurrent_peak_pa)
    if not np.isfinite(peak_pa) or peak_pa < 0:
        raise ValueError('Aftercurrent amplitude must be finite and nonnegative')
    slow_jump = compensating_jump(feedback_jump_pa, COARSE_DT_S)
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
    inhibitory_targets = np.flatnonzero(is_inh[:nobs])
    recovery_units = {'off': np.empty(0, dtype=int), 'e': targets_with_feedback, 'ei': np.arange(nobs)}[recovery_scope]
    recovery_enabled = recovery_units.size != 0
    recovery_g = np.zeros((n_trials, len(recovery_units)))
    history = VoltageRecoveryHistory(recovery_g.shape, p.dt_s) if recovery_history else None
    input_gate = SynapticRecoveryGate(recovery_g.shape, p.dt_s) if recovery_input else None
    gate = history if recovery_history else input_gate
    syn_exc_mv = p.exc_reversal_mv - INPUT_REFERENCE_MV
    syn_inh_mv = p.inh_reversal_mv - INPUT_REFERENCE_MV
    recovery_decay = np.exp(-p.dt_s / RECOVERY_DECAY_S)
    reset_steps = int(np.ceil(RESET_CLAMP_S / p.dt_s - 1e-12))
    standard_ref_steps = int(np.ceil(p.refractory_s / p.dt_s - 1e-12))
    permissive_steps = standard_ref_steps - reset_steps
    ref_steps = np.asarray(refractory_steps_by_unit)
    if ref_steps.shape != (n,) or not np.issubdtype(ref_steps.dtype, np.integer):
        raise ValueError('The refractory clock requires one integer step count per network unit')
    without_permissive_reset = np.ones(n, dtype=bool)
    without_permissive_reset[recovery_units] = False
    if recovery_scope != 'e' or not recovery_input or recovery_history or permissive_steps <= 0:
        raise ValueError('The phenotype requires the inherited observed-E synaptic recovery gate')
    if (np.any(ref_steps[without_permissive_reset] != standard_ref_steps)
            or np.any(ref_steps <= permissive_steps) or np.any(ref_steps > standard_ref_steps)):
        raise ValueError('Only observed E cells may shorten their clock while retaining a positive reset clamp')
    reset_steps_by_unit = ref_steps.copy()
    reset_steps_by_unit[recovery_units] -= permissive_steps
    standard_reset_steps = np.full(n, standard_ref_steps, dtype=int)
    standard_reset_steps[recovery_units] = reset_steps
    if shorten_refractory and not shorten_clamp and np.any(standard_reset_steps > ref_steps):
        raise ValueError('The standard clamp would outlast the shortened refractory duration')
    if np.isnan(refractory_window_threshold):
        raise ValueError('The refractory window threshold cannot be NaN')
    clock_area = np.zeros(n, dtype=np.int64)
    clock_area[recovery_units] = network['area'][recovery_units]
    spike_hold_steps, spike_clamp_steps = [], []
    recovery_trace = []
    release_steps, release_trials, release_units, release_voltages = [], [], [], []
    release_enabled, release_availability = [], []
    release_input_active, release_input_drive, input_trace = [], [], []
    if earlier_waveform is None or not resource_aftercurrent:
        raise ValueError('The visual gate needs the earlier resource-dependent waveform')
    aftercurrent = VisualStateAftercurrent((n_trials, len(targets_with_feedback)), p.dt_s,
                                          targets_with_feedback, peak_pa, p.refractory_s,
                                          earlier_waveform, state_threshold)
    archived_pulse = marginal.IsolatedAftercurrent((0, 0), COARSE_DT_S, np.empty(0), peak_pa,
                                                    ARCHIVED_REFRACTORY_S)
    aftercurrent.outward_ratio = archived_pulse.outward_ratio
    launch_visual = profile['exc_drive'][:, network['area'][targets_with_feedback]]
    phasic_in = np.zeros((n_trials, len(inhibitory_targets)))
    phasic_out = np.zeros_like(phasic_in)
    phasic_ready = np.ones_like(phasic_in)
    phasic_in_decay = np.exp(-p.dt_s / PHASIC_IN_TAU_S)
    phasic_out_decay = np.exp(-p.dt_s / PHASIC_OUT_TAU_S)
    phasic_ready_decay = np.exp(-p.dt_s / PHASIC_READY_TAU_S)
    charge_ratio = np.expm1(-COARSE_DT_S / PHASIC_OUT_TAU_S) / np.expm1(-COARSE_DT_S / PHASIC_IN_TAU_S)
    i_in_trace, i_out_trace, i_ready_trace = [], [], []
    i_steps, i_trials, i_units, i_amplitudes = [], [], [], []
    # The two state matrices cover only the targeted synthetic cells.
    fast_state = np.zeros((n_trials, len(targets_with_feedback)))
    slow_state = np.zeros_like(fast_state)
    fast_decay = np.exp(-p.dt_s / FAST_TAU_S)
    slow_decay = np.exp(-p.dt_s / SLOW_TAU_S)
    fast_trace = []
    slow_trace = []
    dendrite = np.full_like(fast_state, p.initial_voltage_mv)
    bap = np.zeros_like(dendrite)
    availability = np.ones_like(dendrite)
    bap_decay = np.exp(-p.dt_s / BAP_TAU_S)
    dendrite_trace, availability_trace, bap_trace, axial_trace, nap_trace = [], [], [], [], []
    max_dendrite = dendrite.copy()
    recruitment = np.zeros_like(dendrite)
    readiness = np.ones_like(dendrite)
    activity_hz = np.zeros_like(dendrite)
    activity_decay = np.exp(-p.dt_s / ACTIVITY_TAU_S)
    activity_jump_hz = -np.expm1(-p.dt_s / ACTIVITY_TAU_S) / p.dt_s
    activity_trace, recruit_activity = [], []
    plateau_rise = np.zeros_like(dendrite)
    plateau_decay = np.zeros_like(dendrite)
    plateau_ready = np.ones_like(dendrite)
    plateau_rise_factor = np.exp(-p.dt_s / PLATEAU_RISE_S)
    plateau_decay_factor = np.exp(-p.dt_s / PLATEAU_DECAY_S)
    plateau_recovery_factor = np.exp(-p.dt_s / PLATEAU_RECOVERY_S)
    peak_time = np.log(PLATEAU_DECAY_S / PLATEAU_RISE_S) / (1 / PLATEAU_RISE_S - 1 / PLATEAU_DECAY_S)
    peak_shape = np.exp(-peak_time / PLATEAU_DECAY_S) - np.exp(-peak_time / PLATEAU_RISE_S)
    plateau_conductance_scale = PLATEAU_MAX_NS / peak_shape
    plateau_rise_trace, plateau_decay_trace, plateau_ready_trace, plateau_ns_trace = [], [], [], []
    plateau_step, plateau_trial, plateau_unit, plateau_strength = [], [], [], []
    recruitment_decay = np.exp(-p.dt_s / RECRUITMENT_TAU_S)
    readiness_decay = np.exp(-p.dt_s / READINESS_TAU_S)
    recruitment_trace, readiness_trace = [], []
    recruit_trial, recruit_unit, recruit_step, recruit_strength = [], [], [], []
    ref_until = np.full((n_trials, n), -1, dtype=int)
    clamp_until = np.full_like(ref_until, -1)
    actual_seed=int(p.seed if seed is None else seed);rng=np.random.default_rng(actual_seed);hidden_rng=np.random.default_rng(actual_seed+82000001)
    private=rng.normal(size=(n_trials,nobs));common=rng.normal(size=(n_trials,1));hidden=hidden_rng.normal(size=(n_trials,nh))
    rho=np.exp(-p.dt_s/p.noise_tau_s);innovation=np.sqrt(1-rho*rho)
    state_rng=np.random.default_rng(actual_seed+84000001)
    state_global=state_rng.normal(size=(n_trials,1));state_regional=state_rng.normal(size=(n_trials,3))
    state_rho=np.exp(-p.dt_s/state_tau_s);state_innovation=np.sqrt(1-state_rho*state_rho)
    noise_draws = CoupledInnovations((rng, rng, hidden_rng, state_rng, state_rng),
        (private.shape, common.shape, hidden.shape, state_global.shape, state_regional.shape),
        (rho, rho, rho, state_rho, state_rho), subdivisions, actual_seed)
    noise_record_stride = max(p.record_every_n, subdivisions)
    if nsteps % subdivisions or noise_record_stride % subdivisions:
        raise ValueError('Simulation length and trace stride must align with the archived clock')
    state_global_history=[];state_regional_history=[];noise_history=[];private_noise_history=[]
    noise_end_steps, noise_end_private, noise_end_global, noise_end_regional = [], [], [], []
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
        white_private, white_common, white_hidden, white_global, white_regional = noise_draws.next(k)
        private=rho*private+innovation*white_private
        common=rho*common+innovation*white_common
        hidden=rho*hidden+innovation*white_hidden
        visual=np.where(is_inh,network['visual_current_inh_pa']*idrive[k,nsource],network['visual_current_exc_pa']*edrive[k,nsource])
        visual=visual[None,:]*unit_gain
        raw_private_noise=np.concatenate((private,hidden),axis=1)
        noise=raw_private_noise
        state_global=state_rho*state_global+state_innovation*white_global
        state_regional=state_rho*state_regional+state_innovation*white_regional
        # Archived coarse input index k was used over its step, but the OU
        # state itself corresponds to the END of that step. Record that clock.
        if k % noise_record_stride == subdivisions - 1 or k + 1 == nsteps:
            noise_end_steps.append(k + 1)
            noise_end_private.append(raw_private_noise[0].copy())
            noise_end_global.append(state_global[0].copy())
            noise_end_regional.append(state_regional[0].copy())
        if state_fraction>0:
            noise=(np.sqrt(1-state_fraction)*noise
                +np.sqrt(state_fraction*(1-state_cross_fraction))*state_regional[:,state_region]
                +np.sqrt(state_fraction*state_cross_fraction)*state_global)
        current=network['baseline_current_pa']+visual+p.noise_sd_pa*noise-w
        current[:, targets_with_feedback] += fast_state - slow_state
        axial = AXIAL_NS * (dendrite - voltage[:, targets_with_feedback])
        current[:, targets_with_feedback] += axial
        current[:, inhibitory_targets] += phasic_in - phasic_out
        if peak_pa:
            current[:, targets_with_feedback] += aftercurrent.current()
        nap = NAP_MAX_NS * activation(dendrite) * availability * recruitment
        plateau_ns = plateau_conductance_scale * (plateau_decay - plateau_rise) * plateau_activation(dendrite)
        if k%p.record_every_n==0:
            recovery_trace.append(recovery_g[0].copy())
            if input_gate is not None:
                input_trace.append(np.stack((input_gate.fast[0], input_gate.background[0])))
            aftercurrent.capture()
            dendrite_trace.append(dendrite[0].copy())
            availability_trace.append(availability[0].copy())
            bap_trace.append(bap[0].copy())
            axial_trace.append(axial[0].copy())
            nap_trace.append(nap[0].copy())
            recruitment_trace.append(recruitment[0].copy())
            readiness_trace.append(readiness[0].copy())
            activity_trace.append(activity_hz[0].copy())
            plateau_rise_trace.append(plateau_rise[0].copy())
            plateau_decay_trace.append(plateau_decay[0].copy())
            plateau_ready_trace.append(plateau_ready[0].copy())
            plateau_ns_trace.append(plateau_ns[0].copy())
            i_in_trace.append(phasic_in[0].copy())
            i_out_trace.append(phasic_out[0].copy())
            i_ready_trace.append(phasic_ready[0].copy())
            fast_trace.append(fast_state[0].copy())
            slow_trace.append(slow_state[0].copy())
            trace_time.append(times[k]);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
            trace_current.append(current[0].copy());trace_visual.append(visual[0].copy());trace_w.append(w[0].copy())
            state_global_history.append(state_global[0].copy());state_regional_history.append(state_regional[0].copy());noise_history.append(noise[0].copy());private_noise_history.append(raw_private_noise[0].copy())
        dendrite, availability = dendrite_step(
            dendrite, availability, bap, axial, nap + plateau_ns, p.rest_mv, p.dt_s
        )
        np.maximum(max_dendrite, dendrite, out=max_dendrite)
        candidate = lif.voltage_step(voltage, ge, gi, current, p)
        held = k < ref_until
        clamped = held.copy() if recovery_enabled else held
        if recovery_enabled:
            u = recovery_units
            if input_gate is not None:
                input_gate.advance(syn_exc_mv * ge[:, u] + syn_inh_mv * gi[:, u])
            candidate[:, u] = recovery_voltage_step(voltage[:, u], ge[:, u], gi[:, u], current[:, u], recovery_g, p)
            # Reset pins voltage. The synaptic gate can extend the clamp to absolute release.
            clamped[:, u] = k < clamp_until[:, u]
            if gate is not None:
                clamped[:, u] |= held[:, u] & ~gate.active
            released_trial, released_unit = np.nonzero(ref_until[:, u] == k + 1)
            if len(released_trial):
                release_steps.append(np.full(len(released_trial), k + 1, np.int32))
                release_trials.append(released_trial)
                release_units.append(u[released_unit])
                release_voltages.append(np.where(clamped[released_trial, u[released_unit]], p.reset_mv,
                                                 candidate[released_trial, u[released_unit]]))
                if history is not None:
                    release_enabled.append(history.active[released_trial, released_unit])
                    release_availability.append(history.at_spike[released_trial, released_unit])
                if input_gate is not None:
                    release_input_active.append(input_gate.active[released_trial, released_unit])
                    release_input_drive.append(input_gate.at_spike[released_trial, released_unit])
        candidate[clamped] = p.reset_mv
        fired=(candidate>=p.threshold_mv)&~held
        drive_i = private[:, inhibitory_targets]
        i_trigger = (fired[:, inhibitory_targets] & (drive_i >= PHASIC_DRIVE_THRESHOLD)
                     & (phasic_ready >= PHASIC_READY_THRESHOLD))
        phasic_in *= phasic_in_decay
        phasic_out *= phasic_out_decay
        phasic_ready = 1. - (1. - phasic_ready) * phasic_ready_decay
        if i_trigger.any():
            drive_above = drive_i[i_trigger] - PHASIC_DRIVE_THRESHOLD
            jump = PHASIC_MIN_PA + (PHASIC_MAX_PA - PHASIC_MIN_PA) * -np.expm1(-drive_above / PHASIC_DRIVE_SCALE)
            phasic_in[i_trigger] += jump
            phasic_out[i_trigger] += jump * charge_ratio
            phasic_ready[i_trigger] = 0.
            trial_i, unit_i = np.nonzero(i_trigger)
            i_steps.append(np.full(len(trial_i), k + 1, dtype=np.int32))
            i_trials.append(trial_i.astype(np.int32))
            i_units.append(inhibitory_targets[unit_i].astype(np.int16))
            i_amplitudes.append(jump)
        if fired.any():
            tr, un = np.nonzero(fired)
            tr_out.append(tr.astype(np.int32))
            un_out.append(un.astype(np.int16))
            step_out.append(np.full(len(tr), k + 1, np.int32))
            pre_reset.append(candidate[fired].copy())
            visual_at_launch = profile['exc_drive'][k, clock_area[un]]
            engaged = visual_at_launch >= refractory_window_threshold
            hold_steps = np.where(engaged & shorten_refractory, ref_steps[un], standard_ref_steps)
            clamp_steps = np.where(engaged & shorten_clamp, reset_steps_by_unit[un], standard_reset_steps[un])
            spike_hold_steps.append(hold_steps.astype(np.int8))
            spike_clamp_steps.append(clamp_steps.astype(np.int8))
            ref_until[tr, un] = k + 1 + hold_steps
            clamp_until[tr, un] = k + 1 + clamp_steps
        recovery_g *= recovery_decay
        scoped_spikes = fired[:, recovery_units]
        if history is not None and scoped_spikes.any():
            scoped_spikes = history.update(scoped_spikes, k + 1)
        if input_gate is not None and scoped_spikes.any():
            scoped_spikes = input_gate.update(scoped_spikes)
        recovery_g[scoped_spikes] += RECOVERY_CONDUCTANCE_NS
        candidate[fired] = p.reset_mv
        voltage = candidate
        emitted[(k+1)%ring_size]=fired;ge*=ge_decay;gi*=gi_decay
        w=combined.adaptation_step(w,fired,p.dt_s,mechanism.adaptation_tau_s,mechanism.adaptation_jump_pa)
        # END spikes affect the next START step. Refractory cells retain both states.
        feedback_spikes = fired[:, targets_with_feedback]
        # An actual own spike and a preceding private-drive excursion must coincide.
        drive_at_spike = private[:, targets_with_feedback]
        aftercurrent.advance(feedback_spikes, drive_at_spike, k + 1, launch_visual[k])
        recruited = feedback_spikes & (drive_at_spike >= DRIVE_THRESHOLD)
        recruited &= readiness >= READINESS_THRESHOLD
        plateau_recruited = (feedback_spikes & (drive_at_spike >= PLATEAU_DRIVE_MIN)
                             & (drive_at_spike < DRIVE_THRESHOLD)
                             & (plateau_ready >= PLATEAU_READY_THRESHOLD))
        plateau_activity = activity_hz[plateau_recruited]
        plateau_drive = drive_at_spike[plateau_recruited] - PLATEAU_DRIVE_MIN
        amplitude = (PLATEAU_BASE_STRENGTH + (1. - PLATEAU_BASE_STRENGTH)
                     * -np.expm1(-plateau_drive / PLATEAU_DRIVE_SCALE))
        amplitude *= PLATEAU_ACTIVITY_FLOOR + (1. - PLATEAU_ACTIVITY_FLOOR) * facilitation(plateau_activity)
        plateau_rise *= plateau_rise_factor
        plateau_decay *= plateau_decay_factor
        plateau_rise[plateau_recruited] += amplitude
        plateau_decay[plateau_recruited] += amplitude
        plateau_ready = 1. - (1. - plateau_ready) * plateau_recovery_factor
        plateau_ready[plateau_recruited] = 0.
        if plateau_recruited.any():
            t, u = np.nonzero(plateau_recruited)
            plateau_step.append(np.full(len(t), k + 1, dtype=np.int32))
            plateau_trial.append(t.astype(np.int32))
            plateau_unit.append(targets_with_feedback[u].astype(np.int16))
            plateau_strength.append(amplitude)
        recruitment *= recruitment_decay
        readiness = 1. - (1. - readiness) * readiness_decay
        drive = private[:, targets_with_feedback][recruited] - DRIVE_THRESHOLD
        strength = RECRUITMENT_MIN + (1. - RECRUITMENT_MIN) * -np.expm1(-drive / DRIVE_SCALE)
        recent_activity = activity_hz[recruited]
        strength *= facilitation(recent_activity)
        recruitment[recruited] = strength
        activity_hz *= activity_decay
        activity_hz += activity_jump_hz * feedback_spikes
        readiness[recruited] = 0.
        if recruited.any():
            t, u = np.nonzero(recruited)
            recruit_trial.append(t.astype(np.int32))
            recruit_unit.append(targets_with_feedback[u].astype(np.int16))
            recruit_step.append(np.full(len(t), k + 1, dtype=np.int32))
            recruit_strength.append(strength)
            recruit_activity.append(recent_activity)
        bap *= bap_decay
        bap += BAP_JUMP_NS * feedback_spikes
        fast_state *= fast_decay
        slow_state *= slow_decay
        fast_state += feedback_jump_pa * feedback_spikes
        slow_state += slow_jump * feedback_spikes
        if not (np.isfinite(voltage).all() and np.isfinite(w).all() and np.isfinite(dendrite).all()
                and np.isfinite(availability).all() and np.isfinite(bap).all()
                and np.isfinite(recruitment).all() and np.isfinite(readiness).all()
                and np.isfinite(activity_hz).all()
                and np.isfinite(plateau_rise).all() and np.isfinite(plateau_decay).all()
                and np.isfinite(plateau_ready).all() and np.isfinite(phasic_ready).all()
                and np.isfinite(phasic_in).all() and np.isfinite(phasic_out).all()):
            raise FloatingPointError('Nonfinite soma, dendrite, or gating state')
    dendrite_trace.append(dendrite[0].copy())
    aftercurrent.capture()
    availability_trace.append(availability[0].copy())
    bap_trace.append(bap[0].copy())
    axial_trace.append((AXIAL_NS * (dendrite - voltage[:, targets_with_feedback]))[0].copy())
    nap_trace.append(NAP_MAX_NS * activation(dendrite[0]) * availability[0] * recruitment[0])
    recruitment_trace.append(recruitment[0].copy())
    readiness_trace.append(readiness[0].copy())
    activity_trace.append(activity_hz[0].copy())
    plateau_rise_trace.append(plateau_rise[0].copy())
    plateau_decay_trace.append(plateau_decay[0].copy())
    plateau_ready_trace.append(plateau_ready[0].copy())
    i_in_trace.append(phasic_in[0].copy())
    i_out_trace.append(phasic_out[0].copy())
    i_ready_trace.append(phasic_ready[0].copy())
    plateau_ns_trace.append(plateau_conductance_scale * (plateau_decay[0] - plateau_rise[0]) * plateau_activation(dendrite[0]))
    fast_trace.append(fast_state[0].copy())
    slow_trace.append(slow_state[0].copy())
    recovery_trace.append(recovery_g[0].copy())
    if input_gate is not None:
        input_trace.append(np.stack((input_gate.fast[0], input_gate.background[0])))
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
                delivered_conductance_ns=delivered,n_trials=np.asarray(n_trials),simulation_seed=np.asarray(actual_seed), **feedback,
                dendritic_mode=np.asarray(dendritic_mode), dendritic_target_units=targets_with_feedback,
                dendritic_voltage_trace_mv=np.asarray(dendrite_trace),
                dendritic_availability_trace=np.asarray(availability_trace),
                dendritic_bap_trace_ns=np.asarray(bap_trace),
                dendritic_axial_to_soma_trace_pa=np.asarray(axial_trace),
                dendritic_nap_trace_ns=np.asarray(nap_trace),
                dendritic_final_voltage_mv=dendrite, dendritic_final_availability=availability,
                dendritic_final_bap_ns=bap, dendritic_peak_voltage_mv=max_dendrite,
                dendritic_recruitment_trace=np.asarray(recruitment_trace),
                dendritic_readiness_trace=np.asarray(readiness_trace),
                dendritic_recruitment_final=recruitment, dendritic_readiness_final=readiness,
                dendritic_recruitment_step=cat(recruit_step, np.int32),
                dendritic_recruitment_trial=cat(recruit_trial, np.int32),
                dendritic_recruitment_unit=cat(recruit_unit, np.int16),
                dendritic_recruitment_strength=cat(recruit_strength, float),
                dendritic_activity_trace_hz=np.asarray(activity_trace),
                dendritic_activity_final_hz=activity_hz,
                dendritic_recruitment_activity_hz=cat(recruit_activity, float),
                dendritic_plateau_rise_trace=np.asarray(plateau_rise_trace),
                dendritic_plateau_decay_trace=np.asarray(plateau_decay_trace),
                dendritic_plateau_ready_trace=np.asarray(plateau_ready_trace),
                dendritic_plateau_conductance_trace_ns=np.asarray(plateau_ns_trace),
                dendritic_plateau_rise_final=plateau_rise, dendritic_plateau_decay_final=plateau_decay,
                dendritic_plateau_ready_final=plateau_ready,
                dendritic_plateau_step=cat(plateau_step, np.int32),
                dendritic_plateau_trial=cat(plateau_trial, np.int32),
                dendritic_plateau_unit=cat(plateau_unit, np.int16),
                dendritic_plateau_strength=cat(plateau_strength, float),
                phasicinterneuron_units=inhibitory_targets,
                phasicinterneuron_in_trace_pa=np.asarray(i_in_trace),
                phasicinterneuron_out_trace_pa=np.asarray(i_out_trace),
                phasicinterneuron_ready_trace=np.asarray(i_ready_trace),
                phasicinterneuron_in_final_pa=phasic_in, phasicinterneuron_out_final_pa=phasic_out,
                phasicinterneuron_ready_final=phasic_ready,
                phasicinterneuron_outward_jump_ratio=np.asarray(charge_ratio),
                phasicinterneuron_step=cat(i_steps, np.int32),
                phasicinterneuron_trial=cat(i_trials, np.int32),
                phasicinterneuron_unit=cat(i_units, np.int16),
                phasicinterneuron_amplitude_pa=cat(i_amplitudes, float), **aftercurrent.packed(cat),
                aftercurrent_state_exc_drive=profile['exc_drive'],
                clockrefine_noise_end_step=np.asarray(noise_end_steps, dtype=np.int32),
                clockrefine_noise_end_private=np.asarray(noise_end_private),
                clockrefine_noise_end_global=np.asarray(noise_end_global),
                clockrefine_noise_end_regional=np.asarray(noise_end_regional),
                recovery_voltage_scope=np.asarray(recovery_scope), recovery_voltage_units=recovery_units,
                recovery_voltage_reset_steps=np.asarray(reset_steps), recovery_voltage_decay_s=np.asarray(RECOVERY_DECAY_S),
                phenotype_refractory_steps_by_unit=ref_steps,
                phenotype_reset_steps_by_unit=reset_steps_by_unit,
                phenotype_permissive_recovery_steps=np.asarray(permissive_steps),
                phenotype_window_threshold=np.asarray(refractory_window_threshold),
                spike_refractory_steps=cat(spike_hold_steps, np.int8),
                spike_reset_clamp_steps=cat(spike_clamp_steps, np.int8),
                phenotype_shorten_clamp=np.asarray(shorten_clamp, dtype=bool),
                phenotype_shorten_refractory=np.asarray(shorten_refractory, dtype=bool),
                recovery_voltage_jump_ns=np.asarray(RECOVERY_CONDUCTANCE_NS),
                recovery_voltage_reversal_mv=np.asarray(RECOVERY_REVERSAL_MV),
                recovery_voltage_g_trace_ns=np.asarray(recovery_trace), recovery_voltage_g_final_ns=recovery_g,
                recovery_voltage_release_step=cat(release_steps,np.int32), recovery_voltage_release_trial=cat(release_trials,np.int32),
                recovery_voltage_release_unit=cat(release_units,np.int16), recovery_voltage_release_mv=cat(release_voltages,float),
                recovery_history_enabled=np.asarray(recovery_history), recovery_history_tau_s=np.asarray(AVAILABILITY_TAU_S),
                recovery_history_retained=np.asarray(AVAILABILITY_RETAINED),
                recovery_history_threshold=np.asarray(AVAILABILITY_THRESHOLD),
                recovery_history_release_active=cat(release_enabled, bool),
                recovery_history_release_availability=cat(release_availability, float),
                recovery_input_enabled=np.asarray(recovery_input), recovery_input_reference_mv=np.asarray(INPUT_REFERENCE_MV),
                recovery_input_fast_tau_s=np.asarray(INPUT_FAST_TAU_S),
                recovery_input_background_tau_s=np.asarray(INPUT_BACKGROUND_TAU_S),
                recovery_input_threshold_pa=np.asarray(INPUT_THRESHOLD_PA),
                recovery_input_release_active=cat(release_input_active, bool),
                recovery_input_release_drive_pa=cat(release_input_drive, float),
                recovery_input_trace_pa=np.asarray(input_trace),
                aftercurrent_resource_enabled=np.asarray(resource_aftercurrent),
                aftercurrent_resource_tau_s=np.asarray(RESOURCE_TAU_S),
                aftercurrent_resource_retained=np.asarray(RESOURCE_RETAINED))
