"""Phase-gain variant of the frozen 51036563 spiking integrator.

Keep the original engine byte-identical for historical fit replay.
"""
import numpy as np

from two_area_spiking import SCENARIOS, SCHEDULES, inverse_softplus, softplus, stimulus_envelope


def simulate(model, p, trial_gains, gain_index, scenario="both", schedule="reference",
             seed=None, response_envelope=None):
    """Binned stochastic point process: P(spike)=1-exp(-hazard*dt).

    Each integration step selects one trial-by-unit gain matrix. The integration
    and RNG order match the archived constant-gain implementation.
    """
    if scenario not in SCENARIOS or schedule not in SCHEDULES:
        raise ValueError("Unknown scenario or schedule")
    dt = p.dt_s
    if not (0 < dt <= p.refractory_s and 0 <= p.inhibitory_fraction <= 1):
        raise ValueError("Require 0 < dt <= refractory and a fraction in [0,1]")
    if min(p.local_delay_s, p.feedforward_delay_s, p.feedback_delay_s) < dt:
        raise ValueError("Every connection delay must be at least one time step")
    rng = np.random.default_rng(p.seed if seed is None else seed)
    start = p.start_s - p.burn_in_s
    times = start + np.arange(round((p.end_s - start) / dt)) * dt
    keep_start = round(p.burn_in_s / dt)
    ntrial, nunit = model["targets"].shape
    trial_gains = np.asarray(trial_gains, float)
    gain_index = np.asarray(gain_index)
    if (trial_gains.ndim != 3 or trial_gains.shape[1:] != (ntrial, nunit)
            or not np.all(np.isfinite(trial_gains)) or np.any(trial_gains <= 0)):
        raise ValueError("Trial gains must be positive finite state x trial x unit values")
    if (gain_index.shape != times.shape or gain_index.dtype.kind not in "iu"
            or np.any(gain_index < 0) or np.any(gain_index >= len(trial_gains))):
        raise ValueError("Gain index must select a valid state at every integration step")
    response_function = stimulus_envelope if response_envelope is None else response_envelope
    env = response_function(times, SCHEDULES[schedule], model["stimulus_latency_s"])
    if env.shape != (len(times), nunit) or not np.all(np.isfinite(env)):
        raise ValueError("Response envelope must be a finite time x unit array")
    # Approximate stationary rate-to-hazard compensation for refractory silence.
    hazard_base = model["base"] / (1 - model["base"] * p.refractory_s)
    hazard_target = model["targets"] / (1 - model["targets"] * p.refractory_s)
    eta0 = inverse_softplus(hazard_base, p.softplus_scale_hz)
    stimulus_gain = inverse_softplus(hazard_target, p.softplus_scale_hz) - eta0
    slow_shared, fast_shared, coupled = SCENARIOS[scenario]
    weights = model["weights"].copy()
    if not coupled:
        weights[1:] = 0.
    delays = np.rint(np.array([p.local_delay_s, p.feedforward_delay_s, p.feedback_delay_s]) / dt).astype(int)
    common_lag = int(round(p.shared_input_lag_s / dt))
    ring_size = max(int(delays.max()), common_lag) + 1
    ring = np.zeros((ring_size, ntrial, nunit), dtype=bool)
    common_ring = np.zeros((ring_size, ntrial))
    syn = np.zeros((3, ntrial, nunit))
    # Center filtered synaptic input at the empirical baseline; approximate only.
    center = np.einsum("kij,j->ki", weights, model["base"]) * p.synaptic_tau_s
    ref_until = np.full((ntrial, nunit), -1, dtype=int)
    independent = rng.normal(size=(ntrial, 2))
    common = rng.normal(size=ntrial)
    rho = np.exp(-dt / p.drive_tau_s)
    decay = np.exp(-dt / p.synaptic_tau_s)
    area = model["area"]
    unit_loading = np.linspace(.75, 1.25, nunit)[None, :]
    spike_times, spike_samples, spike_trials, spike_units = [], [], [], []
    hazard_sum = np.zeros((len(times) - keep_start, nunit))
    saturated = 0
    for t in range(len(times)):
        syn *= decay
        for k, delay in enumerate(delays):
            if np.any(weights[k]):
                syn[k] += ring[(t - delay) % ring_size] @ weights[k].T
        independent = rho * independent + np.sqrt(1 - rho * rho) * rng.normal(size=independent.shape)
        common = rho * common + np.sqrt(1 - rho * rho) * rng.normal(size=ntrial)
        common_ring[t % ring_size] = common
        eta = eta0 + env[t] * stimulus_gain + (syn - center[:, None, :]).sum(0)
        eta += p.area_private_drive_sd_hz * independent[:, area]
        if slow_shared:
            eta += model["slow"]
        if fast_shared:
            # Unequal arrival time of the same external input can generate a lag.
            common_pair = np.column_stack([common_ring[(t - common_lag) % ring_size], common])
            eta += p.common_drive_sd_hz * common_pair[:, area] * unit_loading
        hazard = softplus(eta, p.softplus_scale_hz)
        hazard *= trial_gains[gain_index[t]]
        saturated += np.count_nonzero(hazard > p.max_hazard_hz)
        hazard = np.minimum(hazard, p.max_hazard_hz)
        hazard[t <= ref_until] = 0.
        fired = rng.random((ntrial, nunit)) < -np.expm1(-hazard * dt)
        ref_until[fired] = t + max(1, int(np.ceil(p.refractory_s / dt))) - 1
        ring[t % ring_size] = fired
        if t >= keep_start:
            ti, ui = np.nonzero(fired)
            spike_trials.append(ti.astype(np.int32))
            spike_units.append(ui.astype(np.int16))
            spike_times.append(np.full(len(ti), p.start_s + (t - keep_start) * dt, dtype=np.float64))
            spike_samples.append(np.full(len(ti), t - keep_start, dtype=np.int32))
            hazard_sum[t - keep_start] = hazard.mean(0)
    return dict(trial=np.concatenate(spike_trials), unit=np.concatenate(spike_units),
                time_s=np.concatenate(spike_times), sample_index=np.concatenate(spike_samples),
                times_s=p.start_s + np.arange(len(times) - keep_start) * dt,
                mean_conditional_hazard_hz=hazard_sum,
                hazard_cap_fraction=saturated / (len(times) * ntrial * nunit))
