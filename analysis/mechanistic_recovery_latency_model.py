"""Change late inward pulse timing without removing the early outward conductance."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.optimize import brentq

import mechanistic_serial_outward_model as serial


BASE = 'serial_and_quiet_shunt'
MODES = ('history_early', 'frontload')
EARLY_DELAY_S = .009
SCOPE_S = (.001, .005)
FAST_RISE_S = .0005
tail, recovery = serial.tail, serial.tail.memory.recovery


def kernel_peak(rise, decay):
    t = np.log(decay / rise) / (1. / rise - 1. / decay)
    return np.exp(-t / decay) - np.exp(-t / rise)


@lru_cache(maxsize=4)
def frontload_decay(dt):
    """Match the peak and sampled charge of the truncated original pulse."""
    grid = np.arange(round(tail.WINDOW_S / dt)) * dt

    def mass(rise, decay):
        return np.sum(np.exp(-grid / decay) - np.exp(-grid / rise)) / kernel_peak(rise, decay)

    target = mass(recovery.RISE_S, recovery.DECAY_S)
    return float(brentq(lambda decay: mass(FAST_RISE_S, decay) - target, .003, .100, xtol=1e-15))


class LatencyRecovery(tail.TailRecovery):
    """Use the recent ISI to select pulse admission timing or waveform."""

    def __init__(self, shape, dt, units, *args, treatment, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        if treatment not in MODES:
            raise ValueError(f'Unknown recovery waveform treatment: {treatment}')
        self.latency_mode = treatment
        edges = np.asarray((*SCOPE_S, EARLY_DELAY_S))
        ticks = np.rint(edges / dt).astype(int)
        np.testing.assert_allclose(ticks * dt, edges, rtol=0., atol=1e-12)
        self.latency_min, self.latency_max, self.latency_early = ticks
        if self.latency_max >= self.latency_early or self.latency_min + self.latency_early < self.tail_window:
            raise ValueError('Successive active recovery pulses could overlap')
        if treatment == 'frontload':
            decay = frontload_decay(dt)
            self.latency_normal_decay = self.memory_decay_factor
            self.latency_normal_rise = self.memory_rise_factor
            self.latency_fast_decay = np.exp(-dt / decay)
            self.latency_fast_rise = np.exp(-dt / FAST_RISE_S)
            self.latency_scale = kernel_peak(recovery.RISE_S, recovery.DECAY_S) / kernel_peak(FAST_RISE_S, decay)
            self.memory_rise_factor = np.full(shape, self.latency_normal_rise)
            self.memory_decay_factor = np.full(shape, self.latency_normal_decay)
        self.retimed_deliveries = []

    def advance(self, spikes, drive, step, visual):
        arriving = (self.memory_due == step) & ~spikes
        scoped = (self.memory_gap >= self.latency_min) & (self.memory_gap < self.latency_max)
        modified = arriving & scoped
        if np.any(arriving & (self.tail_source_step > 0)):
            raise ValueError('An arriving pulse overlapped a previous recovery pulse')
        super().advance(spikes, drive, step, visual)
        if self.latency_mode == 'history_early':
            newly_latched = (self.memory_due == step + self.memory_wait) & spikes
            early = (self.memory_gap >= self.latency_min) & (self.memory_gap < self.latency_max)
            self.memory_due[newly_latched & early] = step + self.latency_early
        elif arriving.any():
            self.memory_rise_factor[arriving] = self.latency_normal_rise
            self.memory_decay_factor[arriving] = self.latency_normal_decay
            self.memory_rise_factor[modified] = self.latency_fast_rise
            self.memory_decay_factor[modified] = self.latency_fast_decay
            self.memory_rise[modified] *= self.latency_scale
            self.memory_decay[modified] *= self.latency_scale
        if modified.any():
            self.retimed_deliveries.append(self.memory_deliveries[-1][scoped[arriving]])

    def packed(self, cat):
        pulses = np.concatenate(self.retimed_deliveries) if self.retimed_deliveries else np.empty((0, 5))
        return dict(super().packed(cat), retimed_deliveries=pulses)


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return serial.simulate(network, controls, *context, arm=arm)

    class ConfiguredLatency(LatencyRecovery):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, treatment=arm, **kwargs)

    configured_tail = SimpleNamespace(**vars(tail))
    configured_tail.TailRecovery = ConfiguredLatency
    configured = serial.inward.rebind(serial.simulate, 'tail', configured_tail)
    return configured(network, controls, *context, arm=BASE)
