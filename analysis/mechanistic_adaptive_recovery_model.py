"""Let the preceding ISI control the slow inward pulse's peak and timing."""

from types import SimpleNamespace

import numpy as np

import mechanistic_slow_recovery_model as slow


BASE = slow.BASE
MODES = ('amplitude_only', 'history_timed')
latency, rescue = slow.latency, slow.rescue
PEAK_FLOOR_PA = 100.
PEAK_RANGE_PA = 200.
DOSE_HALF_S = .007
MIN_RISE_S = .0025
FAST_HISTORY_S = .005


def waveform_bank(dt, mode):
    """Return the finite waveform for every supported preceding ISI on the grid."""
    if mode not in MODES:
        raise ValueError(f'Unknown adaptive recovery scope: {mode}')
    width = round(slow.WIDTH_S / dt)
    preceding = np.arange(round(.020 / dt)) * dt
    peak = PEAK_FLOOR_PA + PEAK_RANGE_PA / (1. + (preceding / DOSE_HALF_S) ** 4)
    target_rise = MIN_RISE_S + .5 * np.maximum(preceding - FAST_HISTORY_S, 0.)
    rise = np.rint(target_rise / dt).astype(int) if mode == 'history_timed' else np.full(len(peak), width // 2)
    if (rise <= 0).any() or (rise >= width).any():
        raise ValueError('Each recovery pulse must have at least one rising and one falling step')
    time = np.arange(width)[None, :]
    pivot = rise[:, None]
    ascending = .5 - .5 * np.cos(np.pi * time / pivot)
    descending = .5 + .5 * np.cos(np.pi * (time - pivot) / (width - pivot))
    waveform = peak[:, None] * np.where(time <= pivot, ascending, descending)
    np.testing.assert_allclose(waveform.sum(axis=1), peak * width / 2., rtol=1e-12, atol=0.)
    return waveform


class AdaptiveRecovery(slow.SlowRecovery):
    """Change only the active slow current, inheriting its clock and spike termination."""

    def __init__(self, shape, dt, units, *args, adaptive_mode, **kwargs):
        super().__init__(shape, dt, units, *args, slow_mode='broad_slow', **kwargs)
        self.adaptive_wave = waveform_bank(dt, adaptive_mode)

    def advance(self, spikes, drive, step, visual):
        super().advance(spikes, drive, step, visual)
        age = step - self.slow_start
        active = (self.slow_start > 0) & (age < self.adaptive_wave.shape[1])
        self.slow_value[active] = self.adaptive_wave[self.slow_gap[active], age[active]]


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return slow.simulate(network, controls, *context, arm=arm)

    class ConfiguredAdaptive(AdaptiveRecovery):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, adaptive_mode=arm, **kwargs)

    rebind = rescue.serial.inward.rebind
    local_latency = SimpleNamespace(**vars(latency))
    local_latency.simulate = rebind(latency.simulate, 'LatencyRecovery', ConfiguredAdaptive)
    configured = rebind(rescue.simulate, 'latency', local_latency)
    return configured(network, controls, *context, arm=BASE)
