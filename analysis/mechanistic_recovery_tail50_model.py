"""Place part of the adaptive recovery current in a second, later lobe."""

from types import SimpleNamespace

import numpy as np

import mechanistic_adaptive_recovery_model as adaptive


BASE = 'amplitude_only'
MODES = ('split_tail', 'added_tail')
TAIL_WIDTH_S = .010
TAIL_FRACTION = .30


def tail_waveforms(dt):
    """Allocate the same fraction of the original finite charge to each tail."""
    width = round(TAIL_WIDTH_S / dt)
    if width < 2 or not np.isclose(width * dt, TAIL_WIDTH_S, rtol=0., atol=1e-12):
        raise ValueError('Tail width must lie on the simulation grid')
    envelope = np.sin(np.pi * np.arange(width) / width) ** 2
    charge = TAIL_FRACTION * adaptive.waveform_bank(dt, BASE).sum(axis=1)
    return charge[:, None] * (envelope / envelope.sum())


class Tail50Recovery(adaptive.AdaptiveRecovery):
    """Continue the same recovery episode until the next spike or the tail expires."""

    def __init__(self, shape, dt, units, *args, tail_mode, **kwargs):
        super().__init__(shape, dt, units, *args, adaptive_mode=BASE, **kwargs)
        if tail_mode not in MODES:
            raise ValueError(f'Unknown tail treatment: {tail_mode}')
        if tail_mode == 'split_tail':
            self.adaptive_wave *= 1. - TAIL_FRACTION
        self.tail50_wave = tail_waveforms(dt)
        self.tail50_offset = self.adaptive_wave.shape[1]
        self.tail_deliveries = []

    def advance(self, spikes, drive, step, visual):
        super().advance(spikes, drive, step, visual)
        age = step - self.slow_start - self.tail50_offset
        active = (self.slow_start > 0) & (age >= 0) & (age < self.tail50_wave.shape[1])
        self.slow_value[active] = self.tail50_wave[self.slow_gap[active], age[active]]
        opened = active & (age == 0)
        trial, unit = np.nonzero(opened)
        if len(trial):
            anchor = step - self.tail50_offset - self.slow_wait
            self.tail_deliveries.append(np.column_stack((np.full(len(trial), step), trial, self.units[unit],
                                                         np.full(len(trial), anchor), self.slow_gap[opened])))

    def packed(self, cat):
        events = np.concatenate(self.tail_deliveries).astype(np.int32) if self.tail_deliveries else np.empty((0, 5), np.int32)
        return dict(super().packed(cat), tail_deliveries=events)


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return adaptive.simulate(network, controls, *context, arm=arm)
    latency, rescue = adaptive.latency, adaptive.rescue

    class ConfiguredTail(Tail50Recovery):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, tail_mode=arm, **kwargs)

    rebind = rescue.serial.inward.rebind
    local_latency = SimpleNamespace(**vars(latency))
    local_latency.simulate = rebind(latency.simulate, 'LatencyRecovery', ConfiguredTail)
    configured = rebind(rescue.simulate, 'latency', local_latency)
    return configured(network, controls, *context, arm=adaptive.BASE)
