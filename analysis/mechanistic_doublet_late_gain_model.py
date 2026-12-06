"""Compare equal added charge early or late after an emitted doublet."""

from types import SimpleNamespace

import numpy as np

import mechanistic_doublet_rescue_model as rescue


latency = rescue.latency
BASE = 'extended_shunt'
MODES = ('early_gain', 'late_lobe')
LATE_S = .012
LATE_WIDTH_S = .007
EXTRA_FRACTION = .5


def extra_waveform(dt, mode):
    """Return current per pA of additional nominal peak on the sampled grid."""
    recovery = latency.recovery
    rise, decay = recovery.RISE_S, recovery.DECAY_S
    ticks = np.arange(round(latency.tail.WINDOW_S / dt)) * dt
    original = (np.exp(-ticks / decay) - np.exp(-ticks / rise)) / latency.kernel_peak(rise, decay)
    if mode == 'early_gain':
        return original
    width = round(LATE_WIDTH_S / dt)
    lobe = np.sin(np.pi * np.arange(width) / width) ** 2
    return lobe * (original.sum() / lobe.sum())


class LateGain(latency.LatencyRecovery):
    """Recruit an extra current only for a delivered fast-pair pulse."""

    def __init__(self, shape, dt, units, *args, gain_mode, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        if gain_mode not in MODES:
            raise ValueError(f'Unknown late gain mode: {gain_mode}')
        edges = np.array([LATE_S, LATE_WIDTH_S])
        np.testing.assert_allclose(np.rint(edges / dt) * dt, edges, rtol=0., atol=1e-12)
        self.gain_wait = round((LATE_S if gain_mode == 'late_lobe' else latency.EARLY_DELAY_S) / dt)
        self.gain_wave = extra_waveform(dt, gain_mode)
        self.gain_due = np.zeros(shape, dtype=np.int32)
        self.gain_peak = np.zeros(shape)
        self.gain_start = np.zeros(shape, dtype=np.int32)
        self.gain_active_peak = np.zeros(shape)
        self.gain_value = np.zeros(shape)
        self.gain_scheduled = self.gain_canceled = 0
        self.gain_deliveries = []

    def advance(self, spikes, drive, step, visual):
        pairs = ((self.memory_due == step) & ~spikes & (self.memory_gap >= self.one)
                 & (self.memory_gap < self.two))
        super().advance(spikes, drive, step, visual)
        self.gain_canceled += int(np.count_nonzero(self.gain_due[spikes]))
        self.gain_due[spikes] = 0
        self.gain_due[pairs] = step - self.latency_early + self.gain_wait
        self.gain_peak[pairs] = EXTRA_FRACTION * self.memory_peak[pairs]
        self.gain_scheduled += int(pairs.sum())

        arriving = self.gain_due == step
        trial, unit = np.nonzero(arriving)
        if len(trial):
            self.gain_start[arriving] = step
            self.gain_active_peak[arriving] = self.gain_peak[arriving]
            self.gain_due[arriving] = 0
            self.gain_deliveries.append(np.column_stack((np.full(len(trial), step), trial, self.units[unit],
                                                         np.full(len(trial), step - self.gain_wait),
                                                         self.gain_peak[arriving])))
        age = step - self.gain_start
        active = (self.gain_start > 0) & (age < len(self.gain_wave))
        self.gain_value.fill(0.)
        self.gain_value[active] = self.gain_active_peak[active] * self.gain_wave[age[active]]

    def current(self):
        return super().current() + self.gain_value

    def accounting(self):
        delivered = sum(len(rows) for rows in self.gain_deliveries)
        pending = int(np.count_nonzero(self.gain_due))
        if self.gain_scheduled != delivered + self.gain_canceled + pending:
            raise ValueError('An extra-dose event was lost or counted twice')
        return dict(super().accounting(), gain=dict(scheduled=self.gain_scheduled, delivered=delivered,
                                                    canceled=self.gain_canceled, pending=pending))

    def packed(self, cat):
        rows = np.concatenate(self.gain_deliveries) if self.gain_deliveries else np.empty((0, 5))
        return dict(super().packed(cat), gain_deliveries=rows)


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return rescue.simulate(network, controls, *context, arm=arm)

    class ConfiguredGain(LateGain):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, gain_mode=arm, **kwargs)

    rebind = rescue.serial.inward.rebind
    local_latency = SimpleNamespace(**vars(latency))
    local_latency.simulate = rebind(latency.simulate, 'LatencyRecovery', ConfiguredGain)
    configured = rebind(rescue.simulate, 'latency', local_latency)
    return configured(network, controls, *context, arm=BASE)
