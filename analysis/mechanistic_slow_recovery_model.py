"""Recruit a slow inward pulse after a silent interval in the frozen network."""

from types import SimpleNamespace

import numpy as np

import mechanistic_doublet_rescue_model as rescue


latency = rescue.latency
BASE = 'extended_shunt'
MODES = ('pair_slow', 'broad_slow')
WAIT_S = .020
WIDTH_S = .020
PEAK_PA = 240.


class SlowRecovery(latency.LatencyRecovery):
    """Maintain a separate, non-overlapping recovery pulse for each E unit."""

    def __init__(self, shape, dt, units, *args, slow_mode, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        if slow_mode not in MODES:
            raise ValueError(f'Unknown slow recovery scope: {slow_mode}')
        max_gap = .002 if slow_mode == 'pair_slow' else .020
        times = np.array([WAIT_S, WIDTH_S, max_gap])
        self.slow_wait, width, self.slow_max_gap = np.rint(times / dt).astype(int)
        np.testing.assert_allclose(np.rint(times / dt) * dt, times, rtol=0., atol=1e-12)
        self.slow_wave = PEAK_PA * np.sin(np.pi * np.arange(width) / width) ** 2
        self.slow_due = np.zeros(shape, dtype=np.int32)
        self.slow_start = np.zeros(shape, dtype=np.int32)
        self.slow_gap = np.zeros(shape, dtype=np.int32)
        self.slow_value = np.zeros(shape)
        self.slow_scheduled = self.slow_canceled = self.slow_spike_stops = 0
        self.slow_deliveries = []

    def advance(self, spikes, drive, step, visual):
        previous = self.last_step[spikes]
        gaps = step - previous
        super().advance(spikes, drive, step, visual)
        self.slow_canceled += int(np.count_nonzero(self.slow_due[spikes]))
        self.slow_due[spikes] = 0
        old_start = self.slow_start[spikes]
        self.slow_spike_stops += int(np.count_nonzero((old_start > 0) & (step - old_start < len(self.slow_wave))))
        self.slow_start[spikes] = 0

        arriving = self.slow_due == step
        trial, unit = np.nonzero(arriving)
        if len(trial):
            self.slow_deliveries.append(np.column_stack((np.full(len(trial), step), trial, self.units[unit],
                                                         np.full(len(trial), step - self.slow_wait),
                                                         self.slow_gap[arriving])))
            self.slow_start[arriving] = step
            self.slow_due[arriving] = 0
        age = step - self.slow_start
        active = (self.slow_start > 0) & (age < len(self.slow_wave))
        self.slow_value.fill(0.)
        self.slow_value[active] = self.slow_wave[age[active]]

        eligible = (previous > 0) & (step >= self.memory_first_step) & (gaps >= self.one) & (gaps < self.slow_max_gap)
        if eligible.any():
            t, u = (axis[eligible] for axis in np.nonzero(spikes))
            self.slow_due[t, u] = step + self.slow_wait
            self.slow_gap[t, u] = gaps[eligible]
            self.slow_scheduled += len(t)

    def current(self):
        return super().current() + self.slow_value

    def accounting(self):
        delivered = sum(len(rows) for rows in self.slow_deliveries)
        pending = int(np.count_nonzero(self.slow_due))
        if self.slow_scheduled != delivered + self.slow_canceled + pending:
            raise ValueError('Inconsistent slow recovery pulse accounting')
        status = dict(scheduled=self.slow_scheduled, delivered=delivered, canceled=self.slow_canceled,
                      pending=pending, spike_stops=self.slow_spike_stops)
        return dict(super().accounting(), slow_recovery=status)

    def packed(self, cat):
        rows = np.concatenate(self.slow_deliveries).astype(np.int32) if self.slow_deliveries else np.empty((0, 5), np.int32)
        return dict(super().packed(cat), slow_deliveries=rows)


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return rescue.simulate(network, controls, *context, arm=arm)

    class ConfiguredSlow(SlowRecovery):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, slow_mode=arm, **kwargs)

    rebind = rescue.serial.inward.rebind
    local_latency = SimpleNamespace(**vars(latency))
    local_latency.simulate = rebind(latency.simulate, 'LatencyRecovery', ConfiguredSlow)
    configured = rebind(rescue.simulate, 'latency', local_latency)
    return configured(network, controls, *context, arm=BASE)
