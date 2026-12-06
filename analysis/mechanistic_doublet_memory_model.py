"""Use own spike history to grade the late inward aftercurrent."""

import numpy as np

import mechanistic_doublet_recovery_model as recovery


MODES = ('pair_320', 'last_gap', 'spike_trace')
PEAK_PA = 320.
TRACE_TAU_S = .008
CUTOFF_S = .015
FLOOR = np.exp(-CUTOFF_S / TRACE_TAU_S)
SATURATION = np.exp(-.002 / TRACE_TAU_S)


class HistoryRecovery(recovery.parent.DoubletInwardGate):
    """Latch a dose at an emitted spike and deliver it after a silent delay."""

    def __init__(self, shape, dt, units, *args, arm, first_step, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        self.memory_arm = arm
        self.memory_first_step = first_step
        self.memory_decay_per_step = dt / TRACE_TAU_S
        self.memory_wait = round(recovery.DELAY_S / dt)
        self.memory_gap_limit = round(CUTOFF_S / dt)
        if self.memory_wait < 1 or not np.isclose(self.memory_wait * dt, recovery.DELAY_S, rtol=0., atol=1e-12):
            raise ValueError('The aftercurrent delay must be a positive integer number of integration steps')
        self.memory_last_trace = np.zeros(shape)
        self.memory_due = np.zeros(shape, dtype=np.int32)
        self.memory_gap = np.zeros(shape, dtype=np.int32)
        self.memory_peak = np.zeros(shape)
        self.memory_rise = np.zeros(shape)
        self.memory_decay = np.zeros(shape)
        rise, decay = recovery.RISE_S, recovery.DECAY_S
        self.memory_rise_factor, self.memory_decay_factor = np.exp(-dt / rise), np.exp(-dt / decay)
        peak_s = np.log(decay / rise) / (1. / rise - 1. / decay)
        self.memory_jump_scale = 1. / (np.exp(-peak_s / decay) - np.exp(-peak_s / rise))
        self.memory_scheduled = self.memory_canceled = 0
        self.memory_deliveries = []

    def advance(self, spikes, drive, step, visual):
        previous = self.last_step[spikes]
        gaps = step - previous
        super().advance(spikes, drive, step, visual)
        self.memory_rise *= self.memory_rise_factor
        self.memory_decay *= self.memory_decay_factor

        self.memory_canceled += int(np.count_nonzero(self.memory_due[spikes]))
        self.memory_due[spikes] = 0
        due = self.memory_due == step
        trial, unit = np.nonzero(due)
        if len(trial):
            peak = self.memory_peak[due]
            jump = peak * self.memory_jump_scale
            self.memory_rise[due] += jump
            self.memory_decay[due] += jump
            self.memory_deliveries.append(np.column_stack((np.full(len(trial), step), trial, self.units[unit],
                                                           self.memory_gap[due], peak)))
            self.memory_due[due] = 0

        if not len(gaps):
            return
        if self.memory_arm == 'pair_320':
            fraction = (gaps >= self.one) & (gaps < self.two)
        else:
            latest = np.exp(-gaps * self.memory_decay_per_step)
            if self.memory_arm == 'spike_trace':
                signal = self.memory_last_trace[spikes] * latest
                self.memory_last_trace[spikes] = 1. + signal
            else:
                signal = latest * (gaps < self.memory_gap_limit)
            fraction = np.clip((signal - FLOOR) / (SATURATION - FLOOR), 0., 1.)
        trial, unit = np.nonzero(spikes)
        active = (previous > 0) & (fraction > 0.) & (step >= self.memory_first_step)
        t, u = trial[active], unit[active]
        self.memory_due[t, u] = step + self.memory_wait
        self.memory_peak[t, u] = PEAK_PA * fraction[active]
        self.memory_gap[t, u] = gaps[active]
        self.memory_scheduled += int(active.sum())

    def current(self):
        return super().current() + self.memory_decay - self.memory_rise

    def accounting(self):
        delivered = sum(len(batch) for batch in self.memory_deliveries)
        pending = int(np.count_nonzero(self.memory_due))
        if self.memory_scheduled != delivered + self.memory_canceled + pending:
            raise ValueError('The history-driven current has an inconsistent delivery ledger')
        return dict(super().accounting(), memory=dict(scheduled=self.memory_scheduled, delivered=delivered,
                                                      canceled=self.memory_canceled, pending=pending))

    def packed(self, cat):
        ledger = np.concatenate(self.memory_deliveries) if self.memory_deliveries else np.empty((0, 5))
        return dict(super().packed(cat), memory_deliveries=ledger)


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return recovery.simulate(network, controls, *context, arm=arm)
    p = context[0][0]

    class ConfiguredRecovery(HistoryRecovery):
        def __init__(self, shape, dt, units, *args, **kwargs):
            super().__init__(shape, dt, units, *args, arm=arm, first_step=round(-p.start_s / dt), **kwargs)

    configured = recovery.parent.rebind(recovery.parent.simulate, 'DoubletInwardGate', ConfiguredRecovery)
    return configured(network, controls, *context, arm='interruption_and_feedback')
