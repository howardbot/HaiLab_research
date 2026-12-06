"""Stop the graded inward pulse by clock or by the next same-cell spike."""

import numpy as np

import mechanistic_doublet_memory_model as memory


MODES = ('fixed_window', 'cut_tail')
WINDOW_S = .010


class TailRecovery(memory.HistoryRecovery):
    """Clear only the added pulse and retain its spike-history state."""

    def __init__(self, shape, dt, units, *args, policy, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        if policy not in MODES:
            raise ValueError(f'Unknown tail policy: {policy}')
        self.tail_policy = policy
        self.tail_window = round(WINDOW_S / dt)
        if self.tail_window < 1 or not np.isclose(self.tail_window * dt, WINDOW_S, rtol=0., atol=1e-12):
            raise ValueError('The fixed tail window must be a positive integer number of solver steps')
        self.tail_source_step = np.zeros(shape, dtype=np.int32)
        self.tail_stops = []

    def advance(self, spikes, drive, step, visual):
        arriving = (self.memory_due == step) & ~spikes
        super().advance(spikes, drive, step, visual)
        self.tail_source_step[arriving] = step
        if self.tail_policy == 'cut_tail':
            stop = (self.tail_source_step > 0) & spikes
        else:
            stop = (self.tail_source_step > 0) & (step - self.tail_source_step == self.tail_window)
        trial, unit = np.nonzero(stop)
        if len(trial):
            residual = self.memory_decay[stop] - self.memory_rise[stop]
            self.tail_stops.append(np.column_stack((np.full(len(trial), step), trial, self.units[unit],
                                                    self.tail_source_step[stop], residual)))
            self.memory_decay[stop] = 0.
            self.memory_rise[stop] = 0.
            self.tail_source_step[stop] = 0

    def accounting(self):
        return dict(super().accounting(), tail_stops=sum(len(batch) for batch in self.tail_stops))

    def packed(self, cat):
        ledger = np.concatenate(self.tail_stops) if self.tail_stops else np.empty((0, 5))
        return dict(super().packed(cat), tail_stops=ledger)


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return memory.simulate(network, controls, *context, arm=arm)

    class ConfiguredTail(TailRecovery):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, policy=arm, **kwargs)

    configured = memory.recovery.parent.rebind(memory.simulate, 'HistoryRecovery', ConfiguredTail)
    return configured(network, controls, *context, arm='spike_trace')
