"""Route a doublet through a distinct local E cell before enabling a return pulse."""

import numpy as np

import mechanistic_doublet_recovery_model as recovery


MODES = ('forward_only', 'closed_loop', 'repeated_loop')
FORWARD_S = .002
RELAY_DEADLINE_S = .008
RETURN_S = .004
STAGES = ('pairs', 'forward', 'relay', 'eligible')


class DoubletLoop(recovery.parent.DoubletInwardGate):
    """Journal each leg using absolute spike steps and integrate both pulse shapes."""

    def __init__(self, shape, dt, units, *args, partner, arm, first_step, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        self.loop_partner = partner
        self.loop_arm = arm
        self.loop_first_step = first_step
        delays = (FORWARD_S, RELAY_DEADLINE_S, RETURN_S)
        self.loop_forward_delay, self.loop_deadline, self.loop_return_delay = (round(s / dt) for s in delays)
        np.testing.assert_allclose(np.rint(np.asarray(delays) / dt) * dt, delays, rtol=0., atol=1e-12)
        self.loop_pair = np.zeros(shape, dtype=np.int32)
        self.loop_relay = np.zeros(shape, dtype=np.int32)
        self.loop_trial_used = np.zeros(shape[0], dtype=bool)
        self.loop_rise = np.zeros(shape)
        self.loop_decay = np.zeros(shape)
        rise, decay = recovery.RISE_S, recovery.DECAY_S
        self.loop_rise_factor, self.loop_decay_factor = np.exp(-dt / rise), np.exp(-dt / decay)
        peak = np.log(decay / rise) / (1. / rise - 1. / decay)
        self.loop_jump = recovery.PEAK_PA / (np.exp(-peak / decay) - np.exp(-peak / rise))
        self.loop_journal = {stage: [] for stage in STAGES}

    def log_leg(self, stage, step, trial, source):
        if len(trial):
            self.loop_journal[stage].append(np.column_stack((self.loop_pair[trial, source], trial,
                                                             self.units[source], self.units[self.loop_partner[source]],
                                                             np.full(len(trial), step))))

    def advance(self, spikes, drive, step, visual):
        previous = self.last_step[spikes]
        gap = step - previous
        pair = np.zeros_like(spikes)
        pair[spikes] = (previous > 0) & (gap >= self.one) & (gap < self.two) & (step >= self.loop_first_step)
        super().advance(spikes, drive, step, visual)
        self.loop_rise *= self.loop_rise_factor
        self.loop_decay *= self.loop_decay_factor

        # A new source spike terminates the old episode before either leg can arrive.
        self.loop_pair[spikes] = 0
        self.loop_relay[spikes] = 0
        age = step - self.loop_pair
        active = self.loop_pair > 0
        forward = active & (age == self.loop_forward_delay)
        trial, source = np.nonzero(forward)
        recipient = self.loop_partner[source]
        self.loop_rise[trial, recipient] += self.loop_jump
        self.loop_decay[trial, recipient] += self.loop_jump
        self.log_leg('forward', step, trial, source)

        relay = (active & (age > self.loop_forward_delay) & (age <= self.loop_deadline)
                 & (self.loop_relay == 0) & spikes[:, self.loop_partner])
        self.loop_relay[relay] = step
        self.log_leg('relay', step, *np.nonzero(relay))

        due = active & (self.loop_relay > 0) & (step - self.loop_relay == self.loop_return_delay)
        self.log_leg('eligible', step, *np.nonzero(due))
        if self.loop_arm != 'forward_only':
            self.loop_rise[due] += self.loop_jump
            self.loop_decay[due] += self.loop_jump
        expired = due | (active & (self.loop_relay == 0) & (age >= self.loop_deadline))
        self.loop_pair[expired] = 0
        self.loop_relay[expired] = 0

        if self.loop_arm != 'repeated_loop':
            trial, source = np.nonzero(pair & ~self.loop_trial_used[:, None])
            first = np.r_[True, trial[1:] != trial[:-1]] if len(trial) else np.empty(0, dtype=bool)
            trial, source = trial[first], source[first]
            self.loop_trial_used[trial] = True
        else:
            trial, source = np.nonzero(pair)
        self.loop_pair[trial, source] = step
        self.log_leg('pairs', step, trial, source)

    def current(self):
        return super().current() + self.loop_decay - self.loop_rise

    def accounting(self):
        counts = {stage: sum(len(chunk) for chunk in rows) for stage, rows in self.loop_journal.items()}
        if not counts['pairs'] >= counts['forward'] >= counts['relay'] >= counts['eligible']:
            raise ValueError('Invalid doublet loop leg accounting')
        return dict(super().accounting(), loop=counts,
                    loop_return_delivered=counts['eligible'] if self.loop_arm != 'forward_only' else 0)

    def packed(self, cat):
        journal = {f'loop_{stage}': np.concatenate(rows).astype(np.int32) if rows else np.empty((0, 5), np.int32)
                   for stage, rows in self.loop_journal.items()}
        return dict(super().packed(cat), **journal)


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return recovery.simulate(network, controls, *context, arm=arm)
    p = context[0][0]
    start = round(-p.start_s / p.dt_s)
    units, partner = recovery.same_area_permutation(network)

    class ConfiguredLoop(DoubletLoop):
        def __init__(self, shape, dt, targets, *args, **kwargs):
            np.testing.assert_array_equal(targets, units)
            super().__init__(shape, dt, targets, *args, partner=partner, arm=arm, first_step=start, **kwargs)

    frozen = recovery.parent.rebind(recovery.parent.simulate, 'DoubletInwardGate', ConfiguredLoop)
    return frozen(network, controls, *context, arm='interruption_and_feedback')
