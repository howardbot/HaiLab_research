"""Transient post-spike outward conductance scoped by the previous ISI."""

from types import SimpleNamespace

import numpy as np

import mechanistic_doublet_tail_model as tail


inward = tail.memory.recovery.parent
feedback = inward.parent
MODES = ('serial_shunt', 'serial_and_quiet_shunt')
WINDOW_S = (.0025, .0045)
SERIAL_S = (.002, .010)
QUIET_S = .050
PEAK_NS = 12.


class TimedOutward(feedback.DoubletFeedback):
    """Apply a smooth transient via the inherited K-like voltage term."""

    def __init__(self, original, root, dt, delay_s, *, policy, onset, finish):
        super().__init__(original, root, dt, delay_s)
        if policy not in MODES:
            raise ValueError(f'Unknown short-interval recovery policy: {policy}')
        self.serial_extended = policy == 'serial_and_quiet_shunt'
        self.serial_visual_onset = onset
        self.serial_finish = finish
        edges = np.array([*WINDOW_S, *SERIAL_S, QUIET_S])
        grid = np.rint(edges / dt).astype(int)
        np.testing.assert_allclose(grid * dt, edges, rtol=0., atol=1e-12)
        self.serial_start, self.serial_end, self.serial_min, self.serial_max, self.serial_quiet = grid
        phases = (np.arange(self.serial_end - self.serial_start) + .5) / (self.serial_end - self.serial_start)
        self.serial_envelope = PEAK_NS * np.sin(np.pi * phases) ** 2
        self.serial_source = np.zeros_like(self.last)
        self.serial_preceding = np.zeros_like(self.last)
        self.serial_value = np.zeros_like(self.state)
        self.serial_anchors = []
        self.serial_onsets = []

    def log(self, journal, trial, column):
        if len(trial):
            journal.append(np.column_stack((self.serial_source[trial, column], trial,
                                            self.root.observed_e[column], self.serial_preceding[trial, column])))

    def update(self, fired, step):
        fresh = self.root.quiet.last[:, self.root.observed_e] == step
        previous = self.last[fresh]
        gap = step - previous
        super().update(fired, step)
        self.serial_source[fresh] = 0
        eligible = ((gap >= self.serial_min) & (gap < self.serial_max)) | (self.serial_extended & (gap >= self.serial_quiet))
        active = (step >= self.serial_visual_onset) & (previous > 0) & eligible
        trial, column = np.nonzero(fresh)
        trial, column = trial[active], column[active]
        self.serial_source[trial, column] = step
        self.serial_preceding[trial, column] = gap[active]
        self.log(self.serial_anchors, trial, column)

        self.serial_value.fill(0.)
        if step >= self.serial_finish:
            return
        age = step + 1 - self.serial_source
        covering = (self.serial_source > 0) & (age >= self.serial_start) & (age < self.serial_end)
        self.serial_value[covering] = self.serial_envelope[age[covering] - self.serial_start]
        self.log(self.serial_onsets, *np.nonzero(covering & (age == self.serial_start)))

    @property
    def value(self):
        return super().value + self.serial_value

    def packed(self):
        names = ('serial_anchors', 'serial_onsets')
        return {name: np.concatenate(rows).astype(np.int32) if rows else np.empty((0, 4), np.int32)
                for name in names for rows in (getattr(self, name),)}


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return tail.simulate(network, controls, *context, arm=arm)
    p = context[0][0]
    onset = round(-p.start_s / p.dt_s)
    finish = round((p.end_s - p.start_s) / p.dt_s)
    if context[-1] not in feedback.MODES:
        raise ValueError('An inherited doublet feedback treatment is required')
    gates = []

    def outward(*args):
        state = TimedOutward(*args, policy=arm, onset=onset, finish=finish)
        gates.append(state)
        return state

    class FixedPulse(tail.TailRecovery):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, arm='spike_trace', policy='fixed_window', first_step=onset, **kwargs)

    rebind = inward.rebind
    local_feedback = SimpleNamespace(**vars(feedback))
    local_feedback.simulate = rebind(feedback.simulate, 'DoubletFeedback', outward)
    configured = rebind(rebind(inward.simulate, 'parent', local_feedback), 'DoubletInwardGate', FixedPulse)
    result = configured(network, controls, *context, arm='interruption_and_feedback')
    gate, = gates
    return dict(result, **gate.packed())
