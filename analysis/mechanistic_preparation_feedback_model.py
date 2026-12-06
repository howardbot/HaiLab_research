"""Separate early voltage preparation and delayed feedback after a short interval."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

import mechanistic_preintegrating_reset_model as parent


retimed, graded, distributed, rebind = parent.retimed, parent.graded, parent.distributed, parent.rebind
inward, inherited, deferred = retimed.inward, parent.inherited, retimed.deferred
BASE = 'inherited_preparation'
MODES = ('late_gate_opening', 'delayed_feedback', 'opening_and_feedback')
PREPARATION_S = .0006
FEEDBACK_FRACTION = .5
BLOCKED = np.iinfo(np.int32).max


class ReleaseTiming(parent.PreparingRelease):
    def __init__(self, *args, tau, allocation, mode, opening):
        super().__init__(*args, tau=tau, allocation=allocation, mode=mode, treatment='advance_clamp')
        self.opening_steps = round(PREPARATION_S / self.dt) if opening else 0
        self.preintegrate_from = np.full_like(self.last, BLOCKED)
        self.recent = np.zeros_like(self.last, dtype=bool)

    def update(self, trial, unit, step, hold, clamp):
        prior = self.last[trial, unit]
        gap = step - prior
        self.recent[trial, unit] = (prior > 0) & (gap >= self.minimum_gap) & (gap < self.maximum_gap)
        hold, clamp = super().update(trial, unit, step, hold, clamp)
        open_early = (self.retiming_share[trial, unit] > 0.) & (self.opening_steps > 0)
        self.preintegrate_from[trial, unit] = np.where(open_early, step + np.maximum(clamp, hold - self.opening_steps), BLOCKED)
        return hold, clamp


class DelayedFeedback:
    def __init__(self, original):
        self.original = original
        self.jump = original.jump_ns * FEEDBACK_FRACTION
        self.queue = np.zeros_like(original.queue)
        self.scheduled = self.delivered = 0

    @property
    def value(self):
        return self.original.value

    def update(self, fired, step):
        self.original.update(fired, step)
        due = self.queue[step % len(self.queue)]
        self.original.value[due] += self.jump
        self.delivered += int(due.sum())
        due.fill(False)
        recent = self.original.quiet.recent[:, self.original.observed_e]
        trigger = fired & recent
        self.queue[(step + self.original.delay_steps) % len(self.queue)] = trigger
        self.scheduled += int(trigger.sum())

    def accounting(self):
        pending = int(self.queue.sum())
        if self.scheduled != self.delivered + pending:
            raise ValueError('A feedback pulse was lost or delivered twice')
        return dict(self.original.accounting(), feedback_scheduled=self.scheduled, feedback_delivered=self.delivered,
                    feedback_pending=pending, feedback_jump_ns=self.jump)


@lru_cache(maxsize=1)
def preparation_solver():
    path, source = inherited.burst.recovery_source()
    old = b'clamped[:, u] |= held[:, u] & ~gate.active'
    new = old + b' & (k < quiet.preintegrate_from[:, u])'
    if source.count(old) != 1:
        raise ValueError('The frozen gate clamp expression has changed')
    edited = source.replace(old, new)
    burst = SimpleNamespace(**vars(inherited.burst))
    burst.recovery_source = lambda: (path, edited)
    return rebind(inherited.editable_solver.__wrapped__, 'burst', burst)()


def simulate(network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau, retimed_fraction, mode):
    args = (network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau)
    if mode == BASE:
        return parent.simulate(*args, retimed_fraction, 'advance_clamp')
    if mode not in MODES or not 0. <= retimed_fraction <= 1.:
        raise ValueError('Expected a preparation arm and a frozen retiming fraction in [0, 1]')
    use_opening = mode in ('late_gate_opening', 'opening_and_feedback')
    use_feedback = mode in ('delayed_feedback', 'opening_and_feedback')

    def conductance(*params):
        original = (retimed.RetimedConductance(*params, fraction=retimed_fraction, restore=True)
                    if retimed_fraction > 0. else deferred.DeferredConductance(*params))
        return DelayedFeedback(original) if use_feedback else original

    def release(*params, tau, allocation, mode):
        return ReleaseTiming(*params, tau=tau, allocation=allocation, mode=mode, opening=use_opening)

    local_deferred = SimpleNamespace(**vars(deferred))
    local_deferred.DeferredConductance = conductance
    local_inward = SimpleNamespace(**vars(inward))
    local_inward.simulate = rebind(inward.simulate, 'deferred', local_deferred)
    local_i = SimpleNamespace(**vars(inherited))
    local_i.simulate = rebind(inherited.simulate, 'editable_solver', preparation_solver)
    local_graded = SimpleNamespace(**vars(graded))
    local_graded.simulate = rebind(graded.simulate, 'inherited', local_i)
    local_graded.simulate = rebind(local_graded.simulate, 'inward', local_inward)
    configured = rebind(distributed.simulate, 'parent', local_graded)
    configured = rebind(configured, 'DistributedRelease', release)
    return configured(*args, retimed.ROTATING)


def validate_feedback(result, network, dt, jump_ns, mode):
    if mode not in ('delayed_feedback', 'opening_and_feedback'):
        return
    step, trial, unit = (result[key] for key in ('spike_step', 'spike_trial', 'spike_unit'))
    order = np.lexsort((step, unit, trial))
    s, t, u = (values[order] for values in (step, trial, unit))
    gap = np.diff(s)
    same = (t[1:] == t[:-1]) & (u[1:] == u[:-1])
    targets = graded.quiet.burst.recovery.feedback_units(network)
    lo, hi = (round(edge / dt) for edge in (retimed.MIN_HISTORY_S, retimed.MAX_HISTORY_S))
    count = int(np.count_nonzero(same & (gap >= lo) & (gap < hi) & np.isin(u[1:], targets)))
    log = result['deferred_events']
    if count != log['feedback_scheduled'] or log['feedback_jump_ns'] != jump_ns * FEEDBACK_FRACTION:
        raise ValueError('Delayed feedback did not follow the specified predecessor interval')
