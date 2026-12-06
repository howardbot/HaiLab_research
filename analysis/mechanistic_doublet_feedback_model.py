"""Add a refractory-scale outward pulse after a completed 1–2 ms pair."""

from types import SimpleNamespace

import numpy as np

import mechanistic_quiet_tail_model as parent


graded, retimed, distributed, deferred = parent.graded, parent.retimed, parent.distributed, parent.deferred
inward, inherited, rebind = parent.inward, parent.inherited, parent.rebind
BASE = 'inherited_doublet'
MODES = ('feedback_at_pair', 'feedback_after_1p9ms')
DELAY_S = .0019
TAU_S = .004
JUMP_SCALE = 1.


class DoubletFeedback:
    """Integrate an extra outward conductance from the second spike onward."""

    def __init__(self, original, root, dt, delay_s):
        self.original = original
        self.root = root
        self.jump = root.jump_ns * JUMP_SCALE
        self.delay = round(delay_s / dt)
        self.one = round(.001 / dt)
        self.two = round(.002 / dt)
        self.decay = np.exp(-dt / TAU_S)
        self.state = np.zeros_like(root.value)
        self.last = np.zeros_like(root.value, dtype=np.int32)
        self.queue = np.zeros((self.delay + 1, *root.value.shape), dtype=bool)
        self.scheduled = self.delivered = 0

    @property
    def value(self):
        return self.original.value + self.state

    def update(self, fired, step):
        self.original.update(fired, step)
        self.state *= self.decay
        fresh = self.root.quiet.last[:, self.root.observed_e] == step
        gap = step - self.last
        launch = fresh & (self.last > 0) & (gap >= self.one) & (gap < self.two)
        self.last[fresh] = step
        self.scheduled += int(launch.sum())
        if self.delay:
            due = self.queue[step % len(self.queue)]
            self.state[due] += self.jump
            self.delivered += int(due.sum())
            due.fill(False)
            self.queue[(step + self.delay) % len(self.queue)] = launch
        else:
            self.state[launch] += self.jump
            self.delivered += int(launch.sum())

    def accounting(self):
        pending = int(self.queue.sum())
        if self.scheduled != self.delivered + pending:
            raise ValueError('Doublet feedback pulse was lost or delivered twice')
        return dict(self.original.accounting(), doublet_scheduled=self.scheduled, doublet_delivered=self.delivered,
                    doublet_pending=pending, doublet_jump_ns=self.jump)


def simulate(network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau,
             retimed_fraction, preparation, quiet_tail, mode):
    args = (network, controls, setup, background, outward, held, e_fraction, inhibitory_tau)
    if mode == BASE:
        return parent.simulate(*args, tau, retimed_fraction, preparation, quiet_tail)
    if mode not in MODES or quiet_tail not in (parent.BASE, *parent.MODES):
        raise ValueError('Expected a doublet intervention on an inherited quiet-tail branch')
    has_e_tail = quiet_tail in ('e_late_feedback', 'both_tail_controls')
    has_i_tail = quiet_tail in ('i_quiet_cutoff', 'both_tail_controls')
    has_preparation_window = tau > 0. and preparation in parent.parent.MODES
    has_previous_feedback = tau > 0. and preparation in ('delayed_feedback', 'opening_and_feedback')
    delay = 0. if mode == 'feedback_at_pair' else DELAY_S
    dt = setup[0].dt_s

    def build_conductance(*params):
        root = (retimed.RetimedConductance(*params, fraction=retimed_fraction, restore=True)
                if retimed_fraction > 0. else deferred.DeferredConductance(*params))
        archived = parent.parent.DelayedFeedback(root) if has_previous_feedback else root
        if has_e_tail:
            archived = parent.LateEFeedback(archived, root, dt)
        return DoubletFeedback(archived, root, dt, delay)

    local_deferred = SimpleNamespace(**vars(deferred))
    local_deferred.DeferredConductance = build_conductance
    local_inward = SimpleNamespace(**vars(inward))
    local_inward.simulate = rebind(inward.simulate, 'deferred', local_deferred)
    local_i = SimpleNamespace(**vars(inherited))
    local_i.simulate = rebind(inherited.simulate, 'editable_solver', lambda: parent.solver(has_i_tail, has_preparation_window))
    if tau == 0.:
        if retimed_fraction != 0.:
            raise ValueError('Retiming requires a frozen rotating recovery branch')
        configured = rebind(local_i.simulate, 'parent', local_inward)
        return configured(*args, 'charge_matched_amplitude')

    def build_release(*params, tau, allocation, mode):
        if has_preparation_window:
            opening = preparation in ('late_gate_opening', 'opening_and_feedback')
            return parent.parent.ReleaseTiming(*params, tau=tau, allocation=allocation, mode=mode, opening=opening)
        return parent.parent.parent.PreparingRelease(*params, tau=tau, allocation=allocation, mode=mode,
                                                      treatment='advance_clamp')

    local_graded = SimpleNamespace(**vars(graded))
    local_graded.simulate = rebind(graded.simulate, 'inherited', local_i)
    local_graded.simulate = rebind(local_graded.simulate, 'inward', local_inward)
    configured = rebind(distributed.simulate, 'parent', local_graded)
    return rebind(configured, 'DistributedRelease', build_release)(*args, tau, retimed.ROTATING)
