"""Control late E and I responses in different preceding-interval regimes."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

import mechanistic_preparation_feedback_model as parent


retimed, graded, distributed = parent.retimed, parent.graded, parent.distributed
inward, inherited, deferred, rebind = parent.inward, parent.inherited, parent.deferred, parent.rebind
quiet = graded.quiet
BASE = 'inherited_quiet_tail'
MODES = ('e_late_feedback', 'i_quiet_cutoff', 'both_tail_controls')
E_FRACTION = .5
I_FRACTION = .5
E_DELAY_S = .0024
E_TAU_S = .0006
I_DELAY_S = .0029


class LateEFeedback:
    def __init__(self, original, root, dt):
        self.original = original
        self.root = root
        self.jump = root.jump_ns * E_FRACTION
        self.delay = round(E_DELAY_S / dt)
        self.decay = np.exp(-dt / E_TAU_S)
        self.minimum = round(.005 / dt)
        self.maximum = round(.010 / dt)
        self.late = np.zeros_like(root.value)
        self.queue = np.zeros((self.delay + 1, *root.value.shape), dtype=bool)
        self.last = np.zeros_like(root.value, dtype=np.int32)
        self.scheduled = self.delivered = 0

    @property
    def value(self):
        return self.root.value + self.late

    def update(self, fired, step):
        self.original.update(fired, step)
        self.late *= self.decay
        due = self.queue[step % len(self.queue)]
        self.late[due] += self.jump
        self.delivered += int(due.sum())
        due.fill(False)
        fresh = self.root.quiet.last[:, self.root.observed_e] == step
        gap = step - self.last
        trigger = fresh & (self.last > 0) & (gap >= self.minimum) & (gap < self.maximum)
        self.last[fresh] = step
        self.queue[(step + self.delay) % len(self.queue)] = trigger
        self.scheduled += int(trigger.sum())

    def accounting(self):
        pending = int(self.queue.sum())
        if self.scheduled != self.delivered + pending:
            raise ValueError('An E tail conductance pulse was lost or delivered twice')
        return dict(self.original.accounting(), late_e_scheduled=self.scheduled, late_e_delivered=self.delivered,
                    late_e_pending=pending, late_e_jump_ns=self.jump)


class QuietInwardTail:
    def __init__(self, shape, units, dt, decay, history):
        self.units, self.decay, self.history = units, decay, history
        self.delay = round(I_DELAY_S / dt)
        self.queue = np.zeros((self.delay + 1, *shape))
        self.value = np.zeros(shape)
        self.multiplier = I_FRACTION * decay ** self.delay
        self.scheduled = self.delivered = 0

    def advance(self, step):
        self.value *= self.decay
        due = self.queue[step % len(self.queue)]
        self.value += due
        self.delivered += int(np.count_nonzero(due))
        due.fill(0.)

    def launch(self, step, trial, column, inward_jump, visual_drive):
        last = self.history.last[trial, self.units[column]]
        allowed = (last > 0) & (step - last >= self.history.quiet) & (inward_jump > 0.) & (visual_drive > 0.)
        self.queue[(step + self.delay) % len(self.queue), trial[allowed], column[allowed]] = inward_jump[allowed] * self.multiplier
        self.scheduled += int(allowed.sum())

    def accounting(self):
        pending = int(np.count_nonzero(self.queue))
        if self.scheduled != self.delivered + pending:
            raise ValueError('A quiet-history I current correction was lost or delivered twice')
        return dict(scheduled=self.scheduled, delivered=self.delivered, pending=pending)


@lru_cache(maxsize=4)
def solver(with_i_tail, with_gate_window):
    path, source = inherited.burst.recovery_source()
    if not with_i_tail and not with_gate_window:
        return inherited.editable_solver()
    edits = {}
    if with_gate_window:
        old = b'clamped[:, u] |= held[:, u] & ~gate.active'
        edits[old] = old + b' & (k < quiet.preintegrate_from[:, u])'
    if with_i_tail:
        edits.update({
            b'i_steps, i_trials, i_units, i_amplitudes = [], [], [], []':
                b'i_steps, i_trials, i_units, i_amplitudes = [], [], [], []\n'
                b'    quiet_i = QuietInwardTail(phasic_in.shape, inhibitory_targets, p.dt_s, phasic_in_decay, quiet)',
            b'current[:, inhibitory_targets] += phasic_in - phasic_out':
                b'current[:, inhibitory_targets] += phasic_in - phasic_out - quiet_i.value',
            b'if i_trigger.any():': b'quiet_i.advance(k + 1)\n        if i_trigger.any():',
            b'i_amplitudes.append(jump)': b'i_amplitudes.append(jump)\n'
            b'            quiet_i.launch(k + 1, trial_i, unit_i, jump * PHASIC_APPLIED_IN_AMPLITUDE,\n'
            b'                           idrive[k, nsource[inhibitory_targets[unit_i]]])',
            b'phasicinterneuron_units=inhibitory_targets,':
                b'quiet_i_tail=quiet_i.accounting(), phasicinterneuron_units=inhibitory_targets,',
        })
    for token, replacement in edits.items():
        if source.count(token) != 1:
            raise ValueError(f'Unexpected frozen solver statement: {token!r}')
        source = source.replace(token, replacement)
    burst = SimpleNamespace(**vars(inherited.burst))
    burst.recovery_source = lambda: (path, source)
    patched = rebind(inherited.editable_solver.__wrapped__, 'burst', burst)()
    return rebind(patched, 'QuietInwardTail', QuietInwardTail)


def simulate(network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau,
             retimed_fraction, selected, mode):
    args = (network, controls, setup, background, outward, held, e_fraction, inhibitory_tau)
    if mode == BASE:
        if tau == 0.:
            return graded.simulate(*args, 0., graded.BASE)
        return parent.simulate(*args, tau, retimed_fraction, selected)
    if mode not in MODES or (tau == 0. and retimed_fraction != 0.):
        raise ValueError('Unknown quiet-tail intervention or inconsistent frozen context')
    add_e = mode in ('e_late_feedback', 'both_tail_controls')
    remove_i = mode in ('i_quiet_cutoff', 'both_tail_controls')
    inherited_feedback = tau > 0. and selected in ('delayed_feedback', 'opening_and_feedback')
    gate_window = tau > 0. and selected in parent.MODES

    def conductance(*params):
        root = (retimed.RetimedConductance(*params, fraction=retimed_fraction, restore=True)
                if retimed_fraction > 0. else deferred.DeferredConductance(*params))
        original = parent.DelayedFeedback(root) if inherited_feedback else root
        return LateEFeedback(original, root, setup[0].dt_s) if add_e else original

    local_deferred = SimpleNamespace(**vars(deferred))
    local_deferred.DeferredConductance = conductance
    local_inward = SimpleNamespace(**vars(inward))
    local_inward.simulate = rebind(inward.simulate, 'deferred', local_deferred)
    local_i = SimpleNamespace(**vars(inherited))
    local_i.simulate = rebind(inherited.simulate, 'editable_solver', lambda: solver(remove_i, gate_window))
    if tau == 0.:
        configured = rebind(local_i.simulate, 'parent', local_inward)
        return configured(*args, 'charge_matched_amplitude')

    def release(*params, tau, allocation, mode):
        if gate_window:
            opening = selected in ('late_gate_opening', 'opening_and_feedback')
            return parent.ReleaseTiming(*params, tau=tau, allocation=allocation, mode=mode, opening=opening)
        return parent.parent.PreparingRelease(*params, tau=tau, allocation=allocation, mode=mode, treatment='advance_clamp')

    local_graded = SimpleNamespace(**vars(graded))
    local_graded.simulate = rebind(graded.simulate, 'inherited', local_i)
    local_graded.simulate = rebind(local_graded.simulate, 'inward', local_inward)
    configured = rebind(distributed.simulate, 'parent', local_graded)
    return rebind(configured, 'DistributedRelease', release)(*args, tau, retimed.ROTATING)
