"""Move part of the immediate outward conductance to the end of the early-release window."""

from types import SimpleNamespace

import numpy as np

import mechanistic_distributed_recovery_model as distributed


graded = distributed.parent
inward = graded.inward
deferred, rebind = inward.deferred, graded.rebind
ROTATING = 'trial_varying_recovery'
MODES = ('retimed_outward', 'early_reduction')
MIN_HISTORY_S = .002
MAX_HISTORY_S = .005


class ScopedRelease(distributed.DistributedRelease):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.minimum_gap = round(MIN_HISTORY_S / self.dt)
        self.maximum_gap = round(MAX_HISTORY_S / self.dt)
        self.retiming_share = np.zeros_like(self.partial)

    def update(self, trial, unit, step, hold, clamp):
        prior = self.last[trial, unit]
        gap = step - prior
        known_short = (prior > 0) & (gap >= self.minimum_gap) & (gap < self.maximum_gap)
        hold, clamp = super().update(trial, unit, step, hold, clamp)
        self.retiming_share[trial, unit] = np.where(known_short, self.partial[trial, unit], 0.)
        return hold, clamp


class RetimedConductance(deferred.DeferredConductance):
    def __init__(self, *args, fraction, restore, **kwargs):
        super().__init__(*args, **kwargs)
        self.fraction = fraction
        self.restore = restore
        self.retimed_queue = np.zeros(self.queue.shape) if restore else None
        self.modified_count = self.restored_count = 0
        self.modified_ns = self.restored_ns = 0.

    def update(self, fired, step):
        super().update(fired, step)
        if self.restore:
            due = self.retimed_queue[step % len(self.retimed_queue)]
            self.value += due
            self.restored_count += int(np.count_nonzero(due))
            self.restored_ns += float(due.sum())
            due.fill(0.)
        trial, column = np.nonzero(fired)
        share = self.quiet.retiming_share[trial, self.observed_e[column]]
        take = (share > 0.) & (self.jump_ns > 0.)
        trial, column = trial[take], column[take]
        amount = self.fraction * self.jump_ns * share[take]
        self.value[trial, column] -= amount
        self.modified_count += len(amount)
        self.modified_ns += float(amount.sum())
        if self.restore:
            self.retimed_queue[(step + self.delay_steps) % len(self.retimed_queue), trial, column] = amount

    def accounting(self):
        original = super().accounting()
        pending_count = int(np.count_nonzero(self.retimed_queue)) if self.restore else 0
        pending_ns = float(self.retimed_queue.sum()) if self.restore else 0.
        if self.restore and (self.modified_count != self.restored_count + pending_count
                             or not np.isclose(self.modified_ns, self.restored_ns + pending_ns, rtol=1e-11, atol=1e-10)):
            raise ValueError('Retimed outward conductance failed launch accounting')
        return dict(original, modified_count=self.modified_count, modified_ns=self.modified_ns,
                    restored_count=self.restored_count, restored_ns=self.restored_ns,
                    retimed_pending_count=pending_count, retimed_pending_ns=pending_ns)


def simulate(network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau, fraction, mode):
    args = (network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau, ROTATING)
    if mode not in MODES or not 0. <= fraction <= 1.:
        raise ValueError('Expected a known outward intervention and a fraction in [0, 1]')
    if fraction == 0.:
        return distributed.simulate(*args)

    def conductance(*params):
        return RetimedConductance(*params, fraction=fraction, restore=mode == 'retimed_outward')

    local_deferred = SimpleNamespace(**vars(deferred))
    local_deferred.DeferredConductance = conductance
    local_inward = SimpleNamespace(**vars(inward))
    local_inward.simulate = rebind(inward.simulate, 'deferred', local_deferred)
    local_graded = SimpleNamespace(**vars(graded))
    local_graded.simulate = rebind(graded.simulate, 'inward', local_inward)
    configured = rebind(distributed.simulate, 'parent', local_graded)
    configured = rebind(configured, 'DistributedRelease', ScopedRelease)
    return configured(*args)


def validate_launches(result, dt, tau, jump_ns, fraction):
    step, trial, unit = (result[key] for key in ('spike_step', 'spike_trial', 'spike_unit'))
    order = np.lexsort((step, unit, trial))
    step, trial, unit = (values[order] for values in (step, trial, unit))
    same = (trial[1:] == trial[:-1]) & (unit[1:] == unit[:-1])
    gap = np.diff(step)
    lo, hi = (round(instant / dt) for instant in (MIN_HISTORY_S, MAX_HISTORY_S))
    access = result['allocation'].trial_access[trial[1:], unit[1:]]
    accepted = same & (gap >= lo) & (gap < hi) & access
    expected = fraction * jump_ns * graded.availability(gap[accepted], dt, tau)
    saved = result['deferred_events']
    if jump_ns > 0. and len(expected) != saved['modified_count']:
        raise ValueError('Outward retiming touched an unexpected spike')
    np.testing.assert_allclose(expected.sum(), saved['modified_ns'], atol=1e-10, rtol=1e-11)
