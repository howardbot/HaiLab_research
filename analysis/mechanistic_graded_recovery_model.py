"""Give the fast-recovery E subset a history-dependent partial release."""

from types import SimpleNamespace

import numpy as np

import mechanistic_inhibitory_aftercurrent_model as inherited


quiet, rebind = inherited.quiet, inherited.rebind
inward = inherited.parent
BASE = 'binary_recovery'
MODES = ('graded_clock', 'graded_clock_and_inward')
RECOVERY_START_S = .001


def availability(gap, dt, tau):
    elapsed = np.clip(gap * dt - RECOVERY_START_S, 0., quiet.QUIET_S - RECOVERY_START_S)
    return np.expm1(-elapsed / tau) / np.expm1(-(quiet.QUIET_S - RECOVERY_START_S) / tau)


def partial_shortening(gap, dt, tau, standard, short):
    return np.minimum(np.rint((standard - short) * availability(gap, dt, tau)).astype(int), standard - short - 1)


class GradedRelease(quiet.QuietRelease):
    def __init__(self, n_trials, clock, eligible_units, dt, relax, tau):
        super().__init__(n_trials, clock, eligible_units, dt, relax)
        self.dt = dt
        self.tau = tau
        self.partial = np.zeros_like(self.last, dtype=float)

    def update(self, trial, unit, step, hold, clamp):
        previous = self.last[trial, unit]
        gap = step - previous
        partial = self.eligible_units[unit] & (previous > 0) & (gap < self.quiet)
        self.partial[trial, unit] = np.where(partial, availability(gap, self.dt, self.tau), 0.)
        shortening = np.where(partial, partial_shortening(gap, self.dt, self.tau, hold, self.clock), 0)
        hold, clamp = super().update(trial, unit, step, hold, clamp)
        return hold - shortening, clamp - shortening


class PartialInward(inward.InwardReduction):
    """Restore early inward current in proportion to recovery, then remove it at 1.9 ms."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.partial_queue = np.zeros_like(self.queue)
        self.partial_decay = self.factors[:, :, None, None] ** self.delay
        self.partial_launches = self.partial_deliveries = 0

    def advance(self, spikes, drive, step, visual):
        events_before = len(self.events)
        super().advance(spikes, drive, step, visual)
        due = self.partial_queue[step % len(self.partial_queue)]
        self.reduction += due[:, None, :, :] * self.partial_decay
        self.partial_deliveries += int(np.count_nonzero(due))
        due.fill(0.)
        if len(self.events) == events_before:
            return
        _, trial, unit, _, _, jump = self.events[-1]
        weights = self.quiet_release.partial[trial, unit]
        take = (weights > 0.) & (jump > 0.)
        trial, unit = trial[take], unit[take]
        bank = np.asarray(self.trigger_selectors[-1], dtype=np.intp)[take]
        column = np.fromiter((self.indices[u] for u in unit), dtype=np.intp, count=len(unit))
        early = (1. - self.fraction) * weights[take] * jump[take]
        for pole in (0, 1):
            self.reduction[bank, pole, trial, column] -= early
        self.partial_queue[(step + self.delay) % len(self.partial_queue), bank, trial, column] = early
        self.partial_launches += len(early)

    def accounting(self):
        tally = super().accounting()
        pending = int(np.count_nonzero(self.partial_queue))
        if self.partial_launches != self.partial_deliveries + pending:
            raise ValueError('A partial inward pulse missed its scheduled termination')
        return dict(tally, partial_launches=self.partial_launches, partial_deliveries=self.partial_deliveries,
                    partial_pending=pending)


def simulate(network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau, mode):
    if mode == BASE and tau == 0.:
        return inherited.simulate(network, controls, setup, background, outward, held, e_fraction,
                                  inhibitory_tau, 'charge_matched_amplitude')
    if mode not in MODES or not np.isfinite(tau) or tau <= 0.:
        raise ValueError('Expected a graded recovery arm and positive time constant')

    def graded(*args):
        return GradedRelease(*args, tau=tau)

    local_quiet = SimpleNamespace(**vars(quiet))
    local_quiet.simulate = rebind(quiet.simulate, 'QuietRelease', graded)
    configured = rebind(inherited.simulate, 'quiet', local_quiet)
    if mode == 'graded_clock_and_inward':
        local_inward = SimpleNamespace(**vars(inward))
        local_inward.simulate = rebind(inward.simulate, 'InwardReduction', PartialInward)
        configured = rebind(configured, 'parent', local_inward)
    return configured(network, controls, setup, background, outward, held, e_fraction,
                      inhibitory_tau, 'charge_matched_amplitude')


def validate_clock(result, network, dt, inherited_hold, tau):
    step, trial, unit, hold, clamp = (result[key] for key in ('spike_step', 'spike_trial', 'spike_unit',
                                                            'spike_refractory_steps', 'spike_reset_clamp_steps'))
    order = np.lexsort((step, unit, trial))
    step, trial, unit, hold, clamp = (values[order] for values in (step, trial, unit, hold, clamp))
    same = (trial[1:] == trial[:-1]) & (unit[1:] == unit[:-1])
    intervals = np.diff(step)
    if np.any(intervals[same] <= hold[:-1][same]):
        raise ValueError('A spike occurred before its own release')
    gap = np.r_[step[0], np.where(same, intervals, step[1:])]
    eligible = quiet.phenotype.allocate(network)[quiet.phenotype.SPARSE] < quiet.phenotype.STANDARD_STEPS
    long = eligible[unit] & (gap >= round(quiet.QUIET_S / dt))
    partial = eligible[unit] & ~long & np.r_[False, same]
    standard = quiet.phenotype.STANDARD_STEPS
    short = round(inherited_hold / dt)
    expected = np.where(long, short, standard)
    expected[partial] -= partial_shortening(gap[partial], dt, tau, standard, short)
    np.testing.assert_array_equal(hold, expected)
    e_units = quiet.burst.recovery.feedback_units(network)
    window = standard - round(quiet.burst.recovery.RESET_CLAMP_S / dt)
    np.testing.assert_array_equal(hold - clamp, np.where(np.isin(unit, e_units), window, 0))
    if int(long.sum()) != result['deferred_events']['scheduled']:
        raise ValueError('The inherited long-silence outward trigger changed')
    return int(np.count_nonzero(partial & (hold < standard)))
