"""Redistribute the inherited short-history recovery capacity across observed E cells."""

from dataclasses import dataclass

import numpy as np

import mechanistic_graded_recovery_model as parent


MODES = ('diluted_recovery', 'trial_varying_recovery')
SEED_DOMAIN = 0x52444953


@dataclass(frozen=True)
class Allocation:
    fast_count: np.ndarray
    pool_count: np.ndarray
    rank: np.ndarray
    trial_access: np.ndarray

    def terms(self, mode, trial, unit, depth, availability):
        if mode == 'trial_varying_recovery':
            active = self.trial_access[trial, unit]
            return active * depth, active * availability
        count, pool = self.fast_count[unit], self.pool_count[unit]
        base, remainder = np.divmod(count * depth, pool)
        return base + (self.rank[unit] < remainder), availability * count / pool


def allocate(network, n_trials, seed):
    regions = network['area']
    targets = parent.quiet.burst.recovery.feedback_units(network)
    fast = parent.quiet.phenotype.allocate(network)[parent.quiet.phenotype.SPARSE] < parent.quiet.phenotype.STANDARD_STEPS
    fast_count = np.zeros(len(regions), dtype=int)
    pool_count = np.ones(len(regions), dtype=int)
    rank = np.zeros(len(regions), dtype=int)
    access = np.zeros((n_trials, len(regions)), dtype=bool)
    for region in (0, 1):
        units = targets[regions[targets] == region]
        size = len(units)
        slots = int(np.count_nonzero(fast[units]))
        if not 0 < slots < size:
            raise ValueError('A matched allocation requires a proper fast E subset in each area')
        rng = np.random.default_rng(np.random.SeedSequence([int(network['graph_seed']), int(seed), region, SEED_DOMAIN]))
        order = rng.permutation(units)
        fast_count[units], pool_count[units] = slots, size
        rank[order] = np.arange(size)
        # Each full block uses every E cell equally; new orders vary which cells share a trial.
        n_blocks = (n_trials + size - 1) // size
        blocks = [np.tile(rng.permutation(units), slots).reshape(size, slots) for _ in range(n_blocks)]
        assignments = np.concatenate(blocks, axis=0)[:n_trials]
        access[np.arange(n_trials)[:, None], assignments[rng.permutation(n_trials)]] = True
        np.testing.assert_array_equal(access[:, units].sum(axis=1), np.full(n_trials, slots))
        if np.ptp(access[:, units].sum(axis=0)) > 1:
            raise ValueError('Trial allocation was not balanced across E cells')
    return Allocation(fast_count, pool_count, rank, access)


class DistributedRelease(parent.GradedRelease):
    def __init__(self, *args, tau, allocation, mode):
        super().__init__(*args, tau=tau)
        self.allocation = allocation
        self.mode = mode

    def update(self, trial, unit, step, hold, clamp):
        previous = self.last[trial, unit]
        gap = step - previous
        partial = (previous > 0) & (gap < self.quiet)
        depth = parent.partial_shortening(gap, self.dt, self.tau, hold, self.clock)
        availability = parent.availability(gap, self.dt, self.tau)
        reduction, share = self.allocation.terms(self.mode, trial, unit, depth, availability)
        self.partial[trial, unit] = np.where(partial, share, 0.)
        hold, clamp = parent.quiet.QuietRelease.update(self, trial, unit, step, hold, clamp)
        shortening = np.where(partial, reduction, 0)
        return hold - shortening, clamp - shortening


def simulate(network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau, mode):
    if mode not in MODES or not np.isfinite(tau) or tau <= 0.:
        raise ValueError('Expected a distributed arm and a positive inherited recovery constant')
    allocation = allocate(network, controls['n_trials'], controls['seed'])

    def build(*args, tau):
        return DistributedRelease(*args, tau=tau, allocation=allocation, mode=mode)

    configured = parent.rebind(parent.simulate, 'GradedRelease', build)
    result = configured(network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau,
                        'graded_clock_and_inward')
    return dict(result, allocation=allocation)


def validate_clock(result, network, dt, inherited_hold, tau, mode):
    allocation = result['allocation']
    step, trial, unit, hold, clamp = (result[key] for key in ('spike_step', 'spike_trial', 'spike_unit',
                                                            'spike_refractory_steps', 'spike_reset_clamp_steps'))
    order = np.lexsort((step, unit, trial))
    step, trial, unit, hold, clamp = (values[order] for values in (step, trial, unit, hold, clamp))
    same = (trial[1:] == trial[:-1]) & (unit[1:] == unit[:-1])
    intervals = np.diff(step)
    if np.any(intervals[same] <= hold[:-1][same]):
        raise ValueError('A spike occurred before its own release')
    gap = np.r_[step[0], np.where(same, intervals, step[1:])]
    fast = parent.quiet.phenotype.allocate(network)[parent.quiet.phenotype.SPARSE] < parent.quiet.phenotype.STANDARD_STEPS
    is_quiet = gap >= round(parent.quiet.QUIET_S / dt)
    long = fast[unit] & is_quiet
    partial = ~is_quiet & np.r_[False, same]
    standard = parent.quiet.phenotype.STANDARD_STEPS
    short = round(inherited_hold / dt)
    expected = np.where(long, short, standard)
    depth = parent.partial_shortening(gap[partial], dt, tau, standard, short)
    available = parent.availability(gap[partial], dt, tau)
    shortening, _ = allocation.terms(mode, trial[partial], unit[partial], depth, available)
    expected[partial] -= shortening
    np.testing.assert_array_equal(hold, expected)
    e_units = parent.quiet.burst.recovery.feedback_units(network)
    permissive = standard - round(parent.quiet.burst.recovery.RESET_CLAMP_S / dt)
    np.testing.assert_array_equal(hold - clamp, np.where(np.isin(unit, e_units), permissive, 0))
    if int(long.sum()) != result['deferred_events']['scheduled']:
        raise ValueError('The inherited long-silence outward trigger changed')
    dosed = unit[partial][shortening > 0]
    return dict(shortened_spikes=int(len(dosed)), shortened_units=np.bincount(dosed, minlength=len(network['area'])).tolist(),
                shortening_steps_by_area=np.bincount(network['area'][unit[partial]], weights=shortening, minlength=2).tolist())
