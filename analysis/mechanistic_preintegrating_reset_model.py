"""Allow membrane voltage integration during part of a fixed refractory hold."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

import mechanistic_retimed_outward_model as retimed


graded, distributed, rebind = retimed.graded, retimed.distributed, retimed.rebind
inherited = graded.inherited
ADVANCE_S = .0004
MODES = ('gate_bypass', 'advance_clamp', 'advance_and_bypass')


class PreparingRelease(retimed.ScopedRelease):
    def __init__(self, *args, tau, allocation, mode, treatment):
        super().__init__(*args, tau=tau, allocation=allocation, mode=mode)
        self.permit = treatment in ('gate_bypass', 'advance_and_bypass')
        self.advance_steps = round(ADVANCE_S / self.dt) if treatment in ('advance_clamp', 'advance_and_bypass') else 0
        self.preintegrate = np.zeros_like(self.last, dtype=bool)

    def update(self, trial, unit, step, hold, clamp):
        hold, clamp = super().update(trial, unit, step, hold, clamp)
        eligible = self.retiming_share[trial, unit] > 0.
        self.preintegrate[trial, unit] = self.permit & eligible
        advance = np.where(eligible, np.minimum(self.advance_steps, clamp - 1), 0)
        return hold, clamp - advance


@lru_cache(maxsize=1)
def preintegration_solver():
    filename, source = inherited.burst.recovery_source()
    old = b'clamped[:, u] |= held[:, u] & ~gate.active'
    new = old + b' & ~quiet.preintegrate[:, u]'
    if source.count(old) != 1:
        raise ValueError('The frozen gate clamp expression has changed')
    edited = source.replace(old, new)
    local_burst = SimpleNamespace(**vars(inherited.burst))
    local_burst.recovery_source = lambda: (filename, edited)
    return rebind(inherited.editable_solver.__wrapped__, 'burst', local_burst)()


def simulate(network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau, retimed_fraction, mode):
    args = (network, controls, setup, background, outward, held, e_fraction, inhibitory_tau, tau)
    if mode == 'inherited_clamp':
        return retimed.simulate(*args, retimed_fraction, 'retimed_outward')
    if mode not in MODES or not 0. <= retimed_fraction <= 1.:
        raise ValueError('Unknown voltage preparation arm or inherited retiming fraction')
    local_inherited = SimpleNamespace(**vars(inherited))
    local_inherited.simulate = rebind(inherited.simulate, 'editable_solver', preintegration_solver)
    local_graded = SimpleNamespace(**vars(graded))
    local_graded.simulate = rebind(graded.simulate, 'inherited', local_inherited)
    local_distributed = SimpleNamespace(**vars(distributed))
    local_distributed.simulate = rebind(distributed.simulate, 'parent', local_graded)

    def release(*params, tau, allocation, mode):
        return PreparingRelease(*params, tau=tau, allocation=allocation, mode=mode, treatment=treatment)

    treatment = mode
    configured = rebind(retimed.simulate, 'distributed', local_distributed)
    configured = rebind(configured, 'graded', local_graded)
    configured = rebind(configured, 'ScopedRelease', release)
    local_distributed.simulate = rebind(local_distributed.simulate, 'DistributedRelease', release)
    return configured(*args, retimed_fraction, 'retimed_outward')


def validate_clock(result, network, dt, inherited_hold, tau, mode):
    step, trial, unit, hold, actual = (result[key] for key in ('spike_step', 'spike_trial', 'spike_unit',
                                                               'spike_refractory_steps', 'spike_reset_clamp_steps'))
    order = np.lexsort((step, unit, trial))
    s, t, u = (values[order] for values in (step, trial, unit))
    same = (t[1:] == t[:-1]) & (u[1:] == u[:-1])
    gap = np.diff(s)
    lo, hi = (round(edge / dt) for edge in (retimed.MIN_HISTORY_S, retimed.MAX_HISTORY_S))
    access = result['allocation'].trial_access[t[1:], u[1:]]
    scoped = np.r_[False, same & access & (gap >= lo) & (gap < hi)]
    targets = graded.quiet.burst.recovery.feedback_units(network)
    window = graded.quiet.phenotype.STANDARD_STEPS - round(graded.quiet.burst.recovery.RESET_CLAMP_S / dt)
    nominal = hold - window * np.isin(unit, targets)
    reduction = np.zeros_like(nominal)
    if mode in ('advance_clamp', 'advance_and_bypass'):
        eligible = order[scoped]
        reduction[eligible] = np.minimum(round(ADVANCE_S / dt), nominal[eligible] - 1)
    np.testing.assert_array_equal(nominal - reduction, actual)
    if np.any(actual <= 0):
        raise ValueError('An intervention removed the mandatory first reset step')
    original_clamp = dict(result, spike_reset_clamp_steps=nominal)
    distributed.validate_clock(original_clamp, network, dt, inherited_hold, tau, retimed.ROTATING)
    return dict(scoped_spikes=int(scoped.sum()), advanced_spikes=int(np.count_nonzero(reduction)),
                advance_steps=int(reduction.sum()))
