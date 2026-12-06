"""Suppress fast re-firing after a spike terminates a persistent inward state."""

from types import SimpleNamespace

import numpy as np

import mechanistic_persistent_recovery_model as persistent


tail = persistent.tail
adaptive, rescue = tail.adaptive, tail.adaptive.rescue
BASE = 'equal_charge_state'
MODES = ('return_shunt', 'chain_shunt')
WINDOW_S = (.0025, .0055)
RISE_S = .0005
CHAIN_S = .020
PEAK_NS = 30.


class PostReturnOutward(rescue.DoubletOutward):
    """Route a new, finite potassium-like conductance via the frozen voltage update."""

    def __init__(self, original, root, dt, delay_s, *, mode, inward_state, **kwargs):
        super().__init__(original, root, dt, delay_s, **kwargs)
        if mode not in MODES:
            raise ValueError(f'Unknown post-return scope: {mode}')
        self.return_chain = mode == 'chain_shunt'
        self.return_inward = inward_state
        times = np.asarray((*WINDOW_S, CHAIN_S, RISE_S))
        self.return_start, self.return_end, self.return_limit, rise = np.rint(times / dt).astype(int)
        np.testing.assert_allclose(np.rint(times / dt) * dt, times, rtol=0., atol=1e-12)
        width = self.return_end - self.return_start
        leading = .5 - .5 * np.cos(np.pi * (np.arange(rise) + .5) / rise)
        trailing = .5 + .5 * np.cos(np.pi * (np.arange(width - rise) + .5) / (width - rise))
        self.return_wave = PEAK_NS * np.r_[leading, trailing]
        self.return_root = np.zeros_like(self.last)
        self.return_trigger = np.zeros_like(self.last)
        self.return_kind = np.zeros_like(self.last)
        self.return_value = np.zeros_like(self.state)
        self.postreturn_anchors = []
        self.postreturn_onsets = []

    def log_return(self, ledger, trial, col):
        if len(trial):
            ledger.append(np.column_stack((self.return_trigger[trial, col], trial, self.root.observed_e[col],
                                           self.return_root[trial, col], self.return_kind[trial, col])))

    def update(self, fired, step):
        fresh = self.root.quiet.last[:, self.root.observed_e] == step
        state = self.return_inward()
        # The solver updates the conductance before clearing the inward state at the spike.
        inward_began = state.slow_start[fresh]
        direct = (inward_began > 0) & (step - 1 - inward_began - state.persist_offset > 0)
        gap = step - self.last[fresh]
        root = self.return_root[fresh]
        chain = self.return_chain & (root > 0) & (step - root < self.return_limit) & (gap >= self.one) & ~direct
        super().update(fired, step)

        self.return_trigger[fresh] = 0
        trial, col = np.nonzero(fresh)
        self.return_root[trial[direct], col[direct]] = step
        eligible = direct | chain
        t, u = trial[eligible], col[eligible]
        self.return_trigger[t, u] = step
        self.return_kind[t, u] = np.where(direct[eligible], 1, 2)
        self.log_return(self.postreturn_anchors, t, u)

        self.return_value.fill(0.)
        if step >= self.serial_finish:
            return
        age = step + 1 - self.return_trigger
        active = (self.return_trigger > 0) & (age >= self.return_start) & (age < self.return_end)
        self.return_value[active] = self.return_wave[age[active] - self.return_start]
        self.log_return(self.postreturn_onsets, *np.nonzero(active & (age == self.return_start)))

    @property
    def value(self):
        return super().value + self.return_value

    def packed(self):
        names = ('postreturn_anchors', 'postreturn_onsets')
        books = {key: np.concatenate(rows).astype(np.int32) if rows else np.empty((0, 5), np.int32)
                 for key in names for rows in (getattr(self, key),)}
        return dict(super().packed(), **books)


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return persistent.simulate(network, controls, *context, arm=arm)

    inward = []

    class LoggedInward(persistent.PersistentRecovery):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            inward.append(self)

    class ConfiguredOutward(PostReturnOutward):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, mode=arm, inward_state=lambda: inward[0], **kwargs)

    rebind = rescue.serial.inward.rebind
    local_rescue = SimpleNamespace(**vars(rescue))
    local_rescue.simulate = rebind(rescue.simulate, 'DoubletOutward', ConfiguredOutward)
    local_adaptive = SimpleNamespace(**vars(adaptive))
    local_adaptive.rescue = local_rescue
    local_tail = SimpleNamespace(**vars(tail))
    local_tail.adaptive = local_adaptive
    local_tail.simulate = rebind(tail.simulate, 'adaptive', local_adaptive)
    configured = rebind(rebind(persistent.simulate, 'tail', local_tail), 'PersistentRecovery', LoggedInward)
    return configured(network, controls, *context, arm=BASE)
