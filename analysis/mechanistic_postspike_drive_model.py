"""Scale the inward aftercurrent while preserving its outward component."""

import numpy as np

import mechanistic_deferred_burst_model as deferred


quiet = deferred.prior
PRESSURE_MODES = ('uniform_reduction', 'protect_first')
VisualStateAftercurrent = quiet.burst.recovery.VisualStateAftercurrent


class InwardReduction(VisualStateAftercurrent):
    def __init__(self, shape, dt, units, peak_pa, refractory_s, earlier, threshold, *,
                 quiet_release, fraction, protect):
        super().__init__(shape, dt, units, peak_pa, refractory_s, earlier, threshold)
        self.quiet_release = quiet_release
        self.fraction = fraction
        self.protect = protect
        self.delay = round(deferred.DELAY_S / dt)
        self.reduction = np.zeros((2, 2, *shape))
        self.factors = np.array([[self.rise_factor, self.inward_factor], earlier_factors(earlier, dt)])
        self.queue = np.zeros((self.delay + 1, 2, *shape)) if protect else None
        self.indices = {int(unit): i for i, unit in enumerate(units)}
        self.removed_launches = 0
        self.protected_launches = 0
        self.delivered_tails = 0

    def advance(self, spikes, drive, step, visual):
        count = len(self.events)
        super().advance(spikes, drive, step, visual)
        self.reduction *= self.factors[:, :, None, None]
        if self.queue is not None:
            due = self.queue[step % len(self.queue)]
            self.delivered_tails += int(np.count_nonzero(due))
            self.reduction += due[:, None, :, :] * self.factors[:, :, None, None] ** self.delay
            due.fill(0.)
        if len(self.events) == count:
            return
        _, trial, unit, _, _, jump = self.events[-1]
        column = np.fromiter((self.indices[u] for u in unit), dtype=np.intp, count=len(unit))
        bank = np.asarray(self.trigger_selectors[-1], dtype=np.intp)
        removed = (1. - self.fraction) * jump
        protect = self.protect & self.quiet_release.exempt[trial, unit] & (self.quiet_release.last[trial, unit] == step)
        immediate = ~protect
        for pole in (0, 1):
            self.reduction[bank[immediate], pole, trial[immediate], column[immediate]] += removed[immediate]
        if self.queue is not None:
            self.queue[(step + self.delay) % len(self.queue), bank[protect], trial[protect], column[protect]] = removed[protect]
        self.removed_launches += len(trial)
        self.protected_launches += int(protect.sum())

    def current(self):
        positive_correction = (self.reduction[:, 1] - self.reduction[:, 0]).sum(axis=0)
        return super().current() - positive_correction

    def accounting(self):
        pending = int(np.count_nonzero(self.queue)) if self.queue is not None else 0
        if self.protected_launches != self.delivered_tails + pending:
            raise ValueError('An inward correction was lost or delivered twice')
        return dict(launches=self.removed_launches, protected=self.protected_launches,
                    delivered_tails=self.delivered_tails, queued_tails=pending)


def earlier_factors(waveform, dt):
    return np.exp(-dt / np.asarray(waveform.taus_s)[:2])


def simulate(network, controls, setup, background, jump_ns, dc_pa, hold, gain, mode, fraction):
    if mode not in PRESSURE_MODES or not 0. <= fraction <= 1.:
        raise ValueError('Expected an inward amplitude fraction in [0,1] and a known launch policy')
    if fraction == 1.:
        return deferred.simulate(network, controls, setup, background, jump_ns, dc_pa, hold, gain)
    if hold <= 0.:
        raise ValueError('This comparison anchors the phase clock to an existing active deferred treatment')
    dt = setup[0].dt_s
    delay = round(deferred.DELAY_S / dt)
    observed_e = quiet.burst.recovery.feedback_units(network)
    original = quiet.solver()

    def run(*args, quiet, **kwargs):
        conductances, aftercurrents = [], []

        def outward(shape, step_dt, jump, trigger):
            state = deferred.DeferredConductance(shape, step_dt, jump, trigger, quiet, observed_e, delay, gain)
            conductances.append(state)
            return state

        def aftercurrent(*params):
            state = InwardReduction(*params, quiet_release=quiet, fraction=fraction, protect=mode == 'protect_first')
            aftercurrents.append(state)
            return state

        solver = deferred.rebind(original, 'PostSpikeConductance', outward)
        solver = deferred.rebind(solver, 'VisualStateAftercurrent', aftercurrent)
        result = solver(*args, quiet=quiet, **kwargs)
        outward_state, = conductances
        inward_state, = aftercurrents
        return dict(result, deferred_events=outward_state.accounting(), inward_reduction=inward_state.accounting())

    configured = deferred.rebind(quiet.simulate, 'solver', lambda: run)
    return configured(network, controls, setup, background, jump_ns, dc_pa, hold, True)
