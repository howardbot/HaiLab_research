"""Deliver the quiet-pair outward conductance after the early release window."""

from types import FunctionType

import numpy as np

import mechanistic_quiet_doublet_model as prior


DELAY_S = .0019


class DeferredConductance(prior.burst.PostSpikeConductance):
    def __init__(self, shape, dt, jump, trigger, quiet, observed_e, delay_steps, gain):
        super().__init__(shape, dt, jump, trigger)
        self.quiet = quiet
        self.observed_e = observed_e
        self.delay_steps = delay_steps
        self.delayed_jump = jump * gain
        self.queue = np.zeros((delay_steps + 1, *shape), dtype=bool)
        self.scheduled = 0
        self.delivered = 0
        self.first_delivery = None

    def update(self, fired, step):
        super().update(fired, step)
        due = self.queue[step % len(self.queue)]
        self.value[due] += self.delayed_jump
        delivered = int(due.sum())
        self.delivered += delivered
        if delivered and self.first_delivery is None:
            self.first_delivery = step
        due.fill(False)
        if np.any(self.quiet.last[:, self.observed_e] == step):
            exempt = self.quiet.exempt[:, self.observed_e] & (self.quiet.last[:, self.observed_e] == step)
            self.scheduled += int(exempt.sum())
            if self.delay_steps:
                self.queue[(step + self.delay_steps) % len(self.queue)] = exempt
            else:
                self.value[exempt] += self.delayed_jump
                self.delivered += int(exempt.sum())
                if exempt.any() and self.first_delivery is None:
                    self.first_delivery = step

    def accounting(self):
        pending = int(self.queue.sum())
        if self.scheduled != self.delivered + pending:
            raise ValueError('Deferred outward events were lost or counted twice')
        return dict(scheduled=self.scheduled, delivered=self.delivered, pending=pending,
                    first_delivery=self.first_delivery)


def rebind(function, name, value):
    """Keep a frozen function's implementation and replace one local dependency."""
    namespace = {**function.__globals__, name: value}
    copy = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    copy.__kwdefaults__ = function.__kwdefaults__
    return copy


def simulate(network, controls, setup, background, jump_ns, dc_pa, release_s, gain, delay_s=DELAY_S):
    dt = setup[0].dt_s
    delay_steps = round(delay_s / dt)
    if delay_steps < 0 or not np.isclose(delay_steps * dt, delay_s, rtol=0, atol=1e-12) or gain <= 0:
        raise ValueError('Deferred conductance requires a grid-aligned delay and positive gain')
    if release_s == 0.:
        return prior.simulate(network, controls, setup, background, jump_ns, dc_pa, 0., False)
    observed_e = prior.burst.recovery.feedback_units(network)
    source_solver = prior.solver()

    def run(*args, quiet, **kwargs):
        instances = []

        def build(shape, step_dt, jump, trigger):
            current = DeferredConductance(shape, step_dt, jump, trigger, quiet, observed_e, delay_steps, gain)
            instances.append(current)
            return current

        frozen_stepper = rebind(source_solver, 'PostSpikeConductance', build)
        result = frozen_stepper(*args, quiet=quiet, **kwargs)
        current, = instances
        return dict(result, deferred_events=current.accounting())

    configured = rebind(prior.simulate, 'solver', lambda: run)
    return configured(network, controls, setup, background, jump_ns, dc_pa, release_s, True)
