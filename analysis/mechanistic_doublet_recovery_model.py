"""Route a delayed excitatory current after a completed pair and a silent interval."""

import numpy as np

import mechanistic_doublet_inward_model as parent


BASE = 'inherited_interruption'
MODES = ('source_cell', 'same_area_partner', 'repeated_source_cell')
DELAY_S = .010
RISE_S = .002
DECAY_S = .008
PEAK_PA = 200.
ROUTE_DOMAIN = 0x5245434F
DELIVERY_FIELDS = ('recovery_source_step', 'recovery_source_trial', 'recovery_source_unit', 'recovery_source_recipient')


def same_area_permutation(network):
    """Pair each readout excitatory unit with a different unit in its own region."""
    units = parent.graded.quiet.burst.recovery.feedback_units(network)
    area = network['area'][units]
    generator = np.random.default_rng(np.random.SeedSequence([int(network['graph_seed']), ROUTE_DOMAIN]))
    destination = np.arange(len(units))
    for region in (0, 1):
        group = generator.permutation(np.flatnonzero(area == region))
        if len(group) < 2:
            raise ValueError('Each area needs at least two E readouts for a distinct recipient')
        destination[group] = np.roll(group, 1)
    return units, destination


class DelayedRecovery(parent.DoubletInwardGate):
    def __init__(self, shape, dt, units, *args, route, repeats, first_step, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        self.route = route
        self.repeats = repeats
        self.first_step = first_step
        self.recovery_delay = round(DELAY_S / dt)
        if self.recovery_delay < 1 or not np.isclose(self.recovery_delay * dt, DELAY_S, rtol=0., atol=1e-12):
            raise ValueError('Expected a positive grid-aligned recovery delay')
        self.recovery_queue = np.zeros((self.recovery_delay + 1, *shape), dtype=bool)
        self.used_trial = np.zeros(shape[0], dtype=bool)
        self.boost_rise = np.zeros(shape)
        self.boost_decay = np.zeros(shape)
        self.rise_retained = np.exp(-dt / RISE_S)
        self.decay_retained = np.exp(-dt / DECAY_S)
        peak_s = np.log(DECAY_S / RISE_S) / (1. / RISE_S - 1. / DECAY_S)
        self.jump = PEAK_PA / (np.exp(-peak_s / DECAY_S) - np.exp(-peak_s / RISE_S))
        self.scheduled = self.canceled = 0
        self.deliveries = []

    def advance(self, spikes, drive, step, visual):
        previous = self.last_step[spikes]
        gap = step - previous
        pair = np.zeros_like(spikes)
        pair[spikes] = (previous > 0) & (gap >= self.one) & (gap < self.two) & (step >= self.first_step)
        super().advance(spikes, drive, step, visual)
        self.boost_rise *= self.rise_retained
        self.boost_decay *= self.decay_retained
        due = self.recovery_queue[step % len(self.recovery_queue)]
        delivered = due & (self.last_step == step - self.recovery_delay)
        trial, source = np.nonzero(delivered)
        if len(trial):
            recipient = self.route[source]
            self.boost_rise[trial, recipient] += self.jump
            self.boost_decay[trial, recipient] += self.jump
            self.deliveries.append((np.full(len(trial), step - self.recovery_delay), trial,
                                    self.units[source], self.units[recipient]))
        self.canceled += int(np.count_nonzero(due)) - len(trial)
        due.fill(False)
        if not self.repeats:
            trial, source = np.nonzero(pair & ~self.used_trial[:, None])
            pair.fill(False)
            if len(trial):
                first = np.r_[True, trial[1:] != trial[:-1]]
                pair[trial[first], source[first]] = True
                self.used_trial[trial[first]] = True
        self.scheduled += int(pair.sum())
        self.recovery_queue[(step + self.recovery_delay) % len(self.recovery_queue)] = pair

    def current(self):
        return super().current() + self.boost_decay - self.boost_rise

    def accounting(self):
        delivered = sum(len(row[0]) for row in self.deliveries)
        pending = int(self.recovery_queue.sum())
        if self.scheduled != delivered + self.canceled + pending:
            raise ValueError('A delayed recovery pulse was lost or counted twice')
        return dict(super().accounting(), recovery_scheduled=self.scheduled, recovery_delivered=delivered,
                    recovery_canceled=self.canceled, recovery_pending=pending)

    def packed(self, cat):
        fields = zip(*self.deliveries, strict=True) if self.deliveries else ((),) * len(DELIVERY_FIELDS)
        deliveries = {name: cat(chunks, np.int32) for name, chunks in zip(DELIVERY_FIELDS, fields, strict=True)}
        return dict(super().packed(cat), **deliveries)


def simulate(network, controls, *context, arm):
    if arm == BASE:
        return parent.simulate(network, controls, *context, arm='interruption_and_feedback')
    if arm not in MODES:
        raise ValueError(f'Unknown delayed recovery intervention: {arm}')
    p = context[0][0]
    start = round(-p.start_s / p.dt_s)
    units, rotated = same_area_permutation(network)
    route = rotated if arm == 'same_area_partner' else np.arange(len(units))

    class RoutedRecovery(DelayedRecovery):
        def __init__(self, shape, dt, targets, *args, **kwargs):
            np.testing.assert_array_equal(targets, units, err_msg='Recovery waveform units differ from the routing map')
            super().__init__(shape, dt, targets, *args, route=route, repeats=arm == 'repeated_source_cell',
                             first_step=start, **kwargs)

    configured = parent.rebind(parent.simulate, 'DoubletInwardGate', RoutedRecovery)
    return configured(network, controls, *context, arm='interruption_and_feedback')
