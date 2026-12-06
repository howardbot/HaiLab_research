"""Redistribute a fixed nominal current budget over within-area relay routes."""

import numpy as np

import mechanistic_burst_relay_model as broad


ARMS = ('sparse_strong', 'broad_weak', 'weak_forward', 'silent_forward')
RETAINED_FRACTION = .25
WEAK_FORWARD_FRACTION = .05
ROUTE_DOMAIN = 94129


def route_scales(network, units, arm):
    """Choose a fixed subset per graph and match its nominal budget within each area."""
    if arm == 'full_replay':
        return np.ones((2, len(units)))
    if arm in ('weak_forward', 'silent_forward'):
        fraction = WEAK_FORWARD_FRACTION if arm == 'weak_forward' else 0.
        return np.vstack((np.full(len(units), fraction), np.ones(len(units))))
    if arm not in ARMS:
        raise ValueError(f'Unknown route intervention {arm}')
    rng = np.random.default_rng(np.random.SeedSequence([int(network['graph_seed']), ROUTE_DOMAIN]))
    scale = np.zeros(len(units))
    for area in (0, 1):
        members = np.flatnonzero(network['area'][units] == area)
        kept = max(1, round(RETAINED_FRACTION * len(members)))
        chosen = rng.permutation(members)[:kept]
        scale[chosen if arm == 'sparse_strong' else members] = 1. if arm == 'sparse_strong' else kept / len(members)
    return np.stack((scale, scale))


class ScaledRelay(broad.RelayAftercurrent):
    """Track potential relay events and scale the forward and return commands by route."""

    def __init__(self, shape, dt, units, *args, scales, **kwargs):
        super().__init__(shape, dt, units, *args, return_enabled=False, **kwargs)
        self.route_scales = scales
        self.forward_scale = np.empty(len(units))
        self.forward_scale[self.partner] = scales[0]
        self.source_return_scale = np.broadcast_to(scales[1], shape)

    def advance(self, spikes, drive, step, visual):
        super().advance(spikes, drive, step, visual)
        self.packet_value *= self.forward_scale
        return_age = step - self.relay_step - self.return_delay
        receiving = (self.relay_step > 0) & (return_age >= 0) & (return_age < len(self.return_wave))
        self.packet_value[receiving] += self.return_wave[return_age[receiving]] * self.source_return_scale[receiving]
        age = step - self.packet_source
        compensate = (self.relay_step > 0) & (age >= self.outward_start) & (age < len(self.packet_wave))
        self.packet_value[compensate] += self.common_outward[age[compensate] - self.outward_start] * self.source_return_scale[compensate]

    def packed(self, cat):
        return dict(super().packed(cat), route_scales=self.route_scales)


def simulate(network, controls, *context, arm):
    p = context[0][0]
    units, partners = broad.same_area_permutation(network)
    scales = route_scales(network, units, arm)
    onset = round(-p.start_s / p.dt_s)
    finish = round((p.end_s - p.start_s) / p.dt_s)
    pulse = broad.initiation.waveform(p.dt_s, 'fast_packet')

    class ConfiguredRelay(ScaledRelay):
        def __init__(self, shape, dt, target, *args, **kwargs):
            np.testing.assert_array_equal(target, units)
            super().__init__(shape, dt, target, *args, partner=partners, scales=scales, pulse=pulse,
                             onset=onset, finish=finish, **kwargs)

    recovery = broad.initiation.recovery
    rebind = recovery.tail.adaptive.rescue.serial.inward.rebind
    configured = rebind(recovery.simulate, 'PersistentRecovery', ConfiguredRelay)
    return configured(network, controls, *context, arm='equal_charge_state')
