"""Controlled V3A-to-CIP routes on an archived conductance network."""

import numpy as np

from mechanistic_lif_crossarea import CHANNEL_NAMES, DELAYS_S, STRENGTHS_NS


ROUTES = ('shared_only', 'direct_v3a_to_cip', 'relay_v3a_to_cip')


def configure_route(network, route, *, strength_ns=2.4, common_strength_ns=2.4):
    """Build an active route using the archive's masks, local weights, and drives.

    Every arm has the same common input. Inactive relay input legs keep the
    precursor's weak budget as in the cross-area model. Each active forward
    leg uses the same conductance budget and its archived delay. All entries
    are in target-by-source order within a channel.
    """
    if route not in ROUTES:
        raise ValueError(f'Unknown V3A perturbation route: {route}')
    if not np.all(np.isfinite([strength_ns, common_strength_ns])) or min(strength_ns, common_strength_ns) <= 0:
        raise ValueError('Forward and common-input budgets must be positive and finite')
    if (tuple(network['channel_names']) != CHANNEL_NAMES
            or not np.array_equal(network['channel_delays_s'], DELAYS_S)):
        raise ValueError('Archive channels and delays must match the cross-area precursor')

    budgets = dict(
        ff_to_relay=STRENGTHS_NS[0],
        fb_to_relay=STRENGTHS_NS[0],
        common_to_cip=common_strength_ns,
        common_to_v3a=common_strength_ns,
    )
    if route == 'direct_v3a_to_cip':
        budgets['direct_ff'] = strength_ns
    elif route == 'relay_v3a_to_cip':
        budgets.update(ff_to_relay=strength_ns, ff_from_relay=strength_ns)

    configured = dict(network)
    for kind in ('exc', 'inh'):
        nominal = network[f'weights_{kind}_ns']
        active_key = f'active_weights_{kind}_ns'
        active = np.zeros_like(nominal)
        active[:2] = network[active_key][:2]
        for channel, name in enumerate(CHANNEL_NAMES[2:], start=2):
            active[channel] = nominal[channel] * budgets.get(name, 0.0)
        configured[active_key] = active
    return configured
