"""Draw fresh connectivity while retaining the frozen per-cell model settings."""

from dataclasses import replace

import numpy as np

import mechanistic_lif as lif
import mechanistic_lif_crossarea as crossarea
from mechanistic_v3a_perturbation_routes import ROUTES, configure_route


def build_matched_graph(template, parameters, graph_seed):
    """Sample the original graph generators at an exact, fresh seed.

    Conditioning the local graph on the template's cell types preserves the
    alignment of current vectors and any per-cell refractory map. The incoming
    template may retain those maps directly or use them as simulation controls.
    The returned graph starts with the shared-only route active.
    """
    graph_seed = int(graph_seed)
    if graph_seed == int(template['graph_seed']):
        raise ValueError('A matched graph requires a seed distinct from the template')

    n_observed = template['n_observed']
    counts = template['observed_counts']
    # Unit conductances expose the sampled adjacency independently of the
    # generator's temporary E/I assignment, even with a zero model weight.
    unit_parameters = replace(parameters, local_exc_ns=1.0, local_inh_ns=1.0)
    parent = lif.build_network(*counts, unit_parameters, seed=graph_seed)
    inhibitory = template['inhibitory'][:n_observed]
    local = (parent['weights_exc_ns'][0] > 0) | (parent['weights_inh_ns'][0] > 0)
    parent['labels'] = template['labels'][:n_observed]
    parent['inhibitory'] = inhibitory
    parent['weights_exc_ns'][0] = local * (~inhibitory) * parameters.local_exc_ns
    parent['weights_inh_ns'][0] = local * inhibitory * parameters.local_inh_ns

    fresh = crossarea.build_network(
        parent, parameters, seed=graph_seed, hidden_currents=template['hidden_currents']
    )
    for key in ('area', 'observed_area', 'inhibitory', 'readout_indices', 'observed_counts',
                'hidden_pool_indices', 'labels', 'channel_names', 'channel_delays_s'):
        if not np.array_equal(fresh[key], template[key]):
            raise ValueError(f'Incompatible matched graph template: {key}')

    result = dict(template, graph_seed=graph_seed)
    for key in ('weights_exc_ns', 'weights_inh_ns'):
        result[key] = fresh[key]
        result['active_' + key] = fresh[key]
    return configure_route(result, ROUTES[0])


def has_forward_routes(network):
    """Check support for both forward routes and common input using masks only."""
    indices = dict(zip(network['channel_names'], range(len(network['channel_names'])), strict=True))
    weights = network['weights_exc_ns']
    observed = network['readout_indices']
    observed_area = network['observed_area']
    cip = observed[observed_area == 0]
    v3a = observed[observed_area == 1]
    v3a_e = v3a[~network['inhibitory'][v3a]]
    _, projector, relay, _, common = network['hidden_pool_indices']

    def edges(name, targets, sources):
        return weights[indices[name]][np.ix_(targets, sources)] > 0

    driven_projectors = edges('latent_local', projector, v3a_e).any(axis=1)
    direct = edges('direct_ff', cip, projector) @ driven_projectors
    driven_relay = edges('ff_to_relay', relay, projector) @ driven_projectors
    indirect = edges('ff_from_relay', cip, relay) @ driven_relay
    return bool(direct.any() and indirect.any()
                and edges('common_to_cip', cip, common).any()
                and edges('common_to_v3a', v3a, common).any())
