"""Change only the modeled inhibitory cells' inward spike aftercurrent."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

import mechanistic_postspike_drive_model as parent


quiet, rebind = parent.quiet, parent.deferred.rebind
burst = quiet.burst
INHERITED_TAU_S = burst.recovery.PHASIC_IN_TAU_S
MODES = ('faster_decay', 'charge_matched_amplitude')


def post_release_charge_ratio(dt, refractory, tau):
    """Ratio of isolated inward charge accessible after I-cell voltage clamp."""
    steps = round(refractory / dt)
    return float(np.exp(steps * dt * (1. / INHERITED_TAU_S - 1. / tau))
                 * np.expm1(-dt / INHERITED_TAU_S) / np.expm1(-dt / tau))


@lru_cache(maxsize=1)
def editable_solver():
    path, source = burst.recovery_source()
    changes = {
        b'phasic_in_decay = np.exp(-p.dt_s / PHASIC_IN_TAU_S)':
            b'phasic_in_decay = np.exp(-p.dt_s / PHASIC_APPLIED_IN_TAU_S)',
        b'phasic_in[i_trigger] += jump':
            b'phasic_in[i_trigger] += jump * PHASIC_APPLIED_IN_AMPLITUDE',
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise ValueError(f'Unexpected frozen inhibitory current source: {old!r}')
        source = source.replace(old, new)
    configured = SimpleNamespace(**vars(burst))
    configured.recovery_source = lambda: (path, source)
    return rebind(quiet.solver.__wrapped__, 'burst', configured)()


def simulate(network, controls, setup, background, outward, held, e_fraction, tau, mode):
    if mode not in MODES or not 0. < tau <= INHERITED_TAU_S:
        raise ValueError('Expected a known inward treatment and a positive shortened decay')
    p = setup[0]
    if mode == 'faster_decay':
        applied_tau, amplitude = tau, 1.
    else:
        applied_tau = INHERITED_TAU_S
        amplitude = post_release_charge_ratio(p.dt_s, p.refractory_s, tau)
    solver = rebind(editable_solver(), 'PHASIC_APPLIED_IN_TAU_S', applied_tau)
    solver = rebind(solver, 'PHASIC_APPLIED_IN_AMPLITUDE', amplitude)
    local_quiet = SimpleNamespace(**vars(quiet))
    local_quiet.solver = lambda: solver
    local_quiet.simulate = rebind(quiet.simulate, 'solver', local_quiet.solver)
    configured = rebind(parent.simulate, 'quiet', local_quiet)
    if e_fraction == 1.:
        raise ValueError('This experiment requires an active inherited E-cell intervention')
    result = configured(network, controls, setup, background, outward['jump_ns'], outward['dc_pa'],
                        held['hold_s'], held['gain'], 'protect_first', e_fraction)
    return dict(result, inhibitory_treatment=dict(tau_s=applied_tau, amplitude_fraction=amplitude))
