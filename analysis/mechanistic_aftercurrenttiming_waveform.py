"""Discrete charge matching for shifted resource-dependent aftercurrent waveforms."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from mechanistic_clockrefine_model import ARCHIVED_REFRACTORY_S, COARSE_DT_S
from mechanistic_marginalburst_model import (
    COMPENSATION_DECAY_S, CURRENT_DECAY_S, CURRENT_RISE_S, IsolatedAftercurrent,
)


REFERENCE_TAUS_S = (CURRENT_RISE_S, CURRENT_DECAY_S, COMPENSATION_DECAY_S)


@dataclass(frozen=True)
class Waveform:
    taus_s: tuple[float, float, float]
    outward_ratio: float
    jump_scale: float
    post_ref_charge_pa_s: tuple[float, float]


def tail_components(taus, dt, refractory):
    tau = np.asarray(taus)
    start = int(np.ceil(refractory / dt - 1e-12))
    stop = start + int(np.ceil(40 * tau.max() / dt))
    kernel = np.exp(-dt * np.arange(start, stop)[:, None] / tau)
    full_integrals = dt * np.exp(-dt * start / tau) / -np.expm1(-dt / tau)
    return kernel[:, 1] - kernel[:, 0], kernel[:, 2] - kernel[:, 0], full_integrals


def charges(components, ratio):
    inward, outward, integral = components
    positive_samples = np.maximum(inward - ratio * outward, 0.).sum()
    signed = (integral[1] - integral[0]) - ratio * (integral[2] - integral[0])
    return positive_samples, signed


def match(dt, refractory, reference_peak, speed):
    """Match the two signed lobes from the first fully released integration step."""
    archived = IsolatedAftercurrent((0, 0), COARSE_DT_S, np.empty(0), reference_peak, ARCHIVED_REFRACTORY_S)
    positive, signed = charges(tail_components(REFERENCE_TAUS_S, dt, refractory), archived.outward_ratio)
    ref_positive = dt * positive
    ref_negative = ref_positive - signed
    reference = np.asarray([ref_positive, ref_negative]) * archived.jump_pa
    if speed == 1.:
        return Waveform(REFERENCE_TAUS_S, archived.outward_ratio, 1., tuple(reference))
    taus = (speed * CURRENT_RISE_S, speed * CURRENT_DECAY_S, COMPENSATION_DECAY_S)
    components = tail_components(taus, dt, refractory)

    def residual(ratio):
        rows, integral = charges(components, ratio)
        pos = dt * rows
        return (pos - integral) * ref_positive - ref_negative * pos

    ratio = brentq(residual, 0., 1., xtol=1e-14)
    rows, integral = charges(components, ratio)
    scale = ref_positive / (dt * rows)
    candidate = np.asarray([dt * rows, dt * rows - integral]) * archived.jump_pa * scale
    np.testing.assert_allclose(candidate, reference, rtol=1e-10, atol=1e-10)
    return Waveform(taus, ratio, scale, tuple(candidate))
