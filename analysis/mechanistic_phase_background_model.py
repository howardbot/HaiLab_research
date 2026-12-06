"""Change the sharing of fast current as visual drive recruits the network."""

import numpy as np

from mechanistic_fast_background_model import FAST_TAU_S, FastCurrent, driven_solver, recovery, simulate as frozen_simulate


REGIONAL_TAU_S = .150
REGIONAL_SEED_OFFSET = 51000011


class BackgroundCurrent:
    def __init__(self, parameters, pulses, network, controls, rms_pa, shared, post_scale, regional_rms_pa):
        dt = parameters.dt_s
        area = network['observed_area']
        trials, seed = controls['n_trials'], controls['seed']
        self.fast = FastCurrent(dt, trials, seed, area, rms_pa, shared) if rms_pa else None
        self.regional = None
        if regional_rms_pa:
            self.regional = FastCurrent(dt, trials, seed + REGIONAL_SEED_OFFSET, area, regional_rms_pa, False)
            self.regional.decay = np.exp(-dt / REGIONAL_TAU_S)
            self.regional.innovation = regional_rms_pa * np.sqrt(1 - self.regional.decay ** 2)
        self.gate = None
        if self.fast is not None and shared and post_scale < 1:
            profile = recovery.regional.vector_profiles(parameters, pulses, controls['mechanism'], controls['tau_by_area'])
            rise = np.clip(profile['rise'][:-1].mean(axis=1), 0., 1.)
            self.gate = 1. - (1. - post_scale) * rise
            self.other = np.sqrt(1. - self.gate ** 2)
            self.columns = area
        self.step = 0

    def next(self):
        fast = 0.
        if self.fast is not None:
            if self.gate is None:
                fast = self.fast.next()
            else:
                self.fast.state *= self.fast.decay
                self.fast.state += self.fast.innovation * self.fast.rng.standard_normal(self.fast.state.shape)
                state = self.fast.state
                v3a = (self.gate[self.step] * state[:, 0] + self.other[self.step] * state[:, 1])
                fast = np.column_stack((state[:, 0], v3a))[:, self.columns]
        self.step += 1
        return fast if self.regional is None else fast + self.regional.next()


def simulate(network, parameters, pulses, *, rms_pa, shared, post_scale=1., regional_rms_pa=0., **controls):
    if (not np.isfinite([rms_pa, regional_rms_pa, post_scale]).all()
            or min(rms_pa, regional_rms_pa) < 0 or not 0 <= post_scale <= 1):
        raise ValueError('Use finite nonnegative current RMS and a post-stimulus correlation between zero and one')
    if regional_rms_pa == 0 and (rms_pa == 0 or post_scale == 1. or not shared):
        return frozen_simulate(network, parameters, pulses, rms_pa=rms_pa, shared=shared, **controls)
    current = BackgroundCurrent(parameters, pulses, network, controls, rms_pa, shared, post_scale, regional_rms_pa)
    return driven_solver()(network, parameters, pulses, fast_current=current, **controls)
