"""Recovering resources for hidden excitatory terminals, indexed by presynaptic source."""

import numpy as np


TERMINALS = ('direct_ff', 'ff_from_relay', 'direct_fb', 'fb_from_relay')
USE_FRACTION = .25
RECOVERY_S = .30
WINDOWS_S = (-.25, 0., .25, .50)


def terminal_indices(network):
    names = list(map(str, network['channel_names']))
    return tuple(names.index(name) for name in TERMINALS)


def archived_mean_scale(network, parameters, steps, trials, units):
    """Freeze each terminal source's expected multiplier under the intact synthetic train."""
    weights = network['active_weights_exc_ns']
    delay_steps = np.rint(network['channel_delays_s'] / parameters.dt_s).astype(int)
    end = round((parameters.end_s - parameters.start_s) / parameters.dt_s)
    scale = np.ones((weights.shape[0], weights.shape[2]))
    for channel in terminal_indices(network):
        for source in np.flatnonzero(np.any(weights[channel], axis=0)):
            selected = (units == source) & (steps + delay_steps[channel] < end)
            time, trial = steps[selected], trials[selected]
            if not len(time):
                continue
            order = np.lexsort((time, trial))
            total = 0.
            previous_trial, previous_step, state = -1, 0, 1.
            for current_trial, current_step in zip(trial[order], time[order], strict=True):
                available = 1.
                if current_trial == previous_trial:
                    gap = (current_step - previous_step) * parameters.dt_s
                    available = 1. - (1. - state) * np.exp(-gap / RECOVERY_S)
                total += available
                state = (1. - USE_FRACTION) * available
                previous_trial, previous_step = current_trial, current_step
            scale[channel, source] = total / len(time)
    return scale


class TerminalTransmission:
    """Apply normalized event amplitudes at the instant each mapped terminal receives a spike."""

    def __init__(self, network, parameters, nsteps, n_trials, mode, static_scale):
        if mode not in ('depression', 'static'):
            raise ValueError('Unknown terminal transmission mode')
        exc = network['active_weights_exc_ns']
        selected = terminal_indices(network)
        if np.any(network['active_weights_inh_ns'][list(selected)]):
            raise ValueError('The terminal hypothesis requires excitatory pathways')
        active = np.zeros((exc.shape[0], exc.shape[2]), bool)
        active[list(selected)] = np.any(exc[list(selected)], axis=1)
        self.channels = frozenset(np.flatnonzero(active.any(axis=1)))
        self.dynamic = mode == 'depression'
        if (static_scale is None) != self.dynamic:
            raise ValueError('Only the static arm requires fixed source multipliers')
        self.scale = np.ones(active.shape) if self.dynamic else np.asarray(static_scale, dtype=float)
        if (self.scale.shape != active.shape or not np.isfinite(self.scale).all()
                or np.any(self.scale <= 0.) or np.any(self.scale > 1.) or np.any(self.scale[~active] != 1.)):
            raise ValueError('Terminal source scale has invalid values or support')
        self.active = active
        self.last = {c: np.zeros((n_trials, exc.shape[2]), dtype=np.int32) for c in self.channels} if self.dynamic else {}
        self.post = {c: np.ones(self.last[c].shape) for c in self.last}
        self.decay = parameters.dt_s / RECOVERY_S
        self.count = np.zeros(active.shape, dtype=np.int64)
        self.total_scale = np.zeros(active.shape)
        self.phase_jump = np.zeros((len(WINDOWS_S) - 1, *active.shape))
        self.phase = np.full(nsteps, -1, dtype=np.int8)
        endpoints = np.ceil((np.asarray(WINDOWS_S) - parameters.start_s) / parameters.dt_s - 1e-9).astype(int)
        for index, (low, high) in enumerate(zip(endpoints[:-1], endpoints[1:], strict=True)):
            self.phase[max(0, low):max(0, high)] = index

    def signal(self, channel, sources, emitted, step):
        trial, column = np.nonzero(emitted & self.active[channel, sources])
        if not trial.size:
            return emitted
        source = sources[column]
        if self.dynamic:
            last, post = self.last[channel], self.post[channel]
            multiplier = 1. - (1. - post[trial, source]) * np.exp(-(step - last[trial, source]) * self.decay)
            last[trial, source] = step
            post[trial, source] = (1. - USE_FRACTION) * multiplier
        else:
            multiplier = self.scale[channel, source]
        self.count[channel] += np.bincount(source, minlength=self.count.shape[1])
        self.total_scale[channel] += np.bincount(source, weights=multiplier, minlength=self.count.shape[1])
        amplitude = np.zeros(emitted.shape)
        amplitude[trial, column] = multiplier
        return amplitude

    def record(self, channel, targets, total, step):
        phase = self.phase[step]
        if phase >= 0:
            self.phase_jump[phase, channel, targets] += total

    def packed(self):
        return dict(terminal_scale_by_channel_source=self.scale, terminal_arrival_count=self.count,
                    terminal_arrival_scale_sum=self.total_scale, terminal_phase_jump_ns=self.phase_jump,
                    terminal_depression_enabled=np.asarray(self.dynamic))
