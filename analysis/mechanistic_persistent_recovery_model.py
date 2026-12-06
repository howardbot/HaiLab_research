"""Compare transient and persistent inward recovery after the 50 ms gate."""

import numpy as np

import mechanistic_recovery_tail50_model as tail


BASE = 'added_tail'
MODES = ('transient_state', 'persistent_state', 'equal_charge_state')
RISE_S = .005
TRANSIENT_TAU_S = .007
PERSISTENT_TAU_S = .024
GAIN = .90


def recovery_profile(dt, mode, steps):
    """Return the sampled waveform and complete discrete charge per pA of source peak."""
    if mode not in MODES:
        raise ValueError(f'Unknown recovery state: {mode}')
    rise = round(RISE_S / dt)
    if rise < 1 or not np.isclose(rise * dt, RISE_S, rtol=0., atol=1e-12):
        raise ValueError('Recovery rise must fit the simulation grid')
    ramp = .5 - .5 * np.cos(np.pi * np.arange(rise) / rise)
    tau = TRANSIENT_TAU_S if mode == 'transient_state' else PERSISTENT_TAU_S
    transient_mass = ramp.sum() - 1. / np.expm1(-dt / TRANSIENT_TAU_S)
    mass = ramp.sum() - 1. / np.expm1(-dt / tau)
    scale = GAIN * (transient_mass / mass if mode == 'equal_charge_state' else 1.)
    decay = np.exp(-np.arange(max(0, steps - rise)) * dt / tau)
    return scale * np.r_[ramp, decay][:steps], scale * mass * dt


class PersistentRecovery(tail.Tail50Recovery):
    """Continue an existing recovery episode only while its source remains quiet."""

    def __init__(self, shape, dt, units, *args, persistent_mode, n_steps, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        self.persist_offset = self.tail50_offset + self.tail50_wave.shape[1]
        self.persist_wave, _ = recovery_profile(dt, persistent_mode, n_steps + 1)
        self.persist_gap_peak = self.adaptive_wave.max(axis=1)
        self.persistent_deliveries = []

    def advance(self, spikes, drive, step, visual):
        super().advance(spikes, drive, step, visual)
        age = step - self.slow_start - self.persist_offset
        active = (self.slow_start > 0) & (age >= 0)
        self.slow_value[active] = self.persist_gap_peak[self.slow_gap[active]] * self.persist_wave[age[active]]
        opened = active & (age == 0)
        trial, unit = np.nonzero(opened)
        if len(trial):
            anchor = step - self.persist_offset - self.slow_wait
            self.persistent_deliveries.append(np.column_stack((np.full(len(trial), step), trial, self.units[unit],
                                                               np.full(len(trial), anchor), self.slow_gap[opened])))

    def packed(self, cat):
        rows = np.concatenate(self.persistent_deliveries).astype(np.int32) if self.persistent_deliveries else np.empty((0, 5), np.int32)
        return dict(super().packed(cat), persistent_deliveries=rows)


def simulate(network, controls, *context, arm):
    if arm not in MODES:
        return tail.simulate(network, controls, *context, arm=arm)
    p = context[0][0]
    steps = round((p.end_s - p.start_s) / p.dt_s)

    class ConfiguredRecovery(PersistentRecovery):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, persistent_mode=arm, n_steps=steps, **kwargs)

    configured = tail.adaptive.rescue.serial.inward.rebind(tail.simulate, 'Tail50Recovery', ConfiguredRecovery)
    return configured(network, controls, *context, arm=BASE)
