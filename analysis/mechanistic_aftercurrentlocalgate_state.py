"""Route each resource-triggered aftercurrent to a wave based on the cell’s recent synaptic drive."""

import numpy as np

import mechanistic_marginalburst_model as marginal
from mechanistic_resourcerecovery_model import RESOURCE_RETAINED, ResourceAftercurrent


THRESHOLD_PA = 30.


class LocalSynapticAftercurrent(ResourceAftercurrent):
    """Maintain two waveform banks and one resource stock per trial and unit."""

    def __init__(self, shape, dt, units, peak_pa, refractory_s, earlier, threshold):
        super().__init__(shape, dt, units, peak_pa, refractory_s)
        self.earlier = earlier
        self.threshold = threshold
        self.early_state = np.zeros((3, *shape))
        self.early_decay = np.exp(-dt / np.asarray(earlier.taus_s))[:, None, None]
        self.early_samples = []
        self.trigger_selectors = []
        self.trigger_synaptic_drive = []

    def advance(self, spikes, drive, step, synaptic_drive):
        gap = step - self.last_step
        triggered = spikes & (drive >= marginal.DRIVE_MIN)
        self.rise *= self.rise_factor
        self.inward *= self.inward_factor
        self.outward *= self.outward_factor
        self.early_state *= self.early_decay
        if spikes.any():
            self.resource[spikes] = 1. - (1. - self.resource[spikes]) * np.exp(-gap[spikes] * self.dt_over_tau)
        if triggered.any():
            trial, unit = np.nonzero(triggered)
            drive_at_spike = drive[triggered]
            fraction = 1. - (1. - marginal.MIN_AMPLITUDE_FRACTION) * np.exp(
                -(drive_at_spike - marginal.DRIVE_MIN) / marginal.MARGINAL_DRIVE_SCALE)
            available = self.resource[triggered]
            local_drive = synaptic_drive[triggered]
            earlier = local_drive >= self.threshold
            jump = np.where(earlier, self.jump_pa * self.earlier.jump_scale, self.jump_pa) * fraction * available
            self.events.append((np.full(len(trial), step, np.int32), trial.astype(np.int32),
                                self.units[unit].astype(np.int16), drive_at_spike, gap[triggered], jump))
            self.recruited_resource.append(available)
            self.trigger_selectors.append(earlier)
            self.trigger_synaptic_drive.append(local_drive)
            t, u = trial[~earlier], unit[~earlier]
            self.rise[t, u] += jump[~earlier]
            self.inward[t, u] += jump[~earlier]
            self.outward[t, u] += jump[~earlier]
            self.early_state[:, trial[earlier], unit[earlier]] += jump[earlier][None, :]
            self.resource[triggered] *= RESOURCE_RETAINED
        self.last_step[spikes] = step

    def current(self):
        rise, inward, outward = self.early_state
        return super().current() + (inward - rise - self.earlier.outward_ratio * (outward - rise))

    def capture(self):
        super().capture()
        self.early_samples.append(self.early_state[:, 0].copy())

    def packed(self, cat):
        return dict(super().packed(cat),
                    aftercurrent_state_uses_earlier=cat(self.trigger_selectors, bool),
                    aftercurrent_local_trigger_drive_pa=cat(self.trigger_synaptic_drive, float),
                    aftercurrent_state_earlier_trace=np.asarray(self.early_samples),
                    aftercurrent_state_earlier_final=self.early_state,
                    aftercurrent_state_earlier_taus_s=np.asarray(self.earlier.taus_s),
                    aftercurrent_state_earlier_jump_scale=np.asarray(self.earlier.jump_scale),
                    aftercurrent_state_earlier_outward_ratio=np.asarray(self.earlier.outward_ratio),
                    aftercurrent_local_threshold_pa=np.asarray(self.threshold))
