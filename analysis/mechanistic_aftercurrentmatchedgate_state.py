"""Assign a fixed waveform at launch using a frozen phase-specific routing plan."""

import numpy as np

import mechanistic_marginalburst_model as marginal
from mechanistic_aftercurrentmatchedgate_calibration import (
    event_hash, local_selected, phase_edges_start_ticks, uniform_selected,
)
from mechanistic_resourcerecovery_model import RESOURCE_RETAINED, ResourceAftercurrent


class PhaseMatchedAftercurrent(ResourceAftercurrent):
    """Maintain two waveform banks and one resource stock per trial and unit."""

    def __init__(self, shape, dt, units, peak_pa, refractory_s, earlier, plan, start_s, area_by_unit, mode):
        if mode not in ('local', 'uniform'):
            raise ValueError('Expected a local-input or uniform selector')
        super().__init__(shape, dt, units, peak_pa, refractory_s)
        self.earlier = earlier
        self.mode = mode
        self.area = area_by_unit
        self.phase_edges = phase_edges_start_ticks(start_s, dt)
        self.share = plan['share_by_bin_area']
        self.thresholds = plan['threshold_pa_by_bin_area']
        self.tie_enabled = plan['tie_enabled_by_bin_area']
        self.tie_hash_upper = plan['tie_hash_upper_by_bin_area']
        self.uniform_hash_upper = plan['uniform_hash_upper_by_bin_area']
        self.hash_seed = plan['hash_seed']
        self.early_state = np.zeros((3, *shape))
        self.early_decay = np.exp(-dt / np.asarray(earlier.taus_s))[:, None, None]
        self.early_samples = []
        self.trigger_selectors = []
        self.trigger_synaptic_drive = []
        self.trigger_phase = []
        self.trigger_draw = []

    def select(self, step, trial, unit, local_drive, visual_drive):
        start_tick = step - 1
        phase = np.searchsorted(self.phase_edges, start_tick, side='right') - 1
        within_phase = 0 <= phase < len(self.share)
        eligible = within_phase & (visual_drive[unit] > 0.)
        source_unit = self.units[unit]
        mark = event_hash(step, trial, source_unit, self.hash_seed)
        draw = (mark >> np.uint64(11)).astype(np.float64) * (2. ** -53)
        earlier = np.zeros(len(trial), dtype=bool)
        if within_phase:
            area = self.area[unit]
            if self.mode == 'local':
                cutoff = self.thresholds[phase, area]
                earlier = eligible & local_selected(local_drive, cutoff, self.tie_enabled[phase, area],
                                                    self.tie_hash_upper[phase, area], mark)
            else:
                earlier = eligible & uniform_selected(self.share[phase, area], self.uniform_hash_upper[phase, area], mark)
        return earlier, np.where(eligible, phase, -1), draw

    def advance(self, spikes, drive, step, synaptic_drive, visual_drive):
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
            earlier, phase, draw = self.select(step, trial, unit, local_drive, visual_drive)
            jump = np.where(earlier, self.jump_pa * self.earlier.jump_scale, self.jump_pa) * fraction * available
            self.events.append((np.full(len(trial), step, np.int32), trial.astype(np.int32),
                                self.units[unit].astype(np.int16), drive_at_spike, gap[triggered], jump))
            self.recruited_resource.append(available)
            self.trigger_selectors.append(earlier)
            self.trigger_synaptic_drive.append(local_drive)
            self.trigger_phase.append(phase)
            self.trigger_draw.append(draw)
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
                    aftercurrent_matched_phase_bin=cat(self.trigger_phase, np.int8),
                    aftercurrent_matched_uniform_draw=cat(self.trigger_draw, float),
                    aftercurrent_matched_selection_mode=np.asarray(self.mode))
