"""Add conductance-matched outward pulses after an emitted 1–2 ms doublet."""

from types import SimpleNamespace

import numpy as np

import mechanistic_recovery_latency_model as latency


serial = latency.serial
BASE = 'history_early'
PROFILES = {'compact_shunt': (.0025, .0045, 24.), 'extended_shunt': (.0025, .0065, 12.)}


class DoubletOutward(serial.TimedOutward):
    """Keep the prior serial shunt and add a separate window after fast pairs."""

    def __init__(self, original, root, dt, delay_s, *, treatment, **kwargs):
        super().__init__(original, root, dt, delay_s, **kwargs)
        start, end, peak = PROFILES[treatment]
        self.doublet_start, self.doublet_end = np.rint(np.array([start, end]) / dt).astype(int)
        np.testing.assert_allclose(np.array([self.doublet_start, self.doublet_end]) * dt, (start, end), rtol=0., atol=1e-12)
        width = self.doublet_end - self.doublet_start
        self.doublet_envelope = peak * np.sin(np.pi * (np.arange(width) + .5) / width) ** 2
        self.doublet_step = np.zeros_like(self.last)
        self.doublet_gap = np.zeros_like(self.last)
        self.doublet_value = np.zeros_like(self.state)
        self.doublet_anchors = []
        self.doublet_onsets = []

    def record(self, book, trial, column):
        if len(trial):
            book.append(np.column_stack((self.doublet_step[trial, column], trial,
                                         self.root.observed_e[column], self.doublet_gap[trial, column])))

    def update(self, fired, step):
        fresh = self.root.quiet.last[:, self.root.observed_e] == step
        before = self.last[fresh]
        gaps = step - before
        super().update(fired, step)
        self.doublet_step[fresh] = 0
        trial, unit = np.nonzero(fresh)
        targets = (step >= self.serial_visual_onset) & (before > 0) & (gaps >= self.one) & (gaps < self.two)
        t, u = trial[targets], unit[targets]
        self.doublet_step[t, u] = step
        self.doublet_gap[t, u] = gaps[targets]
        self.record(self.doublet_anchors, t, u)

        self.doublet_value.fill(0.)
        if step >= self.serial_finish:
            return
        age = step + 1 - self.doublet_step
        active = (self.doublet_step > 0) & (age >= self.doublet_start) & (age < self.doublet_end)
        self.doublet_value[active] = self.doublet_envelope[age[active] - self.doublet_start]
        self.record(self.doublet_onsets, *np.nonzero(active & (age == self.doublet_start)))

    @property
    def value(self):
        return super().value + self.doublet_value

    def packed(self):
        events = {key: np.concatenate(book).astype(np.int32) if book else np.empty((0, 4), np.int32)
                  for key, book in (('doublet_anchors', self.doublet_anchors), ('doublet_onsets', self.doublet_onsets))}
        return dict(super().packed(), **events)


def simulate(network, controls, *context, arm):
    if arm not in PROFILES:
        return latency.simulate(network, controls, *context, arm=arm)

    class ConfiguredDoublet(DoubletOutward):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, treatment=arm, **kwargs)

    rebind = serial.inward.rebind
    configured_serial = SimpleNamespace(**vars(serial))
    configured_serial.simulate = rebind(serial.simulate, 'TimedOutward', ConfiguredDoublet)
    configured = rebind(latency.simulate, 'serial', configured_serial)
    return configured(network, controls, *context, arm=BASE)
