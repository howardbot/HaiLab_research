"""Prime a finite inward current on the first spike after a gap."""

import numpy as np

import mechanistic_persistent_recovery_model as recovery


ARMS = ('spread_current', 'fast_packet')
QUIET_S = .008
BEGIN_S = .0018
INWARD_END = {'spread_current': .0138, 'fast_packet': .0058}
OUTWARD_S = (.014, .034)
CHARGE_PC = 2.


def waveform(dt, arm):
    """Use the same sampled inward and compensating outward charge in both arms."""
    edges = np.array([BEGIN_S, INWARD_END[arm], *OUTWARD_S])
    lo, hi, down, end = np.rint(edges / dt).astype(int)
    np.testing.assert_allclose(np.array([lo, hi, down, end]) * dt, edges, atol=1e-12, rtol=0.)
    value = np.zeros(end)
    for first, last, charge in ((lo, hi, CHARGE_PC), (down, end, -CHARGE_PC)):
        envelope = np.sin(np.pi * (np.arange(last - first) + .5) / (last - first)) ** 2
        value[first:last] = charge * envelope / (dt * envelope.sum())
    return value


class BurstInitiation(recovery.PersistentRecovery):
    """Spend one complete pulse per admission on the emitting model E cell."""

    def __init__(self, shape, dt, units, *args, pulse, onset, finish, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        self.packet_wave = pulse
        self.packet_quiet = round(QUIET_S / dt)
        self.packet_onset = onset
        self.packet_last_admission = finish - len(pulse)
        self.packet_source = np.zeros(shape, dtype=np.int32)
        self.packet_value = np.zeros(shape)
        self.packet_anchors = []

    def advance(self, spikes, drive, step, visual):
        if self.packet_onset <= step <= self.packet_last_admission and spikes.any():
            trial, col = np.nonzero(spikes)
            previous = self.last_step[spikes]
            source = self.packet_source[spikes]
            ready = (source == 0) | (step - source >= len(self.packet_wave))
            admit = ready & ((previous == 0) | (step - previous >= self.packet_quiet))
            if admit.any():
                trial, col = trial[admit], col[admit]
                self.packet_source[trial, col] = step
                self.packet_anchors.append(np.column_stack((np.full(len(trial), step), trial,
                                                            self.units[col], previous[admit])))
        super().advance(spikes, drive, step, visual)
        age = step - self.packet_source
        active = (self.packet_source > 0) & (age < len(self.packet_wave))
        self.packet_value.fill(0.)
        self.packet_value[active] = self.packet_wave[age[active]]

    def current(self):
        return super().current() + self.packet_value

    def packed(self, cat):
        rows = np.concatenate(self.packet_anchors) if self.packet_anchors else np.empty((0, 4))
        return dict(super().packed(cat), packet_anchors=rows.astype(np.int32))


def simulate(network, controls, *context, arm):
    p = context[0][0]
    onset = round(-p.start_s / p.dt_s)
    finish = round((p.end_s - p.start_s) / p.dt_s)
    pulse = waveform(p.dt_s, arm)

    class ConfiguredBurst(BurstInitiation):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, pulse=pulse, onset=onset, finish=finish, **kwargs)

    rebind = recovery.tail.adaptive.rescue.serial.inward.rebind
    configured = rebind(recovery.simulate, 'PersistentRecovery', ConfiguredBurst)
    return configured(network, controls, *context, arm='equal_charge_state')
