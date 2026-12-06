"""Send an initiating spike through a distinct local model E neuron."""

import numpy as np

import mechanistic_burst_initiation_model as initiation
from mechanistic_doublet_recovery_model import same_area_permutation


ARMS = ('forward_only', 'relay_packet')
FORWARD_S = (.0006, .0026)
RELAY_DEADLINE_S = .003
RETURN_DELAY_S = .0011


class RelayAftercurrent(initiation.BurstInitiation):
    """Keep the forward input in both arms, gate a return on an actual partner spike."""

    def __init__(self, shape, dt, units, *args, partner, return_enabled, **kwargs):
        super().__init__(shape, dt, units, *args, **kwargs)
        self.partner = partner
        edges = np.array([*FORWARD_S, RELAY_DEADLINE_S, RETURN_DELAY_S, initiation.BEGIN_S,
                          initiation.INWARD_END['fast_packet'], initiation.OUTWARD_S[0]])
        steps = np.rint(edges / dt).astype(int)
        np.testing.assert_allclose(steps * dt, edges, rtol=0., atol=1e-12)
        self.forward_start, forward_end, self.deadline, self.return_delay, lo, hi, self.outward_start = steps
        width = forward_end - self.forward_start
        forward = np.sin(np.pi * (np.arange(width) + .5) / width) ** 2
        self.forward_wave = forward * (initiation.CHARGE_PC / (dt * forward.sum()))
        self.return_wave = self.packet_wave[lo:hi]
        self.common_outward = self.packet_wave[self.outward_start:]
        self.return_enabled = return_enabled
        self.relay_step = np.zeros(shape, dtype=np.int32)
        self.relay_journal = []

    def advance(self, spikes, drive, step, visual):
        super().advance(spikes, drive, step, visual)
        newly_admitted = self.packet_source == step
        self.relay_step[newly_admitted] = 0
        age = step - self.packet_source
        active = self.packet_source > 0
        # Leave the episode active after a source spike so charge cannot depend on return outcome.
        emits = (active & (age > self.forward_start) & (age <= self.deadline)
                 & (self.relay_step == 0) & spikes[:, self.partner])
        trial, source = np.nonzero(emits)
        if len(trial):
            self.relay_step[emits] = step
            self.relay_journal.append(np.column_stack((self.packet_source[emits], trial, self.units[source],
                                                       self.units[self.partner[source]], np.full(len(trial), step))))

        self.packet_value.fill(0.)
        forward = active & (age >= self.forward_start) & (age < self.forward_start + len(self.forward_wave))
        t, u = np.nonzero(forward)
        self.packet_value[t, self.partner[u]] = self.forward_wave[age[forward] - self.forward_start]
        outward = active & (age >= self.outward_start) & (age < len(self.packet_wave))
        t, u = np.nonzero(outward)
        self.packet_value[t, self.partner[u]] += self.common_outward[age[outward] - self.outward_start]

        if self.return_enabled:
            return_age = step - self.relay_step - self.return_delay
            receiving = (self.relay_step > 0) & (return_age >= 0) & (return_age < len(self.return_wave))
            self.packet_value[receiving] += self.return_wave[return_age[receiving]]
            compensating = outward & (self.relay_step > 0)
            self.packet_value[compensating] += self.common_outward[age[compensating] - self.outward_start]

    def packed(self, cat):
        rows = np.concatenate(self.relay_journal) if self.relay_journal else np.empty((0, 5))
        return dict(super().packed(cat), relay_spikes=rows.astype(np.int32),
                    relay_routes=np.column_stack((self.units, self.units[self.partner])))


def simulate(network, controls, *context, arm):
    if arm not in ARMS:
        raise ValueError(f'Unknown relay arm {arm}')
    p = context[0][0]
    units, partner = same_area_permutation(network)
    pulse = initiation.waveform(p.dt_s, 'fast_packet')
    onset = round(-p.start_s / p.dt_s)
    finish = round((p.end_s - p.start_s) / p.dt_s)

    class ConfiguredRelay(RelayAftercurrent):
        def __init__(self, shape, dt, target, *args, **kwargs):
            np.testing.assert_array_equal(target, units)
            super().__init__(shape, dt, target, *args, partner=partner, pulse=pulse, onset=onset,
                             finish=finish, return_enabled=arm == 'relay_packet', **kwargs)

    recovery = initiation.recovery
    rebind = recovery.tail.adaptive.rescue.serial.inward.rebind
    configured = rebind(recovery.simulate, 'PersistentRecovery', ConfiguredRelay)
    return configured(network, controls, *context, arm='equal_charge_state')
