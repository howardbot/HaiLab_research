"""Test a temporary interruption of excitatory afterdepolarization after a fast pair."""

from types import SimpleNamespace

import numpy as np

import mechanistic_doublet_feedback_model as parent


BASE = 'inherited_feedback'
ABLATED = 'without_feedback'
MODES = ('inward_interruption', 'interruption_and_feedback')
WINDOW_S = .005
rebind, graded, inward = parent.rebind, parent.graded, parent.inward


class DoubletInwardGate:
    """Suppress only the inward aftercurrent during the post-pair interval."""

    def __init__(self, shape, dt, *args, **kwargs):
        super().__init__(shape, dt, *args, **kwargs)
        self.one = round(.001 / dt)
        self.two = round(.002 / dt)
        self.window = round(WINDOW_S / dt)
        self.closed_until = np.zeros_like(self.last_step)
        self.closed = np.zeros_like(self.last_step, dtype=bool)
        self.trigger_count = 0

    def advance(self, spikes, drive, step, visual):
        last = self.last_step[spikes]
        gap = step - last
        pair = np.zeros_like(spikes)
        pair[spikes] = (last > 0) & (gap >= self.one) & (gap < self.two)
        super().advance(spikes, drive, step, visual)
        self.closed_until[pair] = step + self.window
        np.greater(self.closed_until, step, out=self.closed)
        self.trigger_count += int(np.count_nonzero(pair))

    def current(self):
        current = super().current()
        if not self.closed.any():
            return current
        rise, _, outward = self.early_state
        idx = self.closed
        # Derive the outward waveform from its own states. All inward launch,
        # protection and recovery states continue evolving in the background.
        current[idx] = (-self.outward_ratio * (self.outward[idx] - self.rise[idx])
                        - self.earlier.outward_ratio * (outward[idx] - rise[idx]))
        return current

    def accounting(self):
        return dict(super().accounting(), inward_interruption_triggers=self.trigger_count,
                    inward_interruption_active=int(np.count_nonzero(self.closed)))


def simulate(network, controls, *context, arm):
    *settings, inherited_arm = context
    if inherited_arm not in (parent.BASE, *parent.MODES):
        raise ValueError('Unexpected inherited outward feedback branch')
    if arm in (BASE, ABLATED):
        return parent.simulate(network, controls, *settings, inherited_arm if arm == BASE else parent.BASE)
    if arm not in MODES:
        raise ValueError(f'Unknown inward intervention: {arm}')

    def wrap(factory):
        class InterruptedAftercurrent(DoubletInwardGate, factory):
            pass

        return InterruptedAftercurrent

    local_inward = SimpleNamespace(**vars(inward))
    local_inward.simulate = rebind(inward.simulate, 'InwardReduction', wrap(inward.InwardReduction))
    local_graded = SimpleNamespace(**vars(graded))
    local_graded.simulate = rebind(graded.simulate, 'PartialInward', wrap(graded.PartialInward))
    configured = rebind(parent.simulate, 'inward', local_inward)
    configured = rebind(configured, 'graded', local_graded)
    # Use the previous wiring builder with or without the extra conductance.
    # In a no-feedback arm the wrapped original still receives all earlier aftercurrents.
    if arm == 'inward_interruption' or inherited_arm == parent.BASE:
        configured = rebind(configured, 'DoubletFeedback', lambda original, root, dt, delay: original)
        inherited_arm = parent.MODES[0]
    return configured(network, controls, *settings, inherited_arm)
