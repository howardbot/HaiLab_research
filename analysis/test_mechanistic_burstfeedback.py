"""Regression checks for an autonomous, spike-triggered feedback current."""

import unittest

import numpy as np

import mechanistic_burstfeedback_metrics as metrics
import mechanistic_burstfeedback_model as model
from test_mechanistic_factorial import network, settings


class BurstFeedbackChecks(unittest.TestCase):
    def test_charge_balance_is_for_the_integrated_discrete_impulse(self):
        dt = .0002
        times = np.arange(10000) * dt
        jump = 150.
        slow = model.compensating_jump(jump, dt)
        waveform = jump * np.exp(-times / .008) - slow * np.exp(-times / .080)
        self.assertGreater(waveform[0], 100.)
        self.assertLess(waveform[200], 0.)
        self.assertAlmostEqual(waveform.sum() * dt, 0., places=9)

    def test_off_replays_every_parent_field(self):
        p = settings()
        net = network(p)
        pulses = (((.01, .03),), ((.015, .028),))
        parameters = dict(n_trials=3, seed=129, state_fraction=.1, state_cross_fraction=.25)
        expected = model.parent.simulate(net, p, pulses, **parameters)
        actual = model.simulate(net, p, pulses, **parameters)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
        np.testing.assert_array_equal(actual['feedback_fast_trace_pa'], 0.)
        np.testing.assert_array_equal(actual['feedback_slow_final_pa'], 0.)

    def test_generated_end_spikes_reconstruct_current_and_refractory(self):
        p = settings(start_s=-.15, end_s=.1, dt_s=.001)
        net = network(p)
        pulses = (((.012, .035),), ((.016, .033),))
        result = model.simulate(net, p, pulses, 3, 173, feedback_jump_pa=150.)
        enabled = set(np.flatnonzero(~net['inhibitory'][:net['n_observed']]))
        self.assertTrue(any(unit in enabled for unit in result['spike_unit']))
        np.testing.assert_array_equal(result['feedback_enabled_units'], sorted(enabled))
        stops = np.rint((result['trace_times_s'] - p.start_s) / p.dt_s).astype(int)
        for suffix, tau, jump in (('fast', .008, result['feedback_jump_pa']),
                                  ('slow', .080, result['feedback_slow_jump_pa'])):
            expected = np.zeros_like(result[f'feedback_{suffix}_trace_pa'])
            finals = np.zeros_like(result[f'feedback_{suffix}_final_pa'])
            for trial in range(3):
                for unit in range(len(net['area'])):
                    take = (result['spike_trial'] == trial) & (result['spike_unit'] == unit)
                    steps = result['spike_step'][take]
                    self.assertTrue(np.all(np.diff(steps) > p.refractory_s / p.dt_s - 1e-12))
                    if unit not in enabled:
                        continue
                    if trial == 0:
                        expected[:, unit] = [jump * np.exp(-(stop - steps[steps <= stop]) * p.dt_s / tau).sum()
                                             for stop in stops]
                    finals[trial, unit] = jump * np.exp(-(stops[-1] - steps) * p.dt_s / tau).sum()
            np.testing.assert_allclose(result[f'feedback_{suffix}_trace_pa'], expected, atol=1e-10, rtol=0.)
            np.testing.assert_allclose(result[f'feedback_{suffix}_final_pa'], finals, atol=1e-10, rtol=0.)
        current = (net['baseline_current_pa'] + result['visual_current_trace_pa']
                   + p.noise_sd_pa * result['noise_trace'] - result['adaptation_trace_pa']
                   + result['feedback_fast_trace_pa'] - result['feedback_slow_trace_pa'])
        np.testing.assert_allclose(current[:-1], result['current_trace_pa'][:-1], atol=1e-4, rtol=0.)

    def test_half_open_window_excludes_boundary_and_hidden_events(self):
        p = settings(start_s=-.2, dt_s=.001)
        result = dict(spike_step=np.array([25, 26, 50, 199, 200, 225]),
                      spike_trial=np.zeros(6, dtype=int), spike_unit=np.array([0, 0, 0, 2, 1, 1]))
        counts = metrics.generated_window_counts(result, p, 1, 2)
        np.testing.assert_array_equal(counts[0, :, 0], [2, 0])
        np.testing.assert_array_equal(counts[0, :, -1], [0, 1])
        profile = metrics.cluster_profile(counts, [0, 1], [1.])
        np.testing.assert_array_equal(profile[0, 0], [1., 1., 2.])

    def test_selection_keeps_the_cluster_guard_separate_from_early_cdf(self):
        control = dict(mean_rates=[10., 15., 20., 25.], fano_distance=.5, fano_valid=True,
                       kernel_score=-.3, dependency_valid=True, shape_valid=True, mmd=.05,
                       cross_r_error=.12, covariance_error=.72, peak_time_error_ms=3.,
                       peak_amplitude_error=.4, postpeak_error=.5, first_legacy_mae=.09,
                       first_no_spike_mae=.02, first_early_mae=.14, cluster_mae=.08)
        worse_cluster = dict(control, first_early_mae=.12, cluster_mae=.085)
        improved_both = dict(control, first_early_mae=.13, cluster_mae=.07)
        guarded, index, fallback = metrics.choose([control, worse_cluster, improved_both], control['mean_rates'])
        self.assertEqual(index, 2)
        self.assertFalse(guarded[1]['cluster_guard_pass'])
        self.assertFalse(fallback)


if __name__ == '__main__':
    unittest.main()
