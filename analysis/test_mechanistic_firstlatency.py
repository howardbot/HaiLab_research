"""Targeted checks for event alignment, baseline offsets, and selection."""

import unittest
from dataclasses import replace

import numpy as np

import mechanistic_firstlatency_metrics as metrics
from test_mechanistic_factorial import network, settings


class FirstLatencyChecks(unittest.TestCase):
    def test_shift_moves_command_by_twenty_steps_and_preserves_pulse_duration(self):
        from mechanistic_firstlatency_experiment import shifted_pulses
        from mechanistic_lif import pulse_envelope

        p = replace(settings(), start_s=-1.25, end_s=1.2, dt_s=.0002)
        times = p.start_s + np.arange(round((p.end_s-p.start_s)/p.dt_s) + 1) * p.dt_s
        for onset in (.035, .04, .045):
            original = (((onset, 1.017),), ((onset + .005, 1.017),))
            command = pulse_envelope(times, original[0])
            for shift, steps in ((-.004, -20), (.004, 20)):
                moved = shifted_pulses(p, original, [shift, 0.])
                self.assertEqual(moved[0][0][1], original[0][0][1])
                self.assertEqual(moved[1], original[1])
                np.testing.assert_array_equal(pulse_envelope(times, moved[0]), np.roll(command, steps))

    def test_sparse_score_matches_previously_reported_endpoint_convention(self):
        first = np.array([[.025, np.inf, 0., .4998], [.02501, .05, .1, np.inf]])
        area = np.array([0, 0, 1, 1])
        cdf = metrics.first_cdf(first, area, [.75, .25])
        np.testing.assert_allclose(cdf[:, 4], [.375, .375])
        np.testing.assert_allclose(cdf[:, 9], [.625, .375])
        np.testing.assert_allclose(cdf[:, -1], [.625, .875])

    def test_graphwise_error_precedes_graph_average(self):
        truth = np.full((2, 100), .4)
        predicted = np.stack([truth + .1, truth - .1])
        scores = metrics.first_metrics(predicted, truth)
        self.assertAlmostEqual(scores['first_early_mae'], .1)
        self.assertAlmostEqual(scores['first_legacy_mae'], .1)
        self.assertAlmostEqual(scores['first_no_spike_mae'], .1)
        self.assertAlmostEqual(scores['first_cond25_mae'], 0.)

    def test_synthetic_offsets_preserve_area_means_and_hidden_currents(self):
        before = network(settings())
        original = before['baseline_current_pa'].copy()
        after = metrics.apply_baseline_spread(before, 60.)
        self.assertIs(metrics.apply_baseline_spread(before, 0.), before)
        np.testing.assert_array_equal(before['baseline_current_pa'], original)
        offsets = after['baseline_current_pa'] - original
        for a in (0, 1):
            take = before['readout_indices'][before['observed_area'] == a]
            self.assertAlmostEqual(offsets[take].mean(), 0.)
            self.assertAlmostEqual(offsets[take].std(), 60.)
        np.testing.assert_array_equal(offsets[before['n_observed']:], 0.)
        for key in before:
            if key != 'baseline_current_pa':
                self.assertIs(after[key], before[key])

    def test_first_spike_objective_still_requires_population_and_late_guards(self):
        base = dict(mean_rates=[10., 15., 20., 25.], fano_distance=.5, fano_valid=True,
                    kernel_score=-.3, dependency_valid=True, shape_valid=True, mmd=.05,
                    cross_r_error=.12, covariance_error=.72, peak_time_error_ms=3.,
                    peak_amplitude_error=.4, postpeak_error=.5, first_legacy_mae=.09,
                    first_no_spike_mae=.02, first_early_mae=.14)
        bad_population = dict(base, mmd=.052, first_early_mae=.10)
        bad_legacy = dict(base, first_legacy_mae=.091, first_early_mae=.08)
        good = dict(base, mmd=.0505, covariance_error=.75, first_early_mae=.13)
        guarded, index, fallback = metrics.choose([base, bad_population, bad_legacy, good], base['mean_rates'])
        self.assertEqual([row['eligible'] for row in guarded], [True, False, False, True])
        self.assertEqual(index, 3)
        self.assertFalse(fallback)
        _, index, _ = metrics.choose([base, dict(base)], base['mean_rates'])
        self.assertEqual(index, 0)


if __name__ == '__main__':
    unittest.main()
