"""Checks for training-only nuisance reuse and trial/cell statistical boundaries."""
import unittest
import numpy as np
from simulation_statistics import (window_counts, fit_condition_means,
    condition_residuals, condition_adjusted_population_correlation,
    collapse_group_condition_cells, conditional_fano, isi_statistics,
    condition_group_residuals)


class SimulationStatisticsChecks(unittest.TestCase):
    def test_training_means_are_reused_without_test_centering(self):
        train = np.array([[1., 3.], [3., 5.], [10., 20.], [14., 24.]])
        c = np.array([0, 0, 1, 1])
        fitted = fit_condition_means(train, c)
        test = np.array([[102., 204.], [112., 222.]])
        np.testing.assert_allclose(condition_residuals(test, [0, 1], fitted), [[100., 200.], [100., 200.]])
        np.testing.assert_array_equal(fitted[0], [2., 4.])
        with self.assertRaises(ValueError):
            condition_residuals(test[:1], [2], fitted)

    def test_duplicate_group_cells_are_not_independent_repeats(self):
        x = np.array([[0.], [2.], [3.], [8.], [12.], [14.]])
        cond = np.array([0, 0, 0, 1, 1, 1])
        group = np.array([0, 0, 1, 0, 0, 1])
        weight = np.array([.5, .5, 1., .5, .5, 1.])
        collapsed, cc, gg, ww = collapse_group_condition_cells(x, cond, group, weight)
        np.testing.assert_allclose(collapsed[:, 0], [1., 10., 3., 14.])
        result = conditional_fano(x, cond, weight, group)
        np.testing.assert_allclose(result['fano'], [5. / 7.])
        np.testing.assert_array_equal(result['effective_repeats'], [2., 2.])
        np.testing.assert_array_equal(ww, np.ones(4))

    def test_condition_offsets_do_not_create_residual_population_correlation(self):
        c = np.repeat([0, 1], 4)
        noise = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]] * 2)
        x = noise + np.array([[100., 200.] if k else [10., 20.] for k in c])
        result = condition_adjusted_population_correlation(x, c, [0, 1])
        self.assertAlmostEqual(result['population_r'], 0.)
        self.assertTrue(result['means_fitted_on_input'])
        fitted = fit_condition_means(x, c)
        result = condition_adjusted_population_correlation(x, c, [0, 1], condition_means=fitted)
        self.assertFalse(result['means_fitted_on_input'])

    def test_additive_group_and_condition_effects_are_removed_together(self):
        group = np.repeat(np.arange(3), 4)
        condition = np.tile([0, 0, 1, 1], 3)
        noise = np.tile(np.array([[-1., 2.], [1., -2.], [-1., 2.], [1., -2.]]), (3, 1))
        x = noise + condition[:, None] * [100., 200.] + group[:, None] * [20., -30.]
        np.testing.assert_allclose(condition_group_residuals(x, condition, group), noise, atol=1e-12)

    def test_isis_never_cross_trials_and_boundary_spikes_are_excluded(self):
        # Cross-trial concatenation would create an invalid -0.1-s interval.
        spikes = [[np.array([0., .01, .5])], [np.array([0., .02])]]
        result = isi_statistics(spikes, window=(0., .5))
        np.testing.assert_array_equal(result['n_intervals'], [2])
        np.testing.assert_allclose(result['mean_isi_s'], [.015])
        self.assertAlmostEqual(result['isi_cv'][0], np.sqrt(2.) / 3.)

    def test_refractory_threshold_uses_strict_comparison_with_float_tolerance(self):
        result = isi_statistics([[np.array([0., .002 - 1e-16, .003])]])
        np.testing.assert_allclose(result['fraction_below'][0, :2], [0., .5])
        np.testing.assert_allclose(result['weighted_refractory_violations'], [1.])

    def test_window_counting_uses_half_open_selected_bins(self):
        counts = np.array([[[1., 2., 3., 4.]]])
        np.testing.assert_array_equal(window_counts(counts, [-.05, .05, .15, .25], 0., .2), [[5.]])
        with self.assertRaises(ValueError):
            conditional_fano(np.ones((1, 1)), [0])


if __name__ == '__main__':
    unittest.main()
