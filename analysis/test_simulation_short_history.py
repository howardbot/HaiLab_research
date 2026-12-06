"""Checks for exact time bins, lag boundaries and generated recovery."""
import unittest

import numpy as np

from simulation_history_homeostasis import RATE_LOG_CAP, RATE_STEP, rate_correction
from simulation_short_history import age_statistics, fit_kernel, observed_grid
from simulation_timing_refinement import TIMES
from two_area_spiking import Parameters
from two_area_spiking_history import simulate
from two_area_spiking_phase import simulate as simulate_v8


class ShortHistoryChecks(unittest.TestCase):
    def test_rate_correction_is_bounded_and_tapered(self):
        reference = np.full((2, len(TIMES)), 20.)
        drifted = np.array([2. * reference[0], .5 * reference[1]])
        adjusted = rate_correction(reference, drifted)
        np.testing.assert_array_equal(rate_correction(reference, reference), np.ones_like(reference))
        np.testing.assert_allclose(adjusted[:, 40], np.exp(np.array([-1., 1.]) * RATE_LOG_CAP * RATE_STEP))
        self.assertTrue(np.all(np.abs(adjusted[:, 0] - 1.) < np.abs(adjusted[:, 40] - 1.)))
        self.assertTrue(np.all(np.abs(adjusted[:, -1] - 1.) < np.abs(adjusted[:, 40] - 1.)))

    def test_exact_grid_corrects_the_floating_boundary(self):
        samples = [[np.array([.05400000000008731, .05499999999983629])]]
        grid = observed_grid(samples)
        np.testing.assert_array_equal(np.flatnonzero(grid[0, 0]) - 20, [54, 55])

    def test_adjacent_lags_and_thresholds_are_distinct(self):
        samples = [[np.array([-1, 0, 1, 3, 6, 10, 15, 25, 45]) / 1000.]]
        stats = age_statistics(observed_grid(samples), np.ones(1))
        np.testing.assert_array_equal(stats["intervals"].sum(axis=0)[:, 0], [1, 1, 2, 1, 1, 1])
        np.testing.assert_array_equal(stats["occupied"].sum(axis=0)[:, 0], [2, 1, 2, 1, 1, 1])
        same = fit_kernel(stats, stats, 1.)
        np.testing.assert_array_equal(same, np.zeros((20, 1)))

    def test_history_leaves_prestimulus_intact_and_uses_generated_spikes(self):
        params = Parameters(start_s=-.1, end_s=.55, burn_in_s=.02, refractory_s=.001,
                            area_private_drive_sd_hz=0., common_drive_sd_hz=0.)
        model = dict(targets=np.full((20, 2), 160.), base=np.full(2, 160.),
                     stimulus_latency_s=np.zeros(2), weights=np.zeros((3, 2, 2)),
                     area=np.array([0, 1]), slow=np.zeros((20, 2)))
        gains = np.ones((1, 20, 2))
        index = np.zeros(round((params.end_s - params.start_s + params.burn_in_s) / params.dt_s), dtype=int)
        v8 = simulate_v8(model, params, gains, index, seed=5)
        zero = simulate(model, params, gains, index, seed=5, log_recovery=np.zeros((20, 2)))
        for key in v8:
            np.testing.assert_array_equal(v8[key], zero[key])

        kernel = np.zeros((20, 2))
        kernel[0] = -100.
        v9 = simulate(model, params, gains, index, seed=5, log_recovery=kernel)
        for key in ("trial", "unit", "time_s"):
            np.testing.assert_array_equal(v8[key][v8["time_s"] < 0], v9[key][v9["time_s"] < 0])

        def count_adjacent(result):
            keep = (result["sample_index"] >= 120) & (result["sample_index"] < 580)
            trials, units, samples = (result[k][keep] for k in ("trial", "unit", "sample_index"))
            ids = trials * 2 + units
            order = np.lexsort((samples, ids))
            return np.count_nonzero((np.diff(ids[order]) == 0) & (np.diff(samples[order]) == 1))

        self.assertGreater(count_adjacent(v8), 0)
        self.assertEqual(count_adjacent(v9), 0)


if __name__ == "__main__":
    unittest.main()
