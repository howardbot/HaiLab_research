"""Check timing correction normalization and isolation to the intended window."""
import unittest

import numpy as np

from simulation_timing_refinement import TIMES, adjust_schedule, smoothed, timing_factors
from two_area_spiking import Parameters


class TimingRefinementChecks(unittest.TestCase):
    def test_distance_profiles_preserve_reference_rate_mass(self):
        rng = np.random.default_rng(4)
        real, simulated = rng.uniform(5, 40, (2, 3, 4, len(TIMES)))
        reference = smoothed(simulated)
        pooled, distance = timing_factors(real, simulated)
        for profile in (pooled, distance):
            self.assertTrue(np.all(profile > 0))
            np.testing.assert_allclose((reference * profile).sum(axis=-1), reference.sum(axis=-1))
        self.assertGreater(np.max(np.abs(distance - pooled)), 0.01)

    def test_integration_keeps_original_gain_outside_the_scored_window(self):
        params = Parameters(start_s=-.1, end_s=.6, burn_in_s=.02)
        gains = np.array([[[1., 2.], [2., 1.]], [[2., 3.], [3., 2.]]])
        length = round((params.end_s - params.start_s + params.burn_in_s) / params.dt_s)
        index = np.arange(length) % 2
        distances = np.array([0, 2])
        same, same_index = adjust_schedule(gains, index, None, distances, params)
        self.assertIs(same, gains)
        self.assertIs(same_index, index)
        factors = np.repeat(np.array([1.3, .9, .7])[:, None, None], 2, axis=1)
        factors = np.repeat(factors, len(TIMES), axis=2)
        adjusted, new_index = adjust_schedule(gains, index, factors, distances, params)
        start = round((params.burn_in_s - params.start_s) / params.dt_s)
        end = start + 500
        np.testing.assert_array_equal(adjusted[new_index[:start]], gains[index[:start]])
        np.testing.assert_array_equal(adjusted[new_index[end:]], gains[index[end:]])
        np.testing.assert_array_equal(adjusted[new_index[start]], gains[index[start]])
        np.testing.assert_allclose(adjusted[new_index[start + 100]],
                                   gains[index[start + 100]] * np.array([1.3, .7])[:, None])


if __name__ == "__main__":
    unittest.main()
