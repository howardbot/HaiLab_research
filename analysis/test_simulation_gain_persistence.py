"""Check that persistence changes cross-phase dependence, leaving phase marginals intact."""
import unittest

import numpy as np

from simulation_gain_persistence import persistence_profile
from simulation_phase_gain import gain_profile
from two_area_spiking import Parameters


class PersistenceProfileChecks(unittest.TestCase):
    def test_replay_pointwise_covariance_and_cross_phase_modes(self):
        area = np.array([0, 0, 0, 1, 1, 1, 1])
        size = len(area)
        basis = np.sqrt(size + 2) * np.eye(size + 2)
        draws = np.vstack((basis, -basis))
        normal, innovation = draws[:, :size], draws[:, size:]
        sd = np.linspace(.1, .5, size)
        base = np.array([[1.4, .15], [.15, .8]])
        phase = np.array([[[.7, -.1], [-.1, 1.6]], [[2.2, .4], [.4, .9]]])
        params = Parameters(start_s=-.1, end_s=.55, burn_in_s=.02)

        old, old_index = gain_profile(normal, area, sd, base, phase, params)
        replay, replay_index = persistence_profile(normal, innovation, area, sd, base, phase, params, 1.)
        np.testing.assert_array_equal(replay, old)
        np.testing.assert_array_equal(replay_index, old_index)

        persistence = .33
        new, new_index = persistence_profile(normal, innovation, area, sd, base, phase, params, persistence)
        old_latent = (np.log(old) + .5 * sd ** 2) / sd
        new_latent = (np.log(new) + .5 * sd ** 2) / sd
        old_covariance = old_latent.transpose(0, 2, 1) @ old_latent / len(draws)
        new_covariance = new_latent.transpose(0, 2, 1) @ new_latent / len(draws)
        np.testing.assert_allclose(new_covariance[new_index], old_covariance[old_index], atol=1e-12)

        onset = round((params.burn_in_s - params.start_s) / params.dt_s)
        np.testing.assert_array_equal(new[new_index[:onset + 150]], old[old_index[:onset + 150]])
        np.testing.assert_array_equal(new[new_index[onset + 520:]], old[old_index[onset + 520:]])
        early, late = onset + 100, onset + 300
        modes = np.column_stack([area == a for a in (0, 1)])
        modes = modes / np.sqrt(modes.sum(axis=0))
        early_modes = old_latent[old_index[early]] @ modes
        v6_cross = early_modes.T @ (old_latent[old_index[late]] @ modes) / len(draws)
        v7_cross = early_modes.T @ (new_latent[new_index[late]] @ modes) / len(draws)
        np.testing.assert_allclose(v7_cross, persistence * v6_cross, atol=1e-12)

    def test_equal_stage_covariances_still_allow_rotation(self):
        params = Parameters(start_s=-.1, end_s=.55, burn_in_s=.02)
        area = np.array([0, 0, 1, 1])
        normal = np.ones((2, 4))
        innovation = np.zeros((2, 2))
        baseline = np.eye(2)
        phase = np.stack([baseline, baseline])
        old, old_index = gain_profile(normal, area, .25, baseline, phase, params)
        new, new_index = persistence_profile(normal, innovation, area, .25, baseline, phase, params, 0.)
        start = round((.15 - params.start_s + params.burn_in_s) / params.dt_s)
        self.assertLess(new[new_index[start], 0, 0], old[old_index[start], 0, 0])
        self.assertGreater(new[new_index[start], 0, 0], new[new_index[start + 20], 0, 0])


if __name__ == "__main__":
    unittest.main()
