"""Regression checks for phase windows, latent variance and archived engine replay."""
import unittest

import numpy as np

from simulation_joint_fit import CENTERS, POST
from simulation_phase_gain import gain_profile, statistics
from simulation_unit_gain import adjusted_dispersion
from two_area_spiking import Parameters, simulate as simulate_v5
from two_area_spiking_phase import simulate


class PhaseGainChecks(unittest.TestCase):
    def setUp(self):
        self.area = np.array([0, 0, 0, 1, 1, 1, 1])
        self.sd = np.linspace(.1, .5, len(self.area))
        self.base = np.array([[1.4, .15], [.15, .8]])
        self.params = Parameters(start_s=-.1, end_s=.55, burn_in_s=.02)

    def test_constant_profile_exactly_replays_archived_engine(self):
        n_units = len(self.area)
        n_trials = 12
        z = np.random.default_rng(5).normal(size=(n_trials, n_units))
        gains, index = gain_profile(z, self.area, self.sd, self.base,
                                    np.stack((self.base, self.base)), self.params)
        rng = np.random.default_rng(9)
        model = dict(targets=np.full((n_trials, n_units), 55.), base=np.full(n_units, 10.),
                     stimulus_latency_s=np.zeros(n_units), weights=rng.normal(0., .2, (3, n_units, n_units)),
                     area=self.area, slow=rng.normal(0., .5, (n_trials, n_units)),
                     trial_gain=gains[0])
        old = simulate_v5(model, self.params, seed=3)
        new = simulate(model, self.params, gains, index, seed=3)
        for key in old:
            np.testing.assert_array_equal(new[key], old[key])

    def test_ramp_timing_and_unit_marginal_variance(self):
        n_units = len(self.area)
        basis = np.sqrt(n_units) * np.eye(n_units)
        normal = np.vstack((basis, -basis))
        phases = np.array([[[.7, -.1], [-.1, 1.6]], [[2.2, .4], [.4, .9]]])
        gains, index = gain_profile(normal, self.area, self.sd, self.base, phases, self.params)
        latent = (np.log(gains) + .5 * self.sd ** 2) / self.sd
        np.testing.assert_allclose(np.mean(latent ** 2, axis=1), 1., atol=1e-12)
        pre = round((self.params.burn_in_s - self.params.start_s) / self.params.dt_s)
        for boundary, previous, next_state in ((0, 0, 1), (150, 1, 2), (500, 2, 0)):
            first = pre + boundary
            self.assertEqual(index[first - 1], previous)
            self.assertTrue(np.all(index[first:first + 20] > 2))
            self.assertEqual(index[first + 20], next_state)

    def test_phase_sums_reproduce_whole_window_statistics(self):
        conditions = np.tile(np.arange(3), 3)
        groups = np.repeat(np.arange(3), 3)
        counts = np.random.default_rng(5).poisson(.5, (len(groups), len(self.area), len(CENTERS)))
        counts = np.concatenate([counts, counts[:1]])
        conditions, groups = np.r_[conditions, 0], np.r_[groups, 0]
        weights = np.ones(len(counts))
        weights[[0, -1]] = .5
        phase = statistics(counts, conditions, groups, weights, self.area)
        whole = adjusted_dispersion(counts[:, :, POST].sum(2), conditions, groups, weights, self.area)
        np.testing.assert_allclose(phase["full_covariance"], whole["covariance"], atol=1e-12)
        np.testing.assert_allclose(phase["fano"], whole["fano"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
