"""Checks for multi-window latent inference and exact autonomous future scoring."""
import unittest

import numpy as np

from simulation_early_initialization import cropped_future, future_counts, joint_posterior
from simulation_prestimulus_initialization import posterior


class EarlyInitializationChecks(unittest.TestCase):
    def test_pre_only_exact_replay_and_early_only_excludes_pre(self):
        pre = np.array([[5., 13.], [9., 8.]])
        early = np.array([[8., 3.], [4., 7.]])
        mu_pre = np.full_like(pre, 10.)
        mu_early = np.full_like(pre, 5.)
        transform = np.eye(2)
        sd = np.array([.3, .4])
        old = posterior(pre, mu_pre, transform, sd, .25)
        actual = joint_posterior(pre, early, mu_pre, mu_early, transform, transform, sd, .25, 0.)
        for x, y in zip(old, actual):
            np.testing.assert_array_equal(x, y)
        first = joint_posterior(pre, early, mu_pre, mu_early, transform, transform, sd, 0., .25)
        changed = joint_posterior(pre + 200., early, mu_pre * 2, mu_early, transform, transform, sd, 0., .25)
        for x, y in zip(first, changed):
            np.testing.assert_allclose(x, y, rtol=0., atol=1e-12)

    def test_joint_gradient_and_precision_match_working_likelihood(self):
        pre, early = np.array([[4., 11.]]), np.array([[9., 3.]])
        mu_pre, mu_early = np.array([[6., 8.]]), np.array([[5., 5.]])
        base = np.array([[1., .1], [.2, .97]])
        phase = np.array([[.9, .3], [.25, .95]])
        sd = np.array([.3, .4])
        mean, chol = joint_posterior(pre, early, mu_pre, mu_early, base, phase, sd, .25, .125)
        design = np.column_stack((base * sd, phase * sd))
        temper = np.array([.25, .25, .125, .125])
        rate = np.exp(np.log(np.column_stack((mu_pre, mu_early))) -
                      .5 * np.sum(design ** 2, axis=0) + mean @ design)
        gradient = mean + ((rate - np.column_stack((pre, early))) * temper) @ design.T
        precision = np.eye(2) + np.einsum("ik,rk,jk->rij", design, rate * temper, design)
        np.testing.assert_allclose(gradient, 0., atol=1e-7)
        np.testing.assert_allclose(chol @ chol.swapaxes(1, 2), precision, atol=1e-12)

    def test_half_open_future_window_uses_exact_clock(self):
        grid = np.zeros((1, 1, 520), dtype=bool)
        grid[0, 0, [119, 120, 219, 220, 519]] = True
        counts = future_counts(grid)
        self.assertEqual(counts.shape, (1, 1, 60))
        self.assertEqual(counts.sum(), 2)
        self.assertEqual(counts[0, 0, 0], 1)
        self.assertEqual(counts[0, 0, -1], 1)
        times = np.array([5999, 6000, 14999, 15000]) / 30000
        times[1] -= 1e-14
        kept = cropped_future([[times]])[0][0]
        np.testing.assert_array_equal(kept, np.array([6000, 14999]) / 30000)


if __name__ == "__main__":
    unittest.main()
