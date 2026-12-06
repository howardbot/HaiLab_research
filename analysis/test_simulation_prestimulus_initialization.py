"""Checks for onset-only latent inference and proper conditional count scoring."""
import unittest
import numpy as np

from simulation_prestimulus_initialization import (
    energy_score, expected_prestimulus, posterior, sample_latent,
)


class PrestimulusInitializationChecks(unittest.TestCase):
    def test_precision_sampling_orientation_and_mode(self):
        pre = np.array([[5., 18.]])
        expected = np.array([[8., 12.]])
        transform = np.array([[1., .25], [.15, .95]])
        sd = np.array([.4, .3])
        strength = .5
        mean, chol = posterior(pre, expected, transform, sd, strength)
        design = transform * sd
        rate = np.exp(np.log(expected) - .5 * sd**2 + mean @ design)
        gradient = mean + strength * (rate - pre) @ design.T
        np.testing.assert_allclose(gradient, 0., atol=1e-7)
        precision = np.eye(2) + strength * np.einsum("ik,rk,jk->rij", design, rate, design)
        np.testing.assert_allclose(chol @ chol.swapaxes(1, 2), precision, atol=1e-12)
        basis = np.sqrt(2.) * np.vstack((np.eye(2), -np.eye(2)))
        sampled = sample_latent(basis, np.repeat(mean, 4, axis=0), np.repeat(chol, 4, axis=0), strength)
        centered = sampled - mean
        np.testing.assert_allclose(centered.T @ centered / 4, np.linalg.inv(precision[0]), atol=1e-12)
        untouched = sample_latent(basis, mean, chol, 0.)
        self.assertIs(untouched, basis)

    def test_training_prestimulus_expectation_handles_partial_export_group(self):
        condition = np.tile(np.arange(96), 3)
        group = np.repeat([0, 4, 8], 96)
        pre = np.column_stack((np.full(288, 5.), np.full(288, 10.)))
        weights = np.ones(288)
        train = group == 0
        expected = expected_prestimulus(pre, condition, group, weights, train)
        changed = pre.copy()
        changed[~train] += 500.
        refit = expected_prestimulus(changed, condition, group, weights, train)
        np.testing.assert_array_equal(expected, refit)
        self.assertEqual(expected.shape, pre.shape)
        np.testing.assert_allclose(expected, pre)

    def test_energy_score_has_correct_pairwise_normalizer(self):
        draws = np.array([[[0.]], [[2.]], [[4.]], [[6.]]])
        actual = np.array([[3.]])
        expected = np.mean([3., 1., 1., 3.]) - sum([2., 4., 6., 2., 4., 2.]) / 12
        result = energy_score(draws, actual, np.ones(1), np.ones(1))
        self.assertAlmostEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
