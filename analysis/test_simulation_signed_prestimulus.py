"""Regression checks for signed native-state conditioning and information timing."""
import unittest
import numpy as np

from simulation_joint_fit import CENTERS, POST
from simulation_signed_prestimulus import signed_mapping, signed_sample


class SignedPrestimulusChecks(unittest.TestCase):
    def test_signed_predictor_preserves_native_first_two_moments(self):
        basis = np.sqrt(4.) * np.vstack((np.eye(4), -np.eye(4)))
        features, noise = basis[:, :2], basis[:, 2:]
        mapping = np.diag([.3, -.2])
        covariance = mapping.T @ mapping
        result = signed_sample(noise, features, mapping, covariance, 1.)
        np.testing.assert_allclose(result.mean(axis=0), 0., atol=1e-12)
        np.testing.assert_allclose(result.T @ result / len(result), np.eye(2), atol=1e-12)
        np.testing.assert_allclose(features.T @ result / len(result), mapping, atol=1e-12)
        self.assertIs(signed_sample(noise, features, mapping, covariance, 0.), noise)

    def test_mapping_ignores_outer_poststimulus_counts_and_keeps_signed_effects(self):
        rng = np.random.default_rng(8)
        condition = np.tile(np.arange(96), 8)
        group = np.repeat(np.arange(8), 96)
        train = group < 6
        pre = rng.poisson(10., size=(len(group), 4)).astype(float)
        totals = 30. + (pre - 10.) * np.array([1., -1., .8, -.8]) + rng.normal(0., .5, pre.shape)
        counts = np.zeros((len(group), 4, len(CENTERS)))
        bins = np.flatnonzero(POST)
        counts[:, :, bins[0]] = totals / 2
        counts[:, :, bins[-1]] = totals / 2
        data = dict(cond=condition, groups=group, weights=np.ones(len(group)), counts=counts)
        area = np.array([0, 0, 1, 1])
        phase = np.repeat(np.eye(2)[None], 2, axis=0)
        actual = signed_mapping(pre, totals, data, train, area, phase, np.full(4, .3), 1.)
        altered = totals.copy()
        altered[~train] += 500.
        poisoned = dict(data, counts=data["counts"].copy())
        poisoned["counts"][~train] += 30.
        checked = signed_mapping(pre, altered, poisoned, train, area, phase, np.full(4, .3), 1.)
        for left, right in zip(actual[:3], checked[:3]):
            np.testing.assert_array_equal(left, right)
        for key in actual[3]:
            np.testing.assert_array_equal(actual[3][key], checked[3][key])
        np.testing.assert_array_equal(np.sign(actual[3]["shrunk_beta"]), [1., -1., 1., -1.])
        self.assertLessEqual(np.linalg.eigvalsh(actual[2]).max(), .25 + 1e-12)
        np.testing.assert_allclose(np.mean(actual[0][train], axis=0), 0., atol=1e-12)


if __name__ == "__main__":
    unittest.main()
