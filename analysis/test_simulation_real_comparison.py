"""Leakage and timing checks for held-out response-shape calibration."""
import unittest
import numpy as np
from simulation_real_comparison import (CENTERS, eta_for_stationary_rate,
    fit_training_parameters, simulated_arrays, set_design)
from two_area_spiking import Parameters, softplus, inverse_softplus


class RealComparisonChecks(unittest.TestCase):
    def test_test_responses_cannot_change_training_estimates(self):
        rng = np.random.default_rng(10)
        cond = np.tile(np.arange(96), 8)
        group = np.repeat(np.arange(8), 96)
        train = ~np.isin(group, [0, 4])
        counts = rng.poisson(.3, size=(768, 2, 150)).astype(float)
        weights = np.ones(768)
        a = fit_training_parameters(counts, cond, group, weights, train, Parameters())
        counts[~train] += 10000
        b = fit_training_parameters(counts, cond, group, weights, train, Parameters())
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])

    def test_constant_rate_inversion_accounts_for_binned_refractory(self):
        p = Parameters()
        rate = np.array([.1, 10., 100., 300.])
        eta = eta_for_stationary_rate(rate, p)
        probability = -np.expm1(-softplus(eta, p.softplus_scale_hz) * p.dt_s)
        expected = probability / (p.dt_s * (1 + probability))
        np.testing.assert_allclose(expected, rate, atol=1e-10)

    def test_count_and_first_spike_windows_exclude_right_boundary(self):
        result = dict(sample_index=np.array([499, 500, 699, 700, 1499, 1500]),
                      trial=np.zeros(6, dtype=int), unit=np.zeros(6, dtype=int))
        counts, first = simulated_arrays(result, 1, 1, Parameters())
        self.assertEqual(counts.sum(), 5)
        self.assertEqual(counts[0, 0, 50], 1)
        self.assertEqual(counts[0, 0, 70], 1)
        self.assertEqual(first[0, 0], 0.)

    def test_encoded_targets_recover_condition_gain_exactly(self):
        p = Parameters()
        rng = np.random.default_rng(3)
        fitted = dict(baseline=np.array([5., 20., 80.]),
                      gain=rng.uniform(.25, 2.5, size=(96, 3)),
                      offsets=np.zeros((8, 3)))
        c = np.array([0, 10, 90])
        model = set_design({}, fitted, c, np.array([0, 4, 7]), p, True)
        h0 = model["base"] / (1 - model["base"] * p.refractory_s)
        h1 = model["targets"] / (1 - model["targets"] * p.refractory_s)
        recovered = inverse_softplus(h1, p.softplus_scale_hz) - inverse_softplus(h0, p.softplus_scale_hz)
        np.testing.assert_allclose(recovered, fitted["gain"][c], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
