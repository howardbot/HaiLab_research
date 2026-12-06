"""Independent contracts for causal conditional phase calibration."""
import unittest

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

import simulation_phase_rollout as model


class PhaseRolloutChecks(unittest.TestCase):
    def test_phase_mass_strict_tick_boundary_and_positive_rare_mass(self):
        ages = np.array([[1, 29, 30, 600]])
        beta = np.full(4, -12.)
        q = model.phase_probabilities(ages, beta, 1.)
        np.testing.assert_allclose(q.sum(-1), 1., atol=1e-15)
        self.assertTrue(np.all(q > 0))
        theta = np.exp(-12.)
        self.assertAlmostEqual(q[0, 0, :29].sum(), 29 * theta / (29 * theta + 1))
        self.assertAlmostEqual(q[0, 1, 0], theta / (theta + 29))
        np.testing.assert_array_equal(q[0, 2:], np.full((2, 30), 1 / 30))
        # At age29 only phase0 is strictly below30 ticks; phase1 is allowed long.
        self.assertLess(q[0, 1, 0], 1e-6)
        self.assertGreater(q[0, 1, 1], .03)
        self.assertEqual(model.sample_phase(np.array([[29]]), np.array([-12.]), 1.,
                                           np.array([[1e-8]]))[0, 0], 0)

    def test_inverse_cdf_matches_independent_categorical_mass(self):
        rng = np.random.default_rng(430)
        age = rng.integers(1, 601, (500, 4))
        beta = np.array([-12., -2., -.5, 0.])
        u = rng.random(age.shape)
        q = model.phase_probabilities(age, beta, .5)
        expected = (u[..., None] >= np.cumsum(q, axis=-1)).sum(axis=-1)
        np.testing.assert_array_equal(model.sample_phase(age, beta, .5, u), expected)
        with self.assertRaises(ValueError):
            model.sample_phase(age, beta, .5, np.ones_like(u))
        with self.assertRaises(ValueError):
            model.phase_probabilities(np.zeros_like(age), beta, 1.)

    def test_continuous_parent_coupling_preserves_uniform_and_old_ages_exactly(self):
        original = np.tile(np.arange(30), (4, 1)).T
        jitter = np.tile(np.array([1e-8, .2, .7, .999999]), (30, 1))
        age = np.tile(np.array([1, 15, 29, 600]), (30, 1))
        for strength, beta in [(0., np.full(4, -12.)), (1., np.zeros(4))]:
            np.testing.assert_array_equal(model.coupled_phase(age, beta, strength, original, jitter), original)
        nonzero = model.coupled_phase(age, np.full(4, -12.), 1., original, jitter)
        np.testing.assert_array_equal(nonzero[:, -1], original[:, -1])
        # Integerparent0 plus independent tiny jitter can represent rare phase0.
        rare = model.coupled_phase(np.array([[29]]), np.array([-12.]), 1.,
                                   np.array([[0]]), np.array([[1e-7]]))
        self.assertEqual(rare[0, 0], 0)

    def test_continuous_coupling_roundoff_at_upper_endpoint_stays_in_last_phase(self):
        # (29 + nextafter(1,0))/30 can round to 1 despite both inputs valid.
        phase = model.coupled_phase(np.array([[1, 15, 29]]), np.full(3, -12.), 1.,
                                    np.full((1, 3), 29),
                                    np.full((1, 3), np.nextafter(1., 0.)))
        np.testing.assert_array_equal(phase, 29)

    def test_full_conditional_mle_agrees_with_independent_likelihood_and_prior(self):
        rng = np.random.default_rng(345)
        ages = rng.integers(1, 30, 200).astype(float)
        short = rng.binomial(1, expit(-1.1 + np.log((30 - ages) / ages)))
        weights = rng.uniform(.2, 2., len(ages))
        prior = -.6

        def objective(beta):
            theta = np.exp(beta)
            # Phase-specific likelihood differs from membership likelihood by
            # constants in beta, so this independently uses the phase form.
            value = weights @ (np.log((30 - ages) * theta + ages) - short * beta)
            return value + 40 * (np.logaddexp(0., beta) - expit(prior) * beta)

        reference = minimize_scalar(objective, bounds=(-12., 0.), method="bounded",
                                    options=dict(xatol=1e-12))
        fitted = model.bounded_mle(ages, short, weights, prior)
        self.assertAlmostEqual(fitted, reference.x, places=6)
        self.assertEqual(model.bounded_mle(np.array([15.]), np.array([0.]), np.ones(1)), -12.)
        self.assertEqual(model.bounded_mle(np.array([15.]), np.array([1.]), np.ones(1)), 0.)

    def test_equal_known_theta_recovers_with_heterogeneous_age_exposures(self):
        area = np.array([0, 0, 1, 1])
        ages = [np.arange(1, 30, dtype=float) for _ in area]
        weights = [np.linspace(.1, 80., 29) ** (1 + .1 * unit) for unit in range(4)]
        for beta in [0., -1.4, -6.]:
            short = [expit(beta + np.log((30 - a) / a)) for a in ages]
            fitted = model.fit_phase_parameters(ages, short, weights, area)
            np.testing.assert_allclose(fitted["area_logtheta"], beta, atol=1e-10)
            np.testing.assert_allclose(fitted["logtheta"], beta, atol=1e-10)

    def test_empty_area_defaults_to_uniform_and_empty_unit_to_area_prior(self):
        empty = np.array([])
        self.assertEqual(model.bounded_mle(empty, empty, empty), 0.)
        self.assertEqual(model.bounded_mle(empty, empty, empty, -1.3), -1.3)
        ages = [np.array([15., 15.]), empty, empty, empty]
        short = [np.array([1., 0.]), empty, empty, empty]
        weights = [np.array([20., 80.]), empty, empty, empty]
        fitted = model.fit_phase_parameters(ages, short, weights, np.array([0, 0, 1, 1]))
        self.assertAlmostEqual(fitted["area_logtheta"][0], np.log(.2 / .8))
        self.assertEqual(fitted["logtheta"][1], fitted["area_logtheta"][0])
        np.testing.assert_array_equal(fitted["logtheta"][2:], 0.)

    def test_training_samples_only_use_occupied_young_bins_and_strict_physical_gap(self):
        counts = np.zeros((2, 300, 2), dtype=np.int16)
        ages = np.full(counts.shape, 600, dtype=np.int16)
        grid = np.full(counts.shape, -1, dtype=np.int32)
        for r, t, u, age, phase in [(0, 0, 0, 29, 0), (0, 1, 0, 29, 1),
                                     (0, 2, 0, 30, 0), (1, 1, 1, 10, 5)]:
            counts[r, t, u] = 1
            ages[r, t, u] = age
            grid[r, t, u] = (200 + t) * 30 + phase
        ages[0, 3, 0] = 2  # Empty young bin is outside the CONDITIONAL phase LL.
        left, short, weights = model.phase_training_samples(counts, ages, grid, np.array([1., .25]))
        np.testing.assert_array_equal(left[0], [29., 29.])
        np.testing.assert_array_equal(short[0], [1., 0.])
        np.testing.assert_array_equal(weights[1], [.25])

    def test_state_parent_zero_and_uniform_null_replay_counts_ticks_ages(self):
        rng = np.random.default_rng(242)
        mean = rng.normal(np.log(.04), .15, (4, 400, 4))
        rho = np.array([.01, .01, .02, .02])
        gain = rng.normal(0, .03, (4, 4))
        kernel = rng.normal(0, .1, (4, 6)); kernel[:, -1] = 0.
        args = (mean, rho, np.full((4, 4), 600), 204, gain, kernel, np.zeros(4))
        parent = model.recovery.state_draw(*args)
        for beta, strength in [(np.full(4, -3.), 0.), (np.zeros(4), 1.)]:
            result = model.state_draw(*args, beta, strength)
            for index in range(3):
                np.testing.assert_array_equal(result[index], parent[index])

    def test_nonzero_phase_feeds_only_future_age_and_retains_tick_grid(self):
        ntrial = 20
        mean = np.full((ntrial, 400, 2), np.log(.45))
        args = (mean, np.full(2, .01), np.full((ntrial, 2), 600), 210,
                np.zeros((ntrial, 2)), np.zeros((2, 6)), np.zeros(2))
        parent = model.recovery.state_draw(*args)
        result = model.state_draw(*args, np.full(2, -12.), 1.)
        # With age-independent occupancy, current phase does not change counts.
        np.testing.assert_array_equal(result[0], parent[0])
        self.assertTrue(np.any(result[1] != parent[1]))
        ticks = result[1]
        np.testing.assert_array_equal(ticks >= 0, result[0])
        previous = ticks[:, :-1]
        next_left = np.arange(201, 500)[None, :, None] * 30
        expected_age = np.minimum(next_left - previous, model.ar.clock.MAX_AGE)
        np.testing.assert_array_equal(result[2][:, 1:][previous >= 0], expected_age[previous >= 0])
        left = np.arange(200, 500)[None, :, None] * 30
        phases = ticks - left
        self.assertTrue(np.all((phases[ticks >= 0] >= 0) & (phases[ticks >= 0] < 30)))

    def test_network_parent_zero_and_uniform_null_exact(self):
        rng = np.random.default_rng(921)
        area = np.array([0, 0, 1, 1])
        fitted = dict(beta=rng.normal(0, .02, (4, 15)), history_mean=np.zeros((4, 11)),
                      history_sd=np.ones((4, 11)), state_mean=np.zeros((4, 3)),
                      state_sd=np.ones((4, 3)), age_beta=rng.normal(0, .02, (4, 5)),
                      age_sd=np.ones((4, 4)), rho=np.full(4, .01))
        prefix = rng.binomial(1, .03, (3, 200, 4)).astype(np.int16)
        args = (fitted, area, np.arange(3), np.full((96, 600, 4), .03), prefix,
                np.full((3, 4), 30), rng.normal(0, .2, (3, 4, 3)), 401,
                rng.normal(0, .05, (3, 4)), rng.normal(0, .05, (4, 6)), np.zeros(4))
        parent = model.recovery.network_draw(*args)
        for beta, strength in [(np.full(4, -5.), 0.), (np.zeros(4), 1.)]:
            result = model.network_draw(*args, beta, strength)
            for index in range(3):
                np.testing.assert_array_equal(result[index], parent[index])


if __name__ == "__main__":
    unittest.main()
