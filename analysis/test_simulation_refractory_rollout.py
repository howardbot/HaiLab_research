"""Independent causal and risk-set contracts for soft rollout age correction."""
import unittest

import numpy as np
from scipy.special import expit

import simulation_refractory_rollout as model


class RefractoryRolloutChecks(unittest.TestCase):
    def test_exact_left_edge_age_excludes_current_boundary_spike(self):
        ticks = np.array([2999, 3000, 5999, 6000, 6030])
        counts, ages, _ = model.ar.clock.grid_for_unit(ticks)
        self.assertEqual(ages[100], 1)
        self.assertEqual(ages[200], 1)
        self.assertEqual(ages[201], 30)
        self.assertEqual(ages[202], 30)
        self.assertEqual(counts[model.ar.ms.PRE_BINS + 200], 1)
        np.testing.assert_array_equal(
            np.searchsorted(model.AGE_EDGES,
                            [1, 29, 30, 59, 60, 119, 120, 239, 240, 599, 600, 601],
                            side="right"),
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])

    def test_risk_counts_zero_outcomes_and_no_spike_trials(self):
        counts = np.zeros((2, 300, 4), dtype=np.int16)
        counts[0, [0, 49, 50, 299], 0] = 1
        ages = np.full(counts.shape, 600, dtype=np.int16)
        ages[0, 0, 0] = 29
        weights = np.array([1., .25])
        statistics = model.age_statistics(counts, ages, weights)
        self.assertEqual(statistics["risk"].sum(), 1.25 * 300 * 4)
        self.assertEqual(statistics["events"].sum(), 4.)
        self.assertEqual(statistics["risk"][0, 0, 0], 1.)
        self.assertEqual(statistics["events"][0, 0, 0], 1.)
        self.assertEqual(statistics["risk"][3, 4, 5], 1.25 * 50)
        self.assertEqual(statistics["events"][3, 4, 5], 0.)
        with self.assertRaises(AssertionError):
            model.age_statistics(counts, np.zeros_like(ages), weights)

    def test_matching_hazards_do_not_create_age_effect_from_exposure_composition(self):
        # Both populations have the SAME per-unit/time hazard, flat over age.
        # Changing only age-risk composition must not create a recovery kernel.
        area = np.array([0, 0, 1, 1])
        rates = (np.array([.01, .10, .03, .15])[:, None, None]
                 * np.linspace(.7, 1.3, 6)[None, :, None])
        risk = np.empty((4, 6, 6))
        for unit in range(4):
            profile = [10000, 2000, 300, 500, 5000, 100]
            risk[unit] = profile if unit % 2 == 0 else profile[::-1]
        simulated_risk = risk[:, :, ::-1].copy()
        real = dict(risk=risk, events=risk * rates)
        simulated = dict(risk=simulated_risk, events=simulated_risk * rates)
        np.testing.assert_allclose(model.fit_kernel(real, simulated, area), 0., atol=1e-10)
        self.assertLess(model.hazard_error(real, simulated, area), 1e-10)

    def test_equal_nonflat_hazards_ignore_unequal_exposures(self):
        rng = np.random.default_rng(809)
        area = np.array([0, 0, 0, 1, 1])
        risk = rng.uniform(50., 15000., (5, 6, 6))
        simulated_risk = rng.uniform(10., 20000., risk.shape)
        # Rates differ across units, time strata AND ages, identically on both
        # sides. A prior based on each side's own exposure mix breaks this null.
        rates = rng.uniform(.002, .17, risk.shape)
        real = dict(risk=risk, events=risk * rates)
        simulated = dict(risk=simulated_risk, events=simulated_risk * rates)
        np.testing.assert_allclose(model.fit_kernel(real, simulated, area), 0., atol=1e-10)
        self.assertLess(model.hazard_error(real, simulated, area), 1e-10)

    def test_identical_stats_and_kernel_bound(self):
        area = np.array([0, 0, 1, 1])
        risk = np.full((4, 6, 6), 10000.)
        event = risk * np.array([.001, .002, .004, .01, .02, .04])[None, None]
        stats = dict(risk=risk, events=event)
        np.testing.assert_array_equal(model.fit_kernel(stats, stats, area), 0.)
        self.assertEqual(model.hazard_error(stats, stats, area), 0.)
        other = dict(risk=risk, events=event[:, :, ::-1])
        kernel = model.fit_kernel(stats, other, area)
        self.assertLessEqual(abs(kernel).max(), model.KERNEL_BOUND)
        np.testing.assert_array_equal(kernel[:, -1], 0.)

    def test_state_mean_ignores_every_post_origin_observed_count(self):
        rng = np.random.default_rng(90)
        ntrial, nunit = 16, 4
        conditions = np.tile(np.arange(4), 4)
        train = np.arange(ntrial) < 12
        data = dict(condition=conditions, area=np.array([0, 0, 1, 1]),
                    weights=np.ones(ntrial), labels=[f"u{k}" for k in range(nunit)])
        counts = rng.poisson(.02, (ntrial, 600, nunit))
        pre = rng.poisson(5., (ntrial, nunit)).astype(float)
        offset = np.full((96, 600, nunit), .02)
        coefficients = {label: dict(feature_training_mean=np.zeros(4),
                                    feature_training_sd=np.ones(4), intercept=.01,
                                    standardized_coefficients=np.array([.02, -.01, .03, .015]))
                        for label in data["labels"]}
        first = model.state_mean(data, counts, pre, train, offset, ~train, coefficients, {0: .01, 1: .02})
        poisoned = counts.copy()
        poisoned[:, 200:] += 50
        second = model.state_mean(data, poisoned, pre, train, offset, ~train, coefficients, {0: .01, 1: .02})
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_state_zero_matches_parent_future_rng_despite_warmup(self):
        rng = np.random.default_rng(28)
        mean = rng.normal(np.log(.025), .2, (5, 400, 4))
        rho = np.array([.01, .01, .02, .02])
        gain = rng.normal(0, .1, (5, 4))
        correction = rng.normal(0, .015, 4)
        result = model.state_draw(mean, rho, np.full((5, 4), 600), 119,
                                  gain, np.zeros((4, 6)), correction)
        probability = expit(model.ar.clock.calibrated_logit(
            mean[:, 100:] + gain[:, None] + correction, rho))
        parent = model.ar.sample_control(probability, 119)
        np.testing.assert_array_equal(result[0], parent[0])
        np.testing.assert_array_equal(result[1], parent[1])
        self.assertTrue(np.all(result[2] > 0))

    def test_nonzero_state_age_uses_generated_warmup(self):
        # Identical future means/uniforms; only generated warmup differs.
        mean = np.full((32, 400, 4), np.log(.2))
        cold, warm = mean.copy(), mean.copy()
        cold[:, :100] = np.log(1e-8)
        warm[:, :100] = np.log(3.)
        kernel = np.full((4, 6), -model.KERNEL_BOUND)
        kernel[:, -1] = 0.
        args = (np.full(4, .01), np.full((32, 4), 600), 93,
                np.zeros((32, 4)), kernel, np.zeros(4))
        low = model.state_draw(cold, *args)
        high = model.state_draw(warm, *args)
        self.assertTrue(np.all(low[2][:, 0] == 600))
        self.assertTrue(np.any(high[2][:, 0] < 600))
        self.assertTrue(np.any(low[0] != high[0]))

    def test_network_zero_matches_parent_counts_ticks_and_generated_ages(self):
        rng = np.random.default_rng(562)
        area = np.array([0, 0, 1, 1])
        fit = dict(beta=rng.normal(0, .025, (4, 15)), history_mean=np.zeros((4, 11)),
                   history_sd=np.ones((4, 11)), state_mean=np.zeros((4, 3)),
                   state_sd=np.ones((4, 3)), age_beta=rng.normal(0, .02, (4, 5)),
                   age_sd=np.ones((4, 4)), rho=np.full(4, .01))
        prefix = rng.binomial(1, .03, (3, 200, 4)).astype(np.int16)
        offset = np.full((96, 600, 4), .025)
        gain = rng.normal(0, .05, (3, 4))
        args = (fit, area, np.arange(3), offset, prefix, np.full((3, 4), 30),
                rng.normal(0, .2, (3, 4, 3)), 401, gain)
        parent = model.latent.network_rollout(*args)
        result = model.network_draw(*args, np.zeros((4, 6)), np.zeros(4))
        np.testing.assert_array_equal(result[0], parent[0])
        np.testing.assert_array_equal(result[1], parent[1])
        self.assertTrue(np.all(result[2] > 0))
        # For consecutive future bins the preceding generated phase sets age.
        tick = result[1][:, :-1]
        following_left = (np.arange(201, 500)[None, :, None] * 30)
        expected = np.minimum(following_left - tick, model.ar.clock.MAX_AGE)
        np.testing.assert_array_equal(result[2][:, 1:][tick >= 0], expected[tick >= 0])


if __name__ == "__main__":
    unittest.main()
