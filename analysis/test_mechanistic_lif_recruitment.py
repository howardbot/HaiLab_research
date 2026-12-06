"""Independent physical cascade and six-current calibration contracts."""
import unittest
from unittest.mock import patch
from dataclasses import replace

import numpy as np

import mechanistic_lif_recruitment as model


def parameters(**kwargs):
    p = model.lif.Parameters(dt_s=.001, start_s=0., end_s=.03, record_every_n=1,
                             local_delay_s=.002, feedforward_delay_s=.003,
                             feedback_delay_s=.004, baseline_current_pa=0.,
                             visual_current_pa=0., noise_sd_pa=0., inhibitory_fraction=.5)
    return replace(p, **kwargs)


class RecruitmentChecks(unittest.TestCase):
    def test_cascade_matches_constant_input_closed_form_and_semigroup(self):
        q0, h0, S, dt, tq, u, th = .8, .15, 1., .07, .2, 1., .025
        a, b = (1 + u * S) / tq, 1 / th
        q_inf = 1 / (1 + u * S)
        expected_q = q_inf + (q0 - q_inf) * np.exp(-a * dt)
        expected_h = (h0 * np.exp(-b * dt) + S * q_inf * (1 - np.exp(-b * dt))
                      + S * (q0 - q_inf) * b * (np.exp(-a * dt) - np.exp(-b * dt)) / (b - a))
        actual = model.cascade_step(q0, h0, S, dt, tq, u, th)
        np.testing.assert_allclose(actual, [expected_q, expected_h], atol=1e-14)
        first = model.cascade_step(q0, h0, S, dt / 3, tq, u, th)
        np.testing.assert_allclose(model.cascade_step(*first, S, 2 * dt / 3, tq, u, th), actual, atol=1e-14)

    def test_cascade_equal_rate_limit_off_recovery_and_bounds(self):
        q0, h0, dt, th = .7, .2, .01, .025
        q, h = model.cascade_step(q0, h0, 1., dt, .05, 1., th)
        exponent = np.exp(-dt / th)
        expected_h = h0 * exponent + .5 * (1 - exponent) + (q0 - .5) * (dt / th) * exponent
        self.assertAlmostEqual(h, expected_h, places=13)
        self.assertAlmostEqual(q, .5 + .2 * exponent, places=13)
        q, h = model.cascade_step(.3, .8, 0., .1, .2, 1., .025)
        self.assertAlmostEqual(q, 1 - .7 * np.exp(-.5))
        self.assertAlmostEqual(h, .8 * np.exp(-4))
        for S in (0., 1.):
            q, h = model.cascade_step(np.linspace(0, 1, 11), np.linspace(1, 0, 11), S, 10., .2, 1., .025)
            self.assertTrue(np.all((q >= 0) & (q <= 1)))
            self.assertTrue(np.all((h >= 0) & (h <= 1)))

    def test_input_states_retain_memory_and_inhibition_is_delayed_without_empirical_curve(self):
        p = parameters(end_s=.12)
        profile = model.input_profiles(p, ((0., .02), (.06, .02)), model.MECHANISMS[1])
        self.assertEqual(profile["exc_drive"][0], 1.)
        self.assertEqual(profile["inh_drive"][0], 0.)
        self.assertGreater(profile["inh_drive"][1], 0.)
        self.assertLess(profile["q_exc"][60], 1.)
        self.assertGreater(profile["q_exc"][60], profile["q_exc"][20])
        self.assertGreater(profile["inh_drive"][20], 0.)  # Tail after current is off.
        self.assertLess(profile["exc_drive"][60], profile["exc_drive"][0])

    def test_six_current_map_respects_area_and_synthetic_source_type(self):
        p = parameters()
        n = model.lif.build_network(4, 4, p, seed=44)
        before = n["baseline_current_pa"].copy()
        v = np.array([100., 110., 200., 210., 300., 310.])
        changed = model.current_network(n, v)
        expected = np.where(n["inhibitory"], v[4:6][n["area"]], v[2:4][n["area"]])
        np.testing.assert_array_equal(changed["baseline_current_pa"], v[:2][n["area"]])
        np.testing.assert_array_equal(changed["visual_current_pa"], expected)
        np.testing.assert_array_equal(n["baseline_current_pa"], before)

    def test_rectangle_equal_class_drives_replays_parent_bit_for_bit(self):
        p = parameters(noise_sd_pa=50., end_s=.05)
        n = model.lif.build_network(4, 4, p, seed=88)
        n = model.current_network(n, np.array([200., 210., 150., 160., 150., 160.]))
        pulses = ((0., .02),)
        parent = model.lif.simulate(n, p, "local_only", pulses, 3, 78)
        result = model.simulate(n, p, pulses, 3, 78, model.MECHANISMS[0])
        for key in parent:
            np.testing.assert_array_equal(result[key], parent[key])

    def test_filtered_branch_preserves_source_delay_and_rejects_dale_violation(self):
        p = parameters(end_s=.008, refractory_s=.1, inhibitory_fraction=0.)
        n = model.lif.build_network(2, 2, p, seed=88)
        n["weights_exc_ns"][:] = 0.; n["weights_inh_ns"][:] = 0.
        n["weights_exc_ns"][0, 1, 0] = 2.
        n = model.current_network(n, np.zeros(6)); n["baseline_current_pa"][0] = 10000.
        result = model.simulate(n, p, (), 1, 77, model.MECHANISMS[1])
        arrival = np.flatnonzero(result["g_exc_trace_ns"][:, 1] > 0)[0]
        self.assertAlmostEqual(result["trace_times_s"][arrival], .001 + p.local_delay_s)
        n["inhibitory"][0] = True
        with self.assertRaises(ValueError):
            model.simulate(n, p, (), 1, 77, model.MECHANISMS[1])

    def test_window_moments_fixed_eight_targets_weights_and_heldout_isolation(self):
        counts = np.zeros((3, 75, 4)); area = np.array([0, 0, 1, 1])
        for k, (lo, hi, duration) in enumerate(model.WINDOWS):
            counts[:, lo:hi, :2] = k + 1
            counts[:, lo:hi, 2:] = 2 * (k + 1)
        expected = np.array([100., 200., 200., 400., 300., 600., 400., 800.])
        np.testing.assert_allclose(model.window_moments(counts[:2], area, np.array([1., .5])), expected)
        counts[2] = 99999
        np.testing.assert_allclose(model.window_moments(counts[:2], area, np.array([1., .5])), expected)

    def test_linear_mock_jacobian_budget_scaling_rank_and_seed_averaging(self):
        p = parameters()
        networks = [model.lif.build_network(2, 2, p, seed=seed) for seed in (33, 55)]
        matrix = np.zeros((8, 6))
        matrix[:6] = np.diag(np.arange(1, 7) * .01)
        matrix[6:] = .002
        intercept = np.arange(8) + 10.
        initial = np.array([100., 110., 120., 130., 140., 150.])
        target = intercept + matrix @ (initial + 10)
        normalizer = np.maximum(target, 5.)
        calls = []

        def simulate(n, settings, pulses, trials, seed, mechanism):
            values = np.r_[n["baseline_current_pa"][[0, 2]],
                           n["visual_current_exc_pa"][[0, 2]], n["visual_current_inh_pa"][[0, 2]]]
            calls.append((seed, trials))
            return dict(values=values, seed=seed)

        def counts(result, settings, nunit):
            return result

        def moments(result, area):
            perturbation = 1. if result["seed"] == 71 else -1.
            return intercept + matrix @ result["values"] + perturbation

        for mechanism in model.MECHANISMS:
            calls.clear()
            with patch.object(model, "simulate", side_effect=simulate), \
                    patch.object(model.fit, "simulated_counts", side_effect=counts), \
                    patch.object(model, "window_moments", side_effect=moments):
                final, history = model.calibrate(networks, p, target, [71, 81], mechanism, initial)
            self.assertEqual(len(calls), 58)
            self.assertEqual([x[0] for x in calls], [71, 81] * 29)
            self.assertTrue(all(x[1] == 24 for x in calls))
            self.assertEqual(history["points"].shape, (29, 6))
            np.testing.assert_allclose(history["jacobians"], np.broadcast_to(matrix / normalizer[:, None], (4, 8, 6)), atol=1e-14)
            np.testing.assert_array_equal(history["jacobian_ranks"], 6)
            for index in range(4):
                np.testing.assert_allclose(history["singular_values"][index], np.linalg.svd(matrix / normalizer[:, None], compute_uv=False), atol=1e-14)
            self.assertTrue(np.all(final >= model.BOUNDS[:, 0]) & np.all(final <= model.BOUNDS[:, 1]))
            self.assertTrue(np.linalg.norm((target - (intercept + matrix @ final)) / normalizer)
                            < np.linalg.norm((target - (intercept + matrix @ initial)) / normalizer))

    def test_fixed_candidate_selection_and_flagged_no_eligible_fallback(self):
        rows = [dict(name="rect", eligible=True, training_window_rmse=.2, mean_relative_rate_error=.1),
                dict(name="recruit", eligible=False, training_window_rmse=.0, mean_relative_rate_error=.2),
                dict(name="fast", eligible=True, training_window_rmse=.2, mean_relative_rate_error=.3)]
        chosen, failed = model.choose(rows)
        self.assertEqual(chosen["name"], "rect"); self.assertFalse(failed)
        chosen, failed = model.choose([dict(row, eligible=False) for row in rows])
        self.assertEqual(chosen["name"], "rect"); self.assertTrue(failed)


if __name__ == "__main__":
    unittest.main()
