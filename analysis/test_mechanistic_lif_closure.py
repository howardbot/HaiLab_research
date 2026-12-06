"""Independent closure-first calibration contracts; no recording inputs."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import mechanistic_lif_closure as model


def toy():
    return replace(model.lif.Parameters(), dt_s=.001, start_s=-.05, end_s=.08,
                   noise_sd_pa=40., record_every_n=1,
                   local_delay_s=.002, feedforward_delay_s=.006, feedback_delay_s=.01)


class ClosureChecks(unittest.TestCase):
    def test_baseline_truncation_matches_all_full_mechanism_prefixes(self):
        p = toy()
        n = model.lif.build_network(4, 4, p, seed=17)
        n = model.recruitment.current_network(n, [240., 260., 120., 130., 150., 160.])
        baseline = model.lif.simulate(n, replace(p, end_s=0.), 'local_only', (), 3, 77)
        self.assertGreater(len(baseline['spike_step']), 0)
        for mechanism in model.recruitment.MECHANISMS:
            full = model.recruitment.simulate(n, p, ((.05, .1),), 3, 77, mechanism)
            before = full['spike_time_s'] < 0.
            for key in ('spike_step', 'spike_trial', 'spike_unit'):
                np.testing.assert_array_equal(full[key][before], baseline[key][baseline['spike_time_s'] < 0.])
            for key in ('voltage_trace_mv', 'g_exc_trace_ns', 'g_inh_trace_ns'):
                np.testing.assert_array_equal(full[key][full['trace_times_s'] <= 0.], baseline[key])

    def test_eleven_baseline_points_full_budget_brackets_and_nonmonotonic_flags(self):
        p = toy(); area = np.array([0, 1]); networks = [dict(area=area, inhibitory=np.zeros(2,bool)) for _ in range(2)]
        calls = []
        def simulate(network, settings, family, pulses, trials, seed):
            calls.append((settings.end_s, family, pulses, trials, seed))
            return network['baseline_current_pa']
        def rate(values, area):
            return np.r_[np.asarray(values) / 10., 0., 0.]
        with patch.object(model.lif, 'simulate', side_effect=simulate), \
             patch.object(model.fit, 'simulated_counts', side_effect=lambda result, *args: result), \
             patch.object(model.fit, 'area_rates', side_effect=rate):
            chosen, history = model.baseline_calibration(networks, p, np.array([12., 31.]), [71, 81])
        self.assertEqual(len(calls), 22)
        self.assertEqual([x[-1] for x in calls], [71, 81] * 11)
        self.assertTrue(all(x[:4] == (0., 'local_only', (), 576) for x in calls))
        np.testing.assert_array_equal(history['points'][:2], [[0., 0.], [500., 500.]])
        self.assertTrue(history['bracketed'].all()); self.assertFalse(history['nonmonotonic'].any())
        mean = history['rates'].mean(1)
        index = np.argmin(abs(mean - [12., 31.]), axis=0)
        np.testing.assert_array_equal(chosen, history['points'][index, np.arange(2)])
        with patch.object(model.lif, 'simulate', side_effect=simulate), \
             patch.object(model.fit, 'simulated_counts', side_effect=lambda result, *args: result), \
             patch.object(model.fit, 'area_rates', side_effect=lambda x, a: np.r_[50.-x/10., 0., 0.]):
            _, bad = model.baseline_calibration(networks, p, np.array([10., 80.]), [71, 81])
        np.testing.assert_array_equal(bad['bracketed'], [True, False])
        self.assertTrue(bad['nonmonotonic'].all())

    def test_constrained_qp_feasible_and_unreachable_mean_fallback(self):
        J = np.eye(6, 4) * .01
        A = np.array([[.1, 0., 0., 0.], [0., .1, 0., 0.]])
        delta, status = model.constrained_step(np.ones(4)*100., J, A, np.zeros(6), np.array([2., 3.]), np.array([10., 10.]), 1.)
        self.assertTrue(status['qp_success'])
        self.assertTrue(np.all(abs(status['proposed_linear_means'] - 10.) <= .5 + 1e-7))
        self.assertTrue(np.all(abs(delta) <= 100.))
        delta, status = model.constrained_step(np.array([0., 700., 10., 690.]), J, np.zeros((2, 4)), np.zeros(6), np.zeros(2), np.ones(2)*10., 1.)
        self.assertFalse(status['qp_success'])
        np.testing.assert_array_equal(delta, 0.)

    def test_success_flag_does_not_override_linear_constraint_check(self):
        fake = SimpleNamespace(success=True, x=np.zeros(4), status=0, nit=1, message='mock success')
        A = np.array([[.01, 0., 0., 0.], [0., .01, 0., 0.]])
        with patch.object(model, 'minimize', return_value=fake):
            delta, status = model.constrained_step(np.ones(4)*100., np.eye(6,4), A, np.zeros(6), np.zeros(2), np.ones(2)*10., 1.)
        self.assertFalse(status['qp_success'])
        np.testing.assert_allclose(delta[:2], [100., 100.])
        np.testing.assert_array_equal(delta[2:], 0.)

    def test_lexicographic_actual_simulation_guard(self):
        self.assertTrue(model.lex_accept((.2, .1, .1), (.1, .5, 9.)))
        self.assertFalse(model.lex_accept((.1, .1, .1), (.2, .01, .001)))
        self.assertTrue(model.lex_accept((.1, .2, .1), (.1, .1, 9.)))
        self.assertFalse(model.lex_accept((0., .2, .2), (.001, .01, .01)))
        self.assertTrue(model.lex_accept((0., .1, .2), (0., .2, .1)))
        self.assertFalse(model.lex_accept((0., .1, .2), (0., .01, .2)))
        self.assertFalse(model.lex_accept((0., .1, .2), (0., .01, .2 - 5e-13)))

    def test_twenty_one_visual_points_same_full_seeds_frozen_baseline_and_jacobians(self):
        p = toy(); area = np.array([0, 1]); networks = [dict(area=area, inhibitory=np.zeros(2,bool)) for _ in range(2)]
        baseline = np.array([80., 90.]); initial = np.array([100., 120., 110., 130.])
        M = np.array([[.02,0.,-.005,0.],[0.,.02,0.,-.005], [.01,0.,-.006,0.],[0.,.01,0.,-.006], [.005,0.,-.004,0.],[0.,.005,0.,-.004]])
        intercept = np.arange(6) + 15.
        target = np.r_[baseline/10., intercept + M @ (initial+10.)]
        mean_M = np.array([[.01,0.,-.004,0.], [0.,.01,0.,-.004]])
        target_mean = np.array([20., 22.]) + mean_M @ (initial+10.)
        calls = []
        def simulate(network, settings, pulses, trials, seed, mechanism):
            x = np.r_[network['visual_current_exc_pa'], network['visual_current_inh_pa']]
            np.testing.assert_array_equal(network['baseline_current_pa'], baseline)
            calls.append((trials, seed, settings.end_s))
            return x
        def moments(x, a): return np.r_[baseline/10., intercept + M@x]
        def rates(x, a): return np.r_[baseline/10., [20.,22.] + mean_M@x]
        for mechanism in model.recruitment.MECHANISMS:
            calls.clear()
            with patch.object(model.recruitment, 'simulate', side_effect=simulate), \
                 patch.object(model.fit, 'simulated_counts', side_effect=lambda result, *args: result), \
                 patch.object(model.recruitment, 'window_moments', side_effect=moments), \
                 patch.object(model.fit, 'area_rates', side_effect=rates):
                final, current, history = model.visual_calibration(networks,p,target,target_mean,[71,81],mechanism,baseline,initial)
            self.assertEqual(len(calls), 42)
            self.assertEqual([c[1] for c in calls], [71,81]*21)
            self.assertTrue(all(c[0] == 576 for c in calls))
            self.assertEqual(history['points'].shape, (21,4))
            np.testing.assert_array_equal(final[:2], baseline)
            np.testing.assert_allclose(history['jacobians'], np.broadcast_to(M / np.maximum(target[2:],5.)[:,None],(4,6,4)), atol=1e-14)
            np.testing.assert_allclose(history['mean_jacobians'], np.broadcast_to(mean_M,(4,2,4)), atol=1e-14)
            for iteration in range(4):
                np.testing.assert_allclose(history['singular_values'][iteration],np.linalg.svd(M / np.maximum(target[2:],5.)[:,None],compute_uv=False),atol=1e-14)
            np.testing.assert_array_equal(current['counts'].shape, (2,4))
            self.assertTrue(np.all(final[2:]>=0.) and np.all(final[2:]<=700.))

    def test_selection_uses_eligibility_then_fixed_lexicographic_fallback(self):
        rows=[dict(name='rect',eligible=True,training_window_rmse=.2,postmean_violation=0.,mean_relative_rate_error=.1),
              dict(name='recruit',eligible=False,training_window_rmse=.01,postmean_violation=.1,mean_relative_rate_error=.01),
              dict(name='fast',eligible=True,training_window_rmse=.2,postmean_violation=0.,mean_relative_rate_error=.2)]
        chosen, failed=model.choose(rows); self.assertEqual(chosen['name'],'rect'); self.assertFalse(failed)
        changed=[dict(r,eligible=False) for r in rows]
        chosen, failed=model.choose(changed); self.assertEqual(chosen['name'],'rect'); self.assertTrue(failed)


if __name__ == '__main__': unittest.main()
