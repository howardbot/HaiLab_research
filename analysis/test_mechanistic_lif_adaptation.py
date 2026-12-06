"""Independent dynamics and training contracts for autonomous adaptation."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import mechanistic_lif_adaptation as model


def parameters(**changes):
    p = model.lif.Parameters(dt_s=.001, start_s=0., end_s=.03, record_every_n=1,
                             local_delay_s=.002, feedforward_delay_s=.003,
                             feedback_delay_s=.004, baseline_current_pa=0.,
                             visual_current_pa=0., noise_sd_pa=0., inhibitory_fraction=0.)
    return replace(p, **changes)


def network(p):
    output = model.lif.build_network(2, 2, p, seed=22)
    output["weights_exc_ns"][:] = 0.
    output["weights_inh_ns"][:] = 0.
    return output


class MechanisticAdaptationChecks(unittest.TestCase):
    def test_resource_exact_on_off_closed_forms_and_semigroup(self):
        initial = np.array([.2, .7, 1.])
        stimulus = np.array([0., 1., 2.])
        tau, u, duration = .2, 4., .15
        factor = 1 + u * stimulus
        equilibrium = 1 / factor
        expected = equilibrium + (initial - equilibrium) * np.exp(-factor * duration / tau)
        np.testing.assert_allclose(model.resource_step(initial, stimulus, duration, tau, u), expected, atol=1e-14)
        first = model.resource_step(initial, stimulus, duration / 3, tau, u)
        np.testing.assert_allclose(model.resource_step(first, stimulus, duration * 2 / 3, tau, u), expected, atol=1e-14)
        recovered = model.resource_step(.2, 0., .1, .2, 4.)
        self.assertAlmostEqual(recovered, 1 - .8 * np.exp(-.5))
        for stimulus in [0., 1., 2.]:
            q = model.resource_step(np.linspace(0, 1, 101), stimulus, 100., .2, 4.)
            self.assertTrue(np.all((q >= 0.) & (q <= 1.)))

    def test_resource_continues_between_pulses_instead_of_resetting(self):
        p = parameters(end_s=.08)
        n = network(p); n["visual_current_pa"][:] = 100.
        mechanism = model.Mechanism("depress", depression_tau_s=.02, depression_u=4.)
        result = model.simulate(n, p, pulses=((0., .02), (.04, .02)), n_trials=1, seed=7, mechanism=mechanism)
        q = result["resource_trace"]
        self.assertEqual(q[0], 1.)
        self.assertLess(q[20], q[0])
        self.assertGreater(q[40], q[20])
        self.assertLess(q[40], 1.)
        np.testing.assert_allclose(result["visual_current_trace_pa"][0], 100.)
        np.testing.assert_allclose(result["visual_current_trace_pa"][40], 100 * q[40], atol=5e-6)
        self.assertLess(result["visual_current_trace_pa"][40, 0], result["visual_current_trace_pa"][0, 0])

    def test_adaptation_decay_then_endpoint_jump_with_physical_current_units(self):
        current = np.array([0., 10., 25.])
        spike = np.array([True, False, True])
        np.testing.assert_allclose(model.adaptation_step(current, spike, .1, .2, 25.),
                                   current * np.exp(-.5) + 25 * spike)
        with self.assertRaises(ValueError):
            model.adaptation_step(current, spike, .1, .2, -1.)

    def test_generated_spike_adaptation_applies_next_step_and_decays_in_refractory(self):
        p = parameters(end_s=.006, refractory_s=.02)
        n = network(p); n["baseline_current_pa"][0] = 10000.
        mechanism = model.Mechanism("adapt", adaptation_tau_s=.2, adaptation_jump_pa=25.)
        result = model.simulate(n, p, pulses=(), n_trials=1, seed=7, mechanism=mechanism)
        np.testing.assert_array_equal(result["spike_step"], [1])
        adaptation = result["adaptation_trace_pa"][:, 0]
        self.assertEqual(adaptation[0], 0.)
        self.assertEqual(adaptation[1], 25.)
        np.testing.assert_allclose(adaptation[1:], 25 * np.exp(-np.arange(6) * .001 / .2), atol=2e-6)
        self.assertEqual(result["current_trace_pa"][0, 0], 10000.)
        self.assertEqual(result["current_trace_pa"][1, 0], 9975.)
        np.testing.assert_array_equal(result["voltage_trace_mv"][1:, 0], p.reset_mv)
        np.testing.assert_array_equal(result["adaptation_trace_pa"][:, 1:], 0.)

    def test_zero_mechanism_delegates_parent_at_same_new_long_burnin_parameters(self):
        p = parameters(start_s=-1.25, end_s=.05, noise_sd_pa=80.)
        n = network(p); n["baseline_current_pa"][:] = 400.
        parent = model.lif.simulate(n, p, family="reciprocal_shared", pulses=((0., .04),), n_trials=2, seed=99)
        result = model.simulate(n, p, family="reciprocal_shared", pulses=((0., .04),), n_trials=2, seed=99,
                                mechanism=model.Mechanism())
        for key in parent:
            np.testing.assert_array_equal(result[key], parent[key])
        np.testing.assert_array_equal(result["resource_trace"], 1.)
        np.testing.assert_array_equal(result["adaptation_trace_pa"], 0.)

    def test_nonzero_mechanisms_preserve_endpoint_delay_and_source_constraints(self):
        p = parameters(end_s=.008, refractory_s=.1)
        n = network(p); n["baseline_current_pa"][0] = 10000.
        n["weights_exc_ns"][0, 1, 0] = 2.
        for mechanism in [model.MECHANISMS[1], model.MECHANISMS[3]]:
            result = model.simulate(n, p, pulses=(), n_trials=1, seed=10, mechanism=mechanism)
            arrival = np.flatnonzero(result["g_exc_trace_ns"][:, 1] > 0)[0]
            source = result["spike_time_s"][result["spike_unit"] == 0][0]
            self.assertAlmostEqual(result["trace_times_s"][arrival], source + p.local_delay_s)
        bad = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in n.items()}
        bad["inhibitory"][0] = True
        with self.assertRaises(ValueError):
            model.simulate(bad, p, pulses=(), n_trials=1, mechanism=model.MECHANISMS[1])

    def test_contrast_targets_use_fixed_windows_training_only_and_training_normalizer(self):
        area = np.array([0, 0, 1, 1]); counts = np.zeros((4, 75, 4))
        counts[:2, 30:40] = [2., 2., 4., 4.]
        counts[:2, 45:75] = [1., 1., 2., 2.]
        data = dict(binned_counts=counts, weights=np.array([1., .5, 1., 1.]), area=area)
        train = np.array([True, True, False, False])
        target = model.contrast_target(data, train)
        np.testing.assert_allclose(target["early_hz"], [200., 400.])
        np.testing.assert_allclose(target["late_hz"], [100., 200.])
        np.testing.assert_allclose(target["post_hz"], [100., 200.])
        np.testing.assert_allclose(target["normalized_contrast"], [1., 1.])
        poisoned = dict(data, binned_counts=counts.copy(), weights=data["weights"].copy())
        poisoned["binned_counts"][~train] = 9999; poisoned["weights"][~train] = 1000.
        for key, value in target.items():
            np.testing.assert_array_equal(model.contrast_target(poisoned, train)[key], value)
        simulated = model.simulated_contrast(counts[:2], area, np.array([50., 100.]))
        np.testing.assert_allclose(simulated, [2., 2.])
        zero = model.simulated_contrast(counts[:2], area, np.zeros(2))
        np.testing.assert_allclose(zero, [20., 40.])

    def test_selection_uses_rectangle_relative_fano_guard_and_fixed_tie_order(self):
        rows = [dict(name="rectangle", training_fano_distance=.4, rate_closure_pass=True,
                     fano_valid=True, contrast_rmse=.3, mean_relative_rate_error=.01),
                dict(name="a", training_fano_distance=.61, rate_closure_pass=True,
                     fano_valid=True, contrast_rmse=0., mean_relative_rate_error=.02),
                dict(name="b", training_fano_distance=.59, rate_closure_pass=True,
                     fano_valid=True, contrast_rmse=.3, mean_relative_rate_error=.03)]
        chosen, failed = model.choose_mechanism(rows)
        self.assertEqual(chosen["name"], "rectangle"); self.assertFalse(failed)
        self.assertFalse(rows[1]["eligible"]); self.assertTrue(rows[2]["eligible"])
        failed_rows = [dict(row, rate_closure_pass=False) for row in rows]
        chosen, failed = model.choose_mechanism(failed_rows)
        self.assertTrue(failed); self.assertEqual(chosen["name"], "rectangle")

    def test_initializer_uses_known_input_integral_and_physical_b_tau_rate(self):
        p = parameters()
        target = np.array([5., 8., 10., 12.])
        for mechanism in model.MECHANISMS:
            q_inf = 1 / (1 + mechanism.depression_u)
            tau_on = mechanism.depression_tau_s / (1 + mechanism.depression_u)
            factor = (q_inf * .45 + (1 - q_inf) * tau_on * (1 - np.exp(-.45 / tau_on))) / .5
            self.assertAlmostEqual(model.mean_visual_resource(mechanism), factor)
            absolute = (model.fit.rate_to_current(target, p)
                        + mechanism.adaptation_jump_pa * mechanism.adaptation_tau_s * target)
            expected = np.r_[absolute[:2], (absolute[2:] - absolute[:2]) / factor]
            expected = np.clip(expected, model.fit.CURRENT_BOUNDS[:, 0], model.fit.CURRENT_BOUNDS[:, 1])
            np.testing.assert_allclose(model.mechanism_initializer(target, p, mechanism), expected, atol=1e-12)
        self.assertEqual(model.mean_visual_resource(model.Mechanism()), .9)

    def test_all_five_mechanisms_receive_equal_two_graph_calibration_budget(self):
        p = parameters()
        networks = [network(p), network(p)]
        target = np.array([5., 8., 10., 12.])
        dummy = dict(n_trials=np.asarray(24), spike_step=np.array([], int),
                     spike_trial=np.array([], int), spike_unit=np.array([], int))
        for mechanism in model.MECHANISMS:
            calls = []

            def simulate(n, settings, family, pulses, trials, seed, used_mechanism):
                calls.append((family, trials, seed, used_mechanism))
                return dummy

            with patch.object(model, "simulate", side_effect=simulate), \
                    patch.object(model.fit, "area_rates", return_value=target.copy()):
                currents, history = model.calibrate_currents(networks, p, "feedforward", target,
                                                             [71, 81], mechanism, n_trials=24)
            self.assertEqual(len(calls), 6)
            self.assertEqual([c[2] for c in calls], [71, 81] * 3)
            self.assertTrue(all(c[0] == "feedforward" and c[1] == 24 and c[3] == mechanism for c in calls))
            self.assertEqual(len(history), 3)
            np.testing.assert_allclose(currents, model.mechanism_initializer(target, p, mechanism), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
