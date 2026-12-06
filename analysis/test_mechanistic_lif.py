"""Independent physical and causal contracts for the illustrative LIF core."""
import inspect
import unittest
from dataclasses import replace

import numpy as np

import mechanistic_lif as model


def settings(**changes):
    base = model.Parameters(dt_s=.001, start_s=0., end_s=.03,
                            local_delay_s=.002, feedforward_delay_s=.003,
                            feedback_delay_s=.004, baseline_current_pa=0.,
                            visual_current_pa=0., noise_sd_pa=0.,
                            inhibitory_fraction=0., record_every_n=1)
    return replace(base, **changes)


def empty_network(p, n_cip=2, n_v3a=2):
    network = model.build_network(n_cip, n_v3a, p, seed=18)
    network["weights_exc_ns"][:] = 0.
    network["weights_inh_ns"][:] = 0.
    return network


class MechanisticLIFChecks(unittest.TestCase):
    def test_exact_constant_conductance_voltage_with_physical_units(self):
        p = settings(dt_s=.0003, local_delay_s=.0006,
                     feedforward_delay_s=.0009, feedback_delay_s=.0012)
        voltage = np.array([-72., -60., -40.])
        ge, gi, current = np.array([0., 2., 7.]), np.array([0., 4., 1.]), np.array([100., -20., 70.])
        conductance = p.leak_ns + ge + gi
        equilibrium = (p.leak_ns * p.rest_mv + ge * p.exc_reversal_mv
                       + gi * p.inh_reversal_mv + current) / conductance
        tau_ms = p.capacitance_pf / conductance
        expected = equilibrium + (voltage - equilibrium) * np.exp(-p.dt_s * 1000 / tau_ms)
        np.testing.assert_allclose(model.voltage_step(voltage, ge, gi, current, p), expected,
                                   atol=1e-13, rtol=0)
        # Two half steps equal a full step when conductances/current are fixed.
        half = replace(p, dt_s=p.dt_s / 2)
        first = model.voltage_step(voltage, ge, gi, current, half)
        np.testing.assert_allclose(model.voltage_step(first, ge, gi, current, half), expected, atol=1e-13)
        self.assertGreater(model.voltage_step(-60., 3., 0., 0., p), model.voltage_step(-60., 0., 0., 0., p))
        self.assertLess(model.voltage_step(-60., 0., 3., 0., p), model.voltage_step(-60., 0., 0., 0., p))

    def test_subthreshold_trajectory_matches_independent_closed_form(self):
        p = settings(initial_voltage_mv=-70., end_s=.05)
        network = empty_network(p)
        network["baseline_current_pa"][:] = 100.
        output = model.simulate(network, p, pulses=(), n_trials=1, seed=10)
        equilibrium = p.rest_mv + 100. / p.leak_ns
        expected = equilibrium + (p.initial_voltage_mv - equilibrium) * np.exp(
            -output["trace_times_s"] * 1000 * p.leak_ns / p.capacitance_pf)
        np.testing.assert_allclose(output["voltage_trace_mv"], expected[:, None] + np.zeros((len(expected), 4)), atol=4e-6)
        self.assertEqual(len(output["spike_time_s"]), 0)

    def test_threshold_reset_refractory_and_endpoint_timestamp(self):
        p = settings(end_s=.01, refractory_s=.002)
        network = empty_network(p)
        network["baseline_current_pa"][:] = 10000.
        result = model.simulate(network, p, pulses=(), n_trials=1, seed=10)
        for unit in range(4):
            select = result["spike_unit"] == unit
            np.testing.assert_array_equal(result["spike_step"][select], [1, 4, 7, 10])
            np.testing.assert_allclose(result["spike_time_s"][select], [.001, .004, .007, .010], atol=1e-15)
        self.assertTrue(np.all(result["spike_pre_reset_mv"] >= p.threshold_mv))
        np.testing.assert_array_equal(result["voltage_trace_mv"][1:], p.reset_mv)

    def test_exact_delayed_arrival_and_exponential_conductance_decay(self):
        p = settings(end_s=.008, refractory_s=.1)
        network = empty_network(p)
        network["baseline_current_pa"][0] = 10000.
        network["weights_exc_ns"][0, 1, 0] = 2.
        result = model.simulate(network, p, pulses=(), n_trials=1, seed=10)
        source = result["spike_time_s"][result["spike_unit"] == 0]
        np.testing.assert_array_equal(source, [.001])
        target_g = result["g_exc_trace_ns"][:, 1]
        arrival = np.flatnonzero(target_g > 0)[0]
        self.assertAlmostEqual(result["trace_times_s"][arrival], source[0] + p.local_delay_s)
        self.assertAlmostEqual(target_g[arrival], 2.)
        expected = 2 * np.exp(-(result["trace_times_s"][arrival:] - .003) / p.exc_tau_s)
        np.testing.assert_allclose(target_g[arrival:], expected, atol=1e-7)
        # Delivery at a start boundary alters only the END of that target step.
        self.assertEqual(result["voltage_trace_mv"][arrival, 1], p.rest_mv)
        self.assertGreater(result["voltage_trace_mv"][arrival + 1, 1], p.rest_mv)

    def test_simultaneous_sources_add_without_order_or_same_step_feedback(self):
        p = settings(end_s=.006, refractory_s=.1)
        network = empty_network(p, 3, 2)
        network["baseline_current_pa"][:2] = 10000.
        network["weights_exc_ns"][0, 2, 0] = 1.25
        network["weights_exc_ns"][0, 2, 1] = 2.5
        result = model.simulate(network, p, pulses=(), n_trials=1, seed=3)
        np.testing.assert_array_equal(result["g_exc_trace_ns"][:3, 2], 0.)
        self.assertAlmostEqual(result["g_exc_trace_ns"][3, 2], 3.75)
        # Relabeling within the same area must just relabel deterministic output.
        permutation = np.array([2, 0, 1, 4, 3])
        changed = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in network.items()}
        for key in ["area", "inhibitory", "baseline_current_pa", "visual_current_pa"]:
            changed[key] = network[key][permutation]
        for key in ["weights_exc_ns", "weights_inh_ns"]:
            changed[key] = network[key][:, permutation][:, :, permutation]
        other = model.simulate(changed, p, pulses=(), n_trials=1, seed=3)
        np.testing.assert_array_equal(other["voltage_trace_mv"], result["voltage_trace_mv"][:, permutation])
        np.testing.assert_array_equal(other["g_exc_trace_ns"], result["g_exc_trace_ns"][:, permutation])

    def test_source_dale_signs_cross_directions_and_readout_mapping(self):
        p = settings(inhibitory_fraction=.25, local_probability=1., cross_probability=1.)
        network = model.build_network(8, 12, p, seed=91, observed_counts=(3, 5))
        ge, gi, inhibitory, area = [network[key] for key in ["weights_exc_ns", "weights_inh_ns", "inhibitory", "area"]]
        self.assertTrue(np.all(ge >= 0) and np.all(gi >= 0))
        self.assertFalse(np.any(ge[:, :, inhibitory]))
        self.assertFalse(np.any(gi[:, :, ~inhibitory]))
        self.assertFalse(np.any(gi[1:]))
        np.testing.assert_array_equal(np.diag(ge[0]), 0.)
        np.testing.assert_array_equal(np.diag(gi[0]), 0.)
        self.assertEqual(inhibitory[area == 0].sum(), 2)
        self.assertEqual(inhibitory[area == 1].sum(), 3)
        for target, source in zip(*np.nonzero(ge[1])):
            self.assertEqual((area[target], area[source]), (0, 1))
        for target, source in zip(*np.nonzero(ge[2])):
            self.assertEqual((area[target], area[source]), (1, 0))
        readout = network["readout_indices"]
        np.testing.assert_array_equal(np.bincount(area[readout]), [3, 5])
        self.assertEqual(len(np.unique(readout)), 8)
        before = ge.copy()
        exc, _ = model.active_weights(network, "feedforward")
        self.assertTrue(np.any(exc[1]))
        self.assertFalse(np.any(exc[2]))
        np.testing.assert_array_equal(ge, before)

    def test_trial_states_reset_and_seed_reproduces_full_simulation(self):
        p = settings(end_s=.05)
        network = empty_network(p)
        network["baseline_current_pa"][:] = 450.
        deterministic = model.simulate(network, p, pulses=(), n_trials=3, seed=80)
        one = model.simulate(network, p, pulses=(), n_trials=1, seed=80)
        for trial in range(3):
            take = deterministic["spike_trial"] == trial
            np.testing.assert_array_equal(deterministic["spike_step"][take], one["spike_step"])
            np.testing.assert_array_equal(deterministic["spike_unit"][take], one["spike_unit"])
        noisy = replace(p, noise_sd_pa=100.)
        first = model.simulate(network, noisy, family="shared_only", pulses=(), n_trials=3, seed=99)
        second = model.simulate(network, noisy, family="shared_only", pulses=(), n_trials=3, seed=99)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertFalse(np.all(first["final_voltage_mv"][0] == first["final_voltage_mv"][1]))

    def test_readout_choice_does_not_change_hidden_circuit_or_simulation(self):
        p = settings(inhibitory_fraction=.25, noise_sd_pa=60., end_s=.02)
        all_units = model.build_network(8, 12, p, seed=54)
        subset = model.build_network(8, 12, p, seed=54, observed_counts=(3, 5))
        for key in ["area", "inhibitory", "weights_exc_ns", "weights_inh_ns",
                    "baseline_current_pa", "visual_current_pa"]:
            np.testing.assert_array_equal(subset[key], all_units[key])
        first = model.simulate(all_units, p, family="reciprocal_shared", n_trials=2, seed=99)
        second = model.simulate(subset, p, family="reciprocal_shared", n_trials=2, seed=99)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])

    def test_rectangular_input_and_no_empirical_future_data_api(self):
        times = np.array([-.001, 0., .001, .002, .003])
        np.testing.assert_array_equal(model.pulse_envelope(times, ((0., .002),)), [0., 1., 1., 0., 0.])
        self.assertEqual(set(inspect.signature(model.simulate).parameters),
                         {"network", "p", "family", "pulses", "n_trials", "seed"})
        p = settings(end_s=.004)
        network = empty_network(p)
        network["visual_current_pa"][:] = 50.
        result = model.simulate(network, p, pulses=((0., .002),), n_trials=1, seed=5)
        np.testing.assert_array_equal(result["visual_current_trace_pa"][:4],
                                      np.array([50., 50., 0., 0.])[:, None] + np.zeros((4, 4)))


if __name__ == "__main__":
    unittest.main()
