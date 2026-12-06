"""Training isolation and fair low-dimensional mechanism-calibration contracts."""
import unittest
from unittest.mock import patch

import numpy as np

import mechanistic_lif_fit as model


class MechanisticLIFFitChecks(unittest.TestCase):
    def test_current_map_has_only_four_area_parameters_and_does_not_mutate_graph(self):
        p = model.lif.Parameters()
        network = model.lif.build_network(5, 7, p, seed=19)
        before = {key: value.copy() for key, value in network.items() if isinstance(value, np.ndarray)}
        fitted = model.current_network(network, np.array([140., 175., 80., -10.]))
        np.testing.assert_array_equal(fitted["baseline_current_pa"], np.where(network["area"] == 0, 140., 175.))
        np.testing.assert_array_equal(fitted["visual_current_pa"], np.where(network["area"] == 0, 80., -10.))
        for key, value in before.items():
            np.testing.assert_array_equal(network[key], value)
        np.testing.assert_array_equal(fitted["weights_exc_ns"], network["weights_exc_ns"])

    def test_rates_use_matched_windows_weights_and_no_unit_identity(self):
        area = np.array([0, 0, 1])
        counts = np.zeros((2, 75, 3))
        counts[0, :25] = [1., 3., 2.]
        counts[1, :25] = [3., 1., 4.]
        counts[0, 25:] = [2., 4., 1.]
        counts[1, 25:] = [4., 2., 3.]
        np.testing.assert_allclose(model.area_rates(counts, area, np.array([1., .5])),
                                   [200., 800 / 3., 300., 500 / 3.])
        permute = [1, 0, 2]
        np.testing.assert_array_equal(model.area_rates(counts[:, :, permute], area[permute]),
                                      model.area_rates(counts, area))

    def test_endpoint_spikes_follow_exact_half_open_observation_bins(self):
        p = model.lif.Parameters(dt_s=.001, start_s=-.5, end_s=.5,
                                 local_delay_s=.002, feedforward_delay_s=.006, feedback_delay_s=.010)
        result = dict(n_trials=np.asarray(1), spike_step=np.array([249, 250, 259, 260, 499, 500, 999, 1000]),
                      spike_trial=np.zeros(8, int), spike_unit=np.zeros(8, int))
        counts = model.simulated_counts(result, p, 2)
        # Keep[-.25,.5), assign exact stepEND t=0 to the first post bin.
        self.assertEqual(counts.sum(), 6)
        self.assertEqual(counts[0, 0, 0], 2)
        self.assertEqual(counts[0, 1, 0], 1)
        self.assertEqual(counts[0, 24, 0], 1)
        self.assertEqual(counts[0, 25, 0], 1)
        self.assertEqual(counts[0, 74, 0], 1)

    def test_constant_current_inverse_recovers_analytic_uncoupled_rate(self):
        p = model.lif.Parameters()
        requested = np.array([5., 15., 40., 100.])
        current = model.rate_to_current(requested, p)
        equilibrium = p.rest_mv + current / p.leak_ns
        integration_ms = (p.capacitance_pf / p.leak_ns
                          * np.log((equilibrium - p.reset_mv) / (equilibrium - p.threshold_mv)))
        recovered = 1000. / (integration_ms + 1000 * p.refractory_s)
        np.testing.assert_allclose(recovered, requested, rtol=1e-10, atol=1e-10)

    def test_every_family_gets_same_six_simulations_and_prescribed_seed_pair(self):
        p = model.lif.Parameters()
        networks = [model.lif.build_network(2, 2, p, seed=seed) for seed in [15, 25]]
        target = np.array([10., 12., 20., 22.])
        noise_seeds = [75, 85]
        outputs = []
        for family in model.FAMILIES:
            calls = []

            def simulate(network, settings, used_family, pulses, n_trials, seed):
                calls.append((used_family, pulses, n_trials, seed))
                return dict(n_trials=np.asarray(n_trials), spike_step=np.array([], int),
                            spike_trial=np.array([], int), spike_unit=np.array([], int))

            # Reaching the target should not stop one family before the others.
            with patch.object(model.lif, "simulate", side_effect=simulate), \
                    patch.object(model, "area_rates", return_value=target.copy()):
                current, history = model.calibrate_currents(networks, p, family, target, noise_seeds, n_trials=24)
            self.assertEqual(len(calls), 6)
            self.assertEqual([c[-1] for c in calls], noise_seeds * 3)
            self.assertTrue(all(c[0] == family and c[1] == model.VISUAL_PULSES and c[2] == 24 for c in calls))
            self.assertEqual([h["iteration"] for h in history], [0, 1, 2])
            self.assertTrue(np.all(current >= model.CURRENT_BOUNDS[:, 0]))
            self.assertTrue(np.all(current <= model.CURRENT_BOUNDS[:, 1]))
            outputs.append(current)
        for current in outputs[1:]:
            np.testing.assert_array_equal(current, outputs[0])

    def test_dispersion_removes_condition_and_group_means_and_collapses_duplicates(self):
        rng = np.random.default_rng(592)
        condition = np.tile(np.arange(4), 3)
        group = np.repeat(np.arange(3), 4)
        area = np.array([0, 0, 1, 1])
        counts = np.zeros((12, 75, 4))
        totals = rng.poisson(5., (12, 4)).astype(float)
        counts[:, 25] = totals
        actual = model.dispersion(counts, condition, group, np.ones(12), area)
        # Independent balanced two-way residualization.
        matrix = totals.reshape(3, 4, 4)
        residual = matrix - matrix.mean(0, keepdims=True) - matrix.mean(1, keepdims=True) + matrix.mean((0, 1), keepdims=True)
        dof = (3 - 1) * (4 - 1)
        variance = (residual**2).sum((0, 1)) / dof
        np.testing.assert_allclose(actual["fano"], variance / totals.mean(0), atol=1e-12)
        population = np.stack([residual[:, :, area == a].mean(-1) for a in [0, 1]], axis=-1).reshape(-1, 2)
        np.testing.assert_allclose(actual["covariance"], population.T @ population / dof, atol=1e-12)
        duplicate = np.r_[np.arange(12), 0]
        weights = np.ones(13); weights[[0, -1]] = .5
        collapsed = model.dispersion(counts[duplicate], condition[duplicate], group[duplicate], weights, area)
        for key in actual:
            np.testing.assert_allclose(actual[key], collapsed[key], atol=1e-12)

    def test_fano_distance_ignores_arbitrary_unit_order_but_not_undefined_simulated_units(self):
        area = np.array([0, 0, 1, 1])
        real = dict(fano=np.array([.5, 1.5, 1., 2.]))
        shuffled = dict(fano=np.array([1.5, .5, 2., 1.]))
        self.assertEqual(model.fano_distance(real, shuffled, area), 0.)
        invalid = dict(fano=np.array([np.nan, .5, 1., 2.]))
        self.assertGreaterEqual(model.fano_distance(real, invalid, area), 1e5)

    def test_selection_respects_rate_guard_and_marks_rate_only_fallback(self):
        rows = [dict(candidate="a", rate_closure_pass=True, training_fano_distance=.5, mean_relative_rate_error=.01),
                dict(candidate="b", rate_closure_pass=False, training_fano_distance=0., mean_relative_rate_error=.2),
                dict(candidate="c", rate_closure_pass=True, training_fano_distance=.2, mean_relative_rate_error=.05)]
        selected, fallback = model.choose_candidate(rows)
        self.assertEqual(selected["candidate"], "c"); self.assertFalse(fallback)
        failed = [dict(r, rate_closure_pass=False) for r in rows]
        selected, fallback = model.choose_candidate(failed)
        self.assertEqual(selected["candidate"], "a"); self.assertTrue(fallback)

    def test_outer_test_poison_cannot_change_training_targets_or_fitted_currents(self):
        rng = np.random.default_rng(705)
        ntrial = 36
        train = np.arange(ntrial) < 24
        data = dict(binned_counts=rng.poisson(.2, (ntrial, 75, 4)),
                    area=np.array([0, 0, 1, 1]), condition=np.tile(np.arange(12), 3),
                    group=np.repeat(np.arange(3), 12), weights=np.ones(ntrial))
        altered = {key: value.copy() for key, value in data.items()}
        altered["binned_counts"][~train] += 30000
        altered["condition"][~train] = 1000
        altered["group"][~train] = 1000
        altered["weights"][~train] = 1000.
        first = model.target_statistics(data, train)
        second = model.target_statistics(altered, train)
        np.testing.assert_array_equal(first["rates"], second["rates"])
        for key in first["dispersion"]:
            np.testing.assert_array_equal(first["dispersion"][key], second["dispersion"][key])
        p = model.lif.Parameters()
        networks = [model.lif.build_network(2, 2, p, seed=seed) for seed in [15, 25]]
        dummy = dict(n_trials=np.asarray(24), spike_step=np.array([], int),
                     spike_trial=np.array([], int), spike_unit=np.array([], int))
        fitted = []
        for target in [first["rates"], second["rates"]]:
            with patch.object(model.lif, "simulate", return_value=dummy), \
                    patch.object(model, "area_rates", return_value=target.copy()):
                fitted.append(model.calibrate_currents(networks, p, "reciprocal", target, [75, 85])[0])
        np.testing.assert_array_equal(fitted[0], fitted[1])

    def test_current_fit_averages_both_graphs_before_any_correction(self):
        p = model.lif.Parameters()
        networks = [model.lif.build_network(2, 2, p, seed=seed) for seed in [15, 25]]
        target = np.array([10., 12., 20., 22.])
        difference = np.array([1., -2., 3., -4.])
        dummy = dict(n_trials=np.asarray(24), spike_step=np.array([], int),
                     spike_trial=np.array([], int), spike_unit=np.array([], int))
        predictions = [target - difference, target + difference] * 3
        with patch.object(model.lif, "simulate", return_value=dummy), \
                patch.object(model, "area_rates", side_effect=predictions):
            currents, history = model.calibrate_currents(networks, p, "local_only", target, [75, 85])
        for row in history:
            np.testing.assert_array_equal(row["rates"], target)
            np.testing.assert_array_equal(row["rates_per_graph"], predictions[:2])
        np.testing.assert_array_equal(currents, history[0]["currents"])


if __name__ == "__main__":
    unittest.main()
