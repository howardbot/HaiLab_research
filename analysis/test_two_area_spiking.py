"""Causality, sign constraints and timing checks for the simulation prototype."""
import unittest
import numpy as np

from two_area_spiking import (Parameters, inverse_softplus, make_weights, simulate,
                              softplus, stimulus_envelope, synthetic_types, window_mask)


class SpikingNetworkChecks(unittest.TestCase):
    def test_type_counts_and_dales_signs(self):
        p = Parameters(local_probability=1., cross_probability=1.)
        rng = np.random.default_rng(2)
        area = np.r_[np.zeros(8, int), np.ones(13, int)]
        inh = np.r_[synthetic_types(8, .25, rng), synthetic_types(13, .25, rng)]
        self.assertEqual(inh[:8].sum(), 2)
        self.assertEqual(inh[8:].sum(), 3)
        local, ff, fb = make_weights(area, inh, p, rng)
        self.assertTrue(np.all(local[:, inh] <= 0))
        self.assertTrue(np.all(local[:, ~inh] >= 0))
        np.testing.assert_array_equal(np.diag(local), 0)
        np.testing.assert_array_equal((ff + fb)[:, inh], 0)
        self.assertTrue(np.all(ff[area == 1] == 0))
        self.assertTrue(np.all(fb[area == 0] == 0))

    def test_pulse_shift_and_no_response_before_arrival(self):
        t = np.arange(-.1, .8, .001)
        x = stimulus_envelope(t, [(0., .2)], np.array([.046, .052]))
        y = stimulus_envelope(t, [(.1, .2)], np.array([.046, .052]))
        self.assertTrue(np.all(x[t < .046, 0] == 0))
        self.assertTrue(np.all(x[t < .052, 1] == 0))
        np.testing.assert_allclose(x[:-100], y[100:], atol=1e-12)
        self.assertTrue(np.all(x >= 0))

    def test_softplus_inversion_extreme_rates(self):
        r = np.array([.01, .1, 1., 10., 100., 250.])
        np.testing.assert_allclose(softplus(inverse_softplus(r, 2.), 2.), r, atol=1e-12)

    def test_refractory_and_fixed_seed_reproduce_spikes(self):
        p = Parameters(start_s=-.1, end_s=.2, burn_in_s=.02,
                       area_private_drive_sd_hz=0., common_drive_sd_hz=0.)
        model = dict(targets=np.full((32, 2), 180.), base=np.full(2, 180.),
                     stimulus_latency_s=np.array([.052, .046]), weights=np.zeros((3, 2, 2)),
                     area=np.array([0, 1]), slow=np.zeros((32, 2)))
        a = simulate(model, p, "independent", seed=7)
        b = simulate(model, p, "independent", seed=7)
        c = simulate(model, p, "independent", seed=7, response_envelope=stimulus_envelope)
        unit_gain = dict(model, trial_gain=np.ones((32, 2)))
        d = simulate(unit_gain, p, "independent", seed=7)
        for key in ["trial", "unit", "time_s"]:
            np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(a[key], c[key])
            np.testing.assert_array_equal(a[key], d[key])
        for tr in range(32):
            for un in range(2):
                tt = a["time_s"][(a["trial"] == tr) & (a["unit"] == un)]
                self.assertTrue(np.all(np.diff(tt) >= p.refractory_s - 1e-7))

    def test_shifted_half_open_window_uses_integer_samples(self):
        p = Parameters()
        result = dict(sample_index=np.array([649, 650, 849, 850, 1149, 1150]))
        np.testing.assert_array_equal(window_mask(result, p, .15, .35),
                                      [False, True, True, False, False, False])
        np.testing.assert_array_equal(window_mask(result, p, .15, .65),
                                      [False, True, True, True, True, False])

    def test_trial_gain_rejects_invalid_shape_and_nonpositive_values(self):
        p = Parameters()
        model = dict(targets=np.ones((2, 3)))
        for gain in [np.ones((3, 2)), np.zeros((2, 3)), np.full((2, 3), np.nan)]:
            with self.assertRaises(ValueError):
                simulate(dict(model, trial_gain=gain), p)


if __name__ == "__main__":
    unittest.main()
