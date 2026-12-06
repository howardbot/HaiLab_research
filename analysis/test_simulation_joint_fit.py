"""Independent checks of nested selection, nuisance leakage, and joint scoring."""
import unittest
import numpy as np

from simulation_joint_fit import (fit_training_parameters, nested_splits,
                                 joint_components, select_candidate, set_design)
from two_area_spiking import Parameters


class JointFitChecks(unittest.TestCase):
    def test_outer_test_and_partial_group_cannot_change_training_fit(self):
        rng = np.random.default_rng(43)
        condition = np.r_[np.tile(np.arange(96), 8), np.arange(7)]
        groups = np.r_[np.repeat(np.arange(8), 96), np.repeat(8, 7)]
        counts = rng.poisson(.08, size=(775, 3, 300)).astype(float)
        weights = np.ones(775)
        train = nested_splits(groups, 0)['outer_train']
        parameters = Parameters(end_s=1.)
        before = fit_training_parameters(counts, condition, groups, weights, train, parameters)
        poisoned = counts.copy()
        poisoned[~train] += 10000.
        after = fit_training_parameters(poisoned, condition, groups, weights, train, parameters)
        self.assertEqual(set(before), set(after))
        for key in before:
            np.testing.assert_array_equal(before[key], after[key], err_msg=key)

    def test_nested_splits_exclude_every_outer_test_and_partial_group(self):
        groups = np.r_[np.repeat(np.arange(8), 3), np.repeat(8, 2)]
        seen_outer = np.zeros(len(groups), int)
        for fold, expected in enumerate(((0, 4), (1, 5), (2, 6), (3, 7))):
            masks = nested_splits(groups, fold)
            for key in ('inner_train', 'inner_validation', 'outer_train', 'outer_test'):
                self.assertEqual(masks[key].dtype, np.dtype(bool))
                self.assertEqual(masks[key].shape, groups.shape)
                self.assertFalse(np.any(masks[key][groups == 8]))
            np.testing.assert_array_equal(masks['outer_test'], np.isin(groups, expected))
            self.assertFalse(np.any(masks['inner_train'] & masks['inner_validation']))
            self.assertFalse(np.any(masks['inner_train'] & masks['outer_test']))
            self.assertFalse(np.any(masks['inner_validation'] & masks['outer_test']))
            np.testing.assert_array_equal(masks['inner_train'] | masks['inner_validation'], masks['outer_train'])
            np.testing.assert_array_equal(masks['outer_train'] | masks['outer_test'], groups < 8)
            seen_outer += masks['outer_test']
        np.testing.assert_array_equal(seen_outer[groups < 8], np.ones(np.sum(groups < 8)))

    @staticmethod
    def _statistics():
        return dict(population_psth=np.full((2, 100), 10.),
                    cdf=np.tile(np.linspace(0., .8, 21), (4, 1)),
                    fano=np.array([1., 1.5, 2., 2.5]), population_r=.1)

    def test_joint_score_distinguishes_variance_and_correlation_at_same_psth(self):
        real = self._statistics()
        correct = {key: np.copy(value) if isinstance(value, np.ndarray) else value
                   for key, value in real.items()}
        wrong = {key: np.copy(value) if isinstance(value, np.ndarray) else value
                 for key, value in real.items()}
        wrong['fano'] = real['fano'] / 2.
        wrong['population_r'] = .6
        good = joint_components(real, correct, 10., np.ones(4, bool))
        bad = joint_components(real, wrong, 10., np.ones(4, bool))
        self.assertEqual(good['population_psth_rmse_hz'], bad['population_psth_rmse_hz'])
        self.assertAlmostEqual(good['joint_score'], 0.)
        self.assertGreater(bad['joint_score'], 5.)

    def test_joint_score_uses_declared_component_scales(self):
        real = self._statistics()
        simulated = dict(population_psth=real['population_psth'] + 2.,
                         cdf=real['cdf'] + .01, fano=real['fano'] * 2., population_r=.2)
        result = joint_components(real, simulated, 10., np.ones(4, bool))
        expected = (2. / 10. + .01 / .05
                    + np.mean(abs(np.log((simulated['fano'] + .05) / (real['fano'] + .05)))) / np.log(2.)
                    + abs(.2 - .1) / .1)
        self.assertAlmostEqual(result['population_psth_rmse_hz'], 2.)
        self.assertAlmostEqual(result['joint_score'], expected)

    def test_required_nonfinite_candidate_statistics_are_penalized(self):
        real = self._statistics()
        for key in ('fano', 'population_r', 'population_psth', 'cdf'):
            simulated = {name: np.copy(value) if isinstance(value, np.ndarray) else value
                         for name, value in real.items()}
            if key == 'population_r':
                simulated[key] = np.nan
            else:
                simulated[key].flat[0] = np.nan
            with self.subTest(key=key):
                result = joint_components(real, simulated, 10., np.ones(4, bool))
                self.assertEqual(result['joint_score'], np.inf)

    def test_psth_gate_rejects_bad_shape_even_with_better_joint_score(self):
        candidates = [dict(candidate='A', population_psth_rmse_hz=1., joint_score=2.),
                      dict(candidate='B', population_psth_rmse_hz=1.2, joint_score=1.),
                      dict(candidate='C', population_psth_rmse_hz=1.5, joint_score=0.)]
        winner, rows = select_candidate(candidates)
        self.assertEqual(winner, 'B')
        by_id = {row['candidate']: row for row in rows}
        self.assertTrue(by_id['A']['eligible'])
        self.assertTrue(by_id['B']['eligible'])
        self.assertFalse(by_id['C']['eligible'])
        self.assertEqual([row['candidate'] for row in rows if row['selected']], ['B'])

    def test_selection_never_chooses_a_nonfinite_candidate(self):
        candidates = [dict(candidate='bad_score', population_psth_rmse_hz=1., joint_score=np.nan),
                      dict(candidate='bad_psth', population_psth_rmse_hz=np.nan, joint_score=0.),
                      dict(candidate='valid', population_psth_rmse_hz=1.1, joint_score=3.)]
        winner, _ = select_candidate(candidates)
        self.assertEqual(winner, 'valid')
        with self.assertRaises(ValueError):
            select_candidate([dict(candidate='bad', population_psth_rmse_hz=1., joint_score=np.inf)])
        with self.assertRaises(ValueError):
            select_candidate([])

    def test_weighted_first_spike_cdf_preserves_duplicate_cell_denominators(self):
        from simulation_joint_fit import weighted_cdf, CDF_TIMES
        first = np.array([[.05, np.inf], [.15, .02], [np.inf, 0.]])
        # First two rows represent one duplicated cell; third row is another.
        cdf = weighted_cdf(first, np.array([.5, .5, 1.]))
        self.assertEqual(cdf.shape, (2, 21))
        index = lambda time: int(np.flatnonzero(np.isclose(CDF_TIMES, time))[0])
        np.testing.assert_allclose(cdf[0, [index(0.), index(.05), index(.15), index(.2)]],
                                   [0., .25, .5, .5])
        self.assertAlmostEqual(cdf[1, index(0.)], .5)
        self.assertAlmostEqual(cdf[1, index(.2)], .75)
        base = np.array([[.05, np.inf], [np.inf, 0.]])
        duplicated = np.array([base[0], base[0], base[1]])
        np.testing.assert_allclose(weighted_cdf(base, np.ones(2)),
                                   weighted_cdf(duplicated, [.5, .5, 1.]))

    def test_private_lognormal_gain_has_correct_shape_seed_and_mean_scale(self):
        ntrial, nunit = 20000, 3
        fitted = dict(baseline=np.array([5., 20., 40.]), gain=np.ones((96, nunit)),
                      offsets=np.zeros((8, nunit)))
        network = dict(weights=np.zeros((3, nunit, nunit)))
        condition = np.zeros(ntrial, int)
        groups = np.zeros(ntrial, int)
        candidate = dict(gain_log_sd=.4, cross_scale=1., common_sd_hz=0.)
        a = set_design(network, fitted, condition, groups, Parameters(), candidate, 61)
        b = set_design(network, fitted, condition, groups, Parameters(), candidate, 61)
        self.assertEqual(a['trial_gain'].shape, (ntrial, nunit))
        np.testing.assert_array_equal(a['trial_gain'], b['trial_gain'])
        self.assertTrue(np.all(a['trial_gain'] > 0))
        # Mean one is a distributional property, not exact finite-sample scaling.
        np.testing.assert_allclose(a['trial_gain'].mean(axis=0), np.ones(nunit), atol=.015)
        np.testing.assert_allclose(a['trial_gain'].std(axis=0),
                                   np.full(nunit, np.sqrt(np.expm1(.4 ** 2))), atol=.015)
        no_gain = set_design(network, fitted, condition[:4], groups[:4], Parameters(),
                             dict(candidate, gain_log_sd=0.), 61)
        np.testing.assert_array_equal(no_gain['trial_gain'], np.ones((4, nunit)))


if __name__ == '__main__':
    unittest.main()
