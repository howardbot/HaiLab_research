import unittest
import numpy as np
from tuning_shared_variability import split_quarters, fit, cross_corr, unit_matrix, label_null


class TuningChecks(unittest.TestCase):
    def test_disjoint_balanced_quarters(self):
        groups = np.tile(np.arange(96), 8)
        q = split_quarters(groups, np.random.default_rng(4))
        for g in range(96):
            np.testing.assert_array_equal(np.bincount(q[groups == g]), [2,2,2,2])
        self.assertFalse(np.any((q<2) & (q>=2)))

    def test_partial_fit_equals_full_design_and_ignores_other_trials(self):
        rng = np.random.default_rng(2)
        groups = np.tile(np.arange(12), 8)
        w = rng.normal(size=(96,3)); y = rng.normal(size=(96,5))
        mask = np.arange(96)%3 != 0
        # Ensure every condition is represented in both selections.
        mask = split_quarters(groups, rng)<2
        tune, res = fit(y, groups, w, mask)
        d = np.column_stack([np.eye(12)[groups[mask]], w[mask]])
        beta = np.linalg.lstsq(d, y[mask], rcond=None)[0]
        np.testing.assert_allclose(tune, beta[:12], atol=1e-12)
        np.testing.assert_allclose(res, y[mask]-d@beta, atol=1e-12)
        changed = y.copy(); changed[~mask] += 10000
        np.testing.assert_allclose(fit(changed,groups,w,mask)[0],tune)

    def test_matrix_statistic_matches_pearson(self):
        rng = np.random.default_rng(7)
        x,y = rng.normal(size=(30,3)), rng.normal(size=(30,4))
        np.testing.assert_allclose(cross_corr(x,y), np.corrcoef(x.T,y.T)[:3,3:])
        a,b = rng.normal(size=(3,4)),rng.normal(size=(3,4))
        self.assertAlmostEqual(np.sum(unit_matrix(a)*unit_matrix(b)),np.corrcoef(a.ravel(),b.ravel())[0,1])
        self.assertEqual(label_null(unit_matrix(a)[None],unit_matrix(b)[None],rng,19).shape,(19,))


if __name__ == '__main__':
    unittest.main()
