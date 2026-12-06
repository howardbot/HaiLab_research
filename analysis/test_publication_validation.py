"""Numerical checks for the bootstrap implementation and nuisance controls."""
import unittest
import numpy as np
from publication_validation import weighted_residual, weighted_corr


class ValidationTests(unittest.TestCase):
    def test_weighted_fit_matches_explicit_bootstrap_rows(self):
        rng = np.random.default_rng(13)
        groups = np.tile(np.arange(4), 20)
        w = rng.normal(size=(80,3))
        y = rng.normal(size=(80,2)) + w[:,:2]*3 + groups[:,None]
        ids = rng.integers(80,size=80)
        weight = np.bincount(ids,minlength=80)
        got = weighted_residual(y,groups,w,weight)
        d = np.column_stack([np.eye(4)[groups],w])
        expected = y[ids]-d[ids]@np.linalg.lstsq(d[ids],y[ids],rcond=None)[0]
        np.testing.assert_allclose(got[ids],expected,atol=1e-10)
        self.assertAlmostEqual(weighted_corr(got[:,0],got[:,1],weight),
                               np.corrcoef(expected.T)[0,1],places=10)

    def test_removes_known_shared_condition_and_drift(self):
        rng = np.random.default_rng(42)
        groups = np.tile(np.arange(8),100)
        w = np.linspace(-1,1,800)[:,None]
        d = np.column_stack([np.eye(8)[groups],w])
        noise = rng.normal(size=(800,2))
        noise -= d@np.linalg.lstsq(d,noise,rcond=None)[0]
        noise = np.linalg.qr(noise)[0]*np.sqrt(800)
        y = 100*groups[:,None]+200*w+noise
        self.assertGreater(np.corrcoef(y.T)[0,1],.99)
        res = weighted_residual(y,groups,w)
        np.testing.assert_allclose(res,noise,atol=1e-10)
        self.assertLess(abs(np.corrcoef(res.T)[0,1]),1e-10)


if __name__ == "__main__": unittest.main()
