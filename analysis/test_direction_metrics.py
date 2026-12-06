import unittest
import numpy as np
from convergence_metrics import NBIN
from direction_metrics import asymmetry, granger, lagged_ccg, CCG_LAGS


def smooth_noise(rng, shape, width=3):
    z = rng.standard_normal((shape[0], shape[1] + width))
    return np.stack([np.convolve(r, np.ones(width) / width, 'valid')[:shape[1]] for r in z])


class DirectionChecks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.shape = (200, NBIN)

    def test_lead_sign(self):
        """y copies x 5 ms later: positive asymmetry and forward Granger above backward."""
        x = smooth_noise(self.rng, self.shape)
        y = np.zeros_like(x)
        y[:, 5:] = x[:, :-5]
        y += 1.5 * self.rng.standard_normal(self.shape)
        ccg = lagged_ccg(x, y)
        self.assertEqual(CCG_LAGS[np.argmax(ccg)], 5)
        self.assertGreater(asymmetry(ccg), .05)
        self.assertGreater(granger(x, y), 10 * max(granger(y, x), 1e-4))
        self.assertLess(asymmetry(lagged_ccg(y, x)), -.05)

    def test_common_driver_symmetric(self):
        """A shared zero-lag driver gives a peak at 0 and no direction."""
        z = smooth_noise(self.rng, self.shape)
        x = z + self.rng.standard_normal(self.shape)
        y = z + self.rng.standard_normal(self.shape)
        ccg = lagged_ccg(x, y)
        self.assertEqual(CCG_LAGS[np.argmax(ccg)], 0)
        self.assertLess(abs(asymmetry(ccg)), .01)
        self.assertLess(abs(granger(x, y) - granger(y, x)), .002)


if __name__ == '__main__':
    unittest.main()
