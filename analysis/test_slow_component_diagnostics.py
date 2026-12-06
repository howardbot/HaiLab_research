import unittest
import numpy as np
from slow_component_diagnostics import explained_by


class SlowComponentChecks(unittest.TestCase):
    def test_rank_deficient_nested_design_recovers_known_variance_fraction(self):
        rng=np.random.default_rng(5)
        conditions=np.eye(4)[np.tile(np.arange(4),32)]
        groups=np.eye(8)[np.repeat(np.arange(8),16)]
        d=np.column_stack([conditions,groups])
        trend=groups@rng.normal(size=(8,2))
        trend-=conditions@np.linalg.lstsq(conditions,trend,rcond=None)[0]
        noise=rng.normal(size=(128,2))
        noise-=d@np.linalg.lstsq(d,noise,rcond=None)[0]
        trend/=np.linalg.norm(trend,axis=0)
        noise/=np.linalg.norm(noise,axis=0)
        fraction=np.array([.8,.2])
        y=conditions@rng.normal(size=(4,2))+trend*np.sqrt(fraction)+noise*np.sqrt(1-fraction)
        np.testing.assert_allclose(explained_by(conditions,y,groups),fraction,atol=1e-12)


if __name__=='__main__':unittest.main()
