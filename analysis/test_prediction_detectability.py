import unittest
import numpy as np
from prediction_detectability import construct_axis, resample_blocks, Pipeline, wilson, generator_template
from population_prediction import outer_folds, inner_folds, prepared, choose_model, coefficients


class DetectabilityChecks(unittest.TestCase):
    def test_constructed_signal_has_unit_variance_and_mean_orthogonality(self):
        rng=np.random.default_rng(22)
        source=rng.normal(size=(775,8));source-=source.mean(0)
        z=construct_axis(source,rng)
        self.assertAlmostEqual(z.std(),1.)
        self.assertAlmostEqual(z.mean(),0.)
        self.assertAlmostEqual(float(z@source.mean(1)),0.,places=10)

    def test_block_rows_are_shared_by_all_neurons(self):
        data=np.column_stack([np.arange(775),10*np.arange(775)])
        sampled=resample_blocks(data,np.random.default_rng(6))
        np.testing.assert_array_equal(sampled[:,1],10*sampled[:,0])
        np.testing.assert_array_equal(np.diff(sampled[:25,0])%775,np.ones(24))
        self.assertEqual(sampled.shape,data.shape)
        lo,hi=wilson(0,100)
        self.assertAlmostEqual(lo,0.)
        self.assertLess(hi,.04)

    def test_mean_background_keeps_fitted_scalar_component(self):
        rng=np.random.default_rng(8)
        res=rng.normal(size=(100,7));res-=res.mean(0)
        fitted=np.ones_like(res)*3
        mu,eta=generator_template(fitted,res,slice(0,4),slice(4,None),'mean')
        np.testing.assert_allclose(mu+eta,fitted[:,4:]+res[:,4:])
        np.testing.assert_allclose(res[:,:4].mean(1)@eta,np.zeros(3),atol=1e-12)

    def test_cached_pipeline_matches_original_nested_cv(self):
        rng=np.random.default_rng(33);n=768
        groups=np.tile(np.arange(96),8)
        d=np.column_stack([np.eye(96)[groups],rng.normal(size=(n,2))])
        source=rng.normal(size=(n,4));target=source@rng.normal(size=(4,3))+rng.normal(size=(n,3))
        y=np.column_stack([source,target]);totals=np.zeros(3)
        for fold,tr,te in outer_folds(n):
            parts=[prepared(y,d,it,iv,slice(0,4),slice(4,None)) for it,iv in inner_folds(tr,groups,20260928+fold)]
            x,xt,yy,yt,m,mt=prepared(y,d,tr,te,slice(0,4),slice(4,None))
            rank,alpha=choose_model(parts,'pattern');mr,ma=choose_model(parts,'mean')
            totals += [np.sum(yt**2),np.sum((yt-mt@coefficients(m,yy,mr,ma))**2),np.sum((yt-xt@coefficients(x,yy,rank,alpha))**2)]
        expected=[1-totals[2]/totals[1],1-totals[2]/totals[0],1-totals[1]/totals[0]]
        np.testing.assert_allclose(Pipeline(source,d,groups,0).run(target),expected,atol=1e-11)


if __name__=='__main__':unittest.main()
