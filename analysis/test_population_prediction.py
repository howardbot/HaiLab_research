import unittest
import numpy as np
from population_prediction import coefficients, outer_folds, inner_folds, residual_split, scale_train


class PopulationChecks(unittest.TestCase):
    def test_outer_buffer_and_inner_training_conditions(self):
        n=768;groups=np.tile(np.arange(96),8)
        count=np.zeros(n)
        for fold,tr,te in outer_folds(n):
            count+=te
            self.assertFalse(np.any(tr & te))
            for i in np.flatnonzero(te):
                self.assertFalse(np.any(tr[max(0,i-5):min(n,i+6)]))
            for it,iv in inner_folds(tr,groups,fold):
                self.assertFalse(np.any(it & iv))
                self.assertFalse(np.any((it|iv) & te))
                self.assertEqual(len(np.unique(groups[it])),96)
        np.testing.assert_array_equal(count,np.ones(n))

    def test_nuisance_training_unaffected_by_heldout_responses(self):
        rng=np.random.default_rng(1);groups=np.tile(np.arange(96),8)
        d=np.column_stack([np.eye(96)[groups],rng.normal(size=(768,2))])
        y=rng.normal(size=(768,6));_,tr,te=next(outer_folds(768))
        rt,_=residual_split(y,d,tr,te)
        changed=y.copy();changed[te]+=1000
        changed_rt,_=residual_split(changed,d,tr,te)
        np.testing.assert_allclose(rt,changed_rt)

    def test_mixed_sign_rank_one_signal_predicts_without_mean_signal(self):
        rng=np.random.default_rng(8)
        x=rng.normal(size=(900,4));b=np.outer([1,-1,1,-1],[.7,-.5,.9])
        y=x@b+rng.normal(scale=.1,size=(900,3))
        xx,xt=scale_train(x[:600],x[600:]);yy,yt=scale_train(y[:600],y[600:])
        model=coefficients(xx,yy,1,.001)
        self.assertEqual(np.linalg.matrix_rank(model,tol=1e-10),1)
        self.assertLess(np.mean((yt-xt@model)**2),.02)
        m,mt=scale_train(x[:600].mean(1,keepdims=True),x[600:].mean(1,keepdims=True))
        meanmodel=coefficients(m,yy,1,.001)
        self.assertGreater(np.mean((yt-mt@meanmodel)**2),.8)
        np.testing.assert_array_equal(coefficients(xx,yy,0,0),np.zeros((4,3)))


if __name__=='__main__':unittest.main()
