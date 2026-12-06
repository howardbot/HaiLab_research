"""Selection checks for the separately frozen weak-state experiment."""
import unittest

import numpy as np

import mechanistic_weakstate_experiment as experiment


def row(name='condition', **changes):
    value=dict(setting=name, mean_rates=np.array([10.,20.,30.,40.]),
               fano_distance=.5, fano_valid=True, kernel_score=-.4,
               cross_r_error=.2, covariance_error=1., dependency_valid=True)
    value.update(changes)
    return value


class WeakStateChecks(unittest.TestCase):
    def test_unique_off_and_predeclared_nonzero_grid(self):
        definitions=experiment.inner_definitions(.25)
        self.assertEqual(len(definitions),9)
        self.assertEqual(definitions[0]['state_fraction'],0.)
        self.assertEqual(definitions[0]['state_cross_fraction'],0.)
        self.assertEqual([(d['state_fraction'],d['state_cross_fraction']) for d in definitions[1:]],
                         [(f,c) for f in (.025,.05,.1,.2) for c in (0.,.25)])
        self.assertTrue(all(d['shrink']==.25 and d['state_tau_s']==.2 for d in definitions))

    def test_errors_are_averaged_after_each_graph_without_signed_cancellation(self):
        target=np.diag([9.,9.])
        graphs=np.array([[[9.,4.],[4.,9.]],[[9.,-4.],[-4.,9.]]])
        metrics=experiment.dependency_metrics(graphs,target)
        self.assertTrue(metrics['dependency_valid'])
        self.assertAlmostEqual(metrics['cross_r_error'],4./9.)
        self.assertAlmostEqual(metrics['covariance_error'],np.sqrt(2.)*4./9.)
        self.assertGreater(metrics['cross_r_error'],abs(np.mean(metrics['graph_cross_r'])))
        self.assertEqual(np.linalg.norm(graphs.mean(0)-target),0.)

    def test_covariance_scaling_matches_existing_real_variance_floor(self):
        target=np.diag([.01,.02]);graph=np.array([[[.02,.005],[.005,.04]]])
        metrics=experiment.dependency_metrics(graph,target)
        expected=np.linalg.norm((graph[0]-target)/.05)
        self.assertAlmostEqual(metrics['covariance_error'],expected)
        self.assertAlmostEqual(metrics['cross_r_error'],.005/np.sqrt(.02*.04))

    def test_nonpositive_or_nonfinite_variance_cannot_pass(self):
        target=np.eye(2)
        for bad in (np.diag([0.,1.]),np.diag([-1.,1.]),np.array([[np.nan,0.],[0.,1.]]),
                    np.array([[1.,2.],[2.,1.]])):
            self.assertFalse(experiment.dependency_metrics(bad[None],target)['dependency_valid'])
        self.assertFalse(experiment.dependency_metrics(target[None],np.diag([0.,1.]))['dependency_valid'])

    def test_correlation_and_covariance_are_separate_required_guards(self):
        rows=[row(),row('bad_r',kernel_score=-.9,cross_r_error=.21,covariance_error=.8),
              row('bad_cov',kernel_score=-.8,cross_r_error=.1,covariance_error=1.01),
              row('good',kernel_score=-.5,cross_r_error=.1,covariance_error=.8)]
        guarded=experiment.add_guards(rows,np.array([10.,20.,30.,40.]))
        self.assertEqual([r['eligible'] for r in guarded],[True,False,False,True])
        winner,failed=experiment.conditional_selection(guarded)
        self.assertEqual(winner['setting'],'good');self.assertFalse(failed)

    def test_outer_results_cannot_select_and_off_wins_ties(self):
        rows=[row(outer_score=999.),row('weak',kernel_score=-.5,outer_score=-999.)]
        guarded=experiment.add_guards(rows,np.array([10.,20.,30.,40.]))
        self.assertEqual(experiment.conditional_selection(guarded)[0]['setting'],'weak')
        guarded[1]['outer_score']=1e12
        self.assertEqual(experiment.conditional_selection(guarded)[0]['setting'],'weak')
        guarded[1]['kernel_score']=guarded[0]['kernel_score']
        self.assertIs(experiment.conditional_selection(guarded)[0],guarded[0])
        for value in guarded:value['eligible']=False
        winner,failed=experiment.conditional_selection(guarded)
        self.assertIs(winner,guarded[0]);self.assertTrue(failed)

    def test_old_rate_fano_and_finite_score_guards_still_apply(self):
        rows=[row(),row('rate',mean_rates=np.array([100.,20.,30.,40.])),
              row('fano',fano_distance=.701),row('kernel',kernel_score=np.nan),
              row('dependency',dependency_valid=False)]
        guarded=experiment.add_guards(rows,np.array([10.,20.,30.,40.]))
        self.assertEqual([r['eligible'] for r in guarded],[True,False,False,False,False])


if __name__=='__main__':unittest.main()
