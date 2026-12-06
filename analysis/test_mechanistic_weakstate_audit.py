"""Focused numerical tests for the new independent weak-state audit."""
import unittest
from unittest.mock import patch

import numpy as np

import audit_mechanistic_weakstate as audit


class WeakStateAuditTests(unittest.TestCase):
    def test_covariance_normalization_and_integrated_correlation(self):
        target = np.diag([4., 9.])
        actual = np.array([[8., 3.], [3., 18.]])
        metrics = audit.covariance_metrics(actual, target)
        self.assertTrue(metrics['covariance_valid'])
        self.assertAlmostEqual(metrics['covariance_error'], np.sqrt(2.5))
        self.assertAlmostEqual(metrics['cross_r'], .25)
        self.assertAlmostEqual(metrics['cross_r_error'], .25)
        floored = audit.covariance_metrics(np.diag([.04, .09]), np.diag([.02, .03]))
        self.assertAlmostEqual(floored['covariance_error'], np.hypot(.4, 1.2))

    def test_errors_are_averaged_after_each_graph(self):
        target = np.eye(2)
        graphs = np.array([[[1., .5], [.5, 1.]], [[1., -.5], [-.5, 1.]]])
        summary = audit.summarize_covariance(graphs, target)
        self.assertTrue(summary['dependency_valid'])
        self.assertAlmostEqual(summary['cross_r_error'], .5)
        self.assertAlmostEqual(summary['covariance_error'], np.sqrt(.5))
        self.assertAlmostEqual(audit.covariance_metrics(graphs.mean(0), target)['cross_r_error'], 0.)

    def test_strict_complementary_guards_and_off_tie(self):
        base = dict(mean_rates=[2., 3., 4., 5.], fano_distance=.5, fano_valid=True,
                    kernel_score=-.2, covariance_error=.2, cross_r_error=.1, dependency_valid=True)
        rows = [base, dict(base, kernel_score=-.3, covariance_error=.19, cross_r_error=.11),
                dict(base, kernel_score=-.4, covariance_error=.21, cross_r_error=.09),
                dict(base, kernel_score=-.2)]
        guarded = audit.independent_guards(rows, [2., 3., 4., 5.])
        self.assertEqual([row['eligible'] for row in guarded], [True, False, False, True])
        self.assertEqual(audit.choose(guarded), (0, False))
        rows[3]['kernel_score']=-.21
        self.assertEqual(audit.choose(audit.independent_guards(rows,[2.,3.,4.,5.])),(3,False))
        failed=[dict(row,eligible=False) for row in guarded]
        self.assertEqual(audit.choose(failed),(0,True))

    def test_nonfinite_or_degenerate_dependencies_cannot_qualify(self):
        for covariance in (np.zeros((2,2)),np.full((2,2),np.nan),np.array([[1.,2.],[2.,1.]])):
            self.assertFalse(audit.covariance_metrics(covariance,np.eye(2))['covariance_valid'])
        with self.assertRaises(ValueError):
            audit.covariance_metrics(np.eye(3),np.eye(2))

    def test_control_replay_restores_unserialized_spike_times_and_checks_trace_times(self):
        prefix='train_graph0_'
        generated={key:np.array([1.]) for key in audit.REPLAY_FIELDS}
        generated['trace_times_s']=np.array([-.5,0.,.5])
        generated['state_cross_fraction']=np.array(0.)
        restored={key:value.copy() for key,value in generated.items()}
        restored['state_cross_fraction']=np.array(.5)
        archive={prefix+key:restored[key] for key in audit.EXTRA}
        self.assertNotIn(prefix+'spike_time_s',archive)
        with patch.object(audit,'read_result',return_value=restored) as reader:
            audit.check_replay(generated,archive,prefix,'parameters')
            reader.assert_called_once_with(archive,'parameters',prefix)
        restored['trace_times_s']=np.array([-.5,.1,.5])
        with patch.object(audit,'read_result',return_value=restored),self.assertRaises(AssertionError):
            audit.check_replay(generated,archive,prefix,'parameters')


if __name__=='__main__':unittest.main()
