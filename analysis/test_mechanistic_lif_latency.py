"""Independent physical-arrival and eight-target calibration contracts."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import mechanistic_lif_latency as model


def physical():
    return replace(model.lif.Parameters(),dt_s=.0002,start_s=-.05,end_s=.08,noise_sd_pa=30.,record_every_n=1)


class LatencyChecks(unittest.TestCase):
    def test_fixed_shape_windows_training_weights_and_independent_five_ms_oracle(self):
        area=np.array([0,0,1,1]);counts=np.zeros((4,75,4))
        windows=((28,30,.02),(30,35,.05),(35,45,.1),(45,75,.3))
        for k,(left,right,duration) in enumerate(windows):counts[:3,left:right]=np.array([k+2,k+2,2*(k+2),2*(k+2)])
        train=np.array([True,True,True,False]);weights=np.array([1.,.5,1.])
        target=model.shape_moments(counts[train],area,weights)
        np.testing.assert_allclose(target,[200.,400.,300.,600.,400.,800.,500.,1000.])
        # Independently integrate equivalent5ms bins in absolute relative time.
        fine=np.repeat(counts[train]/2.,2,axis=1);curve=np.average(fine,axis=0,weights=weights)
        centers=-.25+(np.arange(150)+.5)*.005;oracle=[]
        for left,right in ((.03,.05),(.05,.1),(.1,.2),(.2,.5)):
            unit=curve[(centers>=left)&(centers<right)].sum(0)/(right-left)
            oracle.extend([unit[area==a].mean() for a in (0,1)])
        np.testing.assert_allclose(target,oracle)
        counts[~train]=99999.
        np.testing.assert_array_equal(model.shape_moments(counts[train],area,weights),target)
        duplicated=model.shape_moments(np.repeat(counts[train],2,0),area,np.repeat(weights/2.,2))
        np.testing.assert_array_equal(duplicated,target)

    def test_all_physical_arrivals_exact_step_and_35_45_not_rounded(self):
        p=physical();n=model.lif.build_network(4,4,p,seed=71)
        n=model.recruitment.current_network(n,[0.,0.,200.,210.,300.,310.]);mechanism=model.combined.MECHANISMS[3]
        for arrival in model.ARRIVALS_S:
            step=model.verify_arrival(p,arrival,mechanism)
            self.assertEqual(step,round((arrival-p.start_s)/p.dt_s))
            result=model.combined.simulate(n,p,model.pulses_for_arrival(arrival),2,77,mechanism)
            exc=np.flatnonzero(~n['inhibitory'])[0]
            active=np.flatnonzero(result['visual_current_trace_pa'][:,exc]>0)
            self.assertEqual(active[0],step)
            self.assertAlmostEqual(result['trace_times_s'][active[0]],arrival,places=13)
            self.assertTrue(np.all(result['visual_current_trace_pa'][:step,exc]==0.))
        with self.assertRaises(ValueError):model.verify_arrival(p,.0351,mechanism)
        with self.assertRaises(ValueError):model.pulses_for_arrival(-.01)

    def test_common_prefix_before35ms_and_50_same_parameter_engine_replay(self):
        p=physical();n=model.lif.build_network(4,4,p,seed=73)
        n=model.recruitment.current_network(n,[300.,320.,100.,130.,150.,170.]);mechanism=model.combined.MECHANISMS[3]
        reference=model.combined.simulate(n,p,((.05,1.017),),3,79,mechanism)
        for arrival in model.ARRIVALS_S:
            result=model.combined.simulate(n,p,model.pulses_for_arrival(arrival),3,79,mechanism)
            for k in ('spike_step','spike_trial','spike_unit'):
                np.testing.assert_array_equal(result[k][result['spike_time_s']<.035],reference[k][reference['spike_time_s']<.035])
            for k in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','adaptation_trace_pa','current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace'):
                np.testing.assert_array_equal(result[k][result['trace_times_s']<.035],reference[k][reference['trace_times_s']<.035])
            np.testing.assert_array_equal(result['spike_time_s'],p.start_s+result['spike_step']*p.dt_s)
            if arrival==.05:
                for k in reference:np.testing.assert_array_equal(result[k],reference[k])

    def test_all_four_21_point_budgets_baseline_counts_and_eight_by_four_jacobians(self):
        p=physical();area=np.array([0,1]);networks=[dict(area=area,inhibitory=np.zeros(2,bool)) for _ in range(2)]
        base=np.array([80.,90.]);initial=np.array([100.,110.,120.,130.]);M=np.r_[np.eye(4)*.01,np.eye(4)*.02]
        intercept=np.arange(8)+15.;target=intercept+M@(initial+10.);baseline=np.zeros((2,576,25,2));mechanism=model.combined.MECHANISMS[3]
        calls=[]
        def simulate(n,settings,pulses,trials,seed,used):
            np.testing.assert_array_equal(n['baseline_current_pa'],base)
            calls.append((trials,seed,pulses,used));return np.r_[n['visual_current_exc_pa'],n['visual_current_inh_pa']]
        def count(x,*args):
            z=np.zeros((576,75,2));z[0,25:27]=x.reshape(2,2);return z
        def shape(c,a):return intercept+M@c[0,25:27].ravel()
        with patch.object(model.combined,'simulate',side_effect=simulate),patch.object(model.fit,'simulated_counts',side_effect=count),patch.object(model,'shape_moments',side_effect=shape),patch.object(model.fit,'area_rates',return_value=np.r_[base/10.,20.,22.]):
            for arrival in model.ARRIVALS_S:
                calls.clear()
                final,current,history=model.visual_calibration(networks,p,target,np.array([20.,22.]),[71,81],mechanism,base,initial,arrival,baseline)
                self.assertEqual(len(calls),42);self.assertEqual([c[1] for c in calls],[71,81]*21)
                self.assertTrue(all(c[0]==576 and c[2]==((float(arrival),1.017),) and c[3]==mechanism for c in calls))
                self.assertEqual(history['points'].shape,(21,4));self.assertEqual(history['jacobians'].shape,(4,8,4))
                np.testing.assert_array_equal(final[:2],base)
                np.testing.assert_allclose(history['jacobians'],np.broadcast_to(M/np.maximum(target,5.)[:,None],(4,8,4)),atol=1e-14)
                for i in range(4):np.testing.assert_allclose(history['singular_values'][i],np.linalg.svd(M/np.maximum(target,5.)[:,None],compute_uv=False),atol=1e-14)
            bad=baseline.copy();bad[0,0,0,0]=1.
            with self.assertRaises(AssertionError):model.visual_calibration(networks,p,target,np.array([20.,22.]),[71,81],mechanism,base,initial,.05,bad)

    def test_fixed_tie_order_prefers_matched50ms_and_oldselected_is_not_candidate(self):
        np.testing.assert_array_equal(model.ARRIVALS_S,[.05,.045,.04,.035])
        self.assertEqual(model.MODEL_NAMES,('arrival50','arrival45','arrival40','arrival35'))
        rows=[dict(name=n,eligible=True,training_window_rmse=.2,postmean_violation=0.,mean_relative_rate_error=.1) for n in model.MODEL_NAMES]
        winner,failed=model.closure.choose(rows);self.assertEqual(winner['name'],'arrival50');self.assertFalse(failed)


if __name__=='__main__':unittest.main()
