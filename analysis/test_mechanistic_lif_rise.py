"""Independent causal input-state ODE, physical and selector contracts."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp
import mechanistic_lif_rise as model


def oracle(times,pulses,mechanism,tau):
    """Independent continuous4state ODE integrated separately at command edges."""
    boundaries=sorted({float(times[0]),float(times[-1]),*[float(v) for on,duration in pulses for v in (on,on+duration) if times[0]<v<times[-1]]})
    state=np.array([0.,1.,1.,0.]);answer=np.empty((len(times),4));answer[0]=state
    for left,right in zip(boundaries[:-1],boundaries[1:]):
        command=sum(on<(left+right)/2.<on+duration for on,duration in pulses)
        def rhs(t,z):
            r,qe,qi,h=z
            return [(command-r)/tau,(1.-qe-mechanism.exc_u*r*qe)/mechanism.exc_tau_s,
                    (1.-qi-mechanism.inh_u*r*qi)/mechanism.inh_tau_s,(r*qi-h)/mechanism.recruitment_tau_s]
        solution=solve_ivp(rhs,(left,right),state,method='DOP853',rtol=1e-11,atol=1e-13,dense_output=True)
        assert solution.success
        take=(times>left+1e-12)&(times<=right+1e-12)
        answer[take]=solution.sol(np.clip(times[take],left,right)).T
        state=solution.y[:,-1]
    return answer


class RiseChecks(unittest.TestCase):
    def test_exact_r_step_off_semigroup_and_bounds(self):
        initial=np.array([0.,.3,1.]);command=np.array([1.,0.,1.]);dt=.003;tau=.005
        expected=command+(initial-command)*np.exp(-dt/tau)
        np.testing.assert_allclose(model.rise_step(initial,command,dt,tau),expected,atol=1e-15)
        half=model.rise_step(initial,command,dt/2.,tau)
        np.testing.assert_allclose(model.rise_step(half,command,dt/2.,tau),expected,atol=1e-15)
        self.assertTrue(np.all((expected>=0)&(expected<=1)))
        with self.assertRaises(ValueError):model.rise_step(0.,1.,dt,0.)

    def test_midpoint_profiles_converge_to_independent_ode_single_and_paired(self):
        mechanism=model.combined.MECHANISMS[3]
        for pulses in (((.01,.03),),((.01,.03),(.09,.02))):
            for tau in (.005,.010):
                errors=[]
                for dt in (.0002,.0001,.00005):
                    p=replace(model.lif.Parameters(),dt_s=dt,start_s=-.02,end_s=.2)
                    profile=model.input_profiles(p,pulses,mechanism,tau)
                    exact=oracle(profile['times'],pulses,mechanism,tau)
                    actual=np.column_stack([profile[k] for k in ('rise','q_exc','q_inh','recruitment')])
                    np.testing.assert_allclose(actual[:,0],exact[:,0],atol=2e-10,rtol=1e-9)
                    error=float(np.max(abs(actual[:,1:]-exact[:,1:])))
                    errors.append(error)
                    self.assertLess(error,.01)
                    for key in ('rise','q_exc','q_inh','recruitment'):
                        self.assertTrue(np.all(profile[key]>=-1e-12) and np.all(profile[key]<=1.+1e-12))
                self.assertGreater(errors[0]/errors[1],3.5)
                self.assertGreater(errors[1]/errors[2],3.5)

    def test_off_tail_and_resource_memory_not_command_gated_or_reset(self):
        p=replace(model.lif.Parameters(),dt_s=.0002,start_s=-.02,end_s=.16)
        mechanism=model.combined.MECHANISMS[3];pulses=((.01,.03),(.09,.02))
        profile=model.input_profiles(p,pulses,mechanism,.01)
        off=round((.04-p.start_s)/p.dt_s);second=round((.09-p.start_s)/p.dt_s)
        self.assertEqual(profile['stimulus'][off],0.)
        self.assertGreater(profile['rise'][off],0.)
        self.assertGreater(profile['exc_drive'][off],0.)
        self.assertGreater(profile['inh_drive'][off],0.)
        self.assertLess(profile['q_exc'][second],1.)
        self.assertGreater(profile['recruitment'][second],0.)
        np.testing.assert_allclose(profile['exc_drive'],profile['rise']*profile['q_exc'])
        np.testing.assert_allclose(profile['rise_mid'],[model.rise_step(r,s,p.dt_s/2.,.01) for r,s in zip(profile['rise'][:-1],profile['stimulus'][:-1])])

    def test_zero_rise_exact_parent_and_positive_rise_causal_prefix(self):
        p=replace(model.lif.Parameters(),dt_s=.001,start_s=-.05,end_s=.14,record_every_n=1,noise_sd_pa=40.)
        n=model.lif.build_network(4,4,p,seed=71)
        n=model.recruitment.current_network(n,[300.,320.,160.,180.,200.,210.])
        mechanism=model.combined.MECHANISMS[3];pulses=((.01,.03),(.09,.02))
        old=model.combined.simulate(n,p,pulses,3,77,mechanism)
        step=model.simulate(n,p,pulses,3,77,mechanism,0.)
        for field,value in old.items():np.testing.assert_array_equal(step[field],value)
        for tau in (.005,.01):
            result=model.simulate(n,p,pulses,3,77,mechanism,tau)
            for field in ('spike_step','spike_trial','spike_unit'):
                np.testing.assert_array_equal(result[field][result['spike_time_s']<.01-1e-12],old[field][old['spike_time_s']<.01-1e-12])
            for field in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','adaptation_trace_pa'):
                np.testing.assert_array_equal(result[field][result['trace_times_s']<.01-1e-12],old[field][old['trace_times_s']<.01-1e-12])
            for unit in range(8):
                emitted=result['spike_time_s'][(result['spike_trial']==0)&(result['spike_unit']==unit)]
                w=np.array([25.*np.exp(-(t-emitted[emitted<=t+1e-12])/.2).sum() for t in result['trace_times_s']])
                np.testing.assert_allclose(result['adaptation_trace_pa'][:,unit],w,atol=3e-4)
            inhibitory=n['inhibitory'];exc=np.flatnonzero(~inhibitory)[0]
            off=round((.04-p.start_s)/p.dt_s)
            self.assertGreater(result['visual_current_trace_pa'][off,exc],0.)

    def test_training_curve_and_peak_scores_are_per_graph_before_mean(self):
        area=np.array([0,1]);actual=np.ones((4,75,2))
        actual[:,29]=3.
        plus=actual+1.;minus=actual-1.
        stats=model.training_statistics(actual,np.array([plus,minus]),area,np.ones(4))
        self.assertAlmostEqual(stats['psth_rmse_hz'],100.)
        self.assertEqual(stats['peak_timing_mae_ms'],0.)
        np.testing.assert_array_equal(stats['real_peak_times_ms'],[45.,45.])
        averaged=model.fit.area_curves((plus+minus)/2.,area,np.ones(4))
        np.testing.assert_array_equal(averaged,stats['real_area_psth_hz'])
        curve=np.zeros((75,2));curve[28]=10.-5e-11;curve[29]=10.
        np.testing.assert_array_equal(model.peak_times_ms(curve),[35.,35.])
        curve[28]=10.-2e-10
        np.testing.assert_array_equal(model.peak_times_ms(curve),[45.,45.])

    def test_new_timing_guard_and_true_legacy_coarse_rule_differ_without_outer_data(self):
        rows=[dict(mechanism='step',rate_closure_pass=True,fano_valid=True,fano_guard_pass=True,
                   training_peak_timing_mae_ms=5.,training_psth_rmse_hz=3.,training_window_rmse=.3,
                   postmean_violation=0.,mean_relative_rate_error=.1),
              dict(mechanism='rise5',rate_closure_pass=True,fano_valid=True,fano_guard_pass=True,
                   training_peak_timing_mae_ms=10.,training_psth_rmse_hz=1.,training_window_rmse=.1,
                   postmean_violation=0.,mean_relative_rate_error=.1),
              dict(mechanism='rise10',rate_closure_pass=True,fano_valid=True,fano_guard_pass=True,
                   training_peak_timing_mae_ms=5.,training_psth_rmse_hz=2.,training_window_rmse=.2,
                   postmean_violation=0.,mean_relative_rate_error=.1)]
        chosen,failed,legacy,legacy_failed=model.choose_models(rows)
        self.assertEqual((chosen,failed,legacy,legacy_failed),(2,False,1,False))
        self.assertTrue(rows[1]['base_eligible']);self.assertFalse(rows[1]['eligible'])
        tied=[dict(row,training_peak_timing_mae_ms=5.,training_psth_rmse_hz=2.,training_window_rmse=.2) for row in rows]
        self.assertEqual(model.choose_models(tied),(0,False,0,False))
        bad=[dict(row,rate_closure_pass=False,postmean_violation=float(2-i)) for i,row in enumerate(rows)]
        self.assertEqual(model.choose_models(bad),(2,True,2,True))

    def test_all_three_calibrations_have_same_21_point_full576_budget(self):
        p=replace(model.lif.Parameters(),dt_s=.0002,start_s=-1.25,end_s=.5)
        area=np.array([0,1]);networks=[dict(area=area,inhibitory=np.zeros(2,bool)) for _ in range(2)]
        baseline=np.array([80.,90.]);initial=np.array([100.,110.,120.,130.]);matrix=np.r_[np.eye(4)*.01,np.eye(4)*.02]
        target=np.arange(8)+15.+matrix@(initial+10.);reference=np.zeros((2,576,25,2));mechanism=model.combined.MECHANISMS[3]
        calls=[]
        def simulate(n,settings,pulses,trials,seed,used,tau):
            calls.append((trials,seed,pulses,used,tau));np.testing.assert_array_equal(n['baseline_current_pa'],baseline)
            return np.r_[n['visual_current_exc_pa'],n['visual_current_inh_pa']]
        def counts(x,*args):
            c=np.zeros((576,75,2));c[0,25:27]=x.reshape(2,2);return c
        def moments(c,a):return np.arange(8)+15.+matrix@c[0,25:27].ravel()
        for tau in model.RISE_TAU_S:
            calls.clear()
            with patch.object(model,'simulate',side_effect=simulate),patch.object(model.fit,'simulated_counts',side_effect=counts),patch.object(model.latency,'shape_moments',side_effect=moments),patch.object(model.fit,'area_rates',return_value=np.r_[baseline/10.,20.,22.]):
                parameters,current,history=model.visual_calibration(networks,p,target,np.array([20.,22.]),[71,81],mechanism,baseline,initial,.04,reference,tau)
            self.assertEqual(len(calls),42);self.assertEqual([r[1] for r in calls],[71,81]*21)
            self.assertTrue(all(r[0]==576 and r[2]==((.04,1.017),) and r[3]==mechanism and r[4]==tau for r in calls))
            self.assertEqual(history['jacobians'].shape,(4,8,4));np.testing.assert_array_equal(parameters[:2],baseline)
            np.testing.assert_allclose(history['jacobians'],np.broadcast_to(matrix/np.maximum(target,5.)[:,None],(4,8,4)),atol=1e-14)


if __name__=='__main__':unittest.main()
