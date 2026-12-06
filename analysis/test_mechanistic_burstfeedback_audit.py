"""Independent feedback audit fixtures; no network simulations."""
from types import SimpleNamespace
import unittest

import numpy as np

import audit_mechanistic_burstfeedback as audit


class BurstAuditTests(unittest.TestCase):
    def feedback_fixture(self):
        p=SimpleNamespace(start_s=-.01,end_s=.01,dt_s=.0002,refractory_s=.002,noise_sd_pa=20.)
        n=23;nr=2;ns=100;grid=np.arange(ns+1);b=100.;slow=b*np.expm1(-p.dt_s/.08)/np.expm1(-p.dt_s/.008)
        s=np.array([20,40,15,30,60]);tr=np.array([0,0,0,1,1]);unit=np.array([0,0,1,3,2])
        network=dict(area=np.r_[np.array([0,0,1]),np.repeat(np.arange(5),4)],observed_area=np.array([0,0,1]),n_observed=3,
                     inhibitory=np.r_[np.array([False,True,False]),np.tile([False,False,False,True],5)],baseline_current_pa=np.r_[100.,90.,80.,np.full(20,70.)])
        fast=np.zeros((nr,ns+1,n));negative=np.zeros_like(fast);w=np.zeros_like(fast)
        for step,trial,u in zip(s,tr,unit):
            active=grid>=step
            w[trial,active,u]+=25*np.exp(-(grid[active]-step)*p.dt_s/.2)
            if u in (0,2):
                fast[trial,active,u]+=b*np.exp(-(grid[active]-step)*p.dt_s/.008)
                negative[trial,active,u]+=slow*np.exp(-(grid[active]-step)*p.dt_s/.08)
        start=np.minimum(grid,ns-1)
        result=dict(n_trials=nr,spike_step=s,spike_trial=tr,spike_unit=unit,trace_times_s=p.start_s+grid*p.dt_s,
                    feedback_enabled_units=np.array([0,2]),feedback_jump_pa=b,feedback_slow_jump_pa=slow,
                    feedback_fast_tau_s=.008,feedback_slow_tau_s=.08,
                    feedback_fast_trace_pa=fast[0],feedback_slow_trace_pa=negative[0],
                    feedback_fast_final_pa=fast[:,-1],feedback_slow_final_pa=negative[:,-1],
                    visual_current_trace_pa=np.zeros((ns+1,n)),noise_trace=np.zeros((ns+1,n)),private_noise_trace=np.zeros((ns+1,n)),
                    state_regional_trace=np.zeros((ns+1,3)),state_global_trace=np.zeros((ns+1,1)),state_fraction=0.,state_cross_fraction=.25,
                    final_observed_private=np.zeros((nr,3)),final_hidden_private=np.zeros((nr,20)),
                    final_state_regional=np.zeros((nr,3)),final_state_global=np.zeros((nr,1)),final_noise=np.zeros((nr,n)),
                    current_trace_pa=network['baseline_current_pa']-w[0,start]+fast[0,start]-negative[0,start])
        return result,network,p

    def test_own_spike_end_to_start_and_full_refractory_decay(self):
        result,network,p=self.feedback_fixture()
        audit.feedback_and_current(result,network,p,100.)
        self.assertEqual(result['feedback_fast_trace_pa'][19,0],0.)
        self.assertEqual(result['feedback_fast_trace_pa'][20,0],100.)
        self.assertAlmostEqual(result['feedback_fast_trace_pa'][21,0],100*np.exp(-p.dt_s/.008))
        self.assertTrue(np.all(result['feedback_fast_trace_pa'][:,[1,3]]==0))

    def test_wrong_feedback_target_or_reset_cannot_pass(self):
        result,network,p=self.feedback_fixture();result['feedback_fast_trace_pa'][21,0]=0.
        with self.assertRaises(AssertionError):audit.feedback_and_current(result,network,p,100.)
        result,network,p=self.feedback_fixture();result['feedback_fast_trace_pa'][25,3]=1.
        with self.assertRaises(AssertionError):audit.feedback_and_current(result,network,p,100.)

    def test_half_open_short_windows_and_cluster_errors(self):
        p=SimpleNamespace(start_s=-.2,dt_s=.0002)
        # −175 is included; −150 is excluded from that window. Both zero
        # and25ms boundaries exercise the fifth half-open window.
        t=np.array([-.175,-.150,0.,.025]);steps=np.rint((t-p.start_s)/p.dt_s).astype(int)
        result=dict(n_trials=1,spike_step=steps,spike_trial=np.zeros(4,int),spike_unit=np.zeros(4,int))
        counts=audit.event_windows(result,p,2)
        self.assertEqual(counts[0,0,0],1);self.assertEqual(counts[0,0,4],1)
        truth=audit.cluster_profile(counts,np.array([0,1]),np.ones(1))
        simulated=np.stack([truth.copy(),truth.copy()]);simulated[0,:,:,1]+=.2;simulated[1,:,:,1]-=.2
        error=audit.cluster_metrics(simulated,truth)
        self.assertAlmostEqual(error['cluster_mae'],.2)
        self.assertAlmostEqual(error['cluster_post25_mae'],.2)


if __name__=='__main__':unittest.main()
