"""Independent generated-spike adaptation and closure calibration contracts."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import mechanistic_lif_combined as model


def settings(**kw):
    p=replace(model.lif.Parameters(),dt_s=.001,start_s=0.,end_s=.03,record_every_n=1,
              noise_sd_pa=0.,local_delay_s=.002,feedforward_delay_s=.006,feedback_delay_s=.01)
    return replace(p,**kw)


def network(p,drives=None):
    n=model.lif.build_network(4,4,p,seed=31)
    if drives is None:drives=np.zeros(6)
    return model.recruitment.current_network(n,np.asarray(drives))


class CombinedChecks(unittest.TestCase):
    def test_both_zero_adaptation_controls_replay_recruitment_exactly(self):
        p=settings(start_s=-1.25,end_s=.07,noise_sd_pa=60.)
        n=network(p,[250.,270.,100.,130.,140.,160.])
        for mechanism in model.MECHANISMS[:2]:
            old=model.recruitment.Mechanism(**{k:v for k,v in vars(mechanism).items() if not k.startswith('adaptation_')})
            expected=model.recruitment.simulate(n,p,((.01,.04),),2,97,old)
            actual=model.simulate(n,p,((.01,.04),),2,97,mechanism)
            for k,v in expected.items():np.testing.assert_array_equal(actual[k],v)
            np.testing.assert_array_equal(actual['adaptation_trace_pa'],0.)
            np.testing.assert_array_equal(actual['final_adaptation_pa'],0.)

    def test_endpoint_adaptation_next_current_and_refractory_for_both_types(self):
        p=settings(end_s=.006,refractory_s=.02)
        n=network(p);n['weights_exc_ns'][:]=0.;n['weights_inh_ns'][:]=0.
        chosen=[np.flatnonzero(n['inhibitory'])[0],np.flatnonzero(~n['inhibitory'])[0]]
        n['baseline_current_pa'][chosen]=10000.
        result=model.simulate(n,p,(),2,17,model.MECHANISMS[3])
        np.testing.assert_array_equal(result['spike_step'],1)
        for u in chosen:
            w=result['adaptation_trace_pa'][:,u]
            self.assertEqual(w[0],0.); self.assertEqual(w[1],25.)
            np.testing.assert_allclose(w[1:],25.*np.exp(-np.arange(6)*.001/.2),atol=2e-6)
            self.assertEqual(result['current_trace_pa'][1,u],9975.)
            np.testing.assert_array_equal(result['voltage_trace_mv'][1:,u],p.reset_mv)
        unused=np.setdiff1d(np.arange(8),chosen)
        np.testing.assert_array_equal(result['adaptation_trace_pa'][:,unused],0.)
        np.testing.assert_allclose(model.adaptation_step([0.,10.],[True,False],.1,.2,25.),[25.,10*np.exp(-.5)])
        with self.assertRaises(ValueError):model.adaptation_step(0.,True,.001,.2,-1.)

    def test_all_generated_events_reconstruct_w_without_pulse_resets(self):
        p=settings(start_s=-.1,end_s=.16)
        n=network(p,[330.,350.,200.,200.,180.,180.])
        pulses=((0.,.02),(.06,.02))
        result=model.simulate(n,p,pulses,3,78,model.MECHANISMS[2])
        for u in range(8):
            t=result['spike_time_s'][(result['spike_trial']==0)&(result['spike_unit']==u)]
            expected=np.array([10.*np.exp(-(time-t[t<=time+1e-12])/.2).sum() for time in result['trace_times_s']])
            np.testing.assert_allclose(result['adaptation_trace_pa'][:,u],expected,atol=2e-4)
        profile=model.recruitment.input_profiles(p,pulses,model.MECHANISMS[2])
        np.testing.assert_array_equal(result['q_exc_trace'],profile['q_exc'].astype(np.float32))
        self.assertLess(result['q_exc_trace'][160],1.)
        self.assertGreater(result['adaptation_trace_pa'][160].sum(),0.)
        # Changing a later known pulse cannot alter earlier spikes or states.
        other=model.simulate(n,p,((0.,.02),),3,78,model.MECHANISMS[2])
        for k in ('spike_step','spike_trial','spike_unit'):
            np.testing.assert_array_equal(result[k][result['spike_time_s']<.06],other[k][other['spike_time_s']<.06])
        for k in ('adaptation_trace_pa','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa'):
            np.testing.assert_array_equal(result[k][result['trace_times_s']<.06],other[k][other['trace_times_s']<.06])

    def test_adapted_baseline_full_truncated_prefix_and_reproducibility(self):
        p=settings(start_s=-.3,end_s=.08,noise_sd_pa=50.)
        n=network(p,[280.,300.,100.,120.,140.,150.])
        for mechanism in model.MECHANISMS:
            baseline=model.simulate(n,replace(p,end_s=0.),(),3,78,mechanism)
            full=model.simulate(n,p,((.05,.2),),3,78,mechanism)
            repeated=model.simulate(n,p,((.05,.2),),3,78,mechanism)
            for k in full:np.testing.assert_array_equal(full[k],repeated[k])
            for k in ('spike_step','spike_trial','spike_unit'):
                np.testing.assert_array_equal(baseline[k][baseline['spike_time_s']<0.],full[k][full['spike_time_s']<0.])
            for k in ('adaptation_trace_pa','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns'):
                np.testing.assert_array_equal(baseline[k][baseline['trace_times_s']<0.],full[k][full['trace_times_s']<0.])

    def test_adaptation_preserves_delayed_arrivals_and_dale(self):
        p=settings(end_s=.008,refractory_s=.1)
        n=network(p);n['weights_exc_ns'][:]=0.;n['weights_inh_ns'][:]=0.
        source=np.flatnonzero(~n['inhibitory'])[0];target=np.flatnonzero(~n['inhibitory'])[1]
        n['baseline_current_pa'][source]=10000.;n['weights_exc_ns'][0,target,source]=2.
        result=model.simulate(n,p,(),1,7,model.MECHANISMS[2])
        arrival=np.flatnonzero(result['g_exc_trace_ns'][:,target]>0)[0]
        self.assertAlmostEqual(result['trace_times_s'][arrival],.001+p.local_delay_s)
        n['inhibitory'][source]=True
        with self.assertRaises(ValueError):model.simulate(n,p,(),1,7,model.MECHANISMS[2])

    def test_adapted_baseline_eleven_points_same_full_seeds_and_mechanism(self):
        p=settings(start_s=-1.25);area=np.array([0,1]);networks=[dict(area=area,inhibitory=np.zeros(2,bool)) for _ in range(2)]
        for mechanism in (model.MECHANISMS[0],model.MECHANISMS[2],model.MECHANISMS[3]):
            calls=[]
            def simulate(n,pp,pulses,trials,seed,used):
                calls.append((pp.start_s,pp.end_s,pulses,trials,seed,used))
                return n['baseline_current_pa']
            with patch.object(model,'simulate',side_effect=simulate),patch.object(model.fit,'simulated_counts',side_effect=lambda x,*a:x),patch.object(model.fit,'area_rates',side_effect=lambda x,a:np.r_[x/10.,0.,0.]):
                chosen,history=model.baseline_calibration(networks,p,np.array([12.,31.]),[71,81],mechanism)
            self.assertEqual(len(calls),22);self.assertEqual([c[4] for c in calls],[71,81]*11)
            self.assertTrue(all(c[:4]==(-1.25,0.,(),576) and c[5]==mechanism for c in calls))
            self.assertEqual(history['points'].shape,(11,2));self.assertTrue(history['bracketed'].all())
            np.testing.assert_allclose(chosen,[120.,310.],atol=.5)

    def test_all_four_visual_arms_have_identical_full_budget_and_frozen_baseline(self):
        p=settings();area=np.array([0,1]);networks=[dict(area=area,inhibitory=np.zeros(2,bool)) for _ in range(2)]
        baseline=np.array([80.,90.]);initial=np.array([100.,120.,110.,130.]);M=np.eye(6,4)*.01
        target=np.r_[baseline/10.,np.arange(6)+15.+M@(initial+10.)]
        def moments(x,a):return np.r_[baseline/10.,np.arange(6)+15.+M@x]
        for mechanism in model.MECHANISMS:
            calls=[]
            def simulate(n,pp,pulses,trials,seed,used):
                np.testing.assert_array_equal(n['baseline_current_pa'],baseline)
                calls.append((trials,seed,used));return np.r_[n['visual_current_exc_pa'],n['visual_current_inh_pa']]
            with patch.object(model,'simulate',side_effect=simulate),patch.object(model.fit,'simulated_counts',side_effect=lambda x,*a:x),patch.object(model.recruitment,'window_moments',side_effect=moments),patch.object(model.fit,'area_rates',return_value=np.r_[baseline/10.,20.,22.]):
                final,current,history=model.visual_calibration(networks,p,target,np.array([20.,22.]),[71,81],mechanism,baseline,initial)
            self.assertEqual(len(calls),42);self.assertEqual([c[1] for c in calls],[71,81]*21)
            self.assertTrue(all(c[0]==576 and c[2]==mechanism for c in calls))
            np.testing.assert_array_equal(final[:2],baseline)
            np.testing.assert_allclose(history['jacobians'],np.broadcast_to(M/np.maximum(target[2:],5.)[:,None],(4,6,4)),atol=1e-14)
            self.assertEqual(history['points'].shape,(21,4))
            self.assertIs(model.constrained_step,model.closure.constrained_step)
            self.assertIs(model.lex_accept,model.closure.lex_accept)


if __name__=='__main__':unittest.main()
