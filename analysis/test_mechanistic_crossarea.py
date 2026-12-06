"""Independent topology, parent replay and causal hidden-relay LIF tests."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import mechanistic_lif_crossarea as model


def settings(**kw):
    p=replace(model.lif.Parameters(),dt_s=.001,start_s=-.03,end_s=.05,record_every_n=1,noise_sd_pa=45.)
    return replace(p,**kw)


def parent_network(p):
    n=model.lif.build_network(4,4,p,seed=71)
    return model.regional.recruitment.current_network(n,[280.,300.,140.,170.,180.,190.])


class CrossAreaChecks(unittest.TestCase):
    def test_hidden_roles_readout_dale_and_no_observed_cross_edges(self):
        p=settings();parent=parent_network(p);n=model.build_network(parent,p,seed=73)
        self.assertEqual(n['n_observed'],8);self.assertEqual(len(n['area']),28)
        np.testing.assert_array_equal(n['readout_indices'],np.arange(8))
        np.testing.assert_array_equal(n['inhibitory'][:8],parent['inhibitory'])
        np.testing.assert_array_equal(n['observed_area'],parent['area'])
        np.testing.assert_array_equal(n['hidden_pool_indices'].shape,(5,4))
        for pool in n['hidden_pool_indices']:np.testing.assert_array_equal(n['inhibitory'][pool],[False,False,False,True])
        exc,inh=model.lif.active_weights(parent,'local_only')
        np.testing.assert_array_equal(n['weights_exc_ns'][0,:8,:8],exc[0]);np.testing.assert_array_equal(n['weights_inh_ns'][0,:8,:8],inh[0])
        for family in model.FAMILIES:
            active=model.configure(n,np.array([280.,300.,140.,170.,180.,190.]),family,2.4)
            e,i=active['active_weights_exc_ns'],active['active_weights_inh_ns']
            self.assertTrue(np.all(e>=0.) and np.all(i>=0.))
            self.assertFalse(e[:,:,n['inhibitory']].any());self.assertFalse(i[:,:,~n['inhibitory']].any())
            cross=parent['area'][:,None]!=parent['area'][None,:]
            self.assertFalse(e[:,:8,:8][:,cross].any());self.assertFalse(i[:,:8,:8][:,cross].any())
            # Every interareal output is sourced in hidden E projection/relay/common cells.
            for channel in range(2,len(model.CHANNEL_NAMES)):
                _,source=np.nonzero(e[channel])
                self.assertTrue(np.all(source>=8));self.assertFalse(n['inhibitory'][source].any())

    def test_family_gating_keeps_relay_inputs_but_exclusively_gates_outputs(self):
        p=settings();n=model.build_network(parent_network(p),p,seed=73)
        expected={'local':set(),'shared':{8,9},'direct_ff':{2},'direct_fb':{3},'direct_bidir':{2,3},'relay_ff':{5},'relay_fb':{7},'relay_bidir':{5,7}}
        before=n['weights_exc_ns'].copy()
        for family,outgoing in expected.items():
            for strength in (.6,2.4):
                active=model.configure(n,np.ones(6)*100.,family,strength)
                for c in range(2,10):
                    if c in (4,6):
                        corresponding_output=5 if c==4 else 7
                        input_budget=strength if corresponding_output in outgoing else .6
                        np.testing.assert_array_equal(active['active_weights_exc_ns'][c],before[c]*input_budget)
                    elif c in outgoing:np.testing.assert_array_equal(active['active_weights_exc_ns'][c],before[c]*strength)
                    else:self.assertFalse(active['active_weights_exc_ns'][c].any())
        np.testing.assert_array_equal(n['weights_exc_ns'],before)
        pools=n['hidden_pool_indices'];C=np.flatnonzero(n['observed_area']==0);V=np.flatnonzero(n['observed_area']==1)
        expected_routes={2:(C,pools[1][:3]),3:(V,pools[0][:3]),4:(pools[2],pools[1][:3]),5:(C,pools[2][:3]),6:(pools[3],pools[0][:3]),7:(V,pools[3][:3]),8:(C,pools[4][:3]),9:(V,pools[4][:3])}
        for c,(targets,sources) in expected_routes.items():
            t,s=np.nonzero(before[c]);self.assertTrue(np.isin(t,targets).all() and np.isin(s,sources).all())

    def test_all_zero_output_families_replay_observed_parent_exactly(self):
        p=settings();parent=parent_network(p);n=model.build_network(parent,p,seed=73)
        currents=np.array([280.,300.,140.,170.,180.,190.]);mechanism=model.combined.MECHANISMS[3]
        pulses=(((.01,.025),),((.015,.02),));taus=(.005,.01)
        expected=model.regional.simulate(parent,p,pulses,4,97,mechanism,taus)
        for family in model.FAMILIES:
            active=model.configure(n,currents,family,0.)
            full=model.simulate(active,p,pulses,4,97,mechanism,taus);actual=model.observed_result(full,active)
            self.assertTrue(np.all(actual['spike_unit']<8))
            for field in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa','final_voltage_mv','final_g_exc_ns','final_g_inh_ns','final_adaptation_pa'):
                np.testing.assert_array_equal(actual[field],expected[field])
            self.assertGreaterEqual(len(full['spike_step']),len(actual['spike_step']))
        local=model.configure(n,currents,'local',2.4)
        local_result=model.observed_result(model.simulate(local,p,pulses,4,97,mechanism,taus),local)
        np.testing.assert_array_equal(local_result['spike_step'],expected['spike_step'])

    def test_direct_arrival_is_hidden_generated_endpoint_plus_channel_delay(self):
        p=settings(start_s=0.,end_s=.02,noise_sd_pa=0.,refractory_s=.1)
        parent=parent_network(p);n=model.configure(model.build_network(parent,p,seed=73),np.zeros(6),'direct_ff',1.)
        n['active_weights_exc_ns'][:]=0.;n['active_weights_inh_ns'][:]=0.;n['baseline_current_pa'][:]=0.;n['visual_current_exc_pa'][:]=0.;n['visual_current_inh_pa'][:]=0.
        H=int(n['hidden_pool_indices'][1,0]);target=0
        n['baseline_current_pa'][H]=10000.;n['active_weights_exc_ns'][2,target,H]=10.
        result=model.simulate(n,p,((),()),1,7,model.combined.MECHANISMS[3],(.005,.005))
        first=result['spike_step'][result['spike_unit']==H][0];self.assertEqual(first,1)
        arrival=np.flatnonzero(result['g_exc_trace_ns'][:,target]>0)[0]
        self.assertEqual(arrival,first+round(n['channel_delays_s'][2]/p.dt_s))
        self.assertAlmostEqual(result['delivered_conductance_ns'][2,target],10.)
        self.assertFalse(result['g_exc_trace_ns'][:arrival,target].any())

    def test_relay_requires_its_own_threshold_event_and_two_causal_delays(self):
        p=settings(start_s=0.,end_s=.025,noise_sd_pa=0.,refractory_s=.1)
        n=model.configure(model.build_network(parent_network(p),p,seed=73),np.zeros(6),'relay_ff',1.)
        n['active_weights_exc_ns'][:]=0.;n['active_weights_inh_ns'][:]=0.;n['baseline_current_pa'][:]=0.;n['visual_current_exc_pa'][:]=0.;n['visual_current_inh_pa'][:]=0.
        H=int(n['hidden_pool_indices'][1,0]);R=int(n['hidden_pool_indices'][2,0]);target=0
        n['baseline_current_pa'][H]=10000.;n['active_weights_exc_ns'][4,R,H]=1000.;n['active_weights_exc_ns'][5,target,R]=10.
        result=model.simulate(n,p,((),()),1,7,model.combined.MECHANISMS[3],(.005,.005))
        h=int(result['spike_step'][result['spike_unit']==H][0]);r=int(result['spike_step'][result['spike_unit']==R][0])
        first_leg=round(n['channel_delays_s'][4]/p.dt_s);second_leg=round(n['channel_delays_s'][5]/p.dt_s)
        self.assertGreaterEqual(r,h+first_leg+1)
        arrival=int(np.flatnonzero(result['g_exc_trace_ns'][:,target]>0)[0])
        self.assertEqual(arrival,r+second_leg)
        self.assertGreater(arrival,h+first_leg+second_leg)
        self.assertAlmostEqual(result['delivered_conductance_ns'][5,target],10.)
        # Remove the source→relay synapse: no relay event and no forwarded conductance.
        n['active_weights_exc_ns'][4,R,H]=0.
        stopped=model.simulate(n,p,((),()),1,7,model.combined.MECHANISMS[3],(.005,.005))
        self.assertFalse(np.any(stopped['spike_unit']==R));self.assertFalse(stopped['g_exc_trace_ns'][:,target].any())

    def test_refractory_generated_adaptation_and_invalid_weights_delays(self):
        p=settings(start_s=0.,end_s=.015,noise_sd_pa=0.,refractory_s=.002)
        n=model.configure(model.build_network(parent_network(p),p,seed=73),np.zeros(6),'local',0.)
        n['active_weights_exc_ns'][:]=0.;n['active_weights_inh_ns'][:]=0.;n['baseline_current_pa'][:]=10000.
        result=model.simulate(n,p,((),()),2,7,model.combined.MECHANISMS[3],(.005,.005))
        for u in (0,n['hidden_pool_indices'][0,0],n['hidden_pool_indices'][0,3]):
            steps=result['spike_step'][(result['spike_trial']==0)&(result['spike_unit']==u)]
            self.assertTrue(np.all(np.diff(steps)>=3))
            expected=np.array([25.*np.exp(-(t-steps[steps<=t])*p.dt_s/.2).sum() for t in range(len(result['trace_times_s']))])
            np.testing.assert_allclose(result['adaptation_trace_pa'][:,u],expected,atol=2e-4)
        bad=dict(n);bad['channel_delays_s']=n['channel_delays_s'].copy();bad['channel_delays_s'][2]=.0005
        with self.assertRaises(ValueError):model.simulate(bad,p,((),()),1,7,model.combined.MECHANISMS[3],(.005,.005))
        bad=dict(n);bad['active_weights_exc_ns']=n['active_weights_exc_ns'].copy();bad['active_weights_exc_ns'][0,0,np.flatnonzero(n['inhibitory'])[0]]=1.
        with self.assertRaises(ValueError):model.simulate(bad,p,((),()),1,7,model.combined.MECHANISMS[3],(.005,.005))
        bad=dict(n);bad['active_weights_exc_ns']=n['active_weights_exc_ns'].copy();bad['active_weights_exc_ns'][0,0,4]=1.
        with self.assertRaises(ValueError):model.simulate(bad,p,((),()),1,7,model.combined.MECHANISMS[3],(.005,.005))

    def test_experiment_all15_receive_equal_fixed_calibration_budget_and_seed_design(self):
        import mechanistic_crossarea_experiment as experiment
        p=settings();network=model.build_network(parent_network(p),p,seed=73)
        parameters=np.array([280.,300.,140.,170.,180.,190.]);target=np.array([10.,12.,20.,22.]);seeds=np.array([71,81])
        calls=[]
        def simulate(n,settings,pulses,n_trials,seed,mechanism,taus):
            calls.append((n_trials,seed,n['family'],n['strength_ns']))
            return dict(n_trials=n_trials)
        def counts(result,n,settings):return np.zeros((result['n_trials'],75,n['n_observed']))
        for family,strength in experiment.CANDIDATES:
            calls.clear()
            with patch.object(model,'simulate',side_effect=simulate),patch.object(experiment,'observed_counts',side_effect=counts),patch.object(experiment.fit,'area_rates',return_value=target):
                final,final_counts,results,history=experiment.calibrate_currents([network,network],p,parameters,target,seeds,(((.01,.03),),((.015,.025),)),model.combined.MECHANISMS[3],(.005,.01),family,strength)
            self.assertEqual(len(calls),6)
            self.assertEqual([r[0] for r in calls],[96,96,96,96,576,576])
            self.assertEqual([r[1] for r in calls],list(seeds+experiment.CALIBRATION_SEED_OFFSET)*2+list(seeds))
            self.assertTrue(all(r[2:]==(family,strength) for r in calls))
            np.testing.assert_array_equal(final,parameters)
            np.testing.assert_array_equal(history['n_trials'],[96,96,576])
            self.assertEqual(final_counts.shape,(2,576,75,8))

    def test_gain_update_uses_actual_baseline_change_and_respects_physical_limits(self):
        import mechanistic_crossarea_experiment as experiment
        p=settings();baseline=np.array([490.,10.]);gain=np.array([1.,1.]);parent=np.array([490.,10.,100.,200.,50.,100.])
        target=np.array([100.,.1,200.,.1]);measured=np.array([.1,100.,.1,200.])
        mean_budget=np.array([80.,120.]);maximum=np.array([100.,200.])
        b,g,report=experiment.gain_correction(baseline,gain,parent,target,measured,p,mean_budget,maximum)
        np.testing.assert_array_equal(b,[500.,0.])
        np.testing.assert_array_equal(report['actual_baseline_delta_pa'],[10.,-10.])
        requested=.8*(experiment.fit.rate_to_current(target[2:],p)-experiment.fit.rate_to_current(measured[2:],p))-(b-baseline)
        np.testing.assert_allclose(report['desired_visual_mean_delta_pa'],requested)
        self.assertTrue(np.all(abs((g-gain)*maximum)<=100.+1e-12))
        self.assertTrue(np.all(g>=0.) and np.all(g*maximum<=700.))
        _,held,report=experiment.gain_correction(baseline,gain,parent,target,measured,p,np.zeros(2),maximum)
        np.testing.assert_array_equal(held,gain)
        self.assertFalse(report['visual_gain_identified'].any())

    def test_signed_timing_selection_guards_family_winners_and_flagged_fallback(self):
        import mechanistic_crossarea_experiment as experiment
        rows=[dict(candidate=experiment.candidate_name(family,strength),family=family,
                   training_fano_distance=.5,rate_closure_pass=True,fano_valid=True,
                   training_timing_score=-float(i),max_rate_violation=0.,mean_relative_rate_error=.1,
                   outer_timing_score=float(1000-i)) for i,(family,strength) in enumerate(experiment.CANDIDATES)]
        selected,failed,winners=experiment.select_candidates(rows)
        self.assertEqual(selected,14);self.assertFalse(failed)
        self.assertEqual(winners['relay_bidir']['index'],14)
        self.assertFalse(winners['local']['no_eligible_candidate'])
        rows[14]['training_fano_distance']=.71  # local .5 + allowed .2.
        changed=[dict(row,outer_timing_score=-999999.) for row in rows]
        selected,failed,winners=experiment.select_candidates(changed)
        self.assertEqual(selected,13);self.assertFalse(failed);self.assertEqual(winners['relay_bidir']['index'],13)
        tied=[dict(row,training_timing_score=-.1,training_fano_distance=.5) for row in rows]
        self.assertEqual(experiment.select_candidates(tied)[0],0)
        bad=[dict(row,rate_closure_pass=False,max_rate_violation=float(15-i)) for i,row in enumerate(rows)]
        selected,failed,winners=experiment.select_candidates(bad)
        self.assertEqual(selected,14);self.assertTrue(failed)
        self.assertTrue(all(r['no_eligible_candidate'] for r in winners.values()))


if __name__=='__main__':unittest.main()
