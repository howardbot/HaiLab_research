"""Independent regional vector-LIF composition and area-selection tests."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import mechanistic_lif_regional as model


def settings():
    return replace(model.lif.Parameters(),dt_s=.001,start_s=-.03,end_s=.12,record_every_n=1,noise_sd_pa=50.)


def local_network(p):
    n=model.lif.build_network(4,4,p,seed=72)
    n['weights_exc_ns'][1:]=0.;n['weights_inh_ns'][1:]=0.
    return n


class RegionalChecks(unittest.TestCase):
    def test_parameter_assembly_exact_areas_and_no_source_mutation(self):
        values=np.arange(30.).reshape(5,6);before=values.copy()
        result=model.assemble_parameters(values,[3,1])
        np.testing.assert_array_equal(result,[values[3,0],values[1,1],values[3,2],values[1,3],values[3,4],values[1,5]])
        np.testing.assert_array_equal(values,before)
        with self.assertRaises(ValueError):model.assemble_parameters(values,[0,5])

    def test_uniform_vector_profiles_replay_full_scalar_engine(self):
        p=settings();n=local_network(p);n=model.recruitment.current_network(n,[280.,300.,140.,170.,180.,190.])
        mechanism=model.combined.MECHANISMS[3];pulses=((.01,.03),(.08,.02))
        for tau in (0.,.005,.01):
            expected=model.rise.simulate(n,p,pulses,4,77,mechanism,tau)
            actual=model.simulate(n,p,(pulses,pulses),4,77,mechanism,(tau,tau))
            for field in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa','final_voltage_mv','final_g_exc_ns','final_g_inh_ns','final_adaptation_pa'):
                np.testing.assert_array_equal(actual[field],expected[field])
            for field in ('rise_trace','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace'):
                np.testing.assert_array_equal(actual[field],np.repeat(expected[field][:,None],2,axis=1))

    def test_mixed_profiles_full_events_states_and_counts_equal_own_source_areas(self):
        p=settings();n=local_network(p);mechanism=model.combined.MECHANISMS[3]
        values=np.array([[280.,300.,140.,170.,180.,190.],[320.,290.,180.,210.,220.,230.]])
        pulses=(((.01,.03),(.08,.02)),((.02,.04),));taus=(.005,.01)
        source=[model.rise.simulate(model.recruitment.current_network(n,values[a]),p,pulses[a],5,79,mechanism,taus[a]) for a in (0,1)]
        params=model.assemble_parameters(values,[0,1]);actual=model.simulate(model.recruitment.current_network(n,params),p,pulses,5,79,mechanism,taus)
        for area in (0,1):
            units=n['area']==area;take=units[actual['spike_unit']];old_take=units[source[area]['spike_unit']]
            for field in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                np.testing.assert_array_equal(actual[field][take],source[area][field][old_take])
            for field in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','adaptation_trace_pa'):
                np.testing.assert_array_equal(actual[field][:,units],source[area][field][:,units])
            for field in ('final_voltage_mv','final_g_exc_ns','final_g_inh_ns','final_adaptation_pa'):
                np.testing.assert_array_equal(actual[field][:,units],source[area][field][:,units])
            for field in ('rise_trace','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace'):
                np.testing.assert_array_equal(actual[field][:,area],source[area][field])
        # The result was produced by the vector integration, with full matrix
        # RNG dimensions and no source event arrays supplied to its API.
        self.assertGreater(len(actual['spike_step']),0)

    def test_cross_area_weight_is_rejected_in_every_channel(self):
        p=settings();mechanism=model.combined.MECHANISMS[3];pulses=(((.01,.03),),)*2
        for channel in (0,1,2):
            n=local_network(p);source=np.flatnonzero((n['area']==1)&~n['inhibitory'])[0];target=np.flatnonzero(n['area']==0)[0]
            n['weights_exc_ns'][channel,target,source]=1.
            n=model.recruitment.current_network(n,np.ones(6)*100.)
            if channel==0:
                with self.assertRaises(ValueError):model.simulate(n,p,pulses,2,7,mechanism,(.005,.01))
            else:
                exc=n['weights_exc_ns'].copy();inh=n['weights_inh_ns'].copy()
                with patch.object(model.lif,'active_weights',return_value=(exc,inh)):
                    with self.assertRaises(ValueError):model.simulate(n,p,pulses,2,7,mechanism,(.005,.01))
        # Legitimate masked potential cross-area graphs remain untouched.
        potential=model.lif.build_network(4,4,p,seed=72)
        potential=model.recruitment.current_network(potential,np.ones(6)*100.)
        model.simulate(potential,p,pulses,2,7,mechanism,(.005,.01))

    def test_area_guards_parent_reference_ties_and_flagged_fallback(self):
        # All synthetic rate/Fano/peak facts are held fixed; only each area's
        # TRAIN curve quality varies. No OUTER array is passed to selection.
        area=np.array([0,0,1,1]);actual=np.ones((4,75,4));target=np.array([100.,100.,100.,100.])
        real_curve=np.ones((75,2))*100.;curves=np.broadcast_to(real_curve,(5,2,75,2)).copy()
        error=np.array([[4.,3.],[2.,4.],[3.,1.],[1.,2.],[5.,5.]])
        for i in range(5):curves[i,:,25:]+=error[i]
        saved=dict(area=area,selected_mechanism_index=np.array(0),target_training_rates=target,real_train_weights=np.ones(4),real_train_counts=actual,
                   real_training_fano=np.ones(4),all_mechanism_fano=np.ones((5,2,4)),all_mechanism_rates=np.broadcast_to(target,(5,2,4)),
                   all_training_area_psth_hz=curves,all_training_peak_times_ms=np.ones((5,2,2))*35.)
        candidates=[dict(base_eligible=True) for _ in range(5)]
        with patch.object(model.fit,'area_curves',return_value=real_curve):
            chosen,failed,rows=model.area_selection(saved,candidates)
        np.testing.assert_array_equal(chosen,[3,2]);self.assertFalse(failed.any());self.assertEqual(len(rows),10)
        # Disqualifying the bestC source globally must not be ignored.
        candidates[3]['base_eligible']=False
        with patch.object(model.fit,'area_curves',return_value=real_curve):chosen,failed,rows=model.area_selection(saved,candidates)
        np.testing.assert_array_equal(chosen,[1,2])
        with patch.object(model.fit,'area_curves',return_value=real_curve):chosen,failed,rows=model.area_selection(saved,[dict(base_eligible=False)]*5)
        np.testing.assert_array_equal(chosen,[0,0]);self.assertTrue(failed.all())


if __name__=='__main__':unittest.main()
