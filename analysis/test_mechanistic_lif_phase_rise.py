"""Focused fixed arrival/rise schedule and immutable-helper contracts."""
import unittest
from unittest.mock import patch
from dataclasses import replace

import numpy as np
import mechanistic_lif_phase_rise as model


class PhaseRiseChecks(unittest.TestCase):
    def test_fixed_pairing_and_all_clock_onsets(self):
        p=replace(model.lif.Parameters(),dt_s=.0002,start_s=-1.25,end_s=.5)
        mechanism=model.combined.MECHANISMS[3]
        self.assertEqual(model.MODEL_NAMES,('step','rise5','rise10','advance5_rise5','advance10_rise10'))
        for parent in (.035,.04,.045):
            for index in range(5):
                arrival,tau=model.arm_schedule(parent,index)
                expected=parent if index<3 else parent-(.005 if index==3 else .01)
                self.assertAlmostEqual(arrival,expected,places=15)
                self.assertEqual(tau,(0.,.005,.01,.005,.01)[index])
                step=model.latency.verify_arrival(p,arrival,mechanism)
                profile=model.rise.input_profiles(p,model.latency.pulses_for_arrival(arrival),mechanism,tau)
                active=np.flatnonzero(profile['stimulus']>0)
                self.assertEqual(active[0],step)
                self.assertAlmostEqual(profile['times'][step],arrival,places=13)
                self.assertGreaterEqual(arrival,.025-1e-12)
        with self.assertRaises(ValueError):model.arm_schedule(.005,4)
        with self.assertRaises(ValueError):model.arm_schedule(.04,5)

    def test_calibration_forwards_original_warmstart_own_arrival_and_tau_unchanged(self):
        arguments=(object(),model.lif.Parameters(),np.arange(8.),np.array([10.,12.]),np.array([71,81]),
                   model.combined.MECHANISMS[3],np.array([200.,210.]),np.array([100.,110.,120.,130.]),.025,
                   np.zeros((2,576,25,2)),.01)
        expected=object()
        with patch.object(model.rise,'visual_calibration',return_value=expected) as delegated:
            actual=model.calibration(*arguments)
        self.assertIs(actual,expected)
        for received,original in zip(delegated.call_args.args,arguments):self.assertIs(received,original)

    def test_compensated_physical_input_still_has_unmodified_earliest_prefix(self):
        p=replace(model.lif.Parameters(),dt_s=.0002,start_s=-1.25,end_s=.08,noise_sd_pa=40.,record_every_n=25)
        n=model.lif.build_network(4,4,p,seed=72)
        n=model.recruitment.current_network(n,[280.,300.,160.,170.,190.,200.]);mechanism=model.combined.MECHANISMS[3]
        draws=[]
        for index in range(5):
            arrival,tau=model.arm_schedule(.035,index)
            draws.append(model.rise.simulate(n,p,model.latency.pulses_for_arrival(arrival),2,79,mechanism,tau))
        threshold=round((.025-p.start_s)/p.dt_s)
        for result in draws[1:]:
            for field in ('spike_step','spike_trial','spike_unit'):
                np.testing.assert_array_equal(result[field][result['spike_step']<threshold],draws[0][field][draws[0]['spike_step']<threshold])
            clock=np.rint((result['trace_times_s']-p.start_s)/p.dt_s).astype(int)
            for field in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','adaptation_trace_pa'):
                np.testing.assert_array_equal(result[field][clock<threshold],draws[0][field][clock<threshold])
            np.testing.assert_array_equal(result['spike_time_s'],p.start_s+result['spike_step']*p.dt_s)


if __name__=='__main__':unittest.main()
