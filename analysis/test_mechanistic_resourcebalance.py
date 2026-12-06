"""Physical-budget and selection checks for the new resource hypothesis."""
from dataclasses import replace
import unittest

import numpy as np

import mechanistic_resourcebalance_model as model
from test_mechanistic_factorial import network, settings


def fixture():
    p=settings(start_s=-.05,end_s=.5)
    return p,(((.04,.15),),((.06,.4),)),model.engine.combined.MECHANISMS[3],(.005,.01)


def selection_row(name='control',**changes):
    result=dict(setting=name,mean_rates=np.array([10.,20.,30.,40.]),fano_distance=.5,
                fano_valid=True,kernel_score=-.4,cross_r_error=.2,covariance_error=1.,
                dependency_valid=True,peak_amplitude_error=.5,peak_time_error_ms=10.,
                postpeak_error=1.,shape_valid=True)
    result.update(changes)
    return result


class ResourceBalanceChecks(unittest.TestCase):
    def test_charge_budget_uses_start_samples_and_common_integral_ratio(self):
        p,pulses,mechanism,taus=fixture()
        balanced=model.balance_profiles(p,pulses,mechanism,taus,12.)
        old,new=balanced['reference_profile'],balanced['profile']
        indices=np.arange(round(-p.start_s/p.dt_s),round((.5-p.start_s)/p.dt_s))
        old_area=old['exc_drive'][indices].sum(0)*p.dt_s
        new_area=new['exc_drive'][indices].sum(0)*p.dt_s
        np.testing.assert_allclose(balanced['reference_integrals_s'],old_area,rtol=0,atol=1e-13)
        np.testing.assert_allclose(balanced['new_integrals_s'],new_area,rtol=0,atol=1e-13)
        np.testing.assert_allclose(balanced['area_gains']*new_area,old_area,rtol=1e-13)
        self.assertAlmostEqual(balanced['common_gain']*new_area.mean(),old_area.mean())
        self.assertGreater(abs(balanced['common_gain']-np.mean(balanced['area_gains'])),1e-4)
        for key in ('rise','q_inh','recruitment','inh_drive'):
            np.testing.assert_array_equal(old[key],new[key])

    def test_balance_changes_only_excitatory_visual_amplitudes_and_off_is_exact(self):
        p,pulses,mechanism,taus=fixture();net=network(p)
        original={key:value.copy() if isinstance(value,np.ndarray) else value for key,value in net.items()}
        off=model.apply_balance(net,model.balance_profiles(p,pulses,mechanism,taus,4.))
        for key in net:np.testing.assert_array_equal(off[key],net[key])
        balanced=model.balance_profiles(p,pulses,mechanism,taus,8.)
        changed=model.apply_balance(net,balanced)
        for key in net:
            np.testing.assert_array_equal(net[key],original[key],err_msg='parent mutation/'+key)
            if key not in ('visual_current_exc_pa','observed_currents','hidden_currents'):
                np.testing.assert_array_equal(changed[key],net[key])
        for key in ('observed_currents','hidden_currents'):
            target=net[key].copy()
            target[2:4]*=balanced['area_gains']
            np.testing.assert_array_equal(changed[key],target)
        nobs=net['n_observed'];gain=np.r_[balanced['area_gains'][net['observed_area']],
            np.repeat(balanced['area_gains'],4),np.ones(8),np.repeat(balanced['common_gain'],4)]
        np.testing.assert_allclose(changed['visual_current_exc_pa'],net['visual_current_exc_pa']*gain)
        self.assertEqual(nobs,8)

    def test_new_resource_cannot_change_generated_prestimulus_prefix(self):
        p,pulses,mechanism,taus=fixture();net=network(p)
        kwargs=dict(condition_gain_by_trial_area=np.array([[.8,1.2],[1.2,.8]]),
                    state_fraction=.05,state_cross_fraction=.25)
        base=model.engine.simulate(net,p,pulses,2,97,mechanism,taus,**kwargs)
        balanced=model.balance_profiles(p,pulses,mechanism,taus,8.)
        changed=model.engine.simulate(model.apply_balance(net,balanced),p,pulses,2,97,
            replace(mechanism,exc_u=8.),taus,**kwargs)
        before=base['trace_times_s']<.04-1e-12
        for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','adaptation_trace_pa',
                    'visual_current_trace_pa','current_trace_pa','noise_trace'):
            np.testing.assert_array_equal(base[key][before],changed[key][before])
        for key in ('spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
            np.testing.assert_array_equal(base[key][base['spike_time_s']<.04-1e-12],
                                          changed[key][changed['spike_time_s']<.04-1e-12])
        self.assertFalse(np.array_equal(base['visual_current_trace_pa'],changed['visual_current_trace_pa']))

    def test_later_pulse_leaves_first_response_intact_with_frozen_gain(self):
        p,pulses,mechanism,taus=fixture()
        # Reuse the same physical amplitudes for one- and two-pulse schedules.
        balanced=model.balance_profiles(p,pulses,mechanism,taus,8.)
        net=model.apply_balance(network(p),balanced)
        single=(((.04,.03),),((.06,.03),))
        paired=tuple(area+((.22,.03),) for area in single)
        arguments=dict(n_trials=2,seed=97,mechanism=replace(mechanism,exc_u=8.),tau_by_area=taus)
        first=model.engine.simulate(net,p,single,**arguments)
        second=model.engine.simulate(net,p,paired,**arguments)
        before=first['trace_times_s']<.22-1e-12
        for key in ('q_exc_trace','visual_current_trace_pa','adaptation_trace_pa','voltage_trace_mv'):
            np.testing.assert_array_equal(first[key][before],second[key][before])
        for key in ('spike_step','spike_trial','spike_unit'):
            np.testing.assert_array_equal(first[key][first['spike_time_s']<.22],
                                          second[key][second['spike_time_s']<.22])
        self.assertFalse(np.array_equal(first['visual_current_trace_pa'],second['visual_current_trace_pa']))

    def test_shape_errors_are_graphwise_and_split_dip_from_rebound(self):
        area=np.array([0,0,1,1]);real=np.full((2,75,4),.1)
        real[:,30]=.5
        real[:,35:40]=.05;real[:,40:45]=.15
        simulated=np.stack([real.copy(),real.copy()])
        simulated[0,:,30]=.6;simulated[1,:,30]=.4
        simulated[0,:,35:]+=.05;simulated[1,:,35:]-=.05
        metrics=model.shape_metrics(simulated,real,area)
        self.assertTrue(metrics['shape_valid'])
        self.assertAlmostEqual(metrics['peak_amplitude_error'],.25)
        self.assertAlmostEqual(metrics['peak_time_error_ms'],0.)
        self.assertAlmostEqual(metrics['postpeak_error'],1.)
        # Opposite graph errors cancel if outputs are averaged prematurely.
        zero=model.shape_metrics(simulated.mean(0)[None],real,area)
        self.assertAlmostEqual(zero['postpeak_error'],0.)
        self.assertAlmostEqual(zero['peak_amplitude_error'],0.)

    def test_earliest_peak_ties_preserve_timing_error(self):
        area=np.array([0,1]);real=np.full((2,75,2),.1);real[:,28]=real[:,30]=.5
        simulated=real[None].copy();simulated[:,:,28]=.4
        metrics=model.shape_metrics(simulated,real,area)
        self.assertAlmostEqual(metrics['peak_time_error_ms'],20.)

    def test_each_shape_constraint_is_required_before_kernel_selection(self):
        import mechanistic_resourcebalance_experiment as experiment
        rows=[selection_row(),selection_row('height',kernel_score=-.9,peak_amplitude_error=.6),
              selection_row('time',kernel_score=-.8,peak_time_error_ms=11.),
              selection_row('post',kernel_score=-.7,postpeak_error=1.1),
              selection_row('invalid',kernel_score=-.6,shape_valid=False),
              selection_row('good',kernel_score=-.5,peak_amplitude_error=.4,postpeak_error=.9)]
        guarded=experiment.add_guards(rows,np.array([10.,20.,30.,40.]))
        self.assertEqual([row['eligible'] for row in guarded],[True,False,False,False,False,True])
        chosen,failed=experiment.conditional_selection(guarded)
        self.assertEqual(chosen['setting'],'good');self.assertFalse(failed)
        guarded[-1]['kernel_score']=guarded[0]['kernel_score']
        self.assertIs(experiment.conditional_selection(guarded)[0],guarded[0])


if __name__=='__main__':unittest.main()
