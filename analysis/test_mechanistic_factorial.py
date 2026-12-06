"""Independent condition/OU contracts for the autonomous factorial extension."""
from dataclasses import replace
import unittest

import numpy as np

import mechanistic_lif_crossarea as parent
import mechanistic_lif_factorial as model
import mechanistic_factorial_condition as condition


def settings(**kwargs):
    p=replace(parent.lif.Parameters(),dt_s=.001,start_s=-.03,end_s=.05,
              record_every_n=1,noise_sd_pa=45.)
    return replace(p,**kwargs)


def network(p,family='direct_bidir',strength=2.4):
    original=parent.lif.build_network(4,4,p,seed=71)
    built=parent.build_network(original,p,seed=73,hidden_currents=[280.,300.,140.,170.,180.,190.])
    return parent.configure(built,np.array([280.,300.,140.,170.,180.,190.]),family,strength)


def stimulus_values():
    return np.asarray([(s,t,d) for s in (0.,20.,40.,60.) for t in np.arange(0.,360.,45.) for d in (-1.,0.,1.)])


def data_fixture():
    values=stimulus_values();c=np.tile(np.arange(96),6);g=np.repeat(np.arange(6),96)
    x=condition.features(values)[0];rate=np.column_stack((20.+3*x[:,0],25.+3*x[:,1]))
    area=np.array([0,0,1,1]);counts=np.zeros((576,75,4),float)
    for a in (0,1):counts[:,25:,area==a]=rate[c,a,None,None]*.01
    return dict(condition=c,group=g,weights=np.ones(576),source_rows=np.arange(576),
                area=area,binned_counts=counts,condition_values=values)


class FactorialChecks(unittest.TestCase):
    def test_unity_condition_zero_state_replays_every_parent_family_exactly(self):
        p=settings();pulses=(((.01,.025),),((.015,.02),));taus=(.005,.01)
        fields=('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv',
                'voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa',
                'adaptation_trace_pa','final_voltage_mv','final_g_exc_ns','final_g_inh_ns','final_adaptation_pa',
                'delivered_conductance_ns')
        for family in parent.FAMILIES:
            net=network(p,family)
            expected=parent.simulate(net,p,pulses,4,97,parent.combined.MECHANISMS[3],taus)
            actual=model.simulate(net,p,pulses,4,97,parent.combined.MECHANISMS[3],taus,
                condition_gain_by_trial_area=np.ones((4,2)),state_fraction=0.)
            for key in fields:np.testing.assert_array_equal(actual[key],expected[key],err_msg=family+'/'+key)
            self.assertEqual(actual['condition_gains'].shape,(4,2))

    def test_known_condition_scales_visual_not_background_and_preserves_full_prefix(self):
        p=settings();net=network(p);pulses=(((.01,.025),),((.015,.02),));taus=(.005,.01)
        base=model.simulate(net,p,pulses,2,97,parent.combined.MECHANISMS[3],taus)
        gain=np.array([[.5,1.5],[1.5,.5]])
        changed=model.simulate(net,p,pulses,2,97,parent.combined.MECHANISMS[3],taus,condition_gain_by_trial_area=gain)
        nobs=net['n_observed'];unit_gain=np.r_[gain[0,net['observed_area']],np.repeat(gain[0],4),np.ones(8),np.repeat(gain[0].mean(),4)]
        np.testing.assert_allclose(changed['visual_current_trace_pa'],base['visual_current_trace_pa']*unit_gain[None,:],atol=2e-5)
        take=base['trace_times_s']<.01-1e-12
        for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','adaptation_trace_pa'):
            np.testing.assert_array_equal(changed[key][take],base[key][take])
        for key in ('spike_step','spike_unit','spike_trial','spike_pre_reset_mv'):
            np.testing.assert_array_equal(changed[key][changed['spike_time_s']<.01-1e-12],base[key][base['spike_time_s']<.01-1e-12])
        np.testing.assert_array_equal(changed['noise_trace'],base['noise_trace'])
        self.assertTrue(np.all(parent.observed_result(changed,net)['spike_unit']<nobs))

    def test_shared_ou_marginal_variance_covariance_and_actual_noise_formula(self):
        p=settings(start_s=0.,end_s=.001,noise_sd_pa=0.)
        net=network(p,'local',0.);f=.5;c=.5
        result=model.simulate(net,p,((),()),8192,131,parent.combined.MECHANISMS[3],(.005,.01),
                       state_fraction=f,state_cross_fraction=c,state_tau_s=.2)
        private=np.c_[result['final_observed_private'],result['final_hidden_private']]
        regions=np.r_[net['observed_area'],np.repeat([0,1,0,1,2],4)]
        noise=np.sqrt(1-f)*private+np.sqrt(f*(1-c))*result['final_state_regional'][:,regions]+np.sqrt(f*c)*result['final_state_global']
        np.testing.assert_allclose(result['final_noise'],noise,rtol=0,atol=1e-14)
        np.testing.assert_allclose(result['noise_trace'][-1],noise[0],rtol=0,atol=1e-14)
        np.testing.assert_allclose(noise.var(0),np.ones(noise.shape[1]),atol=.075)
        cov=np.corrcoef(noise.T)
        self.assertAlmostEqual(cov[0,1],f,delta=.04)
        self.assertAlmostEqual(cov[0,4],f*c,delta=.04)
        self.assertAlmostEqual(cov[-1,-2],f,delta=.04)
        self.assertAlmostEqual(cov[0,-1],f*c,delta=.04)
        # Exact component recurrence from independent known RNG; private parent
        # draws and all new state draws must follow the declared separate clocks.
        rng=np.random.default_rng(131+84000001)
        global0=rng.normal(size=(8192,1));regional0=rng.normal(size=(8192,3))
        rho=np.exp(-.001/.2);sigma=np.sqrt(1-rho*rho)
        expected_global=rho*global0+sigma*rng.normal(size=global0.shape)
        expected_regional=rho*regional0+sigma*rng.normal(size=regional0.shape)
        np.testing.assert_array_equal(result['final_state_global'],expected_global)
        np.testing.assert_array_equal(result['final_state_regional'],expected_regional)

    def test_current_reconstructs_noise_and_generated_adaptation(self):
        p=settings();net=network(p,'relay_bidir',2.4);f=.25;c=0.
        result=model.simulate(net,p,(((.01,.025),),((.015,.02),)),3,97,parent.combined.MECHANISMS[3],(.005,.01),
            condition_gain_by_trial_area=np.array([[.8,1.2],[1.,1.],[1.2,.8]]),state_fraction=f,state_cross_fraction=c)
        regions=np.r_[net['observed_area'],np.repeat([0,1,0,1,2],4)]
        expected_noise=(np.sqrt(1-f)*result['private_noise_trace']
            +np.sqrt(f*(1-c))*result['state_regional_trace'][:,regions]
            +np.sqrt(f*c)*result['state_global_trace'])
        np.testing.assert_allclose(result['noise_trace'],expected_noise,rtol=0,atol=1e-14)
        # Final current row is the previous START current but final w has already
        # decayed/jumped; use only true START rows for physical-current identity.
        expected=net['baseline_current_pa']+result['visual_current_trace_pa'][:-1]+p.noise_sd_pa*result['noise_trace'][:-1]-result['adaptation_trace_pa'][:-1]
        np.testing.assert_allclose(result['current_trace_pa'][:-1],expected,rtol=0,atol=7e-5)
        for unit in (0,4,net['hidden_pool_indices'][2,0]):
            steps=result['spike_step'][(result['spike_trial']==0)&(result['spike_unit']==unit)]
            target=np.array([25*np.exp(-(t-steps[steps<=t])*.001/.2).sum() for t in range(len(result['trace_times_s']))])
            np.testing.assert_allclose(result['adaptation_trace_pa'][:,unit],target,atol=2e-4)

    def test_feature_geometry_is_periodic_zero_slant_and_categorical_distance(self):
        values=stimulus_values();x,mean,sd=condition.features(values)
        self.assertEqual(x.shape,(96,7));np.testing.assert_allclose(x.mean(0),0.,atol=1e-14)
        shifted=values.copy();shifted[:,1]+=360
        np.testing.assert_allclose(condition.features(shifted)[0],x,atol=1e-13)
        for d in (-1.,0.,1.):
            take=(values[:,0]==0)&(values[:,2]==d)
            np.testing.assert_allclose(x[take],np.broadcast_to(x[take][0],(8,7)),atol=1e-15)
        relabeled=values.copy();relabeled[:,2]=np.select([values[:,2]==-1,values[:,2]==0],[100.,700.],default=10000.)
        np.testing.assert_array_equal(condition.features(relabeled)[0],x)

    def test_condition_fit_uses_only_selected_rows_and_total_counts_not_waveforms(self):
        data=data_fixture();mask=data['group']<4
        before=condition.fit_condition(data,mask)
        poisoned=dict(data);poisoned['binned_counts']=data['binned_counts'].copy()
        poisoned['binned_counts'][~mask]=1e8
        poisoned['binned_counts'][mask,:25]=9e7
        after=condition.fit_condition(poisoned,mask)
        for key in ('coefficients','target_post_rates_hz','modulation','gain_table'):
            np.testing.assert_array_equal(after[key],before[key])
        shifted=dict(data);shifted['binned_counts']=data['binned_counts'].copy()
        shifted['binned_counts'][:,25:]=0.
        shifted['binned_counts'][:,25]=data['binned_counts'][:,25:].sum(1)
        np.testing.assert_allclose(condition.fit_condition(shifted,mask)['coefficients'],before['coefficients'],atol=1e-15)
        np.testing.assert_array_equal(before['fit_groups'],np.arange(4))
        np.testing.assert_array_equal(before['fit_source_rows'],data['source_rows'][mask])
        gains=condition.condition_gains(before,np.arange(96),1.)
        np.testing.assert_allclose(gains.mean(0),1.,atol=1e-14)
        self.assertTrue(np.all(gains>=.5) and np.all(gains<=1.5))
        np.testing.assert_array_equal(condition.condition_gains(before,np.arange(96),0.),np.ones((96,2)))
        self.assertGreater(np.std(gains[:,0]),0.)

    def test_invalid_gains_state_and_condition_design_are_rejected(self):
        p=settings();net=network(p)
        for kwargs in (dict(state_fraction=-.1),dict(state_fraction=1.1),dict(state_cross_fraction=2),
                       dict(state_tau_s=0),dict(state_tau_s=np.nan),dict(state_tau_s=np.inf),
                       dict(condition_gain_by_trial_area=np.ones((2,3))),
                       dict(condition_gain_by_trial_area=np.array([[1.,np.nan],[1.,1.]])),
                       dict(condition_gain_by_trial_area=np.ones((2,2))*1.6)):
            with self.assertRaises(ValueError):model.simulate(net,p,((),()),2,97,**kwargs)
        data=data_fixture();fitted=condition.fit_condition(data,data['group']<4)
        for bad in ([-1],[96],[.5]):
            with self.assertRaises(ValueError):condition.condition_gains(fitted,np.asarray(bad))
        with self.assertRaises(ValueError):condition.condition_gains(fitted,np.arange(96),1.1)
        with self.assertRaises(ValueError):condition.fit_condition(data,data['condition']==0)

    def test_inner_selection_is_signed_guarded_and_does_not_read_outer_scores(self):
        import mechanistic_factorial_experiment as experiment
        target=np.array([10.,20.,30.,40.]);current=np.array([13.,20.,27.,40.])
        rows=[dict(setting='current',mean_rates=current,fano_distance=.5,fano_valid=True,kernel_score=-.4,outer_score=-999.),
              dict(setting='candidate',mean_rates=current+np.array([.1,0,0,0]),fano_distance=.5,fano_valid=True,kernel_score=-.5,outer_score=999.)]
        guarded=experiment.add_guards(rows,target)
        self.assertFalse(guarded[0]['absolute_rate_closure_pass']);self.assertTrue(guarded[0]['relative_rate_guard_pass'])
        np.testing.assert_allclose(guarded[0]['relative_rate_band'],[3.25,2.,3.25,4.])
        winner,failed=experiment.conditional_selection(guarded)
        self.assertEqual(winner['setting'],'candidate');self.assertFalse(failed)
        guarded[1]['outer_score']=-100000.
        self.assertEqual(experiment.conditional_selection(guarded)[0]['setting'],'candidate')
        guarded[1]['kernel_score']=-.4
        self.assertEqual(experiment.conditional_selection(guarded)[0]['setting'],'current')
        guarded[1]['fano_distance']=.701
        experiment.add_guards(guarded,target)
        self.assertFalse(guarded[1]['eligible']);self.assertEqual(experiment.conditional_selection(guarded)[0]['setting'],'current')
        # Protocol fallback is CURRENT even when an ineligible new arm has
        # a smaller violation; do not silently select a failed new mechanism.
        bad=[dict(row,eligible=False,max_rate_violation=float(10-i),mean_relative_rate_error=.1) for i,row in enumerate(guarded)]
        winner,failed=experiment.conditional_selection(bad)
        self.assertTrue(failed);self.assertEqual(winner['setting'],'current')


if __name__=='__main__':unittest.main()
