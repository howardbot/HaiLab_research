"""Independent synthetic numerical fixtures; no recording data are loaded."""
from dataclasses import replace
import unittest

import numpy as np
from scipy.signal import lfilter

import mechanistic_dendritic_model as model
from test_mechanistic_factorial import network, settings


class DendriteIndependentChecks(unittest.TestCase):
    def test_exact_inherited_and_passive_ablation_and_state_recurrence(self):
        p=settings(start_s=-.02,end_s=.08,dt_s=.0002,noise_sd_pa=0.,record_every_n=1)
        net=network(p);pulses=(((.01,.03),),((.015,.03),))
        kwargs=dict(n_trials=2,seed=731,state_fraction=.1,state_cross_fraction=.25,feedback_jump_pa=150.)
        inherited=model.simulate(net,p,pulses,dendritic_mode='inherited',**kwargs)
        original=model.burst.simulate(net,p,pulses,**kwargs)
        self.assertEqual(set(inherited),set(original))
        for key in original:np.testing.assert_array_equal(inherited[key],original[key],err_msg=key)
        passive=model.simulate(net,p,pulses,dendritic_mode='passive',**kwargs)
        old=model.NAP_MAX_NS
        try:
            model.NAP_MAX_NS=0.
            ablated=model.simulate(net,p,pulses,dendritic_mode='active',**kwargs)
        finally:model.NAP_MAX_NS=old
        for key in passive:
            if key!='dendritic_mode':np.testing.assert_array_equal(passive[key],ablated[key],err_msg=key)
        active=model.simulate(net,p,pulses,dendritic_mode='active',**kwargs)
        for mode,result in (('passive',passive),('active',active)):
            target=result['dendritic_target_units'];v=result['dendritic_voltage_trace_mv'];h=result['dendritic_availability_trace']
            bap=result['dendritic_bap_trace_ns'];axial=result['dendritic_axial_to_soma_trace_pa'];nap=result['dendritic_nap_trace_ns']
            self.assertTrue(np.isfinite(v).all() and np.all((h>=0)&(h<=1)))
            # Soma traces are intentionally float32; the axial trace uses the
            # original float64 soma. Its uncertainty is bounded by half an ULP.
            soma=result['voltage_trace_mv'][:,target]
            bound=28.*np.abs(np.spacing(soma))/2+1e-10
            self.assertTrue(np.all(abs(axial-28.*(v-soma))<=bound))
            np.testing.assert_allclose(nap,55./(1+np.exp(-(v+43.)/3.))*h if mode=='active' else 0.,atol=1e-13,rtol=1e-13)
            impulses=np.zeros_like(bap)
            for step,unit,trial in zip(result['spike_step'],result['spike_unit'],result['spike_trial']):
                if trial==0 and unit in target:impulses[step,np.flatnonzero(target==unit)[0]]+=20.
            independent=lfilter([1.],[1.,-np.exp(-p.dt_s/.00045)],impulses,axis=0)
            np.testing.assert_allclose(bap,independent,atol=1e-12,rtol=1e-12)
            final=np.zeros_like(result['dendritic_final_bap_ns']);nsteps=round((p.end_s-p.start_s)/p.dt_s)
            for step,unit,trial in zip(result['spike_step'],result['spike_unit'],result['spike_trial']):
                if unit in target:final[trial,np.flatnonzero(target==unit)[0]]+=20.*np.exp(-(nsteps-step)*p.dt_s/.00045)
            np.testing.assert_allclose(result['dendritic_final_bap_ns'],final,atol=1e-12,rtol=1e-12)
            # Independent equation oracle, including the interval mean of bAP.
            average=bap[:-1]*(-np.expm1(-p.dt_s/.00045))/(p.dt_s/.00045)
            conductance=5.+average+nap[:-1]
            equilibrium=(5.*p.rest_mv+average*35.+nap[:-1]*55.-axial[:-1])/conductance
            expected=v[:-1]+(equilibrium-v[:-1])*(-np.expm1(-conductance*p.dt_s*1000./40.))
            np.testing.assert_allclose(v[1:],expected,atol=1e-12,rtol=1e-12)
            activation=1./(1.+np.exp(-(v[:-1]+43.)/3.));recovery=(1.-activation)/.040;rate=activation/.005+recovery
            expected_h=recovery/rate+(h[:-1]-recovery/rate)*np.exp(-p.dt_s*rate)
            np.testing.assert_allclose(h[1:],expected_h,atol=1e-14,rtol=1e-14)
            self.assertGreater(len(result['spike_step']),0)
            # A dendrite evolves throughout soma refractoriness, without reset.
            spikes=result['spike_step'][(result['spike_trial']==0)&np.isin(result['spike_unit'],target)]
            self.assertTrue(any(np.any(abs(v[s+1]-v[s])>1e-10) for s in spikes if s+1<len(v)))


if __name__=='__main__':unittest.main()
