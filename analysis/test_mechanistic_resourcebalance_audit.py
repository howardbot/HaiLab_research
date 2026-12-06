"""Independent resource/charge/shape numerical preflight, no LIF runs."""
from dataclasses import replace
import unittest

import numpy as np

import audit_mechanistic_resourcebalance_model as audit
import mechanistic_lif as lif
import mechanistic_lif_combined as combined


class ResourceAuditTests(unittest.TestCase):
    def setUp(self):
        self.p=replace(lif.Parameters(),start_s=-.1,end_s=.5,dt_s=.0002)
        self.mechanism=combined.MECHANISMS[3]

    def test_step_resource_matches_analytic_solution(self):
        for u in (4.,6.,8.,12.):
            profile=audit.independent_profile(self.p,((.04,1.017),),self.mechanism,0.,u)
            first=np.flatnonzero(profile['stimulus'])[0];age=profile['times'][first:]-profile['times'][first]
            equilibrium=1/(1+u)
            expected=equilibrium+(1-equilibrium)*np.exp(-(1+u)*age/self.mechanism.exc_tau_s)
            np.testing.assert_allclose(profile['q_exc'][first:],expected,atol=2e-14,rtol=2e-14)

    def test_finite_rise_converges_to_independent_coupled_ode(self):
        errors=[]
        for dt in (.0002,.0001,.00005):
            p=replace(self.p,dt_s=dt)
            actual=audit.independent_profile(p,((.04,.1),(.24,.1)),self.mechanism,.005,12.)
            oracle=audit.continuous_oracle(p,((.04,.1),(.24,.1)),self.mechanism,.005,12.)
            error=max(np.max(abs(actual[key]-oracle[key])) for key in ('rise','q_exc','q_inh','recruitment','exc_drive','inh_drive'))
            errors.append(error)
        self.assertLess(errors[0],.001)
        self.assertLess(errors[1],errors[0]*.7)
        self.assertLess(errors[2],errors[1]*.7)

    def test_charge_and_common_ratio_are_independently_conserved(self):
        pulses=(((.035,1.017),),((.045,1.017),))
        for u in (4.,6.,8.,12.):
            value=audit.independent_balance(self.p,pulses,self.mechanism,(0.,.01),u)
            old=value['reference_integrals_s'];new=value['candidate_integrals_s']
            np.testing.assert_allclose(value['gain_by_area']*new,old,atol=1e-15)
            self.assertAlmostEqual(value['common_gain']*new.sum(),old.sum(),14)
            if u==4.:
                np.testing.assert_array_equal(value['gain_by_area'],[1.,1.]);self.assertEqual(value['common_gain'],1.)
            else:self.assertGreater(abs(value['common_gain']-value['gain_by_area'].mean()),1e-8)

    def test_shape_errors_do_not_cancel_between_graphs(self):
        real=np.ones((1,75,2));real[:,28:35]=2.;real[:,35:75]=.5
        graphs=np.repeat(real[None],2,axis=0)
        graphs[0,:,28:35]+=.2;graphs[1,:,28:35]-=.2
        graphs[0,:,35:40]+=.1;graphs[1,:,35:40]-=.1
        result=audit.independent_shape(graphs,real,np.array([0,1]))
        self.assertAlmostEqual(result['peak_amplitude_error'],.2)
        self.assertAlmostEqual(result['peak_time_error_ms'],0.)
        self.assertGreater(result['postpeak_error'],0.)
        np.testing.assert_array_equal(result['real_peak_time_ms'],[35.,35.])

    def test_each_new_shape_guard_is_required(self):
        base=dict(mean_rates=[2.,3.,4.,5.],fano_distance=.5,fano_valid=True,kernel_score=-.2,
                  covariance_error=.2,cross_r_error=.1,dependency_valid=True,shape_valid=True,
                  peak_amplitude_error=.3,peak_time_error_ms=5.,postpeak_error=.4)
        rows=[base,dict(base,kernel_score=-.5,peak_amplitude_error=.31),
              dict(base,kernel_score=-.6,peak_time_error_ms=5.01),dict(base,kernel_score=-.7,postpeak_error=.41),
              dict(base,kernel_score=-.3,peak_amplitude_error=.2,peak_time_error_ms=0.,postpeak_error=.3)]
        result=audit.guards(rows,[2.,3.,4.,5.])
        self.assertEqual([row['eligible'] for row in result],[True,False,False,False,True])


if __name__=='__main__':unittest.main()
