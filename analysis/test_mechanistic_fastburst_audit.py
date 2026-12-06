"""Independent raw-ISI accounting fixtures, with no model generation."""
from types import SimpleNamespace
import unittest

import numpy as np

import audit_mechanistic_fastburst as audit
import mechanistic_fastburst_metrics as production


class FastBurstAuditTests(unittest.TestCase):
    def test_integer_boundaries_denominators_and_production_parity(self):
        p=SimpleNamespace(start_s=-.5,dt_s=.0002)
        times=np.array([-.25,-.248,-.240,-.001,0.,.002,.012,.1498,.15,.155,.175,.4998,.5])
        t=np.tile(times,16);trial=np.repeat(np.arange(4),4*len(times));unit=np.tile(np.repeat(np.arange(4),len(times)),4)
        result=dict(n_trials=4,spike_step=np.rint((t-p.start_s)/p.dt_s).astype(int),spike_trial=trial,spike_unit=unit)
        network=dict(n_observed=4,area=np.array([0,0,1,1]),observed_area=np.array([0,0,1,1]),readout_indices=np.arange(4),inhibitory=np.array([False,True,False,True]))
        condition=np.array([0,0,1,1]);groups=np.array([0,1,0,1]);weights=np.ones(4)
        independent=audit.independent_report(result,network,condition,groups,weights,p)
        actual=production.generated(result,network,condition,groups,weights,p)
        for key,value in independent.items():np.testing.assert_allclose(actual[key],value,atol=1e-12,rtol=1e-12,equal_nan=True,err_msg=key)
        # PRE has4spikes/unit but3intervals; EARLY ends before150ms.
        np.testing.assert_array_equal(independent['spike_count'][0],[8.,8.])
        np.testing.assert_array_equal(independent['interval_count'][0],[6.,6.])
        np.testing.assert_array_equal(independent['spike_count'][1],[8.,8.])
        np.testing.assert_array_equal(independent['spike_count'][2],[8.,8.])
        self.assertAlmostEqual(independent['isi_probability'][0,0,1],0.)
        self.assertAlmostEqual(independent['isi_probability'][0,0,3],2/3)

    def test_empty_intervals_stay_undefined_and_weights_not_mutated(self):
        weights=np.array([2.,3.]);before=weights.copy()
        answer=audit.fractions(np.zeros((2,2,4,6)),np.zeros((2,2,4)),np.array([0,1]),weights)
        self.assertTrue(np.isnan(answer['fractions']).all())
        np.testing.assert_array_equal(weights,before)


if __name__=='__main__':unittest.main()
