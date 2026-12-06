import unittest
import numpy as np
import mechanistic_crossarea_timing as timing


def measure(times,weight=1.):
    return timing.SpikeMeasure(np.asarray(times,float),np.full(len(times),weight))


def row(times):return (measure(times),measure(np.asarray(times)+.01))


class TimingTests(unittest.TestCase):
    def test_single_spike_and_shift_analytic(self):
        tau=np.array([.002,.005,.010,.020]);empty=measure([]);x=measure([.1]);y=measure([.103])
        np.testing.assert_allclose(timing.squared_distance(x,empty,tau),1.)
        np.testing.assert_allclose(timing.squared_distance(x,y,tau),2*(1-np.exp(-.003/tau)))
        np.testing.assert_array_equal(timing.squared_distance(x,x,tau),np.zeros(4))

    def test_exact_kernel_brute_and_overflow_fallback(self):
        rng=np.random.default_rng(51)
        for span in (.5,20.):
            x=timing.SpikeMeasure(np.sort(rng.uniform(0,span,21)),rng.uniform(.01,.3,21))
            y=timing.SpikeMeasure(np.sort(rng.uniform(0,span,31)),rng.uniform(.01,.3,31))
            expected=[float(x.weights@np.exp(-abs(x.times_s[:,None]-y.times_s[None,:])/tau)@y.weights) for tau in timing.TAUS_S]
            np.testing.assert_allclose(timing.measure_inner(x,y),expected,rtol=1e-13,atol=1e-13)

    def test_full_tail_and_window_boundaries(self):
        x=timing.population_measures_from_events([0.,.49999,.5,-.00001],[0]*4,[0,1,1,0],1,[0,1])
        self.assertEqual([m.mass for m in x[0]],[1.,1.])
        # A spike near the score endpoint has its entire exponential tail.
        np.testing.assert_allclose(timing.squared_distance(x[0][1],measure([])),1.)

    def test_hidden_cells_and_permuted_observed_identity(self):
        t=np.array([.1,.2,.3,.31,.32]);u=np.arange(5);areas=np.array([0,1,0,2,4])
        x=timing.population_measures_from_events(t,np.zeros(5,int),u,1,areas,[0,1],(1,1))
        np.testing.assert_array_equal(x[0][0].times_s,[.1]);np.testing.assert_array_equal(x[0][1].times_s,[.2])
        perm=np.array([1,0,4,2,3]);inverse=np.argsort(perm)
        y=timing.population_measures_from_events(t,np.zeros(5,int),inverse[u],1,areas[perm],inverse[[0,1]],(1,1))
        for a in (0,1):np.testing.assert_array_equal(timing.squared_distance(x[0][a],y[0][a]),0.)
        with self.assertRaises(ValueError):timing.population_measures_from_events(t,np.zeros(5,int),u,1,areas,[0,1,3],(1,1))

    def test_duplicate_cells_do_not_create_repeats(self):
        x=[row([.1]),row([.1]),row([.2])]
        cells,meta=timing.collapse_cells(x,[0,0,0],[0,0,1],[.5,.5,1.])
        self.assertEqual(len(cells),2);self.assertEqual(meta[0]['raw_rows'],2)
        np.testing.assert_allclose(timing.squared_distance(cells[0][0],x[0][0]),0.,atol=1e-15)
        result=timing.evaluate_condition_matched(x,[x[0],x[2]],[0]*3,[0,0,1],[0,0],[7,8],[.5,.5,1.])
        self.assertEqual(result['condition_rows'][0]['real_repeat_cells'],2)
        self.assertEqual(result['condition_rows'][0]['real_sim_pairs'],4)

    def test_signed_unbiased_discrepancy_is_not_clipped(self):
        x=[row([.1]),row([.2])]
        result=timing.evaluate_condition_matched(x,x,[0,0],[0,1],[0,0],[4,5],taus_s=[.005])
        self.assertLess(result['summary_rows'][0]['signed_mean_discrepancy'],0.)
        self.assertAlmostEqual(result['summary_rows'][0]['real_sim_d2'],.5*result['summary_rows'][0]['real_repeat_d2'])

    def test_shape_and_count_are_separate_diagnostics(self):
        x=measure([.1,.2]);y=timing.SpikeMeasure(x.times_s,x.weights*2)
        np.testing.assert_allclose(timing.squared_distance(x,y,normalize_mass=True),0.,atol=1e-15)
        self.assertTrue(np.all(timing.squared_distance(x,y)>0))
        self.assertEqual((x.mass-y.mass)**2,4.)

    def test_empty_shape_pairs_report_coverage(self):
        x=[(measure([]),measure([.1])),(measure([]),measure([.2]))]
        result=timing.evaluate_condition_matched(x,x,[0,0],[0,1],[0,0],[2,3],taus_s=[.005])
        cip=result['summary_rows'][0]
        self.assertEqual(cip['shape_complete_conditions'],0);self.assertIsNone(cip['real_sim_shape_d2']);self.assertEqual(cip['real_sim_d2'],0.)

    def test_all_conditions_required_no_nearest_pairing(self):
        x=[row([.1]),row([.2])]
        with self.assertRaises(ValueError):timing.evaluate_condition_matched(x,x,[0,0],[0,1],[1,1],[2,3])
        with self.assertRaises(ValueError):timing.evaluate_condition_matched(x,x,[0,0],[0,1],[0,0],[2,3],required_conditions=[0,1])
        with self.assertRaises(ValueError):timing.evaluate_condition_matched(x[:1],x,[0],[0],[0,0],[2,3])

    def test_fast_primary_equals_full_all_pairs(self):
        rng=np.random.default_rng(31);real=[];sim=[];condition=[];groups=[]
        for c in (0,1):
            for g in range(3):
                real.append(tuple(measure(np.sort(rng.uniform(0,.5,9)),.25) for _ in range(2)))
                sim.append(tuple(measure(np.sort(rng.uniform(0,.5,7)),.25) for _ in range(2)))
                condition.append(c);groups.append(g)
        # A duplicated row has half mass in the same group/condition cell.
        real.append(real[0]);rc=condition+[0];rg=groups+[0];rw=np.ones(7);rw[0]=rw[-1]=.5
        ref=timing.prepare_reference(real,rc,rg,rw,taus_s=[.005],required_conditions=[0,1])
        fast=timing.score_mean_embedding(ref,sim,condition,groups)
        full=timing.evaluate_condition_matched(real,sim,rc,rg,condition,groups,rw,taus_s=[.005])
        for area in ('CIP','V3A','joint_direct_sum'):
            a=next(r for r in fast['summary_rows'] if r['area']==area);b=next(r for r in full['summary_rows'] if r['area']==area)
            for key in ('real_sim_d2','real_repeat_d2','sim_repeat_d2','signed_mean_discrepancy','signed_count_mean_discrepancy'):
                self.assertAlmostEqual(a[key],b[key],places=12)
        self.assertAlmostEqual(fast['score'],next(r['signed_mean_discrepancy'] for r in full['summary_rows'] if r['area']=='joint_direct_sum'),places=12)

    def test_reference_cannot_hide_missing_or_extra_conditions(self):
        with self.assertRaises(ValueError):timing.prepare_reference([row([.1]),row([.2])],[0,0],[0,1],required_conditions=[0,1])


if __name__=='__main__':unittest.main()
