import unittest
import numpy as np

import mechanistic_crossarea_timing as timing
import mechanistic_factorial_score as score


def measure(times,weight=1.):return timing.SpikeMeasure(np.asarray(times,float),np.full(len(times),weight))
def trial(cip,v3a=None):return (measure(cip),measure(cip if v3a is None else v3a))


class RawTrialKernelTests(unittest.TestCase):
    def test_joint_distance_matches_exact_brute(self):
        rng=np.random.default_rng(51);trials=[tuple(measure(np.sort(rng.uniform(0,.5,11)),.125) for _ in range(2)) for i in range(3)]
        pop=score._population(trials,[0]*3,[0,1,2],None,np.array(score.TAUS_S),[0])[0]
        actual=score._distances(pop,pop,True)
        for i in range(3):
            for j in range(3):
                expected=np.mean([timing.squared_distance(trials[i][a],trials[j][a]) for a in (0,1)],axis=0)
                np.testing.assert_allclose(actual[:,i,j],expected,rtol=1e-12,atol=1e-12)

    def test_raw_trial_kernel_is_not_kernel_of_mean_measure(self):
        # Distinct trials in one group form a mixture, not a new trial with
        # half a spike at each time before the nonlinear transformation.
        real=[trial([.1]),trial([.2]),trial([.15])]
        band=score.prepare_bandwidth([trial([.1]),trial([.2])],[0,0],[0,1],required_conditions=[0])
        ref=score.prepare_reference(real,[0]*3,[0,0,1],[.5,.5,1.],band,[0])
        sim=[trial([.1]),trial([.1])]
        actual=score.score(ref,sim,[0,0],[2,3])['summary_rows'][0]
        distance=lambda x,y:np.mean([timing.squared_distance(x[a],y[a],[.005])[0] for a in (0,1)])
        b=band['bandwidth_squared'][0]
        expected=.25*np.exp(-distance(real[0],sim[0])/(2*b))+.25*np.exp(-distance(real[1],sim[0])/(2*b))+.5*np.exp(-distance(real[2],sim[0])/(2*b))
        self.assertAlmostEqual(actual['rs'],expected,places=12)
        merged=tuple(timing.merge_measures([real[0][a],real[1][a]],[.5,.5]) for a in (0,1))
        wrong=.5*np.exp(-distance(merged,sim[0])/(2*b))+.5*np.exp(-distance(real[2],sim[0])/(2*b))
        self.assertGreater(abs(wrong-actual['rs']),1e-3)

    def test_duplicate_copy_and_within_cell_inverse_weights_invariant(self):
        real=[trial([.1]),trial([.2]),trial([.3])];c=[0]*3;g=[0,1,2]
        band=score.prepare_bandwidth(real,c,g,None,required_conditions=[0])
        duplicated=real+[real[0]]
        band2=score.prepare_bandwidth(duplicated,[0]*4,[0,1,2,0],[.5,1.,1.,.5],required_conditions=[0])
        np.testing.assert_allclose(band['bandwidth_squared'],band2['bandwidth_squared'])
        r1=score.prepare_reference(real,c,g,None,band,[0]);r2=score.prepare_reference(duplicated,[0]*4,[0,1,2,0],[.5,1.,1.,.5],band,[0])
        sim=[trial([.12]),trial([.25])]
        a=score.score(r1,sim,[0,0],[8,9]);b=score.score(r2,sim,[0,0],[8,9])
        for key in ('score','mmd'):self.assertAlmostEqual(a[key],b[key],places=12)

    def test_forecast_score_prefers_true_distribution_to_deterministic_collapse(self):
        # Exact population score: a fair two-outcome forecast beats a
        # deterministic mean-measure forecast, though mean raw d² prefers it.
        real=[trial([.1]),trial([.3])]
        band=score.prepare_bandwidth(real,[0,0],[0,1],required_conditions=[0]);b=band['bandwidth_squared'][0]
        mean=tuple(timing.merge_measures([r[a] for r in real],[.5,.5]) for a in (0,1))
        points=real+[mean];p=score._population(points,[0]*3,[0,1,2],None,np.array([.005]),[0])[0]
        d=score._distances(p,p,True)[0];k=np.exp(-d/(2*b));q=np.array([.5,.5,0.]);collapse=np.array([0.,0.,1.])
        forecast=lambda w:float(w@k@w-2*q@k@w)
        self.assertLess(forecast(q),forecast(collapse))
        self.assertLess(float(q@d@collapse),float(q@d@q))

    def test_score_matches_weighted_all_pairs_formula(self):
        real=[trial([.1]),trial([.2]),trial([.22])];sim=[trial([.11]),trial([.18]),trial([.27])]
        band=score.prepare_bandwidth(real,[0]*3,[0,1,2],taus_s=score.TAUS_S,required_conditions=[0])
        ref=score.prepare_reference(real,[0]*3,[0,1,2],None,band,[0]);report=score.score(ref,sim,[0]*3,[3,4,5])
        rp=ref['population'][0];sp=score._population(sim,[0]*3,[3,4,5],None,np.array(score.TAUS_S),[0])[0]
        rsk=score._kernel(score._distances(rp,sp),band);ssk=score._kernel(score._distances(sp,sp,True),band)
        for i,row in enumerate(report['summary_rows']):
            expected_rs=rsk[i].mean();expected_ss=(ssk[i].sum()-np.trace(ssk[i]))/6
            self.assertAlmostEqual(row['kernel_score'],expected_ss-2*expected_rs,places=12)
            self.assertAlmostEqual(row['mmd'],row['rr']+row['kernel_score'],places=12)

    def test_single_repeat_and_invalid_design_rejected(self):
        real=[trial([.1]),trial([.2])];band=score.prepare_bandwidth(real,[0,0],[0,1],required_conditions=[0]);ref=score.prepare_reference(real,[0,0],[0,1],None,band,[0])
        with self.assertRaises(ValueError):score.score(ref,[real[0]],[0],[7])
        with self.assertRaises(ValueError):score.prepare_bandwidth(real,[0,0],[0,0],required_conditions=[0])
        with self.assertRaises(ValueError):score.score(ref,real,[1,1],[7,8])
        with self.assertRaises(ValueError):score.prepare_bandwidth(real,[0,0],[0,1],required_conditions=[0,1])

    def test_zero_bandwidth_retains_explicit_undefined(self):
        real=[trial([]),trial([])];band=score.prepare_bandwidth(real,[0,0],[0,1],required_conditions=[0]);self.assertFalse(band['defined'][0])
        ref=score.prepare_reference(real,[0,0],[0,1],None,band,[0]);out=score.score(ref,real,[0,0],[3,4]);self.assertIsNone(out['score']);self.assertFalse(out['defined'])

    def test_reference_does_not_fit_validation_bandwidth_or_mutate_source(self):
        fit=[trial([.1]),trial([.2])];band=score.prepare_bandwidth(fit,[0,0],[0,1],required_conditions=[0]);original=band['bandwidth_squared'][0]
        ref=score.prepare_reference([trial([.01]),trial([.49])],[0,0],[8,9],None,band,[0]);self.assertEqual(ref['bandwidth']['bandwidth_squared'][0],original)
        band['bandwidth_squared'][0]=1000.;self.assertNotEqual(ref['bandwidth']['bandwidth_squared'],band['bandwidth_squared'])

    def test_hidden_events_excluded_by_explicit_readout(self):
        events=score.population_measures_from_events([.1,.2,.3],[0,0,0],[0,1,2],1,[0,1,0],[0,1],(1,1))
        np.testing.assert_array_equal(events[0][0].times_s,[.1]);np.testing.assert_array_equal(events[0][1].times_s,[.2])

    def test_equal_condition_summary_not_raw_row_weighted(self):
        real=[trial([.1]),trial([.2]),trial([.3]),trial([.35]),trial([.1])]
        rc=[0,0,1,1,0];rg=[0,1,0,1,0];rw=[.5,1.,1.,1.,.5]
        band=score.prepare_bandwidth(real,rc,rg,rw,required_conditions=[0,1])
        ref=score.prepare_reference(real,rc,rg,rw,band,[0,1]);sim=[trial([.12]),trial([.17]),trial([.22]),trial([.32])]
        report=score.score(ref,sim,[0,0,1,1],[2,3,2,3])
        self.assertAlmostEqual(report['score'],np.mean([row['kernel_score'] for row in report['condition_rows']]),places=12)
        self.assertEqual([row['real_raw_trials'] for row in report['condition_rows']],[3,2])

    def test_joint_kernel_distinguishes_association_with_equal_marginals(self):
        points=[trial([.1],[.1]),trial([.3],[.3]),trial([.1],[.3]),trial([.3],[.1])]
        pop=score._population(points,[0]*4,[0,1,2,3],None,np.array([.005]),[0])[0]
        d=score._distances(pop,pop,True)[0];k=np.exp(-d/2.)
        true=np.array([.5,.5,0.,0.]);opposite=np.array([0.,0.,.5,.5])
        self.assertLess(float(true@k@true-2*true@k@true),float(opposite@k@opposite-2*true@k@opposite))


if __name__=='__main__':unittest.main()
