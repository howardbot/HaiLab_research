import unittest
import numpy as np
from convergence_fit import fi_table
from convergence_metrics import errors, summary
from convergence_model import Design, Params, build, record


def toy_design(n=4):
    area = np.r_[np.zeros(n, int), np.ones(n, int)]
    return Design(area=area, k=np.full(2 * n, 2), tuning=np.ones((2 * n, 96)), base_rate=np.full(2 * n, 5.),
                  stim_rate=np.full(2 * n, 10.), block_path=np.zeros((2, 9)))


def poisson_session(rng, n_trials=192, n_units=8, rate=20.):
    spikes = [[np.sort(rng.uniform(-.25, 1., rng.poisson(rate * 1.25))) for _ in range(n_units)] for _ in range(n_trials)]
    return dict(spikes=spikes, area=np.r_[np.zeros(n_units // 2, int), np.ones(n_units // 2, int)],
                cond=np.tile(np.arange(96), n_trials // 96), block=np.repeat(np.arange(1, n_trials // 96 + 1), 96))


class ConvergenceChecks(unittest.TestCase):
    def test_lockout_and_member_union(self):
        d, p = toy_design(1), Params(use_members=True, lockout=.001)
        net = build(d, p, seed=0)
        members = np.flatnonzero(net['unit'] == 0)
        tr = np.zeros(3, int)
        nn = np.array([members[0], members[1], members[0]])
        tt = np.array([.1, .1004, .1015], np.float32)       # 0.4 ms after the first: removed by lockout
        spikes, _ = record(d, p, net, 1, tr, nn, tt, np.random.default_rng(0))
        np.testing.assert_allclose(spikes[0][0], [.1, .1015], atol=1e-6)

    def test_identical_sessions_have_zero_error(self):
        s = summary(poisson_session(np.random.default_rng(1)))
        e = errors(s, s)
        self.assertTrue(all(v == 0 or np.isnan(v) for v in e.values()))

    def test_shared_events_create_sharp_peak(self):
        rng = np.random.default_rng(2)
        d, n_tr = toy_design(4), 192
        net = build(d, Params(), seed=0)
        empty = (np.array([], int), np.array([], int), np.array([], np.float32))
        base = []
        for rate in (0., 20.):
            sp, _ = record(d, Params(artifact_rate=rate, artifact_p=.5), net, n_tr, *empty, rng)
            session = dict(spikes=sp, area=d.area, cond=np.tile(np.arange(96), 2), block=np.repeat([1, 2], 96))
            base.append(summary(session)['pair']['sharp_peak'])
        self.assertEqual(base[0], 0.)
        self.assertGreater(base[1], 100.)

    def test_rate_curve_respects_rheobase(self):
        currents, rates = fi_table(0., currents=np.array([100., 140., 200., 400.]), reps=4)
        self.assertEqual(rates[0], 0.)
        self.assertEqual(rates[1], 0.)       # rheobase is g_L x 15 mV = 150 pA
        self.assertGreater(rates[3], rates[2])
        self.assertGreater(rates[2], 0.)


if __name__ == '__main__':
    unittest.main()
