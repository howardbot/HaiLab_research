"""Post-hoc robustness check of the direction test (not part of the pre-specified rules).

The pre-specified z-scores use the seed-to-seed spread of the model as the sampling noise of the
real data. Here the real data's own sampling noise is estimated by leave-one-session-out jackknife,
and the same jackknife is applied to one simulated dataset of each symmetric structure to check that
the jackknife reproduces the model's seed spread.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analysis/direction_robustness.py
"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from convergence_fit import as_session
from convergence_metrics import real_session, subset
from convergence_model import Params, build, simulate
from direction_metrics import directional_stats
from direction_test import OUT, STATS, load_state, pair_name


def jackknife(session):
    full = directional_stats(session)
    blocks = np.unique(session['block'])
    loo = [directional_stats(subset(session, session['block'] != b)) for b in blocks]
    n = len(blocks)
    return {s: dict(value=full[s], se=float(np.sqrt((n - 1) / n * np.sum((np.array([x[s] for x in loo]) - np.mean([x[s] for x in loo])) ** 2))),
                    loo=[x[s] for x in loo]) for s in STATS}


def simulated(pi, label, seed=0):
    s = real_session(pi)
    st, fits = load_state(pi)
    fit = fits[(pair_name(pi), label)]
    d, p = st['design'], Params(**fit['params'])
    net = build(d, p, st['net_seed'])
    spikes, cond, block = [], [], []
    for half in (1, 0):
        m = s['block'] % 2 == half
        sp, _ = simulate(d, p, net, fit['currents'], s['cond'][m], s['block'][m], 7000 + 100 * pi + 2 * seed + half)
        spikes += list(sp)
        cond.append(s['cond'][m])
        block.append(s['block'][m])
    return as_session(spikes, d, np.concatenate(cond), np.concatenate(block))


def task(pi):
    out = dict(real=jackknife(real_session(pi)))
    for label in ('none', 'common_input'):
        out[label] = jackknife(simulated(pi, label))
    return pair_name(pi), out


def main():
    decision = json.loads((OUT / 'decision.json').read_text())
    with ProcessPoolExecutor(4) as ex:
        rows = dict(ex.map(task, range(4)))
    report = {}
    for name, r in rows.items():
        report[name] = {}
        for s in STATS:
            sim = decision[name][s]['sim']
            sym_mean = (sim['none']['mean'] + sim['common_input']['mean']) / 2
            seed_sd = np.sqrt((sim['none']['sd'] ** 2 + sim['common_input']['sd'] ** 2) / 2)
            model_jk = np.sqrt((r['none'][s]['se'] ** 2 + r['common_input'][s]['se'] ** 2) / 2)
            real = r['real'][s]
            report[name][s] = dict(real=real['value'], real_jackknife_se=real['se'], model_seed_sd=float(seed_sd),
                                   model_jackknife_se=float(model_jk), z_seed=float((real['value'] - sym_mean) / seed_sd),
                                   z_real_se=float((real['value'] - sym_mean) / real['se']),
                                   loo_same_sign=int(np.sum(np.sign(np.array(real['loo']) - sym_mean) == np.sign(real['value'] - sym_mean))))
            c = report[name][s]
            print(f"{name} {s}: real {c['real']:+.2e}; real jackknife SE {c['real_jackknife_se']:.2e}; model seed SD {c['model_seed_sd']:.2e}; "
                  f"model jackknife SE {c['model_jackknife_se']:.2e}; z(seed) {c['z_seed']:+.2f}; z(real SE) {c['z_real_se']:+.2f}; "
                  f"leave-one-out same side {c['loo_same_sign']}/8")
    (OUT / 'robustness.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
