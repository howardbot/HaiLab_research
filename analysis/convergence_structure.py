"""Compare fast cross-area structures on the converged model, with a recovery (identifiability) test.

Run: OPENBLAS_NUM_THREADS=1 python analysis/convergence_structure.py --base R9
Every structure keeps the base model's unit-level calibration and shared slow state (session
offsets, correlated trial fluctuations); only the fast cross-area mechanism changes:
none, common fast input, direct CIP->V3A, direct V3A->CIP, or both directions. Each is refit on
the training half (with rate re-calibration) and scored on the held-out half.
Recovery: synthetic data are generated from each fitted structure; every structure is refit to
the synthetic training half and scored on the synthetic held-out half. A structure comparison
on real data is interpretable only for structures the recovery test can tell apart.
"""
import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import numpy as np
from convergence_fit import as_session, calibrate, evaluate, fi_tables
from convergence_loop import CAL_BLOCK, ONE, coordinate_search
from convergence_metrics import errors, real_session, subset, summary
from convergence_model import Params, build, simulate
from paired_area_followup import ROOT

OUT = ROOT / 'results' / 'convergence_loop' / 'structure'
CROSS_KEYS = [('ccg_peak', 'both'), ('ccg', 'both'), ('cross_corr', 'both')]
GUARD_KEYS = [('within_corr', 0), ('within_corr', 1), ('pop_fano', 0), ('pop_fano', 1), ('fano', 0), ('fano', 1)]
W = (.25, .5, 1., 2., 4.)
DELAY = (.002, .005, .01)
STRUCTURES = {
    'none': (dict(sigma_cross=0., w_ff=0., w_fb=0.), {}),
    'common_input': (dict(w_ff=0., w_fb=0.), dict(sigma_cross=(0., 5., 10., 20., 30.), tau_shared=(.005, .01, .02))),
    'cip_to_v3a': (dict(sigma_cross=0., w_fb=0.), dict(w_ff=W, cross_delay=DELAY)),
    'v3a_to_cip': (dict(sigma_cross=0., w_ff=0.), dict(w_fb=W, cross_delay=DELAY)),
    'bidirectional': (dict(sigma_cross=0.), dict(w_ff=W, w_fb=W, cross_delay=DELAY)),
}


def fit_structure(design, base_p, currents, train, train_summary, ceiling, name, seed):
    fixed, grid = STRUCTURES[name]
    p = replace(base_p, **fixed)
    if name in ('cip_to_v3a', 'bidirectional') and p.w_ff == 0:
        p = replace(p, w_ff=1.)
    if name in ('v3a_to_cip', 'bidirectional') and p.w_fb == 0:
        p = replace(p, w_fb=1.)
    net = build(design, p, seed)
    currents = calibrate(design, p, net, ONE, CAL_BLOCK, fi_tables(p), currents, iters=3, seed=400)
    if grid:
        fit = coordinate_search(grid, CROSS_KEYS + GUARD_KEYS, recalibrate=True, cal_iters=1)
        p, currents = fit(design, p, net, currents, train, train_summary, ceiling, None)
        net = build(design, p, seed)
        currents = calibrate(design, p, net, ONE, CAL_BLOCK, fi_tables(p), currents, iters=8, seed=410, tol=.03)
    return p, net, currents


def score(design, p, net, currents, test, test_summary, ceiling):
    ev = evaluate(design, p, net, currents, test, test_summary, ceiling)
    cross = {k: ev[f'{k[0]}|{k[1]}'] for k in CROSS_KEYS}
    return dict(cross_ratio_sum=float(sum(min(v['ratio'], 50) for v in cross.values())),
                cross_passed=int(sum(v['passed'] for v in cross.values())),
                all_passed=int(sum(v['passed'] for v in ev.values())), detail=ev)


def real_task(args):
    base, pi, name = args
    s = real_session(pi)
    train, test = subset(s, s['block'] % 2 == 1), subset(s, s['block'] % 2 == 0)
    st = pickle.loads((ROOT / 'results' / 'convergence_loop' / base / 'state.pkl').read_bytes())[s['name']]
    ceiling = json.loads((ROOT / 'results' / 'convergence_loop' / 'ceiling.json').read_text())[s['name']]
    p, net, cur = fit_structure(st['design'], Params(**st['params']), st['currents'], train, summary(train), ceiling, name, st['net_seed'])
    res = score(st['design'], p, net, cur, test, summary(test), ceiling)
    return s['name'], name, res, dict(params=asdict(p), currents=cur)


def recovery_task(args):
    base, pi, truth, candidate = args
    start = time.time()
    s = real_session(pi)
    train, test = subset(s, s['block'] % 2 == 1), subset(s, s['block'] % 2 == 0)
    fitted = pickle.loads((OUT / 'real_fits.pkl').read_bytes())[(s['name'], truth)]
    st = pickle.loads((ROOT / 'results' / 'convergence_loop' / base / 'state.pkl').read_bytes())[s['name']]
    d = st['design']
    tp = Params(**fitted['params'])
    tnet = build(d, tp, st['net_seed'])
    syn = {}
    for half, sess, sd in (('train', train, 5001), ('test', test, 5002)):
        sp, _ = simulate(d, tp, tnet, fitted['currents'], sess['cond'], sess['block'], sd + 10 * pi)
        syn[half] = as_session(sp, d, sess['cond'], sess['block'])
    ceiling = json.loads((ROOT / 'results' / 'convergence_loop' / 'ceiling.json').read_text())[s['name']]
    p, net, cur = fit_structure(d, Params(**st['params']), st['currents'], syn['train'], summary(syn['train']), ceiling, candidate, st['net_seed'])
    res = score(d, p, net, cur, syn['test'], summary(syn['test']), ceiling)
    return s['name'], truth, candidate, res['cross_ratio_sum'], time.time() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--skip-recovery', action='store_true')
    ap.add_argument('--recovery-only', action='store_true', help='reuse real_fits.pkl from an earlier run')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.recovery_only:
        jobs = [(args.base, pi, name) for pi in range(4) for name in STRUCTURES]
        with ProcessPoolExecutor(16) as ex:
            rows = list(ex.map(real_task, jobs))
        (OUT / 'real_fits.pkl').write_bytes(pickle.dumps({(n, k): fit for n, k, _, fit in rows}))
        table = {}
        for n, k, res, fit in rows:
            table.setdefault(n, {})[k] = dict({x: y for x, y in res.items() if x != 'detail'},
                                              params={q: fit['params'][q] for q in ('sigma_cross', 'tau_shared', 'w_ff', 'w_fb', 'cross_delay')})
        (OUT / 'real_comparison.json').write_text(json.dumps(table, indent=1) + '\n')
        for n, v in table.items():
            print(n, ' '.join(f"{k}:{r['cross_ratio_sum']:.2f}({r['cross_passed']}/3,{r['all_passed']}/16)" for k, r in v.items()), flush=True)
    if args.skip_recovery:
        return
    # One file per recovery fit, so progress is visible and an interrupted run resumes where it stopped.
    jobs_dir = OUT / 'recovery_jobs'
    jobs_dir.mkdir(exist_ok=True)
    path = lambda job: jobs_dir / f'p{job[1]}_{job[2]}_{job[3]}.json'
    cost = dict(bidirectional=0, cip_to_v3a=1, v3a_to_cip=1, common_input=2, none=3)
    jobs = [(args.base, pi, t, c) for pi in range(4) for t in STRUCTURES for c in STRUCTURES]
    todo = sorted((j for j in jobs if not path(j).exists()), key=lambda j: cost[j[3]])
    print(f'recovery: {len(jobs) - len(todo)} cached, {len(todo)} to run', flush=True)
    with ProcessPoolExecutor(16) as ex:
        futures = {ex.submit(recovery_task, j): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            n, t, c, val, sec = fut.result()
            path(futures[fut]).write_text(json.dumps(dict(pair=n, truth=t, candidate=c, cross_ratio_sum=val, seconds=sec)) + '\n')
            print(f'{i}/{len(todo)} {n} truth={t} candidate={c} {val:.2f} ({sec / 60:.0f} min)', flush=True)
    conf = {}
    for j in jobs:
        r = json.loads(path(j).read_text())
        conf.setdefault(r['pair'], {}).setdefault(r['truth'], {})[r['candidate']] = r['cross_ratio_sum']
    (OUT / 'recovery.json').write_text(json.dumps(conf, indent=1) + '\n')
    names = list(STRUCTURES)
    for n, v in conf.items():
        print(n)
        for t in names:
            best = min(v[t], key=v[t].get)
            print(f'  truth {t:13s} best {best:13s}', ' '.join(f'{v[t][c]:6.2f}' for c in names))


if __name__ == '__main__':
    main()
