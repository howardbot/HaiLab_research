"""Direction-metric test on simulated data of known structure (simulation_network/convergence_protocol_zh.md, section 7).

Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analysis/direction_test.py
Stage 1 calibrates the strength-test structures (one direction, weight 2 or 4, delay 5 ms).
Stage 2 simulates every structure with 8 seeds over the full 8-session design of each pair; each
simulation is saved on its own, so an interrupted run resumes. Stage 3 applies the decision rules.
Real-data values are interpreted only for (pair, statistic) cells that pass the discriminability rule.
"""
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import numpy as np
from convergence_fit import as_session, calibrate, fi_tables
from convergence_loop import CAL_BLOCK, ONE
from convergence_metrics import real_session
from convergence_model import Params, build, simulate
from direction_metrics import directional_stats
from paired_area_followup import PAIRS, ROOT

BASE = ROOT / 'results' / 'convergence_loop'
OUT = BASE / 'direction'
FITTED = ('none', 'common_input', 'cip_to_v3a', 'v3a_to_cip', 'bidirectional')
STRENGTH = {f'{d}_w{w:g}': dict(w_ff=w if d == 'cip_to_v3a' else 0., w_fb=w if d == 'v3a_to_cip' else 0.)
            for d in ('cip_to_v3a', 'v3a_to_cip') for w in (2., 4.)}
SEEDS = range(8)
STATS = ('asym', 'gc_diff')


def pair_name(pi):
    return '/'.join(PAIRS[pi])


def load_state(pi):
    st = pickle.loads((BASE / 'R9' / 'state.pkl').read_bytes())[pair_name(pi)]
    fits = pickle.loads((BASE / 'structure' / 'real_fits.pkl').read_bytes())
    return st, fits


def calibrate_task(args):
    pi, label = args
    st, fits = load_state(pi)
    none = fits[(pair_name(pi), 'none')]
    p = replace(Params(**none['params']), sigma_cross=0., cross_delay=.005, **STRENGTH[label])
    net = build(st['design'], p, st['net_seed'])
    cur = calibrate(st['design'], p, net, ONE, CAL_BLOCK, fi_tables(p), none['currents'], iters=8, seed=410, tol=.03)
    return pi, label, dict(params=asdict(p), currents=cur)


def simulate_task(args):
    pi, label, fit, seed = args
    start = time.time()
    s = real_session(pi)
    st, _ = load_state(pi)
    d, p = st['design'], Params(**fit['params'])
    net = build(d, p, st['net_seed'])
    spikes, cond, block = [], [], []
    for half in (1, 0):
        m = s['block'] % 2 == half
        sp, _ = simulate(d, p, net, fit['currents'], s['cond'][m], s['block'][m], 7000 + 100 * pi + 2 * seed + half)
        spikes += list(sp)
        cond.append(s['cond'][m])
        block.append(s['block'][m])
    stats = directional_stats(as_session(spikes, d, np.concatenate(cond), np.concatenate(block)))
    return dict(stats, seconds=time.time() - start)


def dprime(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else 0.


def decide(values):
    """values[pi][label][stat] -> list over seeds. Returns the decision table."""
    table = {}
    for pi in range(4):
        v = values[pi]
        real = directional_stats(real_session(pi))
        row = {}
        for stat in STATS:
            sim = {label: dict(mean=float(np.mean(x[stat])), sd=float(np.std(x[stat], ddof=1))) for label, x in v.items()}
            d_dir = dprime(v['cip_to_v3a'][stat], v['v3a_to_cip'][stat])
            strength = {label: dprime(v[label][stat], v['none'][stat]) * (1 if label.startswith('cip') else -1)
                        for label in list(STRENGTH) + ['cip_to_v3a', 'v3a_to_cip']}
            cell = dict(sim=sim, dprime_direction=d_dir, separable=bool(d_dir >= 2), dprime_vs_none=strength)
            if cell['separable']:
                sym_mean = (sim['none']['mean'] + sim['common_input']['mean']) / 2
                sym_sd = np.sqrt((sim['none']['sd'] ** 2 + sim['common_input']['sd'] ** 2) / 2)
                z = (real[stat] - sym_mean) / sym_sd if sym_sd > 0 else 0.
                verdict = 'consistent with CIP->V3A' if z >= 2 else 'consistent with V3A->CIP' if z <= -2 else 'no direction detected'
                cell.update(real=real[stat], z_vs_symmetric=float(z), verdict=verdict)
            else:
                cell.update(real_not_interpreted=real[stat])
            row[stat] = cell
        table[pair_name(pi)] = row
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs_dir = OUT / 'jobs'
    jobs_dir.mkdir(exist_ok=True)
    cal_path = OUT / 'strength_fits.pkl'
    if cal_path.exists():
        strength = pickle.loads(cal_path.read_bytes())
    else:
        with ProcessPoolExecutor(16) as ex:
            rows = list(ex.map(calibrate_task, [(pi, label) for pi in range(4) for label in STRENGTH]))
        strength = {(pi, label): fit for pi, label, fit in rows}
        cal_path.write_bytes(pickle.dumps(strength))
    print('strength structures calibrated', time.strftime('%H:%M'), flush=True)
    fits = pickle.loads((BASE / 'structure' / 'real_fits.pkl').read_bytes())
    jobs = []
    for pi in range(4):
        for label in FITTED:
            jobs += [(pi, label, fits[(pair_name(pi), label)], sd) for sd in SEEDS]
        for label in STRENGTH:
            jobs += [(pi, label, strength[(pi, label)], sd) for sd in SEEDS]
    path = lambda job: jobs_dir / f'p{job[0]}_{job[1]}_s{job[3]}.json'
    todo = [j for j in jobs if not path(j).exists()]
    print(f'{len(jobs) - len(todo)} cached, {len(todo)} to simulate', flush=True)
    with ProcessPoolExecutor(16) as ex:
        futures = {ex.submit(simulate_task, j): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            path(futures[fut]).write_text(json.dumps(fut.result()) + '\n')
            if i % 16 == 0 or i == len(todo):
                print(f'{i}/{len(todo)} done {time.strftime("%H:%M")}', flush=True)
    values = {}
    for pi, label, _, sd in jobs:
        r = json.loads(path((pi, label, None, sd)).read_text())
        for stat in STATS:
            values.setdefault(pi, {}).setdefault(label, {}).setdefault(stat, []).append(r[stat])
    table = decide(values)
    (OUT / 'decision.json').write_text(json.dumps(table, indent=1) + '\n')
    for name, row in table.items():
        for stat, c in row.items():
            tail = f"real {c['real']:+.4f} z {c['z_vs_symmetric']:+.2f} -> {c['verdict']}" if c['separable'] else 'not separable; real not interpreted'
            print(f"{name} {stat}: d'(C->V vs V->C) {c['dprime_direction']:+.2f}; {tail}")
            print('   vs none:', ' '.join(f"{k}:{x:+.1f}" for k, x in c['dprime_vs_none'].items()))


if __name__ == '__main__':
    main()
