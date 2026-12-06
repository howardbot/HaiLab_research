"""Run one round of the convergence loop on all four pairs.

Run: OPENBLAS_NUM_THREADS=1 python analysis/convergence_loop.py --round R1
Each round starts from its parent round's fitted parameters, applies one change,
refits only on the training half, recalibrates rates, then scores the held-out half.
"""
import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import numpy as np
from convergence_fit import (area_psth, as_session, calibrate, calibrate_units, evaluate, fi_table, fi_tables, fit_drive_basis,
                             fit_kernel, make_design)
from convergence_metrics import errors, real_session, subset, summary
from convergence_model import Params, build, simulate
from paired_area_followup import ROOT

OUT = ROOT / 'results' / 'convergence_loop'
# Calibration trials span all four training sessions, so session offsets average out.
ONE = np.tile(np.arange(96), 2)
CAL_BLOCK = np.resize([1, 3, 5, 7], 192)


EVENT_UNITS = 3.     # real near-synchronous groups mostly span 2-4 units (CIP_3/V3A_1 training half)


def fit_artifacts(design, p, net, currents, train, train_summary, ceiling, table, seeds=(700, 701, 702)):
    """Shared electrical events: each reaches ~3 units; rate set so the training-half sharp peak matches.

    The sharp peak is linear in event rate; both probe points are averaged over three seeds
    because the events are rare.
    """
    p = replace(p, artifact_p=float(min(.25, EVENT_UNITS / len(design.area))))
    target = train_summary['pair']['sharp_peak']
    probe = 10.
    vals = []
    for rate in (0., probe):
        q = replace(p, artifact_rate=rate)
        runs = []
        for sd in seeds:
            sp, _ = simulate(design, q, net, currents, train['cond'], train['block'], sd)
            runs.append(summary(as_session(sp, design, train['cond'], train['block']))['pair']['sharp_peak'])
        vals.append(np.mean(runs))
    slope = (vals[1] - vals[0]) / probe
    rate = float(np.clip((target - vals[0]) / slope, 0, 200)) if slope > 0 else 0.
    return replace(p, artifact_rate=rate), currents


def finalize(design, p, net, currents, train, train_summary):
    """Refit the recording layer's shared-event rate to the training half, then re-calibrate rates."""
    if p.use_members:
        p, currents = fit_artifacts(design, p, net, currents, train, train_summary, None, None)
        currents = calibrate(design, p, net, ONE, CAL_BLOCK, fi_tables(p), currents, iters=8, seed=310, tol=.03)
    return p, currents


def fit_units(design, p, net, currents, train, train_summary, ceiling, table):
    """R8: per-unit trial-gain sd and member synchrony, calibrated on the training half."""
    return p, calibrate_units(design, p, net, currents, train, train_summary)


def fit_unit_timescale(design, p, net, currents, train, train_summary, ceiling, table, grid=(.005, .01, .02, .04)):
    """R10: time constant of the unit-shared noise, each candidate with its own per-unit calibration."""
    keys = [('isi', 0), ('isi', 1), ('fano', 0), ('fano', 1), ('within_corr', 0), ('within_corr', 1)]
    best = (train_loss(design, p, net, currents, train, train_summary, ceiling, keys), p, currents)
    for tau in grid:
        q = replace(p, tau_unit=tau)
        cur = calibrate_units(design, q, net, currents, train, train_summary, iters=5)
        loss = train_loss(design, q, net, cur, train, train_summary, ceiling, keys)
        if loss < best[0] - 1e-6:
            best = (loss, q, cur)
    return best[1], best[2]


def train_loss(design, p, net, currents, train, train_summary, ceiling, keys, seed=900):
    sp, _ = simulate(design, p, net, currents, train['cond'], train['block'], seed)
    e = errors(summary(as_session(sp, design, train['cond'], train['block'])), train_summary)
    return float(sum((e[k] / ceiling[f'{k[0]}|{k[1]}']) ** 2 for k in keys if np.isfinite(e[k])))


def coordinate_search(grid, keys, recalibrate=False, cal_iters=2):
    """Factory: coordinate search over per-area or scalar Params fields on the training loss."""
    def fit(design, p, net, currents, train, train_summary, ceiling, table):
        best = train_loss(design, p, net, currents, train, train_summary, ceiling, keys)
        for _ in range(2):
            for name, values in grid.items():
                slots = (0, 1) if isinstance(getattr(p, name), tuple) else (None,)
                for a in slots:
                    for value in values:
                        if a is None:
                            q = replace(p, **{name: value})
                        else:
                            v = list(getattr(p, name)); v[a] = value; q = replace(p, **{name: tuple(v)})
                        if q == p:
                            continue
                        cur = calibrate(design, q, net, ONE, CAL_BLOCK, fi_tables(q), currents, iters=cal_iters) if recalibrate else currents
                        loss = train_loss(design, q, net, cur, train, train_summary, ceiling, keys)
                        if loss < best - 1e-6:
                            best, p, currents = loss, q, cur
        return p, currents
    return fit


ROUNDS = dict(
    R0=dict(parent=None, change=lambda p: p, fits=['kernel']),
    R1=dict(parent='R0', change=lambda p: replace(p, use_members=True, lockout=.001), fits=[fit_artifacts]),
    # Shared variability (Goris et al. 2014; Lin et al. 2015; Cowley et al. 2020; plan B offset).
    R2=dict(parent='R1', change=lambda p: p, fits=[coordinate_search(
        dict(block_scale=(0., 1., 2., 4., 8.), trial_gain=(0., .15, .3, .5, .7),
             trial_add=(0., 5., 10., 20., 35.), trial_rho=(0., .3, .6, .9)),
        keys=[('fano', 0), ('fano', 1), ('pop_fano', 0), ('pop_fano', 1), ('within_corr', 0),
              ('within_corr', 1), ('cross_corr', 'both')], recalibrate=True, cal_iters=1)]),
    # Noise regime: fluctuation-driven, irregular firing (Brunel 2000; Softky & Koch 1993) and
    # slower input fluctuations that cluster spikes.
    R3=dict(parent='R1', change=lambda p: p, fits=[coordinate_search(
        dict(sigma_private=(60., 100., 150., 220., 300.), tau_private=(.002, .005, .01, .02, .05)),
        keys=[('isi', 0), ('isi', 1), ('fano', 0), ('fano', 1)], recalibrate=True)]),
    # Flexible stimulus drive: smooth basis per area, as in point-process stimulus filters
    # (Truccolo et al. 2005; Pillow et al. 2008), fitted to the training population PSTH.
    R4=dict(parent='R3', change=lambda p: p, fits=[fit_drive_basis]),
    # Shared variability v2: per-unit and area-wide trial fluctuations plus session offsets
    # (Goris et al. 2014; Lin et al. 2015; Cowley et al. 2020; plan B offset). R2's area-only
    # fluctuations over-correlated units and were not adopted.
    R5=dict(parent='R4', change=lambda p: p, fits=[coordinate_search(
        dict(trial_gain_unit=(0., .15, .3, .5, .7), trial_add_unit=(0., 10., 20., 35., 50.),
             block_scale=(0., 1., 2., 4., 8.), trial_gain=(0., .1, .2, .35, .5), trial_rho=(0., .3, .6, .9)),
        keys=[('fano', 0), ('fano', 1), ('pop_fano', 0), ('pop_fano', 1), ('within_corr', 0),
              ('within_corr', 1), ('cross_corr', 'both')], recalibrate=True, cal_iters=1)]),
    # Member synchrony: neurons merged into one recorded unit sit near each other on a tetrode
    # and share fast input (correlation falls with distance; Smith & Kohn 2008), which clusters
    # their spikes and fills the 1-8 ms gaps that independent members leave too sparse.
    # Refit jointly with the per-unit trial fluctuations: synchronized members raise a unit's
    # count variability, which R5 fitted assuming independent members (first R6 run rejected).
    R6=dict(parent='R5', change=lambda p: p, fits=[coordinate_search(
        dict(member_shared=(0., .2, .4, .6, .8), trial_gain_unit=(0., .15, .3, .5, .7),
             trial_add_unit=(0., 10., 20., 35., 50.)),
        keys=[('isi', 0), ('isi', 1), ('fano', 0), ('fano', 1), ('pop_fano', 0), ('pop_fano', 1),
              ('within_corr', 0), ('within_corr', 1)],
        recalibrate=True, cal_iters=1)]),
    # Fast shared input within each area and common to both (shared-input account of
    # near-zero-lag correlation; Ostojic, Brunel & Hakim 2009; Trong & Rieke 2008).
    R7=dict(parent='R5', change=lambda p: p, fits=[coordinate_search(
        dict(sigma_area=(0., 20., 40., 70., 100.), sigma_cross=(0., 10., 20., 40., 70.),
             tau_shared=(.005, .01, .02, .05)),
        keys=[('ccg_peak', 'both'), ('ccg', 'both'), ('cross_corr', 'both'), ('within_corr', 0),
              ('within_corr', 1), ('fano', 0), ('fano', 1)], recalibrate=True, cal_iters=1)]),
    # Per-unit calibration of unit-level statistics (Fano factor, short-gap share): unit
    # heterogeneity in cell type, recording quality and how many neurons are merged.
    R8=dict(parent='R7', change=lambda p: p, fits=[fit_units]),
    # Cross-area coupling at slow and fast time scales together: correlated trial fluctuations,
    # session offsets (the shared slow offset of plan B) and common fast input. R5 under-weighted
    # the total cross-area correlation because its ceilings are wide in pairs 1 and 3.
    R9=dict(parent='R8', change=lambda p: p, fits=[coordinate_search(
        dict(trial_rho=(0., .3, .6, .9), block_scale=(0., 1., 2., 4., 8., 12.), trial_add=(0., 5., 10., 20.),
             sigma_cross=(0., 5., 10., 20., 30.), tau_shared=(.005, .01, .02)),
        keys=[('cross_corr', 'both'), ('ccg_peak', 'both'), ('ccg', 'both'), ('pop_fano', 0), ('pop_fano', 1),
              ('within_corr', 0), ('within_corr', 1), ('fano', 0), ('fano', 1)], recalibrate=True, cal_iters=1)]),
    # Slower unit-shared noise: spreads members' clustered spikes over several ms and makes
    # single-neuron units bursty (doubly stochastic firing); per-unit calibration is redone.
    R10=dict(parent='R9', change=lambda p: p, fits=[fit_unit_timescale]),
    # Post-spike recovery: reset voltage per area (weaker after-hyperpolarization allows short
    # gaps), then per-unit calibration redone because the two interact. Parent R9 (R10 rejected).
    R11=dict(parent='R9', change=lambda p: p, fits=[coordinate_search(
        dict(v_reset=(-65., -61., -58., -55.)),
        keys=[('isi', 0), ('isi', 1), ('fano', 0), ('fano', 1), ('within_corr', 0), ('within_corr', 1)],
        recalibrate=True, cal_iters=2), fit_units]),
)


def run_pair(args):
    round_name, pi = args
    t = time.time()
    spec = ROUNDS[round_name]
    s = real_session(pi)
    train, test = subset(s, s['block'] % 2 == 1), subset(s, s['block'] % 2 == 0)
    train_summary, ceiling = summary(train), json.loads((OUT / 'ceiling.json').read_text())[s['name']]
    design = make_design(train)
    inherited = {}
    if spec['parent']:
        with (OUT / spec['parent'] / 'state.pkl').open('rb') as f:
            parent = pickle.load(f)[s['name']]
        p = Params(**parent['params'])
        # per-unit values from R8's calibration travel with the model (same network, same neurons)
        inherited = {k: parent['currents'][k] for k in ('gain_unit', 'sync') if k in parent['currents']}
    else:
        p = Params()
    p = spec['change'](p)
    net = build(design, p, seed=1000 + pi)
    table = fi_tables(p)
    currents = calibrate(design, p, net, ONE, CAL_BLOCK, table)
    if inherited:
        currents = calibrate(design, p, net, ONE, CAL_BLOCK, table, dict(currents, **inherited), iters=3)
    info = {}
    for fit in spec['fits']:
        if fit == 'kernel':
            p, currents, info['kernel_train_psth_rmse'] = fit_kernel(design, p, net, currents, area_psth(train), table, ONE, CAL_BLOCK)
        else:
            p, currents = fit(design, p, net, currents, train, train_summary, ceiling, table)
        table = fi_tables(p)
        currents = calibrate(design, p, net, ONE, CAL_BLOCK, table, currents, iters=8, seed=300, tol=.03)
    p, currents = finalize(design, p, net, currents, train, train_summary)
    result = evaluate(design, p, net, currents, test, summary(test), ceiling)
    state = dict(params=asdict(p), design=design, currents=currents, net_seed=1000 + pi)
    info.update(seconds=time.time() - t, params={k: v for k, v in asdict(p).items()})
    return s['name'], result, state, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', required=True, choices=list(ROUNDS))
    args = ap.parse_args()
    out = OUT / args.round
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        results = list(ex.map(run_pair, [(args.round, pi) for pi in range(4)]))
    table = {name: res for name, res, _, _ in results}
    (out / 'evaluation.json').write_text(json.dumps(table, indent=1) + '\n')
    (out / 'fit_info.json').write_text(json.dumps({name: info for name, _, _, info in results}, indent=1, default=str) + '\n')
    with (out / 'state.pkl').open('wb') as f:
        pickle.dump({name: state for name, _, state, _ in results}, f)
    keys = list(next(iter(table.values())))
    total = sum(len(v) for v in table.values())
    passed = sum(r['passed'] for v in table.values() for r in v.values())
    norm = sum(min(r['ratio'], 50) for v in table.values() for r in v.values())
    print(f'{args.round}: passed {passed}/{total} ({passed / total:.0%}); summed error/ceiling (capped 50) {norm:.1f}')
    print(f"{'metric|area':18s} " + ' '.join(f'{n:>14s}' for n in table))
    for k in keys:
        print(f'{k:18s} ' + ' '.join(f"{table[n][k]['ratio']:9.2f}{' ok' if table[n][k]['passed'] else '   '}  " for n in table))
    for name, _, _, info in results:
        changed = {k: v for k, v in info['params'].items() if k in ('artifact_rate', 'sigma_private', 'trial_gain', 'trial_add', 'trial_rho', 'block_scale', 'sigma_area', 'sigma_cross', 'latency', 'sustained', 'tau_decay')}
        print(name, f"{info['seconds']:.0f}s", json.dumps(changed))


if __name__ == '__main__':
    main()
