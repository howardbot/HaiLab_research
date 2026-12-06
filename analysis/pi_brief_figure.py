"""Two-row figure for the December 2026 PI brief (publication/pi_brief_2026-12-05.md).

Row 1: cross-area population cross-correlogram (0-500 ms, 5 ms bins, condition means removed) on the
held-out sessions, recorded versus the final network model (R9, 8 seeds).
Row 2: lag asymmetry (+2..+10 ms minus -10..-2 ms, 1 ms bins) for the five fitted cross-area
structures (8 seeds each) and the recorded value with its leave-one-session-out 2 SE band.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analysis/pi_brief_figure.py
"""
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
os.environ.setdefault('MPLCONFIGDIR', '/tmp/hailab-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from convergence_fit import as_session
from convergence_metrics import LAGS, real_session, subset, summary
from convergence_model import Params, build, simulate
from paired_area_followup import ROOT

BASE = ROOT / 'results' / 'convergence_loop'
OUT = ROOT / 'results' / 'pi_brief_2026-12'
SEEDS = range(11, 19)                      # the evaluation seeds of the convergence loop
MODEL, RECORDED, MUTED = '#257de0', '#f47230', '#9c9c9c'
TEXT, TEXT2 = '#191919', '#666666'
STRUCTURES = [('none', 'No coupling'), ('common_input', 'Common input'), ('cip_to_v3a', 'CIP→V3A'),
              ('v3a_to_cip', 'V3A→CIP'), ('bidirectional', 'Bidirectional')]
VERDICT = {0: 'no direction detected', 1: 'CIP leads V3A', 2: 'no direction detected', 3: 'no direction detected'}


def ccg_task(args):
    pi, seed = args
    s = real_session(pi)
    test = subset(s, s['block'] % 2 == 0)
    st = pickle.loads((BASE / 'R9' / 'state.pkl').read_bytes())[s['name']]
    p, d = Params(**st['params']), st['design']
    sp, _ = simulate(d, p, build(d, p, st['net_seed']), st['currents'], test['cond'], test['block'], seed)
    model = summary(as_session(sp, d, test['cond'], test['block']))['pair']['ccg']
    real = summary(test)['pair']['ccg'] if seed == SEEDS[0] else None
    return pi, seed, model, real


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(TEXT2)
        ax.spines[side].set_linewidth(.6)
    ax.tick_params(colors=TEXT2, labelsize=6.5, width=.6, length=2.5)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(16) as ex:
        rows = list(ex.map(ccg_task, [(pi, sd) for pi in range(4) for sd in SEEDS]))
    model = {pi: np.array([m for q, _, m, _ in rows if q == pi]) for pi in range(4)}
    real = {pi: r for q, _, _, r in rows if r is not None for pi in [q]}
    jobs = BASE / 'direction' / 'jobs'
    robust = json.loads((BASE / 'direction' / 'robustness.json').read_text())
    compat = json.loads((BASE / 'direction' / 'compatibility_asym.json').read_text())
    names = list(robust)
    data = dict(ccg_lags_ms=(LAGS * 5).tolist(), pairs={})

    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 7, 'text.color': TEXT,
                         'axes.labelcolor': TEXT2, 'axes.titlesize': 7.5})
    fig, axes = plt.subplots(2, 4, figsize=(7.5, 4.6), constrained_layout=True)
    lag = LAGS * 5
    for pi, name in enumerate(names):
        ax = axes[0, pi]
        style(ax)
        lo, hi, mean = model[pi].min(0), model[pi].max(0), model[pi].mean(0)
        ax.axhline(0, color=MUTED, lw=.5)
        ax.fill_between(lag, lo, hi, color=MODEL, alpha=.22, lw=0)
        ax.plot(lag, mean, color=MODEL, lw=1.2)
        ax.plot(lag, real[pi], color=RECORDED, lw=1.2, marker='o', ms=2.2)
        ax.set_title(f'Pair {pi + 1} · {name}', loc='left', color=TEXT)
        ax.set_xlabel('Lag (ms; + = CIP leads)')
        if pi == 0:
            ax.set_ylabel('Cross-area correlation')
        if pi == 2:
            k_rec, k_mod = list(lag).index(-45), list(lag).index(30)
            ax.annotate('Recorded', (lag[k_rec], real[pi][k_rec]), xytext=(2, 9), textcoords='offset points',
                        color=TEXT, fontsize=6.5)
            ax.annotate('Model', (lag[k_mod], mean[k_mod]), xytext=(-6, -14), textcoords='offset points',
                        color=TEXT, fontsize=6.5)

        ax = axes[1, pi]
        style(ax)
        r = robust[name]['asym']
        value, se = r['real'] * 1e3, r['real_jackknife_se'] * 1e3
        ax.axvspan(value - 2 * se, value + 2 * se, color=RECORDED, alpha=.18, lw=0)
        ax.axvline(value, color=RECORDED, lw=1.2)
        sims = {}
        for y, (key, label) in enumerate(STRUCTURES):
            vals = np.array([json.loads((jobs / f'p{pi}_{key}_s{sd}.json').read_text())['asym'] for sd in range(8)]) * 1e3
            sims[key] = vals.tolist()
            ok = abs(compat[name][key]) < 2
            ax.scatter(vals, np.full(len(vals), -y) + np.linspace(-.12, .12, len(vals)), s=7,
                       color=MODEL if ok else MUTED, linewidths=0, zorder=3)
        ax.set_yticks(-np.arange(len(STRUCTURES)), [lab for _, lab in STRUCTURES] if pi == 0 else [])
        ax.set_ylim(-len(STRUCTURES) + .5, .5)
        ax.set_xlabel('Lag asymmetry (×10⁻³)')
        ax.set_title(VERDICT[pi], loc='left', color=TEXT, fontweight='bold' if pi == 1 else 'normal')
        data['pairs'][name] = dict(ccg_recorded=np.asarray(real[pi]).tolist(), ccg_model_mean=mean.tolist(),
                                   ccg_model_min=lo.tolist(), ccg_model_max=hi.tolist(), asym_recorded_e3=value,
                                   asym_recorded_se_e3=se, asym_simulated_e3=sims,
                                   compatible={k: bool(abs(compat[name][k]) < 2) for k, _ in STRUCTURES})
    handles = [plt.Line2D([], [], color=RECORDED, lw=1.2, marker='o', ms=2.5, label='Recorded, held-out sessions (row 1) / all sessions ± 2 SE (row 2)'),
               plt.Line2D([], [], color=MODEL, lw=1.2, label='Model R9, mean and range of 8 seeds (row 1)'),
               plt.Line2D([], [], color=MODEL, lw=0, marker='o', ms=3, label='Simulated structure, compatible with recording (row 2)'),
               plt.Line2D([], [], color=MUTED, lw=0, marker='o', ms=3, label='Simulated structure, excluded (row 2)')]
    fig.legend(handles=handles, loc='outside lower center', ncol=2, frameon=False, fontsize=6.3)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'brief_figure.{ext}', dpi=300)
    (OUT / 'brief_figure_data.json').write_text(json.dumps(data, indent=1) + '\n')
    for name, v in data['pairs'].items():
        i0 = list(LAGS).index(0)
        print(name, 'recorded ccg(0)', round(v['ccg_recorded'][i0], 4), 'model ccg(0)', round(v['ccg_model_mean'][i0], 4),
              'compatible', [k for k, ok in v['compatible'].items() if ok])


if __name__ == '__main__':
    main()
