"""Figure for one convergence round: held-out real versus simulated statistics, and the pass grid.

Run: OPENBLAS_NUM_THREADS=1 python analysis/convergence_report.py --round R4
"""
import argparse
import json
import os
import pickle
os.environ.setdefault('MPLCONFIGDIR', '/tmp/hailab-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from convergence_fit import as_session
from convergence_metrics import LAGS, real_session, subset, summary
from convergence_model import Params, build, simulate
from paired_area_followup import ROOT

OUT = ROOT / 'results' / 'convergence_loop'
AREA = ('CIP', 'V3A')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', required=True)
    args = ap.parse_args()
    folder = OUT / args.round
    states = pickle.loads((folder / 'state.pkl').read_bytes())
    evaluation = json.loads((folder / 'evaluation.json').read_text())
    fig, axes = plt.subplots(4, 5, figsize=(22, 15), constrained_layout=True)
    for pi in range(4):
        s = real_session(pi)
        test = subset(s, s['block'] % 2 == 0)
        st = states[s['name']]
        p, d = Params(**st['params']), st['design']
        net = build(d, p, st['net_seed'])
        sp, _ = simulate(d, p, net, st['currents'], test['cond'], test['block'], 11)
        real, model = summary(test), summary(as_session(sp, d, test['cond'], test['block']))
        t = -.25 + (np.arange(125) + .5) * .01
        for a in (0, 1):
            ax = axes[pi, a]
            ax.plot(t * 1e3, real[a]['psth'], color='k', lw=1.2, label='recorded (held-out)')
            ax.plot(t * 1e3, model[a]['psth'], color='tab:red', lw=1.2, label='model')
            ax.set(title=f"{s['name']} {AREA[a]} time course", xlabel='ms from stimulus onset', ylabel='Hz per unit')
            ax.legend(fontsize=7)
        ax = axes[pi, 2]
        x = np.arange(6)
        for a, (mk, off) in enumerate((('o', -.12), ('s', .12))):
            ax.plot(x + off, real[a]['isi'], mk, color='k', ms=5, label=f'recorded {AREA[a]}')
            ax.plot(x + off, model[a]['isi'], mk, color='tab:red', ms=5, mfc='none', label=f'model {AREA[a]}')
        ax.set_xticks(x, ['0-1', '1-2', '2-4', '4-8', '8-16', '16-32'])
        ax.set(title='Gaps between spikes before onset', xlabel='ms', ylabel='per unit per s')
        ax.legend(fontsize=7)
        ax = axes[pi, 3]
        for a, color in ((0, 'tab:blue'), (1, 'tab:orange')):
            ok = real[a]['fano_ok'] & model[a]['fano_ok']
            ax.scatter(real[a]['fano'][ok], model[a]['fano'][ok], color=color, s=18, label=AREA[a])
        lim = [0, max(4, np.nanmax([real[a]['fano'][real[a]['fano_ok']].max() for a in (0, 1)]))]
        ax.plot(lim, lim, color='gray', lw=.8)
        ax.set(title='Unit Fano factor (0-500 ms)', xlabel='recorded', ylabel='model', xlim=lim, ylim=lim)
        ax.legend(fontsize=7)
        ax = axes[pi, 4]
        ax.plot(LAGS * 5, real['pair']['ccg'], color='k', marker='o', ms=3, label='recorded')
        ax.plot(LAGS * 5, model['pair']['ccg'], color='tab:red', marker='o', ms=3, label='model')
        ev = evaluation[s['name']]
        passed = sum(r['passed'] for r in ev.values())
        ax.set(title=f'CIP-V3A correlogram (5 ms); {passed}/15 checks pass', xlabel='lag (ms)', ylabel='r')
        ax.legend(fontsize=7)
    fig.suptitle(f'Convergence loop {args.round}: held-out sessions 2, 4, 6, 8 versus model', fontsize=14)
    fig.savefig(folder / 'heldout_comparison.png', dpi=130)
    plt.close(fig)
    keys = list(next(iter(evaluation.values())))
    grid = np.array([[min(evaluation[n][k]['ratio'], 10) for k in keys] for n in evaluation])
    fig, ax = plt.subplots(figsize=(14, 3.6), constrained_layout=True)
    im = ax.imshow(grid, cmap='RdYlGn_r', vmin=0, vmax=4, aspect='auto')
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(j, i, f'{grid[i, j]:.1f}', ha='center', va='center', fontsize=8)
    ax.set_xticks(range(len(keys)), [k.replace('|0', ' CIP').replace('|1', ' V3A').replace('|both', '') for k in keys],
                  rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(evaluation)), list(evaluation))
    fig.colorbar(im, ax=ax, label='model error / repeatability ceiling (pass at 2 or less)')
    ax.set_title(f'{args.round}: error relative to the real-data ceiling')
    fig.savefig(folder / 'pass_grid.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()
