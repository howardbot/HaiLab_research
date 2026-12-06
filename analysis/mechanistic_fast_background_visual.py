"""Plot paired held-out timing and rate checks for the fast-background experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_lif_validation import LAGS
from mechanistic_structure_pi_visual import INK, MUTED, pair_label, prettify, sha


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simulation_network/mechanistic_fast_background_refined'
ARMS = ('frozen', 'fast_independent', 'fast_shared')
STYLE = {
    'real': ('Recording', INK, '-'),
    'frozen': ('Frozen network', '#65869c', '--'),
    'fast_independent': ('Independent fast input', '#b46339', ':'),
    'fast_shared': ('Shared fast input', '#168277', '-'),
}


def collect(summary_path):
    summary = json.loads(summary_path.read_text())
    records = summary['records']
    if not records or len(records) != summary['cases']:
        raise ValueError('Expected completed case records in the experiment summary')
    curves = {name: [] for name in STYLE}
    seen = set()
    for row in records:
        pair, fold = row['pair'], row['fold']
        if (pair, fold) in seen:
            raise ValueError(f'Duplicate recording and fold: {pair}, {fold}')
        seen.add((pair, fold))
        name = pair.replace('/', '_') + f'_fold{fold}.npz'
        path = summary_path.parent / 'raw' / name
        if sha(path) != row['archive_sha256']:
            raise ValueError(f'Archive hash differs: {path}')
        with np.load(path, allow_pickle=False) as archive:
            if str(archive['pair']) != pair or int(archive['fold']) != fold:
                raise ValueError(f'Archive case differs: {path}')
            curves['real'].append(archive['real_lag'])
            for arm in ARMS:
                curves[arm].append(np.mean([archive[f'{arm}_graph{graph}_lag'] for graph in range(2)], axis=0))
    means = {name: np.mean(values, axis=0) for name, values in curves.items()}
    zero, = np.flatnonzero(LAGS == 0)
    for name, curve in means.items():
        reference = summary['real_zero_lag'] if name == 'real' else summary['overall'][name]['zero_lag']
        if curve.shape != (2, len(LAGS)) or not np.isfinite(curve).all():
            raise ValueError(f'Invalid PRE/POST lag curves for {name}')
        np.testing.assert_allclose(curve[:, zero], reference, atol=1e-12, rtol=0.)
    return summary, means


def lag_panel(ax, curves, epoch, title):
    ax.axvline(0., color='#a9b6bf', lw=.8)
    ax.axhline(0., color='#a9b6bf', lw=.8)
    for name, curve in curves.items():
        label, color, linestyle = STYLE[name]
        ax.plot(5 * LAGS, curve[epoch], color=color, ls=linestyle, lw=2., label=label,
                marker='o' if name == 'real' else None, ms=3)
    ax.set(xlabel='Lag (ms)', xlim=(-50, 50), xticks=(-50, -25, 0, 25, 50))
    ax.set_title(title, loc='left', fontsize=12, weight='semibold', color=INK)
    prettify(ax)


def pair_panel(ax, by_pair):
    pairs = sorted(by_pair)
    slots = np.arange(len(pairs))
    for arm, offset in zip(ARMS, (-.23, 0., .23), strict=True):
        errors = [by_pair[pair][arm]['zero_lag_abs_error'][1] for pair in pairs]
        ax.bar(slots + offset, errors, width=.21, color=STYLE[arm][1], zorder=3)
    ax.set(xticks=slots, xticklabels=[pair_label(pair) for pair in pairs],
           ylabel='Mean absolute error in residual r', ylim=(0, None))
    ax.set_title('C  Poststimulus zero-lag error by recording pair', loc='left', fontsize=12,
                 weight='semibold', color=INK)
    prettify(ax)


def guard_panel(ax, overall):
    names = ('Rate MAE (Hz)', '5 ms PSTH RMSE (Hz)', 'CIP count variance / data',
             'V3A count variance / data', 'ISI <5 ms MAE (pp)')
    values = [
        (item['rate_mae_hz'], item['psth_rmse_hz'], *item['variance_ratio'],
         100 * np.mean(item['short_isi_abs_error']))
        for item in (overall[arm] for arm in ARMS)
    ]
    ax.set_axis_off()
    ax.set_title('D  Held-out fit checks', loc='left', fontsize=12, weight='semibold', color=INK)
    columns = (.48, .68, .88)
    for arm, column, heading in zip(ARMS, columns, ('Frozen', 'Independent', 'Shared'), strict=True):
        ax.text(column, .9, heading, transform=ax.transAxes, ha='center', color=STYLE[arm][1],
                fontsize=9, weight='semibold')
    ax.axhline(.83, xmin=.02, xmax=.98, color='#a9b6bf', lw=.8)
    for j, label in enumerate(names):
        y = .72 - .14 * j
        ax.text(.02, y, label, transform=ax.transAxes, color=INK, fontsize=9)
        for column, value in zip(columns, values, strict=True):
            ax.text(column, y, f'{value[j]:.2f}', transform=ax.transAxes, ha='center', color=INK, fontsize=9)


def draw(summary, curves, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.8, 8.2), layout='constrained', facecolor='white')
    layout = fig.add_gridspec(3, 2, height_ratios=(.08, 1, 1))
    legend = fig.add_subplot(layout[0, :])
    legend.set_axis_off()
    pre = fig.add_subplot(layout[1, 0])
    post = fig.add_subplot(layout[1, 1], sharey=pre)
    pair = fig.add_subplot(layout[2, 0])
    guard = fig.add_subplot(layout[2, 1])
    lag_panel(pre, curves, 0, 'A  Before visual onset')
    lag_panel(post, curves, 1, 'B  After visual onset')
    pre.set_ylabel('Residual Pearson r')
    handles, labels = pre.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, fontsize=9, loc='center', ncol=4)
    pair_panel(pair, summary['by_pair'])
    guard_panel(guard, summary['overall'])
    fig.suptitle('CIP–V3A spike timing with fast background input', fontsize=17, color=INK, weight='semibold')
    fig.supxlabel(f"{summary['cases']} held-out recording–fold cases. Lag curves average each case equally after averaging its two model graphs.",
                  fontsize=9, color=MUTED)
    fig.savefig(target, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output_name = 'fast_background_validation' + args.summary.stem.removeprefix('summary') + '.png'
    target = args.output or args.summary.with_name(output_name)
    summary, curves = collect(args.summary)
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(summary, curves, target)
    print(target)


if __name__ == '__main__':
    main()
