"""Plot held-out timing estimates for visual-state-dependent input sharing."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_lif_validation import LAGS
from mechanistic_structure_pi_visual import INK, MUTED, pair_label, prettify, sha


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simulation_network/mechanistic_phase_background'
ARMS = ('frozen', 'stationary_previous', 'stationary_matched', 'visual_gate')
STYLE = {
    'real': ('Recording', INK, '-'),
    'frozen': ('Frozen network', '#65869c', '--'),
    'stationary_previous': ('Stationary shared', '#b46339', ':'),
    'stationary_matched': ('Stationary matched RMS', '#9064a1', '--'),
    'visual_gate': ('Visual-state gate', '#168277', '-'),
}
ZERO, = np.flatnonzero(LAGS == 0)


def collect(summary_path):
    report = json.loads(summary_path.read_text())
    records = report['records']
    cases = {(row['pair'], row['fold']) for row in records}
    if not cases or len(cases) != len(records) or len(cases) != report['cases']:
        raise ValueError('Expected unique completed recording-fold cases')
    curves = {name: [] for name in STYLE}
    for row in records:
        pair, fold = row['pair'], row['fold']
        path = summary_path.parent / 'raw' / (pair.replace('/', '_') + f'_fold{fold}.npz')
        if sha(path) != row['archive_sha256']:
            raise ValueError(f'Archive hash differs: {path}')
        with np.load(path, allow_pickle=False) as raw:
            if (str(raw['pair']) != pair or int(raw['fold']) != fold
                    or float(raw['rms_pa']) != row['rms_pa'] or float(raw['post_scale']) != row['post_scale']):
                raise ValueError(f'Archive case or model setting differs: {path}')
            recorded = raw['real_lag']
            np.testing.assert_allclose(recorded[:, ZERO], row['real_zero_lag'], atol=1e-12, rtol=0.)
            curves['real'].append(recorded)
            by_graph = {(outer['arm'], outer['graph']): outer for outer in row['outer']}
            for arm in ARMS:
                traces = []
                for graph in (0, 1):
                    lag = raw[f'{arm}_graph{graph}_lag']
                    expected = by_graph[(arm, graph)]
                    np.testing.assert_allclose(lag[:, ZERO], expected['zero_lag'], atol=1e-12, rtol=0.)
                    drop = lag[0, ZERO] - lag[1, ZERO]
                    recorded_drop = recorded[0, ZERO] - recorded[1, ZERO]
                    np.testing.assert_allclose([drop, abs(recorded_drop - drop)],
                                               [expected['epoch_drop'], expected['epoch_drop_abs_error']],
                                               atol=1e-12, rtol=0.)
                    traces.append(lag)
                curves[arm].append(np.mean(traces, axis=0))
    curves = {name: np.asarray(values) for name, values in curves.items()}
    for name, values in curves.items():
        if values.shape != (len(cases), 2, len(LAGS)) or not np.isfinite(values).all():
            raise ValueError(f'Invalid lag arrays for {name}')
        reference = report['real_zero_lag'] if name == 'real' else report['overall'][name]['zero_lag']
        np.testing.assert_allclose(values[:, :, ZERO].mean(0), reference, atol=1e-12, rtol=0.)
    return report, curves


def lag_panel(ax, curves, epoch, title):
    ax.axvline(0., color='#a9b6bf', lw=.8)
    ax.axhline(0., color='#a9b6bf', lw=.8)
    for name, values in curves.items():
        label, color, linestyle = STYLE[name]
        ax.plot(5 * LAGS, values[:, epoch].mean(0), color=color, ls=linestyle, lw=2., label=label,
                marker='o' if name == 'real' else None, ms=3)
    ax.set(xlabel='Lag (ms)', xlim=(-50, 50), xticks=(-50, -25, 0, 25, 50))
    ax.set_title(title, loc='left', fontsize=12, weight='semibold', color=INK)
    prettify(ax)


def pair_panel(ax, report, curves):
    pairs = sorted(report['by_pair'])
    records = report['records']
    slots = np.arange(len(pairs))
    for offset, (name, values) in zip(np.linspace(-.30, .30, len(STYLE)), curves.items(), strict=True):
        drops = values[:, 0, ZERO] - values[:, 1, ZERO]
        by_pair = [drops[[row['pair'] == pair for row in records]].mean() for pair in pairs]
        ax.bar(slots + offset, by_pair, width=.14, color=STYLE[name][1], zorder=3)
    ax.axhline(0., color='#a9b6bf', lw=.8)
    ax.set(xticks=slots, xticklabels=[pair_label(pair) for pair in pairs], ylabel='Pre minus post residual r')
    ax.set_title('C  Zero-lag drop by recording pair', loc='left', fontsize=12, weight='semibold', color=INK)
    prettify(ax)


def error_panel(ax, overall):
    items = ('Zero-lag r before onset', 'Zero-lag r after onset', 'Pre–post change in r')
    slots = np.arange(len(items))
    for arm, offset in zip(ARMS, np.linspace(-.26, .26, len(ARMS)), strict=True):
        values = [*overall[arm]['zero_lag_abs_error'], overall[arm]['epoch_drop_abs_error']]
        ax.bar(slots + offset, values, width=.16, color=STYLE[arm][1], zorder=3)
    ax.set(xticks=slots, xticklabels=items, ylabel='Mean absolute error', ylim=(0, None))
    ax.set_title('D  Held-out zero-lag errors', loc='left', fontsize=12, weight='semibold', color=INK)
    prettify(ax)


def draw(report, curves, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.8, 8.2), layout='constrained', facecolor='white')
    layout = fig.add_gridspec(3, 2, height_ratios=(.09, 1, 1))
    legend = fig.add_subplot(layout[0, :])
    legend.set_axis_off()
    pre = fig.add_subplot(layout[1, 0])
    post = fig.add_subplot(layout[1, 1], sharey=pre)
    lag_panel(pre, curves, 0, 'A  Before visual onset')
    lag_panel(post, curves, 1, 'B  After visual onset')
    pre.set_ylabel('Residual Pearson r')
    handles, labels = pre.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, fontsize=9, loc='center', ncol=len(STYLE))
    pair_panel(fig.add_subplot(layout[2, 0]), report, curves)
    error_panel(fig.add_subplot(layout[2, 1]), report['overall'])
    fig.suptitle('CIP–V3A synchrony with visual-state-dependent input sharing', fontsize=17, color=INK,
                 weight='semibold')
    fig.supxlabel(f"{report['cases']} held-out recording folds. Curves and signed differences give equal weight to folds. "
                  'Errors are averaged across both graphs per fold.', fontsize=9, color=MUTED)
    fig.savefig(target, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report, curves = collect(args.summary)
    target = args.output or args.summary.with_name('phase_background_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, curves, target)
    print(target)


if __name__ == '__main__':
    main()
