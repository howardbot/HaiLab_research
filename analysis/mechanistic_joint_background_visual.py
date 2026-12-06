"""Compare held-out timing and count variance in the pair-two joint calibration."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_lif_validation import LAGS
from mechanistic_structure_pi_visual import INK, MUTED, prettify, sha


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simulation_network/mechanistic_joint_background'
STYLE = {
    'real': ('Recording', INK, '-'),
    'frozen': ('Frozen network', '#65869c', '--'),
    'phase_only': ('Visual gate only', '#9c6da8', ':'),
    'previous_combined': ('Previous combination', '#b46339', '--'),
    'jointly_symmetric': ('Joint, equal regional RMS', '#4c72b0', '-.'),
    'jointly_regional': ('Joint, separate regional RMS', '#168277', '-'),
}
ZERO, = np.flatnonzero(LAGS == 0)


def collect(summary_path):
    report = json.loads(summary_path.read_text())
    records = report['records']
    if {row['fold'] for row in records} != set(range(4)) or len(records) != 4:
        raise ValueError('Expected all four held-out folds')
    if not set(report['overall']) <= STYLE.keys() or not report['overall']:
        raise ValueError('Unexpected model arms')
    models = tuple(arm for arm in STYLE if arm in report['overall'])
    curves = {arm: [] for arm in ('real', *models)}
    per_fold = {arm: [] for arm in models}
    metrics = ('variance_ratio', 'zero_lag_abs_error', 'epoch_drop_abs_error')
    for record in records:
        fold = record['fold']
        path = summary_path.parent / 'raw' / f'fold{fold}.npz'
        if sha(path) != record['archive_sha256']:
            raise ValueError(f'Archive hash differs: {path}')
        table = {(row['arm'], row['graph']): row for row in record['outer']}
        with np.load(path, allow_pickle=False) as raw:
            if int(raw['fold']) != fold:
                raise ValueError(f'Archive fold differs: {path}')
            recorded = raw['real_lag']
            curves['real'].append(recorded)
            for arm in models:
                graphs = []
                for graph in (0, 1):
                    lag = raw[f'{arm}_graph{graph}_lag']
                    row = table[arm, graph]
                    np.testing.assert_allclose(lag[:, ZERO], row['zero_lag'], atol=1e-12, rtol=0.)
                    np.testing.assert_allclose(np.abs(lag[:, ZERO] - recorded[:, ZERO]),
                                               row['zero_lag_abs_error'], atol=1e-12, rtol=0.)
                    error = abs(np.diff(lag[:, ZERO]).item() - np.diff(recorded[:, ZERO]).item())
                    np.testing.assert_allclose(error, row['epoch_drop_abs_error'], atol=1e-12, rtol=0.)
                    graphs.append(lag)
                curves[arm].append(np.mean(graphs, axis=0))
                per_fold[arm].append({metric: np.mean([table[arm, g][metric] for g in (0, 1)], axis=0)
                                      for metric in metrics})
    means = {arm: np.mean(values, axis=0) for arm, values in curves.items()}
    for arm, values in means.items():
        if values.shape != (2, len(LAGS)) or not np.isfinite(values).all():
            raise ValueError(f'Unexpected lag curve for {arm}')
        if arm in models:
            np.testing.assert_allclose(values[:, ZERO], report['overall'][arm]['zero_lag'], atol=1e-12, rtol=0.)
            for metric in metrics:
                actual = np.mean([row[metric] for row in per_fold[arm]], axis=0)
                np.testing.assert_allclose(actual, report['overall'][arm][metric], atol=1e-12, rtol=0.)
    return report, means, per_fold


def lag_panel(ax, curves, epoch, title):
    ax.axvline(0., color='#a9b6bf', lw=.8)
    ax.axhline(0., color='#a9b6bf', lw=.8)
    for arm, curve in curves.items():
        label, color, linestyle = STYLE[arm]
        ax.plot(5 * LAGS, curve[epoch], color=color, ls=linestyle, lw=2., label=label,
                marker='o' if arm == 'real' else None, ms=3)
    ax.set(xlabel='Lag (ms)', xlim=(-50, 50), xticks=(-50, -25, 0, 25, 50))
    ax.set_title(title, loc='left', fontsize=12, weight='semibold', color=INK)
    prettify(ax)


def variance_panel(ax, overall, per_fold):
    areas = ('CIP', 'V3A')
    for arm, offset in zip(per_fold, np.linspace(-.34, .34, len(per_fold)), strict=True):
        positions = np.arange(2) + offset
        color = STYLE[arm][1]
        values = np.asarray([row['variance_ratio'] for row in per_fold[arm]])
        ax.scatter(positions, overall[arm]['variance_ratio'], color=color, s=45, zorder=4)
        ax.vlines(positions, values.min(axis=0), values.max(axis=0), lw=1.4, color=color, zorder=3)
    ax.axhline(1., color=INK, lw=1., ls=':', label='Recorded variance')
    ax.set(xticks=np.arange(2), xticklabels=areas, xlim=(-.52, 1.52),
           ylabel='Simulated / recorded variance', ylim=(0, None))
    ax.set_title('C  Poststimulus trial-to-trial count variance', loc='left', fontsize=12,
                 weight='semibold', color=INK)
    prettify(ax)


def error_panel(ax, overall, models):
    labels = ('Before onset', 'After onset', 'Pre–post drop')
    for arm, offset in zip(models, np.linspace(-.34, .34, len(models)), strict=True):
        values = [*overall[arm]['zero_lag_abs_error'], overall[arm]['epoch_drop_abs_error']]
        ax.bar(np.arange(3) + offset, values, width=.14, color=STYLE[arm][1], zorder=3)
    ax.set(xticks=np.arange(3), xticklabels=labels, ylabel='Mean absolute error in r', ylim=(0, None))
    ax.set_title('D  Held-out zero-lag errors', loc='left', fontsize=12, weight='semibold', color=INK)
    prettify(ax)


def draw(report, curves, per_fold, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13.2, 8.2), layout='constrained', facecolor='white')
    layout = fig.add_gridspec(3, 2, height_ratios=(.12, 1, 1))
    legend = fig.add_subplot(layout[0, :])
    legend.set_axis_off()
    pre = fig.add_subplot(layout[1, 0])
    post = fig.add_subplot(layout[1, 1], sharey=pre)
    lag_panel(pre, curves, 0, 'A  Before visual onset')
    lag_panel(post, curves, 1, 'B  After visual onset')
    pre.set_ylabel('Residual Pearson r')
    handles, labels = pre.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, fontsize=9, loc='center', ncol=len(curves))
    variance_panel(fig.add_subplot(layout[2, 0]), report['overall'], per_fold)
    error_panel(fig.add_subplot(layout[2, 1]), report['overall'], per_fold)
    fig.suptitle('Joint calibration of CIP 2 and V3A 2 spike timing and variability', fontsize=17,
                 color=INK, weight='semibold')
    fig.supxlabel('Four held-out folds with two simulated graphs per fold. '
                  'Variance marker ranges span the four fold means.', fontsize=9, color=MUTED)
    fig.savefig(target, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report, curves, per_fold = collect(args.summary)
    target = args.output or args.summary.with_name('joint_background_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, curves, per_fold, target)
    print(target)


if __name__ == '__main__':
    main()
