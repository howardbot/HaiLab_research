"""Show pair-two held-out recovery under independently generated spikes."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_lif_validation import LAGS
from mechanistic_structure_pi_visual import INK, MUTED, prettify, sha


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simulation_network/mechanistic_seed_background'
STYLES = {
    'frozen': ('Frozen network', '#65869c'),
    'previous_combined': ('Previous combination', '#b46339'),
    'jointly_regional': ('Prior regional fit', '#6862a3'),
    'robust_regional': ('Resampled regional fit', '#168277'),
}
METRICS = ('zero_lag', 'zero_lag_abs_error', 'epoch_drop_abs_error', 'variance_ratio',
           'rate_mae_hz', 'psth_rmse_hz', 'short_isi_abs_error')
ZERO = int(np.flatnonzero(LAGS == 0)[0])


def verify_graphs(case, path):
    if len(case['graphs']) != 2 or {row['graph'] for row in case['graphs']} != {0, 1}:
        raise ValueError(f'Expected two graph summaries in fold {case["fold"]}')
    for graph in case['graphs']:
        raw_path = path.parent / 'raw' / f'fold{case["fold"]}_graph{graph["graph"]}.npz'
        if sha(raw_path) != graph['raw_sha256']:
            raise ValueError(f'Raw archive hash differs: {raw_path}')
        with np.load(raw_path, allow_pickle=False) as raw:
            if (int(raw['fold']), int(raw['graph']), int(raw['fresh_seed'])) != (case['fold'], graph['graph'], graph['seed']):
                raise ValueError(f'Wrong fold, graph, or seed in {raw_path}')
            recorded = raw['real_lag'][:, ZERO]
            np.testing.assert_allclose(recorded, case['real_zero_lag'], rtol=0., atol=1e-12)
            for row in graph['outer']:
                lag = raw[f'{row["arm"]}_graph{row["replicate"]}_lag'][:, ZERO]
                np.testing.assert_allclose(lag, row['zero_lag'], rtol=0., atol=1e-12)
                np.testing.assert_allclose(abs(lag - recorded), row['zero_lag_abs_error'], rtol=0., atol=1e-12)
                gap_error = abs(np.diff(lag).item() - np.diff(recorded).item())
                np.testing.assert_allclose(gap_error, row['epoch_drop_abs_error'], rtol=0., atol=1e-12)


def load_summary(path):
    report = json.loads(path.read_text())
    records = report['records']
    if report.get('status') != 'complete' or {row['fold'] for row in records} != set(range(4)) or len(records) != 4:
        raise ValueError('Expected a completed four-fold replication')
    if set(report['overall']) != set(STYLES):
        raise ValueError('Unexpected model arms')
    by_arm = {arm: {} for arm in STYLES}
    for case in records:
        verify_graphs(case, path)
        for arm in STYLES:
            fold_rows = [row for row in case['outer'] if row['arm'] == arm]
            identities = {(row['graph'], row['replicate']) for row in fold_rows}
            if len(fold_rows) != 4 or identities != {(0, 0), (0, 1), (1, 0), (1, 1)}:
                raise ValueError(f'Expected two draws per graph for {arm}, fold {case["fold"]}')
            by_arm[arm][case['fold']] = {key: np.mean([row[key] for row in fold_rows], axis=0)
                                         for key in METRICS}
    for arm, by_fold in by_arm.items():
        for key in METRICS:
            repeated = np.mean([row[key] for row in by_fold.values()], axis=0)
            np.testing.assert_allclose(repeated, report['overall'][arm][key], rtol=0., atol=1e-12)
    observed = np.array(report['real_zero_lag'])
    if observed.shape != (2,) or not np.isfinite(observed).all():
        raise ValueError('Missing recorded pre- and post-onset correlations')
    np.testing.assert_allclose(observed, np.mean([case['real_zero_lag'] for case in records], axis=0),
                               rtol=0., atol=1e-12)
    return report, by_arm


def title(ax, text):
    ax.set_title(text, loc='left', fontsize=12, weight='semibold', color=INK, pad=10)


def dot_panel(ax, report, by_arm, key, label, groups, reference, minimum=0.):
    positions = np.arange(len(groups))
    for arm, offset in zip(STYLES, np.linspace(-.27, .27, len(STYLES)), strict=True):
        _, color = STYLES[arm]
        fold_means = np.asarray([row[key] for row in by_arm[arm].values()])
        ax.vlines(positions + offset, fold_means.min(axis=0), fold_means.max(axis=0),
                  color=color, linewidth=1.5, zorder=3, alpha=.76)
        ax.scatter(positions + offset, report['overall'][arm][key], color=color, s=42, zorder=5)
    if np.isscalar(reference):
        ax.axhline(reference, color=INK, linestyle=':', linewidth=1., zorder=2)
    else:
        ax.hlines(reference, positions - .38, positions + .38, color=INK, linestyle=':', linewidth=1., zorder=2)
    ax.set(xlim=(-.52, len(groups) - .48), ylim=(minimum, None), ylabel=label,
           xticks=positions, xticklabels=groups)
    prettify(ax)


def error_panel(ax, overall, historical):
    labels = ('Before onset', 'After onset', 'Pre–post drop')
    slots = np.arange(len(labels))
    for arm, offset in zip(STYLES, np.linspace(-.28, .28, len(STYLES)), strict=True):
        values = [*overall[arm]['zero_lag_abs_error'], overall[arm]['epoch_drop_abs_error']]
        ax.bar(slots + offset, values, width=.17, color=STYLES[arm][1], zorder=3)
        if arm in historical:
            previous = [*historical[arm]['zero_lag_abs_error'], historical[arm]['epoch_drop_abs_error']]
            ax.scatter(slots + offset, previous, marker='_', linewidths=1.8, color=INK, s=57, zorder=5)
    ax.set(xticks=slots, xticklabels=labels, ylabel='Mean absolute error in r', ylim=(0., None))
    prettify(ax)


def guard_panel(ax, overall):
    ax.set_axis_off()
    columns = (.48, .63, .78, .93)
    labels = ('Frozen', 'Previous', 'Prior fit', 'Resampled')
    for arm, x, label in zip(STYLES, columns, labels, strict=True):
        ax.text(x, .75, label, transform=ax.transAxes, color=STYLES[arm][1],
                ha='center', va='center', weight='semibold', fontsize=9)
    ax.plot([.02, .98], [.68, .68], color='#d0dce3', linewidth=.9, transform=ax.transAxes)
    for y, key, label in ((.53, 'rate_mae_hz', 'Firing-rate MAE (Hz)'),
                          (.36, 'psth_rmse_hz', 'PSTH RMSE (Hz)'),
                          (.19, 'short_isi_abs_error', 'ISI <5 ms MAE (pp)')):
        ax.text(.02, y, label, transform=ax.transAxes, color=INK, va='center', fontsize=9)
        for arm, x in zip(STYLES, columns, strict=True):
            value = overall[arm][key]
            number = 100. * np.mean(value) if key == 'short_isi_abs_error' else value
            ax.text(x, y, f'{number:.2f}', transform=ax.transAxes, color=INK, ha='center', va='center', fontsize=9)


def draw(report, by_arm, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(12.6, 7.35), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.12, 1., 1.))
    legend_ax = fig.add_subplot(grid[0, :])
    legend_ax.set_axis_off()
    legend = [Line2D([0], [0], color=color, marker='o', linestyle='none', markersize=6,
                     label=label) for label, color in STYLES.values()]
    legend.append(Line2D([0], [0], color=INK, linestyle=':', label='Recorded target'))
    legend.append(Line2D([0], [0], color=INK, marker='_', linestyle='none', markersize=9,
                         label='Original-seed error'))
    legend_ax.legend(handles=legend, frameon=False, fontsize=9, loc='center', ncol=len(legend))

    zero = fig.add_subplot(grid[1, 0])
    errors = fig.add_subplot(grid[1, 1])
    variance = fig.add_subplot(grid[2, 0])
    guards = fig.add_subplot(grid[2, 1])
    min_r = min(min(row['zero_lag']) for by_fold in by_arm.values() for row in by_fold.values())
    dot_panel(zero, report, by_arm, 'zero_lag', 'Zero-lag residual Pearson r',
              ('Before onset', 'After onset'), report['real_zero_lag'], minimum=min(0., 1.1 * min_r))
    title(zero, 'A  Simulated versus recorded synchrony')
    error_panel(errors, report['overall'], report['historical'])
    title(errors, 'B  Held-out synchrony error')
    dot_panel(variance, report, by_arm, 'variance_ratio', 'Simulated / recorded variance', ('CIP', 'V3A'), 1.)
    title(variance, 'C  Poststimulus trial-to-trial count variance')
    guard_panel(guards, report['overall'])
    title(guards, 'D  Held-out firing statistics')
    fig.suptitle('Independent simulation seeds for CIP 2 and V3A 2', fontsize=17, color=INK, weight='semibold')
    fig.supxlabel('New simulated spike draws on the same four recording folds. Ranges span the four fold means.',
                  fontsize=9, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report, by_arm = load_summary(args.summary)
    target = args.output or args.summary.with_name('seed_background_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, by_arm, target)
    print(target)


if __name__ == '__main__':
    main()
