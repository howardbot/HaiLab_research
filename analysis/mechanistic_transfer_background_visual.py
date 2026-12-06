"""Render the held-out regional-noise transfer comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_lif_validation import LAGS
from mechanistic_structure_pi_visual import INK, MUTED, pair_label, prettify, sha


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simulation_network/mechanistic_transfer_background'
PAIRS = ('CIP_1/V3A_3', 'CIP_3/V3A_1', 'CIP_4/V3A_4')
ARMS = ('frozen', 'fast_only', 'partitioned')
STYLE = {
    'frozen': ('Frozen network', '#65869c'),
    'fast_only': ('Fast input only', '#b46339'),
    'partitioned': ('Fast input + regional reallocation', '#168277'),
}
METRICS = ('variance_log_error', 'zero_lag_abs_error', 'epoch_drop_abs_error',
           'rate_mae_hz', 'psth_rmse_hz', 'short_isi_abs_error')
ZERO, = np.flatnonzero(LAGS == 0)


def validate_means(records, expected):
    for arm in ARMS:
        rows = [outer for record in records for outer in record['outer'] if outer['arm'] == arm]
        for metric in METRICS:
            values = np.asarray([row[metric] for row in rows])
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f'Invalid {metric} for {arm}')
            np.testing.assert_allclose(values.mean(axis=0), expected[arm][metric], atol=1e-12, rtol=0.)


def collect(summary_path):
    report = json.loads(summary_path.read_text())
    records = report['records']
    cases = {(record['pair'], record['fold']) for record in records}
    expected_cases = {(pair, fold) for pair in PAIRS for fold in range(4)}
    if cases != expected_cases or len(cases) != len(records):
        raise ValueError('Expected four held-out folds for each of the three transfer recordings')
    for case in records:
        pair, fold = case['pair'], case['fold']
        rows = {(row['arm'], row['graph']): row for row in case['outer']}
        if len(rows) != len(case['outer']) or set(rows) != {(arm, graph) for arm in ARMS for graph in range(2)}:
            raise ValueError(f'Expected paired simulated graphs for {pair} fold {fold}')
        graphs = case['graphs']
        if len(graphs) != 2 or {graph['graph'] for graph in graphs} != {0, 1}:
            raise ValueError(f'Expected both archived graphs for {pair} fold {fold}')
        for graph in graphs:
            graph_id = graph['graph']
            path = summary_path.parent / 'raw' / f"{pair.replace('/', '_')}_fold{fold}_graph{graph_id}.npz"
            if sha(path) != graph['raw_sha256']:
                raise ValueError(f'Archive hash differs: {path}')
            with np.load(path, allow_pickle=False) as raw:
                if str(raw['pair']) != pair or int(raw['fold']) != fold or int(raw['graph']) != graph_id:
                    raise ValueError(f'Archive identity differs: {path}')
                actual = raw['real_lag'][:, ZERO]
                for arm in ARMS:
                    simulated = raw[f'{arm}_graph0_lag'][:, ZERO]
                    metrics = rows[arm, graph_id]
                    np.testing.assert_allclose(simulated, metrics['zero_lag'], atol=1e-12, rtol=0.)
                    np.testing.assert_allclose(abs(simulated - actual), metrics['zero_lag_abs_error'], atol=1e-12, rtol=0.)
                    np.testing.assert_allclose(abs(np.diff(simulated).item() - np.diff(actual).item()),
                                               metrics['epoch_drop_abs_error'], atol=1e-12, rtol=0.)
    validate_means(records, report['overall'])
    for pair in PAIRS:
        validate_means([case for case in records if case['pair'] == pair], report['by_pair'][pair])
    return report


def grouped_panel(ax, report, metric, ylabel, title, epoch=None):
    slots = np.arange(len(PAIRS))
    for offset, arm in zip((-.24, 0., .24), ARMS, strict=True):
        values = [report['by_pair'][pair][arm][metric] for pair in PAIRS]
        if epoch is not None:
            values = [value[epoch] for value in values]
        label, color = STYLE[arm]
        ax.bar(slots + offset, values, width=.21, color=color, label=label, zorder=3)
    ax.set(xticks=slots, xticklabels=[pair_label(pair) for pair in PAIRS], ylabel=ylabel, ylim=(0., None))
    ax.set_title(title, loc='left', fontsize=12, weight='semibold', color=INK)
    prettify(ax)


def guard_panel(ax, overall):
    ax.set_axis_off()
    ax.set_title('D  Fit checks across recordings', loc='left', fontsize=12, weight='semibold', color=INK)
    columns = (.55, .72, .89)
    for arm, x, heading in zip(ARMS, columns, ('Frozen', 'Fast only', 'Reallocated'), strict=True):
        ax.text(x, .87, heading, transform=ax.transAxes, ha='center', color=STYLE[arm][1],
                fontsize=10, weight='semibold')
    ax.axhline(.80, xmin=.02, xmax=.98, color='#a9b6bf', lw=.8)
    labels = ('Rate MAE (Hz)', '5 ms PSTH RMSE (Hz)', 'ISI <5 ms error (pp)', 'Pre–post change in r MAE')
    for i, label in enumerate(labels):
        ax.text(.02, .67 - .17 * i, label, transform=ax.transAxes, fontsize=10, color=INK)
    for arm, x in zip(ARMS, columns, strict=True):
        row = overall[arm]
        values = (row['rate_mae_hz'], row['psth_rmse_hz'], 100 * np.mean(row['short_isi_abs_error']),
                  row['epoch_drop_abs_error'])
        for i, value in enumerate(values):
            label = f'{value:.4f}' if i == 3 else f'{value:.2f}'
            ax.text(x, .67 - .17 * i, label, transform=ax.transAxes, fontsize=10, color=INK, ha='center')


def draw(report, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.6, 8.0), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.10, 1, 1))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    variance = fig.add_subplot(grid[1, 0])
    grouped_panel(variance, report, 'variance_log_error', 'Mean absolute log variance ratio',
                  'A  Poststimulus count variance')
    handles, labels = variance.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=3, fontsize=10)
    grouped_panel(fig.add_subplot(grid[1, 1]), report, 'zero_lag_abs_error', 'Mean absolute error in r',
                  'B  Zero-lag error before visual onset', epoch=0)
    grouped_panel(fig.add_subplot(grid[2, 0]), report, 'zero_lag_abs_error', 'Mean absolute error in r',
                  'C  Zero-lag error after visual onset', epoch=1)
    guard_panel(fig.add_subplot(grid[2, 1]), report['overall'])
    fig.suptitle('Regional background input across CIP–V3A recordings', fontsize=17, color=INK, weight='semibold')
    fig.supxlabel('Three recording pairs outside the original Pair 2 calibration. Four held-out folds and two '
                  'simulated graphs per fold. Lower is closer to the recordings.', fontsize=9, color=MUTED)
    fig.savefig(target, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = collect(args.summary)
    target = args.output or args.summary.with_name('transfer_background_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, target)
    print(target)


if __name__ == '__main__':
    main()
