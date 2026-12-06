"""Plot late gain, pulse timing and short intervals on the frozen comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import AREA, INK, MUTED, PercentFormatter, plt, short_interval_rate, style
from mechanistic_recovery_latency_visual import TIMING, timing_probabilities


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_doublet_late_gain'
ARMS = {
    'recorded': ('Recorded', INK),
    'prior_selected': ('Previous choice', '#8799ad'),
    'extended_shunt': ('Baseline', '#aa723e'),
    'early_gain': ('Stronger 9 ms pulse', '#217c8e'),
    'late_lobe': ('Extra pulse at 12 ms', '#7855a1'),
    'selected': ('New training choice', '#a14e72'),
}


def draw_bars(ax, values, digits):
    width = .86 / len(values)
    for i, (arm, data) in enumerate(values.items()):
        label, color = ARMS[arm]
        center = np.arange(2) + (i - (len(values) - 1) / 2) * width
        bars = ax.bar(center, data, width * .87, label=label, color=color, zorder=2)
        ax.bar_label(bars, labels=[format(d, digits) if np.isfinite(d) else '—' for d in data],
                     fontsize=8, color=INK, padding=3)
    ax.set_ylim(0, max(.01, 1.25 * np.nanmax(np.stack(list(values.values())), initial=0)))


def probabilities(history):
    panel = np.asarray(history, dtype=float)[:, 1]
    total = np.column_stack((panel.sum(axis=1), panel[:, 4:].sum(axis=1)))
    return np.divide(100. * panel[:, 4, None], total, out=np.full_like(total, np.nan), where=total > 0)


def draw(report, output):
    folds = sorted(report['records'], key=lambda row: row['fold'])
    if report['status'] != 'complete' or [row['fold'] for row in folds] != list(range(4)):
        raise ValueError('Expected four complete holdout folds')
    real = dict(history_counts=report['real_history_counts'], late_timing_counts=report['real_late_timing_counts'],
                history_events_per_unit_s=report['real_history_events_per_unit_s'])
    data = {'recorded': real, **{arm: report['overall'][arm] for arm in ARMS if arm != 'recorded'}}
    timing = {arm: timing_probabilities(data[arm]['history_counts'], data[arm]['late_timing_counts'])[1, 0]
              for arm in ('recorded', 'extended_shunt', 'early_gain', 'late_lobe')}
    late = {arm: probabilities(row['history_counts']) for arm, row in data.items()}

    fig = plt.figure(figsize=(12.7, 7.5), layout='constrained', facecolor='white')
    fig.suptitle('Extra inward current and spike recovery after a fast pair', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.13, 1., 1., .20))
    for i, (title, ylabel) in enumerate((('A   All eligible fast pairs', 'Next spike at 10–20 ms'),
                                         ('B   Pairs followed by 10 ms of silence', 'Next spike at 10–20 ms'))):
        ax = fig.add_subplot(grid[1, i])
        style(ax, title, ylabel)
        draw_bars(ax, {arm: values[:, i] for arm, values in late.items()}, '.1f')
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        if i == 0:
            handles, labels = ax.get_legend_handles_labels()

    density = fig.add_subplot(grid[2, 0])
    style(density, 'C   All 2–5 ms intervals', 'Intervals per unit per second')
    draw_bars(density, {arm: short_interval_rate(row['history_events_per_unit_s']) for arm, row in data.items()}, '.2f')
    bins = fig.add_subplot(grid[2, 1])
    style(bins, 'D   V3A timing after a fast pair', 'Next spike (% of eligible pairs)')
    for (arm, y), marker in zip(timing.items(), ('o', 's', '^', 'D'), strict=True):
        bins.plot(np.arange(len(TIMING)), y, marker=marker, markersize=4.5, linewidth=1.8, color=ARMS[arm][1])
    bins.set_xticks(np.arange(len(TIMING)), TIMING)
    bins.set_xlabel('Next-spike interval (ms)', fontsize=9, color=MUTED)
    bins.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    bins.set_ylim(0., max(1., 1.16 * np.nanmax(np.stack(list(timing.values())), initial=0)))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    legend.legend(handles, labels, loc='center', ncol=len(handles), frameon=False, fontsize=8.5)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .70, 'CIP 4 / V3A 4 · Four held-out folds · Fast pairs have a 1–2 ms preceding gap.',
                transform=footer.transAxes, ha='center', fontsize=9, color=MUTED)
    footer.text(.5, .30, 'The two complete extra inward waveforms have equal sampled charge. The later pulse requires silence through 12 ms.',
                transform=footer.transAxes, ha='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name('doublet_late_gain_validation.png')
    draw(json.loads(args.summary.read_text()), output)
    print(output)


if __name__ == '__main__':
    main()
