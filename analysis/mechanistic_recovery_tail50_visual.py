"""Compare recovery-tail timing and shorter intervals on the held-out trials."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import AREA, INK, MUTED, PercentFormatter, plt, short_interval_rate, style


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_recovery_tail50'
ARMS = {
    'recorded': ('Recorded', INK),
    'amplitude_only': ('Previous fixed waveform', '#a26637'),
    'split_tail': ('Redistributed charge', '#167b81'),
    'added_tail': ('Additional late charge', '#6755a5'),
    'selected': ('Training choice', '#b15077'),
}


def probability(counts, edges, lo, hi, at_risk=None):
    matrix = np.asarray(counts, dtype=float)
    i, j = (edges.index(edge) + 1 for edge in (lo, hi))
    denominator = matrix[..., 0 if at_risk is None else edges.index(at_risk) + 1:].sum(-1)
    return np.divide(100 * matrix[..., i:j].sum(-1), denominator,
                     out=np.full_like(denominator, np.nan), where=denominator > 0.)


def draw(report, output):
    edges = report['following_edges_ms']
    previous = report['preceding_edges_ms']
    intervals = [f'{a:g}–{b:g}' for a, b in zip(previous[:-1], previous[1:], strict=True)]
    ticks = [f'{name}\n{gap}' for name in AREA for gap in intervals]
    records = sorted(report['records'], key=lambda row: row['fold'])
    if report['status'] != 'complete' or [row['fold'] for row in records] != list(range(4)) or len(ticks) != 8:
        raise ValueError('Expected all four folds and two areas with four preceding gaps')
    recorded = dict(long_counts=report['real_long_counts'], history_events_per_unit_s=report['real_history_events_per_unit_s'])
    data = {'recorded': recorded, **{arm: report['overall'][arm] for arm in ARMS if arm != 'recorded'}}
    fig = plt.figure(figsize=(13.9, 7.9), layout='constrained', facecolor='white')
    fig.suptitle('Does a later recovery current restore spikes at 40–50 ms?', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.12, 1., 1., .19))
    panels = ((40, 50, None, 'A   Late next spike'), (20, 40, None, 'B   Earlier slow recovery'),
              (40, 50, 40, 'C   After 40 ms of silence'))
    for index, (lo, hi, risk, title) in enumerate(panels):
        ax = fig.add_subplot(grid[1 + index // 2, index % 2])
        style(ax, title, f'Next spike at {lo}–{hi} ms')
        for arm, row in data.items():
            label, color = ARMS[arm]
            values = probability(row['long_counts'], edges, lo, hi, risk).ravel()
            ax.plot(range(8), values, color=color, label=label, linewidth=1.8, marker='o', markersize=4.2)
        ax.set_xticks(range(8), ticks, fontsize=8)
        ax.axvline(3.5, color='#dce4ea', linewidth=1.)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        if index == 0:
            handles, labels = ax.get_legend_handles_labels()

    density = fig.add_subplot(grid[2, 1])
    style(density, 'D   All 2–5 ms intervals', 'Intervals per unit per second')
    width = .86 / len(data)
    for i, (arm, row) in enumerate(data.items()):
        _, color = ARMS[arm]
        center = np.arange(2) + (i - (len(data) - 1) / 2) * width
        bars = density.bar(center, short_interval_rate(row['history_events_per_unit_s']), width * .87, color=color)
        density.bar_label(bars, fmt='%.2f', fontsize=8, padding=3, color=INK)
    density.set_ylim(top=density.get_ylim()[1] * 1.1)
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    legend.legend(handles, labels, loc='center', ncol=len(handles), frameon=False, fontsize=9)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .75, 'CIP 4 / V3A 4 · Four held-out folds · Complete 50 ms follow-up · Preceding intervals in ms',
                transform=footer.transAxes, ha='center', fontsize=9, color=MUTED)
    footer.text(.5, .30, 'Both new waveforms add the same 40–50 ms lobe. The redistributed waveform has the original total nominal charge.',
                transform=footer.transAxes, ha='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name('recovery_tail50_validation.png')
    draw(json.loads(args.summary.read_text()), output)
    print(output)


if __name__ == '__main__':
    main()
