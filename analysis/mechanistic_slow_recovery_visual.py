"""Plot the 20–40 ms recovery comparison and the short-interval guard."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import AREA, INK, MUTED, PercentFormatter, plt, short_interval_rate, style


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_slow_recovery'
ARMS = {
    'recorded': ('Recorded', INK, 'o'),
    'extended_shunt': ('Baseline', '#aa723e', 's'),
    'pair_slow': ('Doublet-only recovery', '#217c8e', '^'),
    'broad_slow': ('Broader recovery', '#7855a1', 'D'),
    'prior_selected': ('Previous training choice', '#8799ad', 'v'),
    'selected': ('New training choice', '#a14e72', 'P'),
}
PRECEDING_EDGES = (1, 2, 5, 10, 20)
TIMING_EDGES = (20, 25, 30, 40)


def rates(counts, edges):
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (2, 4, len(edges) + 1) or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Expected finite non-negative counts by area, prior interval and next interval')
    cuts = [edges.index(edge) + 1 for edge in TIMING_EDGES]
    numerators = np.stack([counts[..., lo:hi].sum(axis=-1) for lo, hi in zip(cuts[:-1], cuts[1:], strict=True)], axis=-1)
    total = counts.sum(axis=-1, keepdims=True)
    return np.divide(100. * numerators, total, out=np.full_like(numerators, np.nan), where=total > 0.)


def bars(ax, series, labels, digits):
    width = .86 / len(series)
    x = np.arange(len(labels))
    for i, (arm, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        label, color, _ = ARMS[arm]
        patches = ax.bar(x + offset, np.nan_to_num(values), width * .88, color=color, label=label, zorder=2)
        values_text = [format(value, digits) if np.isfinite(value) else '—' for value in values]
        ax.bar_label(patches, labels=values_text, fontsize=8, color=INK, padding=3)
    ax.set_xticks(x, labels)
    ax.set_xlim(-.54, len(labels) - .46)
    ax.set_ylim(0., max(.01, 1.25 * np.nanmax(np.stack(list(series.values())), initial=0)))


def draw(report, output):
    folds = sorted(report['records'], key=lambda row: row['fold'])
    if report['status'] != 'complete' or [row['fold'] for row in folds] != list(range(4)):
        raise ValueError('Expected four complete holdout folds')
    if tuple(report['preceding_edges_ms']) != PRECEDING_EDGES:
        raise ValueError('Unexpected preceding intervals')
    edges = report['following_edges_ms']
    if edges != sorted(set(edges)) or not set(TIMING_EDGES).issubset(edges):
        raise ValueError('Unexpected next-spike bins')
    overall = report['overall']
    long = {'recorded': rates(report['real_long_counts'], edges),
            **{arm: rates(overall[arm]['long_counts'], edges) for arm in ARMS if arm != 'recorded'}}
    short = {'recorded': short_interval_rate(report['real_history_events_per_unit_s']),
             **{arm: short_interval_rate(overall[arm]['history_events_per_unit_s']) for arm in ARMS if arm != 'recorded'}}

    fig = plt.figure(figsize=(12.9, 7.6), layout='constrained', facecolor='white')
    fig.suptitle('Slow inward recovery and the next spike at 20–40 ms', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.15, 1., 1., .22))
    starts = [f'{lo}–{hi}' for lo, hi in zip(PRECEDING_EDGES[:-1], PRECEDING_EDGES[1:], strict=True)]
    x = np.arange(len(starts))
    upper = max(1., 1.15 * np.nanmax(np.stack(list(long.values())).sum(axis=-1), initial=0))
    # Reserve the earlier training choice for the short-interval guard.
    fixed = ('recorded', 'extended_shunt', 'pair_slow', 'broad_slow')
    handles = []
    for region, region_name in enumerate(AREA):
        ax = fig.add_subplot(grid[1, region])
        style(ax, f'{"AB"[region]}   {region_name} next spike at 20–40 ms', 'Share of eligible intervals')
        for arm in (*fixed, 'selected'):
            label, color, marker = ARMS[arm]
            line, = ax.plot(x, long[arm][region].sum(axis=-1), marker=marker, color=color, label=label,
                            linewidth=2.0, linestyle='--' if arm == 'selected' else '-',
                            markerfacecolor=color if arm == 'recorded' else 'white', markersize=5)
            if region == 0:
                handles.append(line)
        ax.set_xticks(x, starts)
        ax.set_xlim(-.2, 3.2)
        ax.set_ylim(0., upper)
        ax.set_xlabel('Previous interval (ms)', fontsize=9, color=MUTED)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    shape = fig.add_subplot(grid[2, 0])
    style(shape, 'C   V3A timing after a 1–2 ms pair', 'Share of eligible pairs')
    bins = [f'{lo}–{hi}' for lo, hi in zip(TIMING_EDGES[:-1], TIMING_EDGES[1:], strict=True)]
    bars(shape, {arm: long[arm][1, 0] for arm in fixed}, bins, '.1f')
    shape.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    shape.set_xlabel('Next-spike interval (ms)', fontsize=9, color=MUTED)

    guard = fig.add_subplot(grid[2, 1])
    style(guard, 'D   All 2–5 ms intervals', 'Intervals per unit per second')
    bars(guard, short, AREA, '.2f')
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    short_patches, _ = guard.get_legend_handles_labels()
    handles.insert(-1, short_patches[-2])
    legend.legend(handles=handles, loc='center', ncol=len(handles), frameon=False, fontsize=9,
                  columnspacing=1.3, handlelength=1.4)
    note = fig.add_subplot(grid[3, :])
    note.set_axis_off()
    note.text(.5, .72, 'CIP 4 / V3A 4 · Four reused trial folds · Panels A–C require 50 ms of complete follow-up.',
              transform=note.transAxes, ha='center', fontsize=9, color=MUTED)
    note.text(.5, .31, 'Slow current starts after 20 ms of silence. Broader recovery covers previous intervals from 1 to 20 ms.',
              transform=note.transAxes, ha='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name('slow_recovery_validation.png')
    draw(json.loads(args.summary.read_text()), output)
    print(output)


if __name__ == '__main__':
    main()
