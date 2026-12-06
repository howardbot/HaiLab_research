"""Plot gap-scaled slow recovery, its timing profile, and short intervals."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from mechanistic_doublet_memory_visual import AREA, INK, MUTED, PercentFormatter, plt, short_interval_rate, style
from mechanistic_slow_recovery_visual import PRECEDING_EDGES, TIMING_EDGES, rates


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_adaptive_recovery'
MODELS = {
    'recorded': ('Recorded', INK, 'o'),
    'prior_selected': ('Previous training choice', '#7c8798', 'v'),
    'extended_shunt': ('No slow pulse', '#adb8c5', 's'),
    'broad_slow': ('Fixed slow pulse', '#b27135', 'D'),
    'amplitude_only': ('Gap-scaled peak', '#6656a5', '^'),
    'history_timed': ('Gap-scaled peak and rise', '#147b76', 'P'),
    'selected': ('New training choice', '#a34c71', 'X'),
}
FIXED = ('recorded', 'extended_shunt', 'broad_slow', 'amplitude_only', 'history_timed')
LINESTYLES = {'prior_selected': 'None', 'selected': '--'}


def groups(ax, series, labels, decimals):
    x = np.arange(len(labels))
    width = .86 / len(series)
    for i, (arm, values) in enumerate(series.items()):
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(x + offset, np.nan_to_num(values), width * .87, color=MODELS[arm][1], zorder=2)
        annotations = [f'{value:.{decimals}f}' if np.isfinite(value) else '—' for value in values]
        ax.bar_label(bars, labels=annotations, fontsize=8, color=INK, padding=3)
    ax.set_xticks(x, labels)
    ax.set_xlim(-.53, len(labels) - .47)
    ax.set_ylim(0., max(.1, 1.24 * np.nanmax(np.stack(list(series.values())), initial=0.)))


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
            **{arm: rates(overall[arm]['long_counts'], edges) for arm in MODELS if arm != 'recorded'}}
    short = {'recorded': short_interval_rate(report['real_history_events_per_unit_s']),
             **{arm: short_interval_rate(overall[arm]['history_events_per_unit_s']) for arm in MODELS if arm != 'recorded'}}

    fig = plt.figure(figsize=(13.9, 8.0), layout='constrained', facecolor='white')
    fig.suptitle('History-dependent slow recovery and the next spike', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.16, 1., 1., .21))
    strata = [f'{lo}–{hi}' for lo, hi in zip(PRECEDING_EDGES[:-1], PRECEDING_EDGES[1:], strict=True)]
    x = np.arange(len(strata))
    upper_keys = (*FIXED, 'selected')
    upper = max(1., 1.16 * np.nanmax(np.stack([long[arm] for arm in upper_keys]).sum(axis=-1), initial=0.))
    for i, area in enumerate(AREA):
        panel = fig.add_subplot(grid[1, i])
        style(panel, f'{"AB"[i]}   {area} next spike at 20–40 ms', 'Share of eligible intervals')
        for arm in upper_keys:
            _, color, marker = MODELS[arm]
            panel.plot(x, long[arm][i].sum(axis=-1), color=color, marker=marker, markersize=5,
                       markerfacecolor=color if arm == 'recorded' else 'white',
                       linewidth=2., linestyle=LINESTYLES.get(arm, '-'))
        panel.set_xticks(x, strata)
        panel.set_xlim(-.18, len(strata) - .82)
        panel.set_ylim(0., upper)
        panel.set_xlabel('Previous interval (ms)', fontsize=9, color=MUTED)
        panel.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    timing = fig.add_subplot(grid[2, 0])
    style(timing, 'C   V3A timing after a 1–2 ms pair', 'Share of eligible pairs')
    subwindows = [f'{lo}–{hi}' for lo, hi in zip(TIMING_EDGES[:-1], TIMING_EDGES[1:], strict=True)]
    groups(timing, {arm: long[arm][1, 0] for arm in FIXED}, subwindows, 1)
    timing.set_xlabel('Next-spike interval (ms)', fontsize=9, color=MUTED)
    timing.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    guard = fig.add_subplot(grid[2, 1])
    style(guard, 'D   All 2–5 ms intervals', 'Intervals per unit per second')
    groups(guard, short, AREA, 2)

    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles = [Line2D([0], [0], label=label, color=color, marker=marker, markersize=4.6,
                      markerfacecolor=color if arm == 'recorded' else 'white',
                      linewidth=2., linestyle=LINESTYLES.get(arm, '-'))
               for arm, (label, color, marker) in MODELS.items()]
    legend.legend(handles=handles, loc='center', ncol=len(handles), frameon=False, fontsize=8.8,
                  columnspacing=1.4, handlelength=1.4)
    note = fig.add_subplot(grid[3, :])
    note.set_axis_off()
    note.text(.5, .71, 'CIP 4 / V3A 4 · Four reused trial folds · Panels A–C require 50 ms of complete follow-up.',
              transform=note.transAxes, ha='center', fontsize=9, color=MUTED)
    note.text(.5, .28, 'Gap-scaled variants share a 20 ms silent interval, pulse peak, duration and full-pulse charge.',
              transform=note.transAxes, ha='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name('adaptive_recovery_validation.png')
    draw(json.loads(args.summary.read_text()), output)
    print(output)


if __name__ == '__main__':
    main()
