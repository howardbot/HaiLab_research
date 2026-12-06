"""Plot held-out 50–100 ms recovery and the short-interval guard."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import AREA, INK, MUTED, PercentFormatter, plt, short_interval_rate, style


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_persistent_recovery'
HORIZON_EDGES_MS = (20, 40, 50, 60, 80, 100)
TAIL_WINDOWS_MS = ((50, 60), (60, 80), (80, 100))
TREATMENTS = {
    'recorded': ('Recorded', INK, 'o', '-'),
    'prior_selected': ('Previous training choice', '#84909c', 'x', ':'),
    'added_tail': ('40–50 ms tail', '#a97630', 's', '-'),
    'transient_state': ('Transient, 7 ms decay', '#187b86', '^', '-'),
    'persistent_state': ('Persistent, equal peak', '#6d51a3', 'D', '-'),
    'equal_charge_state': ('Persistent, equal charge', '#688b48', 'v', '--'),
    'selected': ('New training choice', '#ac4c71', 'P', '--'),
}


def window_probability(counts, edges, lo, hi):
    values = np.asarray(counts, dtype=float)
    if values.shape != (2, 4, len(edges) + 1) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Expected nonnegative counts for two areas, four preceding gaps and complete outcome bins')
    start, end = (edges.index(ms) + 1 for ms in (lo, hi))
    anchors = values.sum(axis=-1)
    return np.divide(100. * values[..., start:end].sum(axis=-1), anchors,
                     out=np.full_like(anchors, np.nan), where=anchors > 0.)


def plot_lines(ax, series):
    for arm, values in series.items():
        label, color, marker, line = TREATMENTS[arm]
        ax.plot(np.arange(len(values)), values, label=label, color=color, marker=marker,
                linestyle=line, linewidth=1.8, markersize=4.5,
                markerfacecolor=color if arm == 'recorded' else 'white')
    ax.set_ylim(bottom=0.)
    ax.set_xlim(-.25, len(next(iter(series.values()))) - .75)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))


def draw(report, output):
    records = sorted(report['records'], key=lambda row: row['fold'])
    if report['status'] != 'complete' or [row['fold'] for row in records] != list(range(4)):
        raise ValueError('Expected four complete held-out folds')
    edges = tuple(report.get('horizon_edges_ms', HORIZON_EDGES_MS))
    if edges != HORIZON_EDGES_MS:
        raise ValueError('Expected complete 100 ms follow-up with 20, 40, 50, 60, 80 and 100 ms edges')
    prior_edges = tuple(report['preceding_edges_ms'])
    if prior_edges != (1, 2, 5, 10, 20):
        raise ValueError('Expected four preceding interval categories from 1 to 20 ms')
    gaps = [f'{a:g}–{b:g}' for a, b in zip(prior_edges[:-1], prior_edges[1:], strict=True)]
    choices = [row['selected'] for row in records]
    data = {'recorded': dict(horizon_counts=report['real_horizon_counts'],
                             history_events_per_unit_s=report['real_history_events_per_unit_s'])}
    data.update({arm: report['overall'][arm] for arm in TREATMENTS if arm != 'recorded'})
    if len(set(choices)) == 1:
        data.pop('selected')

    late = {arm: window_probability(row['horizon_counts'], edges, 50, 100) for arm, row in data.items()}
    fixed = ('recorded', 'added_tail', 'transient_state', 'persistent_state', 'equal_charge_state')
    shape = {arm: np.array([window_probability(data[arm]['horizon_counts'], edges, lo, hi)[1, 0]
                            for lo, hi in TAIL_WINDOWS_MS]) for arm in fixed}

    fig = plt.figure(figsize=(13.1, 7.8), layout='constrained', facecolor='white')
    fig.suptitle('Does sustained inward recovery restore spikes at 50–100 ms?',
                 color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.13, 1., 1., .22))
    upper = max(1., 1.15 * np.nanmax(np.stack(list(late.values())), initial=0.))
    for area, title in enumerate(('A   CIP by preceding interval', 'B   V3A by preceding interval')):
        ax = fig.add_subplot(grid[1, area])
        style(ax, title, 'Next spike at 50–100 ms')
        plot_lines(ax, {arm: values[area] for arm, values in late.items()})
        ax.set_xticks(range(len(gaps)), gaps)
        ax.set_xlabel('Preceding interval (ms)', color=MUTED, fontsize=9)
        ax.set_ylim(0., upper)
        if area == 0:
            handles, labels = ax.get_legend_handles_labels()

    ax = fig.add_subplot(grid[2, 0])
    style(ax, 'C   V3A after a fast pair', 'Next spike per eligible pair')
    plot_lines(ax, shape)
    ax.set_xticks(range(len(TAIL_WINDOWS_MS)), [f'{a}–{b}' for a, b in TAIL_WINDOWS_MS])
    ax.set_xlabel('Next-spike interval (ms)', color=MUTED, fontsize=9)

    density = fig.add_subplot(grid[2, 1])
    style(density, 'D   All 2–5 ms intervals', 'Intervals per unit per second')
    width = .88 / len(data)
    for i, (arm, row) in enumerate(data.items()):
        _, color, _, _ = TREATMENTS[arm]
        center = np.arange(2) + (i - (len(data) - 1) / 2.) * width
        bars = density.bar(center, short_interval_rate(row['history_events_per_unit_s']), width * .9, color=color)
        density.bar_label(bars, fmt='%.2f', fontsize=7.4, padding=3, color=INK)
    density.set_ylim(top=density.get_ylim()[1] * 1.13)

    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    legend.legend(handles, labels, loc='center', ncol=len(handles), frameon=False, fontsize=8.3,
                  handlelength=1.5, columnspacing=1.2)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .72, 'CIP 4 / V3A 4 · Four held-out folds · Complete 100 ms follow-up for panels A–C',
                transform=footer.transAxes, ha='center', fontsize=9, color=MUTED)
    footer.text(.5, .27, 'The slower waveform is compared at the same peak and separately at the same complete-pulse charge.',
                transform=footer.transAxes, ha='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name('persistent_recovery_validation.png')
    draw(json.loads(args.summary.read_text()), output)
    print(output)


if __name__ == '__main__':
    main()
