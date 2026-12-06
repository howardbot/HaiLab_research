"""Plot short intervals and retained 50–100 ms firing after outward feedback."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import AREA, INK, MUTED, PercentFormatter, plt, short_interval_rate, style
from mechanistic_persistent_recovery_visual import HORIZON_EDGES_MS, window_probability


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_postreturn_recovery'
TREATMENTS = {
    'recorded': ('Recorded', INK, 'o', '-'),
    'prior_selected': ('Previous training choice', '#87949f', 'x', ':'),
    'added_tail': ('40–50 ms tail', '#a5743c', 's', ':'),
    'equal_charge_state': ('Persistent, equal charge', '#755ba1', 'D', '--'),
    'return_shunt': ('Shunt after first return', '#207b89', '^', '-'),
    'chain_shunt': ('Shunt through short sequence', '#5b853f', 'v', '-'),
    'selected': ('New training choice', '#b24f71', 'P', '--'),
}


def matched_short(report):
    """Use the common first late return for both arms and the frozen comparator."""
    if tuple(report['matched_edges_ms']) != (2, 5, 10, 20):
        raise ValueError('Matched event bins must include 2–5 ms')
    directions = tuple(report['matched_directions'])
    if directions != ('control', 'treatment'):
        raise ValueError('Expected control and treatment rows in matched event arrays')
    rows = {key: np.asarray(report['matched'][key], dtype=float) for key in ('return_shunt', 'chain_shunt')}
    for array in rows.values():
        if array.shape != (2, 2, 5) or not np.isfinite(array).all() or (array < 0.).any():
            raise ValueError('Expected nonnegative matched counts by side, area and outcome')
        np.testing.assert_array_equal(array[0].sum(axis=-1), array[1].sum(axis=-1))
    np.testing.assert_array_equal(rows['return_shunt'][0], rows['chain_shunt'][0])
    grouped = {'equal_charge_state': rows['return_shunt'][0], **{key: value[1] for key, value in rows.items()}}
    result = {}
    for key, cells in grouped.items():
        denominator, count = cells.sum(axis=-1), cells[:, 1]
        rate = np.divide(100. * count, denominator, where=denominator > 0., out=np.full(2, np.nan))
        labels = [f'{a:g}/{b:g}' if b > 0. else '—' for a, b in zip(count, denominator, strict=True)]
        result[key] = rate, labels
    return result


def bars(ax, columns):
    width = .89 / len(columns)
    for index, (key, (values, labels)) in enumerate(columns.items()):
        label, color, _, _ = TREATMENTS[key]
        center = np.arange(len(AREA)) + (index - (len(columns) - 1) / 2.) * width
        frame = ax.bar(center, np.nan_to_num(values), width * .88, label=label, color=color)
        ax.bar_label(frame, labels=labels, fontsize=8, padding=3, color=INK)
    upper = max(float(np.nanmax(values, initial=0.)) for values, _ in columns.values())
    ax.set_ylim(0., max(.01, upper * 1.24))


def draw(report, output):
    records = sorted(report['records'], key=lambda row: row['fold'])
    if report['status'] != 'complete' or [row['fold'] for row in records] != list(range(4)):
        raise ValueError('Expected four complete held-out folds')
    edges = tuple(report['horizon_edges_ms'])
    if edges != HORIZON_EDGES_MS:
        raise ValueError('Expected complete 100 ms follow-up')
    prior_edges = tuple(report['preceding_edges_ms'])
    if prior_edges != (1, 2, 5, 10, 20):
        raise ValueError('Expected four preceding interval categories from 1 to 20 ms')
    gaps = [f'{a:g}–{b:g}' for a, b in zip(prior_edges[:-1], prior_edges[1:], strict=True)]
    choices = [row['selected'] for row in records]
    data = {'recorded': dict(horizon_counts=report['real_horizon_counts'],
                             history_events_per_unit_s=report['real_history_events_per_unit_s'])}
    data.update({key: report['overall'][key] for key in TREATMENTS if key != 'recorded'})
    if len(set(choices)) == 1 and choices[0] in data:
        data.pop('selected')

    fig = plt.figure(figsize=(13., 7.9), layout='constrained', facecolor='white')
    fig.suptitle('Can outward feedback limit short intervals after recovery?', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.12, 1., 1., .2))
    overall = fig.add_subplot(grid[1, 0])
    style(overall, 'A   All 2–5 ms intervals', 'Intervals per unit per second')
    density = {key: short_interval_rate(row['history_events_per_unit_s']) for key, row in data.items()}
    bars(overall, {key: (values, [f'{val:.2f}' for val in values]) for key, values in density.items()})

    first = fig.add_subplot(grid[1, 1])
    style(first, 'B   Immediately after the first qualifying return', 'Next spike at 2–5 ms')
    bars(first, matched_short(report))
    first.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    late = {key: window_probability(row['horizon_counts'], edges, 50, 100) for key, row in data.items()}
    upper = max(1., 1.15 * np.nanmax(np.stack(list(late.values())), initial=0.))
    for area, title in enumerate(('C   CIP late recovery', 'D   V3A late recovery')):
        axis = fig.add_subplot(grid[2, area])
        style(axis, title, 'Next spike at 50–100 ms')
        for key, values in late.items():
            _, color, marker, line = TREATMENTS[key]
            axis.plot(range(len(gaps)), values[area], color=color, marker=marker, linestyle=line,
                      linewidth=1.8, markersize=4.5, markerfacecolor=color if key == 'recorded' else 'white')
        axis.set_xticks(range(len(gaps)), gaps)
        axis.set_xlabel('Preceding interval (ms)', color=MUTED, fontsize=9)
        axis.set_xlim(-.25, len(gaps) - .75)
        axis.set_ylim(0., upper)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles, labels = overall.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=min(len(handles), 4), frameon=False,
                  fontsize=8.7, handlelength=1.5, columnspacing=2.)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .72, 'CIP 4 / V3A 4 · Four held-out folds · Panels C and D require complete 100 ms follow-up.',
                transform=footer.transAxes, ha='center', fontsize=9, color=MUTED)
    footer.text(.5, .28, 'Panel B shows weighted counts after the first state-terminating spike, with matching histories before the planned shunt.',
                transform=footer.transAxes, ha='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name('postreturn_recovery_validation.png')
    draw(json.loads(args.summary.read_text()), output)
    print(output)


if __name__ == '__main__':
    main()
