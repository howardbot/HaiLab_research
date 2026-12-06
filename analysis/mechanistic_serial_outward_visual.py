"""Plot short-interval density and late firing across outward conductance arms."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import (AREA, INK, MUTED, PercentFormatter, late_probabilities,
                                              plt, short_interval_rate, style)


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_serial_outward'
TREATMENTS = {
    'recorded': ('Recorded', INK),
    'prior_selected': ('Previous training choice', '#6686af'),
    'fixed_window': ('Recovery pulse cap', '#8c899e'),
    'serial_shunt': ('Serial-gap shunt', '#167b81'),
    'serial_and_quiet_shunt': ('Serial and long-gap shunt', '#b47830'),
    'selected': ('New training choice', '#a15080'),
}


def draw_bars(ax, values, digits, *, annotate=True):
    width = .88 / len(values)
    for index, (arm, measurements) in enumerate(values.items()):
        label, color = TREATMENTS[arm]
        offset = (index - (len(values) - 1) / 2) * width
        bars = ax.bar(np.arange(len(measurements)) + offset, np.nan_to_num(measurements), width * .87,
                      color=color, label=label, zorder=2)
        if annotate:
            labels = [format(value, digits) if np.isfinite(value) else '—' for value in measurements]
            ax.bar_label(bars, labels=labels, padding=3.5, color=INK, fontsize=8)


def draw_sequences(ax, report, arms):
    classes = ('2–5', '5–10', '≥50')
    labels = tuple(report['sequence_labels'])
    indices = [labels.index(label) for label in classes]
    recorded = np.asarray(report['real_sequence_rates'], dtype=float)
    if recorded.shape != (len(AREA), len(labels)) or not np.isfinite(recorded).all():
        raise ValueError('Expected recorded sequence rates by area and preceding gap')
    values = {}
    for arm in arms:
        rates = np.asarray(report['overall'][arm]['sequence_rates'], dtype=float)
        if rates.shape != recorded.shape or not np.isfinite(rates).all():
            raise ValueError(f'Expected finite sequence rates with matching bins for {arm}')
        values[arm] = (rates - recorded)[:, indices].ravel()

    style(ax, 'D   Excess 2–5 ms intervals by preceding gap', 'Difference from recorded (intervals/unit/s)')
    draw_bars(ax, values, '.2f', annotate=False)
    ax.set_xticks(range(2 * len(classes)), [f'{area}\n{gap} ms' for area in AREA for gap in classes])
    ax.set_xlim(-.55, 2 * len(classes) - .45)
    ax.axhline(0., color=MUTED, linewidth=.8)
    ax.axvline(len(classes) - .5, color='#e1e7ee', linewidth=.8)


def draw(report, output):
    ordered = sorted(report['records'], key=lambda record: record['fold'])
    if report['status'] != 'complete' or [record['fold'] for record in ordered] != list(range(4)):
        raise ValueError('Expected a complete four-fold comparison')
    choices = [record['selected'] for record in ordered]
    arms = list(TREATMENTS)[1:]
    if len(set(choices)) == 1 and choices[0] in arms:
        arms.remove('selected')

    late = {'recorded': late_probabilities(report['real_history_counts'])}
    short = {'recorded': short_interval_rate(report['real_history_events_per_unit_s'])}
    for arm in arms:
        data = report['overall'][arm]
        late[arm] = late_probabilities(data['history_counts'])
        short[arm] = short_interval_rate(data['history_events_per_unit_s'])
    late_ylim = max(1., 1.25 * np.nanmax(np.stack(list(late.values()))))
    short_ylim = max(.1, 1.25 * np.max(np.stack(list(short.values()))))

    fig = plt.figure(figsize=(12.6, 7.7), layout='constrained', facecolor='white')
    fig.suptitle('Short spike intervals and late recovery after a brief outward conductance',
                 color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.12, 1., 1., .18))
    first, second = [fig.add_subplot(grid[1, index]) for index in range(2)]
    early = fig.add_subplot(grid[2, 0])
    draw_sequences(fig.add_subplot(grid[2, 1]), report, arms)

    for index, (ax, title) in enumerate(((first, 'A   After a 1–2 ms interval'), (second, 'B   After a 2–5 ms interval'))):
        style(ax, title, 'Next spike at 10–20 ms')
        draw_bars(ax, {arm: measured[:, index] for arm, measured in late.items()}, '.1f')
        ax.set_ylim(0., late_ylim)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    style(early, 'C   All 2–5 ms intervals', 'Intervals per unit per second')
    draw_bars(early, short, '.2f')
    early.set_ylim(0., short_ylim)

    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles, labels = first.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=len(handles), frameon=False, fontsize=9,
                  handlelength=1.3, columnspacing=1.3)

    footer = fig.add_subplot(grid[-1, :])
    footer.set_axis_off()
    footer.text(.5, .76, 'CIP 4 / V3A 4 · Four held-out folds · A and B require 20 ms of follow-up.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    footer.text(.5, .48, 'The serial shunt follows a 2–10 ms gap. The second shunt arm also follows gaps of at least 50 ms.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    picks = ' · '.join(TREATMENTS[arm][0] for arm in choices)
    footer.text(.5, .20, f'Training choices by fold   {picks}', transform=footer.transAxes,
                ha='center', va='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    output = args.output or args.summary.with_name('serial_outward_validation.png')
    draw(report, output)
    print(output)


if __name__ == '__main__':
    main()
