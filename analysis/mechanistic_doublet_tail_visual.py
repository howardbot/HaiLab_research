"""Plot late timing, short intervals and the matched tail-cut comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import (AREA, INK, MUTED, PercentFormatter, late_probabilities,
                                              plt, short_interval_rate, style)


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_doublet_tail'
TREATMENTS = {
    'recorded': ('Recorded', INK),
    'prior_selected': ('Previous training choice', '#6686af'),
    'spike_trace': ('Persistent pulse', '#c87a4a'),
    'fixed_window': ('10 ms pulse cap', '#8c899e'),
    'cut_tail': ('Cut at next spike', '#167b81'),
    'selected': ('New training choice', '#a15080'),
}


def draw_bars(ax, values, digits, labels=None):
    width = min(.29, .9 / len(values))
    for index, (arm, measured) in enumerate(values.items()):
        label, color = TREATMENTS[arm]
        offset = (index - (len(values) - 1) / 2) * width
        bars = ax.bar(np.arange(len(AREA)) + offset, np.nan_to_num(measured), width * .86,
                      color=color, label=label, zorder=2)
        bar_labels = (labels[arm] if labels else
                      [format(value, digits) if np.isfinite(value) else '—' for value in measured])
        ax.bar_label(bars, labels=bar_labels, padding=3.5, color=INK, fontsize=8)


def matched_proportions(strict):
    counts = {name: np.asarray(strict[name], dtype=float) for name in ('episodes', 'persistent', 'cut', 'both')}
    total = counts['episodes']
    invalid = any(row.shape != (2,) or not np.isfinite(row).all() or (row < 0.).any() or (row > total).any()
                  for row in counts.values())
    if invalid or (counts['both'] > np.minimum(counts['persistent'], counts['cut'])).any():
        raise ValueError('Invalid matched cut counts')
    proportions, annotation = {}, {}
    for arm, key in (('spike_trace', 'persistent'), ('cut_tail', 'cut')):
        count = counts[key]
        proportions[arm] = np.divide(100. * count, total, out=np.full_like(total, np.nan), where=total > 0)
        annotation[arm] = [f'{k:g}/{n:g}' if n else '—' for k, n in zip(count, total, strict=True)]
    return proportions, annotation


def draw(report, output):
    records = report['records']
    if report['status'] != 'complete' or sorted(record['fold'] for record in records) != list(range(4)):
        raise ValueError('Expected a complete four-fold comparison')
    choices = [record['selected'] for record in sorted(records, key=lambda row: row['fold'])]
    arms = list(TREATMENTS)[1:]
    if len(set(choices)) == 1 and choices[0] in arms:
        arms.remove('selected')

    late = {'recorded': late_probabilities(report['real_history_counts'])}
    early = {'recorded': short_interval_rate(report['real_history_events_per_unit_s'])}
    for arm in arms:
        data = report['overall'][arm]
        late[arm] = late_probabilities(data['history_counts'])
        early[arm] = short_interval_rate(data['history_events_per_unit_s'])
    late_ylim = max(1., 1.22 * np.nanmax(np.stack(list(late.values()))))
    early_ylim = max(.1, 1.22 * np.max(np.stack(list(early.values()))))

    fig = plt.figure(figsize=(12.6, 7.6), layout='constrained', facecolor='white')
    fig.suptitle('Does ending the recovery current limit short spike intervals?', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.12, 1., 1., .21))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    first = fig.add_subplot(grid[1, 0])
    second = fig.add_subplot(grid[1, 1], sharey=first)
    short = fig.add_subplot(grid[2, 0])
    matched = fig.add_subplot(grid[2, 1])

    for index, (ax, title) in enumerate(((first, 'A   After a 1–2 ms interval'), (second, 'B   After a 2–5 ms interval'))):
        style(ax, title, 'Next spike at 10–20 ms')
        draw_bars(ax, {arm: values[:, index] for arm, values in late.items()}, '.1f')
        ax.set_ylim(0., late_ylim)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    style(short, 'C   All 2–5 ms intervals', 'Intervals per unit per second')
    draw_bars(short, early, '.2f')
    short.set_ylim(0., early_ylim)

    style(matched, 'D   After the first matched reset', 'Next spike at 2–5 ms')
    values, labels = matched_proportions(report['strict_cut'])
    draw_bars(matched, values, '.1f', labels)
    max_fraction = np.nan_to_num(np.stack(list(values.values()))).max()
    matched.set_ylim(0., max(1., 1.26 * max_fraction))
    matched.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    handles, legend_labels = first.get_legend_handles_labels()
    legend.legend(handles, legend_labels, loc='center', ncol=len(handles), frameon=False, fontsize=9,
                  handlelength=1.35, columnspacing=1.55)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .77, 'CIP 4 / V3A 4 · Four held-out folds · A and B use anchors with 20 ms of follow-up.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    footer.text(.5, .44, 'D uses condition-weighted events with matching spike histories through the first reset.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    pick_labels = ' · '.join(TREATMENTS[arm][0] for arm in choices)
    footer.text(.5, .11, f'Training choices by fold   {pick_labels}', transform=footer.transAxes,
                ha='center', va='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    output = args.output or args.summary.with_name('doublet_tail_validation.png')
    draw(report, output)
    print(output)


if __name__ == '__main__':
    main()
