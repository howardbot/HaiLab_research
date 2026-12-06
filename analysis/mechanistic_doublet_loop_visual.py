"""Plot same-unit timing and the matched first-pair control for the local loop."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_doublet_loop'
INK = '#182f42'
MUTED = '#495968'
AREA = ('CIP', 'V3A')
ARMS = {
    'recorded': ('Recorded', INK),
    'inherited_interruption': ('Before delayed recovery', '#acbaca'),
    'prior_selected': ('Previous direct drive', '#4169a2'),
    'forward_only': ('Forward only', '#9c6549'),
    'closed_loop': ('First-pair loop', '#6f9692'),
    'repeated_loop': ('Repeated loop', '#167970'),
    'selected': ('Training-selected', '#a44370'),
}


def eligible_fraction(count, total):
    return np.divide(count, total, out=np.full_like(total, np.nan, dtype=float), where=total > 0.)


def style(ax, title, ylabel, xlabel=AREA):
    ax.set_title(title, loc='left', color=INK, weight='bold', pad=12)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_xticks(range(len(xlabel)), xlabel)
    ax.tick_params(axis='both', length=0, colors=INK)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#e3e9ee')
    ax.grid(axis='y', color='#e9eff4', zorder=0)
    ax.set_axisbelow(True)


def arm_bars(ax, distribution, digits):
    indices = np.arange(len(AREA))
    width = .85 / len(distribution)
    maximum = max(np.nanmax(values) for values in distribution.values())
    for idx, (arm, values) in enumerate(distribution.items()):
        label, color = ARMS[arm]
        center = indices + (idx - (len(distribution) - 1) / 2) * width
        bars = ax.bar(center, values, width *.86, color=color, label=label, zorder=2)
        ax.bar_label(bars, labels=[format(value, digits) if np.isfinite(value) else '—' for value in values],
                     padding=3, color=INK, fontsize=7.4)
    ax.set_ylim(0., maximum * 1.24 if maximum > 0. else 1.)
    ax.set_xlim(-.56, 1.56)


def matched_bars(ax, matched):
    total = np.asarray(matched['episodes'], dtype=float)
    shown = {
        'forward_only': ('Forward only', ARMS['forward_only'][1]),
        'closed_loop': ('Return enabled', ARMS['repeated_loop'][1]),
    }
    maximum = .0
    for index, (arm, (label, color)) in enumerate(shown.items()):
        count = np.asarray(matched[arm], dtype=float)
        if np.any((count < 0) | (count > total)):
            raise ValueError('Matched outcome counts exceed the common event total')
        value = 100. * eligible_fraction(count, total)
        maximum = max(maximum, np.nanmax(value, initial=0.))
        center = np.arange(len(AREA)) + (index - .5) * .29
        bars = ax.bar(center, np.nan_to_num(value), .25, color=color, label=label, zorder=2)
        labels = [f'{hit:g}/{n:g}' if n > 0. else '' for hit, n in zip(count, total, strict=True)]
        ax.bar_label(bars, labels=labels, padding=4, color=INK, fontsize=8)
    for idx in np.flatnonzero(total == 0.):
        ax.annotate('No episodes', (idx, 0.), xytext=(0., 4.), textcoords='offset points',
                    ha='center', color=MUTED, fontsize=8)
    ax.set_ylim(0., max(1., maximum * 1.35))
    ax.set_xlim(-.55, 1.55)
    ax.legend(loc='upper left', frameon=False, fontsize=8, ncol=2, handlelength=1.25, columnspacing=1.1)


def draw(report, output):
    matched = report['strict_matched']
    if (report['status'] != 'complete' or tuple(matched['area_order']) != AREA
            or {row['fold'] for row in report['records']} != set(range(4))):
        raise ValueError('Expected a complete four-fold CIP/V3A report with aligned matched counts')
    picks = [row['selected'] for row in sorted(report['records'], key=lambda row: row['fold'])]
    overall = report['overall']
    # Omit the selected duplicate when the same arm wins every fold.
    skip = 'selected' if len(set(picks)) == 1 else None
    arms = [name for name in ARMS if name != 'recorded' and name in overall and name != skip]
    recorded = np.asarray(report['real_following_counts'], dtype=float)
    probabilities = {'recorded': 100. * eligible_fraction(recorded[:, 4], recorded.sum(axis=1))}
    short_rates = {'recorded': np.asarray(report['real_history_events_per_unit_s'])[:, :, 1].sum(axis=1)}
    for arm in arms:
        probabilities[arm] = 100. * np.asarray(overall[arm]['following_fraction'])[:, 4]
        short_rates[arm] = np.asarray(overall[arm]['history_events_per_unit_s'])[:, :, 1].sum(axis=1)

    fig = plt.figure(figsize=(15.2, 5.7), layout='constrained', facecolor='white')
    fig.suptitle('Does local feedback restore a later spike after a fast pair?', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(3, 3, height_ratios=(.13, 1., .23), width_ratios=(1.30, 1., 1.30))
    legend = fig.add_subplot(grid[0, :])
    a, b, c = [fig.add_subplot(grid[1, idx]) for idx in range(3)]
    footer = fig.add_subplot(grid[2, :])
    legend.set_axis_off()
    footer.set_axis_off()

    style(a, 'A   Next spike at 10–20 ms', 'Share of eligible fast pairs')
    arm_bars(a, probabilities, '.1f')
    style(b, 'B   Matched first-pair episodes', 'Share with a next spike at 10–20 ms')
    matched_bars(b, matched)
    style(c, 'C   All 2–5 ms intervals', 'Intervals per unit per second')
    arm_bars(c, short_rates, '.2f')
    for ax in (a, b):
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    handles, labels = a.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=len(handles), frameon=False, fontsize=8.5,
                  handlelength=1.4, columnspacing=1.45)
    pick_label = (f'{ARMS[picks[0]][0]} in all four folds' if skip else
                  ' · '.join(ARMS[arm][0] for arm in picks))
    delays = report['config']['loop_delays_s']
    forward, deadline, back = (1000. * delays[name] for name in ('forward', 'relay_deadline', 'back'))
    footer.text(.5, .81, 'CIP 4 / V3A 4 · Four held-out folds · Fast pairs have 1–2 ms separation and complete 20 ms follow-up.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    footer.text(.5, .59, f'The forward pulse arrives at +{forward:g} ms. A same-area partner spike by +{deadline:g} ms '
                         f'starts a {back:g} ms return delay.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    footer.text(.5, .37, 'B shows weighted counts for the same episodes, with identical spike histories through the potential return.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    footer.text(.5, .15, f'Training choices by fold   {pick_label}', transform=footer.transAxes,
                ha='center', va='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    output = args.output or args.summary.with_name('doublet_loop_validation.png')
    draw(report, output)
    print(output)


if __name__ == '__main__':
    main()
