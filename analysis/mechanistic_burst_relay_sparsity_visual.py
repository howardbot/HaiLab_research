"""Plot joint short-interval and peer-timing fit across paired recordings."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import INK, MUTED, plt
from mechanistic_postreturn_transfer_visual import PAIRS


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_burst_relay_sparsity'
AREAS = ('CIP', 'V3A')
STYLES = {
    'recorded': ('Recorded', INK, '*'),
    'equal_charge_state': ('Baseline', '#7e8994', 'x'),
    'fast_packet': ('Same-cell current', '#17817e', 'D'),
    'relay_packet': ('Broad strong relay', '#7862a6', '^'),
    'sparse_strong': ('Sparse strong relay', '#b75d24', 'o'),
    'broad_weak': ('Broad weak relay', '#2369a2', 's'),
    'weak_forward': ('Weak forward, full return', '#aa4071', 'P'),
    'silent_forward': ('Silent forward, full return', '#547136', 'h'),
}


def measurements(report):
    """Read short interval rates and peer excess per 1,000 in shared area order."""
    if report['status'] != 'complete':
        raise ValueError('Expected a completed relay sparsity summary')
    arms = tuple(STYLES)
    if tuple(report['config']['arms']) != arms:
        raise ValueError('Expected all eight experiment arms in their original order')
    if tuple(report['config']['lag_ms']) != (1.2, 2.7):
        raise ValueError('Expected same-area peer excess at 1.2–2.7 ms')
    pairs = [report['pairs'][pair]['points'] for pair in PAIRS]
    short = np.asarray([[row[arm]['short_rate'] for row in pairs] for arm in arms], dtype=float)
    excess = np.asarray([[row[arm]['peer_excess'] for row in pairs] for arm in arms], dtype=float)
    if (short.shape != (len(arms), len(PAIRS), len(AREAS)) or excess.shape != short.shape
            or not np.isfinite(short).all() or np.any(short < 0.) or not np.isfinite(excess).all()):
        raise ValueError('Expected finite rates and peer excess for every arm, pair and area')
    return arms, short, excess


def decorate(axis, area, title, xlim, ylim, nonlinear):
    axis.set_title(title, loc='left', fontsize=11, weight='bold', color=INK, pad=7)
    axis.set_xlim(xlim)
    axis.set_ylim(ylim)
    axis.set_axisbelow(True)
    axis.grid(linestyle='-', color='#edf0f2', linewidth=.8)
    axis.tick_params(axis='both', length=0, labelsize=8.2, colors=MUTED, labelbottom=area == 1)
    axis.spines[['top', 'right']].set_visible(False)
    axis.spines[['bottom', 'left']].set_color('#d9e1e6')
    if nonlinear:
        axis.set_yscale('symlog', linthresh=10., linscale=.9)
        marks = (-100, -30, -10, -5, 0, 5, 10, 30, 100, 300, 1000)
        shown = [mark for mark in marks if ylim[0] <= mark <= ylim[1]]
        axis.set_yticks(shown, [str(mark) for mark in shown])
        axis.set_ylim(ylim)


def draw(arms, short, excess, output):
    """Show the raw two-metric target and model points on identical axes in every panel."""
    nonlinear = max(np.max(excess), -np.min(excess)) > 20.
    xlim = (-.16, 1.055 * max(1., float(np.max(short))))
    lower, upper = min(float(np.min(excess)), 0.), max(float(np.max(excess)), 2.)
    ylim = (lower * 1.16 - .85, upper * 1.16 + .85)
    fig = plt.figure(figsize=(13.6, 6.7), layout='constrained', facecolor='white')
    fig.suptitle('Short spike intervals and same-area peer timing', fontsize=18, weight='bold', color=INK)
    grid = fig.add_gridspec(4, len(PAIRS), height_ratios=(.25, 1., 1., .25))
    observed = arms.index('recorded')
    for column, pair in enumerate(PAIRS):
        for area, name in enumerate(pair.split('/')):
            axis = fig.add_subplot(grid[area + 1, column])
            decorate(axis, area, name.replace('_', ' '), xlim, ylim, nonlinear)
            if column:
                axis.tick_params(labelleft=False)
            else:
                axis.set_ylabel('Peer spikes above shift\nper 1,000 opportunities', color=MUTED, fontsize=9)
            axis.axvline(short[observed, column, area], linestyle='--', color='#9aa7b3', linewidth=.9, zorder=1)
            axis.axhline(excess[observed, column, area], linestyle='--', color='#9aa7b3', linewidth=.9, zorder=1)
            for index, arm in enumerate(arms):
                label, color, marker = STYLES[arm]
                x, y = short[index, column, area], excess[index, column, area]
                size = 125 if arm == 'recorded' else 57
                scatter = dict(s=size, marker=marker, c=color, label=label, linewidths=.7,
                               zorder=5 if arm == 'recorded' else 4)
                if marker != 'x':
                    scatter['edgecolors'] = 'white'
                axis.scatter(x, y, **scatter)

    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles, labels = axis.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=4, frameon=False, fontsize=9.2, columnspacing=1.6)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .82, '2–5 ms intervals per unit per second', transform=footer.transAxes, ha='center',
                fontsize=10.2, color=INK)
    footer.text(.5, .42, 'Peer spikes 1.2–2.7 ms after a spike preceded by a gap ≥8 ms, above the same-condition trial shift.',
                transform=footer.transAxes, ha='center', fontsize=8.8, color=MUTED)
    footer.text(.5, .10, 'The observed target is marked by a star in each panel.'
                + (' Peer axis is linear through ±10 and logarithmic beyond.' if nonlinear else ''),
                transform=footer.transAxes, ha='center', fontsize=8.8, color=MUTED)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name('burst_relay_sparsity_validation.png')
    draw(*measurements(json.loads(args.summary.read_text())), output)
    print(output)


if __name__ == '__main__':
    main()
