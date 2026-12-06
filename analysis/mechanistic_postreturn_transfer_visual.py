"""Plot short- and late-interval transfer across four CIP/V3A recording pairs."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import INK, MUTED, MaxNLocator, PercentFormatter, plt
from mechanistic_persistent_recovery_visual import HORIZON_EDGES_MS, window_probability


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_postreturn_transfer'
PAIRS = ('CIP_1/V3A_3', 'CIP_2/V3A_2', 'CIP_3/V3A_1', 'CIP_4/V3A_4')
ARMS = {
    'recorded': ('Recorded', INK),
    'added_tail': ('40–50 ms tail', '#b68547'),
    'equal_charge_state': ('Equal-charge recovery', '#75609c'),
    'chain_shunt': ('Recovery + chain shunt', '#248478'),
}


def measured(rows):
    """Compute the two summaries on the same area and arm ordering."""
    rate, late = {}, {}
    for arm in ARMS:
        data = [row['recorded'] if arm == 'recorded' else row['arms'][arm] for row in rows]
        rates = np.asarray([row['short_rate'] for row in data], dtype=float)
        if rates.shape != (len(rows), 2) or not np.isfinite(rates).all() or (rates < 0).any():
            raise ValueError('Expected a finite nonnegative short-interval rate for each area and pair')
        rate[arm] = rates
        late[arm] = np.stack([window_probability(row['horizon_counts'], HORIZON_EDGES_MS, 50, 100)[:, 0]
                              for row in data])
    return rate, late


def plot_panels(axis, series, area, rows, development, title, probability):
    axis.set_title(title, loc='left', fontsize=12, weight='bold', color=INK, pad=9)
    axis.set_ylabel('Share of eligible spikes' if probability else 'Intervals per unit per second',
                    color=MUTED, fontsize=9)
    axis.spines[['top', 'right', 'left']].set_visible(False)
    axis.spines['bottom'].set_color('#d5dfe5')
    axis.set_axisbelow(True)
    axis.grid(axis='y', color='#ebeff3')
    axis.yaxis.set_major_locator(MaxNLocator(6))
    if probability:
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    centers = np.arange(len(PAIRS))
    axis.axvspan(development - .47, development + .47, color='#f2eee4', zorder=.5)
    width = .19
    for i, (arm, (label, color)) in enumerate(ARMS.items()):
        values = series[arm][:, area]
        bars = axis.bar(centers + (i - 1.5) * width, np.nan_to_num(values), .94 * width,
                        color=color, label=label, zorder=2)
        labels = [f'{value:.1f}%' if probability else f'{value:.2f}' for value in values]
        axis.bar_label(bars, labels=[label if np.isfinite(value) else 'n/a'
                                     for label, value in zip(labels, values, strict=True)],
                       padding=2.5 + 5. * (i % 2), fontsize=6.5, color=INK)
    pair_labels = [f'{pair.replace("_", " ").replace("/", " / ")}\n{row["n_units"][area]} units'
                   for pair, row in zip(PAIRS, rows, strict=True)]
    axis.set_xticks(centers, pair_labels)
    axis.tick_params(axis='both', length=0, colors=INK, labelsize=8)
    upper = np.nanmax(np.stack(list(series.values()))[..., area], initial=0.)
    axis.set_ylim(0., max(upper * 1.24, 1. if probability else .05))
    axis.set_xlim(-.52, len(PAIRS) - .48)


def draw(report, output):
    rows = [report['pairs'][pair] for pair in PAIRS]
    scopes = [row['scope'] for row in rows]
    if scopes.count('development') != 1 or scopes.count('transfer') != 3:
        raise ValueError('Expected one development pair and three transfer pairs')
    development = scopes.index('development')
    rate, late = measured(rows)

    fig = plt.figure(figsize=(12.2, 6.8), layout='constrained', facecolor='white')
    fig.suptitle('Do the same recovery mechanisms transfer across recordings?',
                 color=INK, fontsize=16, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.11, 1., 1., .23))
    for column, (area, name) in enumerate(((1, 'V3A'), (0, 'CIP'))):
        short_axis = fig.add_subplot(grid[1, column])
        plot_panels(short_axis, rate, area, rows, development, f'{name}  ·  2–5 ms intervals', probability=False)
        late_axis = fig.add_subplot(grid[2, column])
        plot_panels(late_axis, late, area, rows, development, f'{name}  ·  Next spike at 50–100 ms', probability=True)

    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles, labels = short_axis.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=len(ARMS), frameon=False, fontsize=9)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .69, 'Shading marks the development recording. The remaining pairs use transferred recovery settings.',
                transform=footer.transAxes, ha='center', color=MUTED, fontsize=9)
    footer.text(.5, .22, 'Late probabilities follow a 1–2 ms preceding interval and require 100 ms of observable follow-up.',
                transform=footer.transAxes, ha='center', color=MUTED, fontsize=9)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name('postreturn_transfer_validation.png')
    draw(json.loads(args.summary.read_text()), output)
    print(output)


if __name__ == '__main__':
    main()
