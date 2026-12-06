"""Compare brief and spread inward current against recorded short intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import INK, MUTED, MaxNLocator, PercentFormatter, plt
from mechanistic_postreturn_transfer_visual import PAIRS


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_burst_initiation'
LABELS = {
    'recorded': ('Recorded', INK),
    'equal_charge_state': ('Previous model', '#8b97a0'),
    'spread_current': ('12 ms inward', '#a66d28'),
    'fast_packet': ('4 ms inward', '#168080'),
}


def measurements(report):
    """Return rates and percentages indexed by series, recording pair and area."""
    rates, shares = [], []
    for arm in LABELS:
        rows = [report['pairs'][pair][arm] for pair in PAIRS]
        rate = np.asarray([row['short_rate'] for row in rows], dtype=float)
        counts = np.asarray([row['opportunities_hits'] for row in rows], dtype=float)
        if rate.shape != (len(PAIRS), 2) or not np.isfinite(rate).all() or (rate < 0.).any():
            raise ValueError('Expected finite nonnegative short interval rates by pair and area')
        if counts.shape != (len(PAIRS), 2, 2, 2) or not np.isfinite(counts).all() or (counts < 0.).any():
            raise ValueError('Expected finite nonnegative opportunity and hit counts by pair, area and cohort')
        if (counts[..., 1] > counts[..., 0]).any():
            raise ValueError('Each cohort must have at least as many opportunities as hits')
        quiet_cohort = counts[:, :, 0, :]
        opportunities, hits = quiet_cohort[..., 0], quiet_cohort[..., 1]
        probability = np.divide(100. * hits, opportunities, where=opportunities > 0.,
                                out=np.full_like(opportunities, np.nan))
        rates.append(rate)
        shares.append(probability)
    return np.asarray(rates), np.asarray(shares)


def draw_panel(axis, values, title, upper, percentage):
    axis.set_title(title, loc='left', fontsize=12, weight='bold', color=INK, pad=9)
    axis.set_ylabel('Percent of eligible spikes' if percentage else 'Intervals per unit per second',
                    fontsize=9, color=MUTED)
    axis.spines[['top', 'right', 'left']].set_visible(False)
    axis.spines['bottom'].set_color('#d5dfe5')
    axis.set_axisbelow(True)
    axis.grid(axis='y', color='#ebeff3')
    axis.yaxis.set_major_locator(MaxNLocator(6))
    if percentage:
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    centers = np.arange(len(PAIRS))
    width = .19
    for i, (series, (label, color)) in enumerate(zip(values, LABELS.values(), strict=True)):
        bars = axis.bar(centers + (i - 1.5) * width, np.nan_to_num(series), .94 * width,
                        label=label, color=color, zorder=2)
        formatter = '{:.1f}' if percentage else '{:.2f}'
        axis.bar_label(bars, labels=[formatter.format(value) if np.isfinite(value) else 'n/a' for value in series],
                       color=INK, fontsize=6.5, padding=2.5 + 5. * (i % 2))
    axis.set_xticks(centers, [pair.replace('_', ' ').replace('/', ' / ') for pair in PAIRS])
    axis.tick_params(axis='both', length=0, colors=INK, labelsize=8)
    axis.set_xlim(-.52, len(PAIRS) - .48)
    axis.set_ylim(0., upper)


def draw(report, output):
    if report['status'] != 'complete':
        raise ValueError('Expected a complete burst-initiation simulation')
    rate, probability = measurements(report)
    charge_pc = float(report['config']['charge_pc'])
    quiet_ms = 1000. * float(report['config']['quiet_s'])
    max_rate = max(.05, float(np.max(rate)) * 1.24)
    max_probability = max(1., float(np.nanmax(probability, initial=0.)) * 1.24)

    fig = plt.figure(figsize=(11.9, 6.5), layout='constrained', facecolor='white')
    fig.suptitle('Can a briefer inward current restore short spike intervals?', fontsize=16,
                 weight='bold', color=INK)
    grid = fig.add_gridspec(4, 2, height_ratios=(.10, 1., 1., .18))
    for area, name in enumerate(('CIP', 'V3A')):
        rate_axis = fig.add_subplot(grid[1, area])
        draw_panel(rate_axis, rate[..., area], f'{name}  ·  2–5 ms intervals', max_rate, percentage=False)
        probability_axis = fig.add_subplot(grid[2, area])
        title = f'{name}  ·  2–5 ms continuation after ≥{quiet_ms:g} ms gap'
        draw_panel(probability_axis, probability[..., area], title, max_probability, percentage=True)

    legend_axis = fig.add_subplot(grid[0, :])
    legend_axis.set_axis_off()
    handles, labels = rate_axis.get_legend_handles_labels()
    legend_axis.legend(handles, labels, loc='center', ncol=len(LABELS), frameon=False, fontsize=9)
    note_axis = fig.add_subplot(grid[3, :])
    note_axis.set_axis_off()
    note_axis.text(.5, .73, f'Both waveforms deliver +{charge_pc:g} pC inward and share the same −{charge_pc:g} pC phase.',
                   transform=note_axis.transAxes, ha='center', color=MUTED, fontsize=9)
    note_axis.text(.5, .25, 'Percentages use post-onset spikes with a known preceding interval and 5 ms of follow-up.',
                   transform=note_axis.transAxes, ha='center', color=MUTED, fontsize=9)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.summary.with_name('burst_initiation_validation.png')
    draw(json.loads(args.summary.read_text()), output)
    print(output)


if __name__ == '__main__':
    main()
