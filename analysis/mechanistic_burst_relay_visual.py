"""Plot spike timing for same-cell current and within-area relay simulations."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import INK, MUTED, MaxNLocator, PercentFormatter, plt
from mechanistic_postreturn_transfer_visual import PAIRS


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_burst_relay'
STYLES = {
    'recorded': ('Recorded', INK),
    'equal_charge_state': ('Previous model', '#a2aeb8'),
    'fast_packet': ('Same-cell current', '#168080'),
    'forward_only': ('Forward only', '#be8d53'),
    'relay_packet': ('Forward + return', '#7961a6'),
}
MATCHED = ('forward_only', 'relay_packet')
PEER_ARMS = ('recorded', 'fast_packet', *MATCHED)
AREAS = ('CIP', 'V3A')
PAIR_LABELS = [pair.replace('_', ' ').replace('/', ' / ') for pair in PAIRS]


def measurements(report):
    """Extract population rates and the paired outcome on the same first return opportunities."""
    pairs = [report['pairs'][pair] for pair in PAIRS]
    rates = np.asarray([[row[arm]['short_rate'] for row in pairs] for arm in STYLES], dtype=float)
    if rates.shape != (len(STYLES), len(PAIRS), 2) or not np.isfinite(rates).all() or (rates < 0.).any():
        raise ValueError('Expected finite nonnegative rates for both areas in every recording pair')
    if tuple(report['matched_arms']) != MATCHED:
        raise ValueError('Expected matched rows for forward only and forward with return')
    counts = np.asarray([row['matched_return'] for row in pairs], dtype=float)
    if counts.shape != (len(PAIRS), len(MATCHED), 2, 2) or not np.isfinite(counts).all() or (counts < 0.).any():
        raise ValueError('Expected finite nonnegative matched opportunity and hit counts')
    opportunities, hits = counts[..., 0], counts[..., 1]
    if (hits > opportunities).any() or not np.allclose(opportunities[:, 0], opportunities[:, 1], rtol=0., atol=1e-10):
        raise ValueError('The matched simulations must share the same opportunities in each area')
    percentages = np.divide(100. * hits, opportunities, where=opportunities > 0.,
                            out=np.full_like(hits, np.nan))
    return rates, percentages.transpose(1, 0, 2), opportunities[:, 0]


def style_panel(axis, title, ylabel, names):
    axis.set_title(title, loc='left', weight='bold', fontsize=12, color=INK, pad=9)
    axis.set_ylabel(ylabel, color=MUTED, fontsize=9)
    axis.spines[['top', 'right', 'left']].set_visible(False)
    axis.spines['bottom'].set_color('#d5dfe5')
    axis.set_axisbelow(True)
    axis.grid(axis='y', color='#ebeff3')
    axis.yaxis.set_major_locator(MaxNLocator(6))
    axis.set_xticks(np.arange(len(PAIRS)), names)
    axis.tick_params(axis='both', length=0, colors=INK, labelsize=8)
    axis.set_xlim(-.52, len(PAIRS) - .48)


def panel(axis, values, arms, title, upper, denominators=None):
    matched = denominators is not None
    ylabel = 'Percent of matched opportunities' if matched else 'Intervals per unit per second'
    names = PAIR_LABELS
    if matched:
        names = [f'{pair}\nn = {count:g}' for pair, count in zip(names, denominators, strict=True)]
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    style_panel(axis, title, ylabel, names)
    centers = np.arange(len(PAIRS))
    width = .76 / len(arms)
    for index, (arm, series) in enumerate(zip(arms, values, strict=True)):
        label, color = STYLES[arm]
        center = centers + (index - (len(arms) - 1) / 2.) * width
        bars = axis.bar(center, np.nan_to_num(series), .92 * width, label=label, color=color, zorder=2)
        formatter = '{:.1f}' if matched else '{:.2f}'
        axis.bar_label(bars, labels=[formatter.format(value) if np.isfinite(value) else 'n/a' for value in series],
                       padding=2.5 + 5. * (index % 2), fontsize=7 if matched else 6.2, color=INK)
    axis.set_ylim(0., upper)


def draw(report, output):
    if report['status'] != 'complete':
        raise ValueError('Expected the completed local relay experiment')
    rates, percentages, denominators = measurements(report)
    charge_pc = float(report['config']['charge_pc'])
    delay_ms = 1000. * float(report['config']['return_delay_s'])
    deadline_ms = 1000. * float(report['config']['relay_deadline_s'])
    max_rate = max(.05, float(np.max(rates)) * 1.24)
    max_share = max(1., float(np.nanmax(percentages, initial=0.)) * 1.24)

    fig = plt.figure(figsize=(12.4, 6.7), layout='constrained', facecolor='white')
    fig.suptitle('Short spike intervals with a simulated local relay', fontsize=16, weight='bold', color=INK)
    grid = fig.add_gridspec(4, 2, height_ratios=(.10, 1., 1., .19))
    for area, name in enumerate(AREAS):
        overall = fig.add_subplot(grid[1, area])
        panel(overall, rates[..., area], tuple(STYLES), f'{name}  ·  2–5 ms interval rate', max_rate)
        paired = fig.add_subplot(grid[2, area])
        panel(paired, percentages[..., area], MATCHED, f'{name}  ·  2–5 ms continuation at first possible return',
              max_share, denominators=denominators[:, area])

    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles, labels = overall.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=len(STYLES), frameon=False, fontsize=9)
    foot = fig.add_subplot(grid[3, :])
    foot.set_axis_off()
    foot.text(.5, .74, f'Each delivered leg adds {charge_pc:g} pC of inward current. Return follows a partner spike '
              f'by {delay_ms:g} ms, with partner spikes accepted through {deadline_ms:g} ms.',
              transform=foot.transAxes, ha='center', fontsize=8.8, color=MUTED)
    foot.text(.5, .25, 'Matched counts pool first return opportunities with an identical pre-return trajectory '
              'and no source continuation before that return.',
              transform=foot.transAxes, ha='center', fontsize=8.8, color=MUTED)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def peer_measurements(report):
    """Read same-area residuals and condition-resampling bounds per 1,000 opportunities."""
    if tuple(report['source_areas']) != AREAS or tuple(report['peer_areas']) != AREAS:
        raise ValueError('Expected source and peer areas in CIP, V3A order')
    rows = [report['pairs'][pair]['same_area_primary'] for pair in PAIRS]
    if any(tuple(row['lag_ms']) != (1.2, 2.7) for row in rows):
        raise ValueError('Expected the primary peer lag of 1.2–2.7 ms')
    stats = [[row['excess'][arm]['all_outcomes'] for row in rows] for arm in PEER_ARMS]
    scale = 1000.
    estimates = scale * np.asarray([[entry['estimate'] for entry in arm] for arm in stats], dtype=float)
    intervals = scale * np.asarray([[entry['percentile95'] for entry in arm] for arm in stats], dtype=float)
    if estimates.shape != (len(PEER_ARMS), len(PAIRS), 2) or intervals.shape != (*estimates.shape, 2):
        raise ValueError('Expected a peer excess estimate and two percentiles for every pair and area')
    return estimates, intervals


def draw_peer(report, output):
    estimates, intervals = peer_measurements(report)
    lower = min(float(np.nanmin(intervals, initial=0.)), float(np.nanmin(estimates, initial=0.)))
    upper = max(float(np.nanmax(intervals, initial=0.)), float(np.nanmax(estimates, initial=0.)))
    margin = max(1., .13 * (upper - lower))

    fig = plt.figure(figsize=(11.4, 4.2), layout='constrained', facecolor='white')
    fig.suptitle('Early same-area peer spikes after an initiating spike', fontsize=16, weight='bold', color=INK)
    grid = fig.add_gridspec(3, 2, height_ratios=(.14, 1., .20))
    centers = np.arange(len(PAIRS))
    for area, name in enumerate(AREAS):
        axis = fig.add_subplot(grid[1, area])
        style_panel(axis, name, 'Excess spikes per 1,000 opportunities', PAIR_LABELS)
        axis.axhline(0., color='#9aa7b3', linewidth=1.)
        for index, arm in enumerate(PEER_ARMS):
            label, color = STYLES[arm]
            x = centers + .18 * (index - (len(PEER_ARMS) - 1) / 2.)
            bounds = intervals[index, :, area]
            keep = np.isfinite(bounds).all(axis=1)
            axis.vlines(x[keep], bounds[keep, 0], bounds[keep, 1], color=color, linewidth=1.4, zorder=2)
            axis.hlines(bounds[keep].ravel(), np.repeat(x[keep] - .027, 2), np.repeat(x[keep] + .027, 2),
                        color=color, linewidth=1., zorder=2)
            axis.scatter(x, estimates[index, :, area], s=17, color=color, label=label, zorder=3)
        axis.set_ylim(lower - margin, upper + margin)

    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles, labels = axis.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=len(PEER_ARMS), frameon=False, fontsize=9)
    foot = fig.add_subplot(grid[2, :])
    foot.set_axis_off()
    foot.text(.5, .74, 'Same-area spikes at 1.2–2.7 ms above the condition-matched trial shift. '
              'Each initiating spike follows a gap of at least 8 ms.',
              transform=foot.transAxes, ha='center', fontsize=8.6, color=MUTED)
    foot.text(.5, .25, 'Lines show the 2.5th–97.5th percentiles after resampling conditions within each recording pair.',
              transform=foot.transAxes, ha='center', fontsize=8.6, color=MUTED)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--peer', nargs='?', const=OUT / 'peer_timing.json', type=Path,
                        help='Include the separate peer-timing figure, optionally with a custom input JSON path')
    args = parser.parse_args()
    output = args.output or args.summary.with_name('burst_relay_validation.png')
    draw(json.loads(args.summary.read_text()), output)
    print(output)
    if args.peer is not None:
        peer_output = args.peer.with_name('burst_relay_peer_timing.png')
        draw_peer(json.loads(args.peer.read_text()), peer_output)
        print(peer_output)


if __name__ == '__main__':
    main()
