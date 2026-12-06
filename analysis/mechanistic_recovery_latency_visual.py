"""Plot the recovery-latency comparison from the four held-out folds."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import (AREA, INK, MUTED, PercentFormatter, late_probabilities,
                                              plt, short_interval_rate, style)


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_recovery_latency'
HISTORY = ('1–2', '2–5')
TIMING = ('8–10', '10–12.5', '12.5–15', '15–17.5', '17.5–20')
TIMING_EDGES_MS = (8, 10, 12.5, 15, 17.5, 20)
TREATMENTS = {
    'recorded': ('Recorded', INK),
    'prior_selected': ('Previous training choice', '#82909b'),
    'serial_and_quiet_shunt': ('Standard 10 ms pulse', '#b47830'),
    'history_early': ('Earlier 9 ms pulse', '#167b81'),
    'frontload': ('Front-loaded 10 ms pulse', '#6652a3'),
    'selected': ('New training choice', '#a15080'),
}
FIXED_MODELS = ('recorded', 'serial_and_quiet_shunt', 'history_early', 'frontload')


def timing_probabilities(history, timing):
    """Use the same complete follow-up denominator as the aggregate late probability."""
    history = np.asarray(history, dtype=float)
    timing = np.asarray(timing, dtype=float)
    aggregate = history[:, 1:3, :]
    if timing.shape != (len(AREA), len(HISTORY), len(TIMING)) or not np.isfinite(timing).all() or (timing < 0).any():
        raise ValueError('Expected non-negative recovery counts by area, preceding gap and next-spike timing')
    if not np.allclose(timing[:, :, 1:].sum(axis=-1), aggregate[:, :, 4]):
        raise ValueError('Late timing bins must reconstruct the aggregate 10–20 ms counts')
    if (timing[:, :, 0] > aggregate[:, :, 3]).any():
        raise ValueError('The 8–10 ms counts cannot exceed the corresponding 5–10 ms totals')
    count = aggregate.sum(axis=-1, keepdims=True)
    return np.divide(100. * timing, count, out=np.full_like(timing, np.nan), where=count > 0.)


def draw_bars(ax, values, digits):
    width = .9 / len(values)
    for index, (arm, values_at_gap) in enumerate(values.items()):
        label, color = TREATMENTS[arm]
        offset = (index - (len(values) - 1) / 2) * width
        bars = ax.bar(np.arange(len(values_at_gap)) + offset, np.nan_to_num(values_at_gap), width * .86,
                      color=color, label=label, zorder=2)
        labels = [format(value, digits) if np.isfinite(value) else '—' for value in values_at_gap]
        ax.bar_label(bars, labels=labels, padding=3.5, color=INK, fontsize=7.6)


def draw_timing(ax, timing, gap, upper):
    title = f'{"CD"[gap]}   V3A after a {HISTORY[gap]} ms interval'
    style(ax, title, 'Next spike (% of eligible anchors)')
    x = range(len(TIMING))
    for arm, marker in zip(FIXED_MODELS, ('o', 's', '^', 'D'), strict=True):
        _, color = TREATMENTS[arm]
        options = {'linewidth': 1.8, 'linestyle': '-', 'marker': marker, 'markersize': 4.3,
                   'markerfacecolor': color if arm == 'recorded' else 'white'}
        ax.plot(x, timing[arm][1, gap], color=color, **options)
    ax.axvline(.5, color='#dce4ea', linewidth=1.)
    ax.set_xticks(list(x), TIMING)
    ax.set_xlim(-.23, len(TIMING) - .75)
    ax.set_ylim(0., upper)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.set_xlabel('Next-spike interval (ms)', color=MUTED, fontsize=9, labelpad=5)


def draw(report, output):
    ordered = sorted(report['records'], key=lambda record: record['fold'])
    if report['status'] != 'complete' or [record['fold'] for record in ordered] != list(range(4)):
        raise ValueError('Expected a complete four-fold comparison')
    if tuple(report.get('late_edges_ms', TIMING_EDGES_MS)) != TIMING_EDGES_MS:
        raise ValueError('Expected recorded and model timing bins between 8 and 20 ms')
    choices = [record['selected'] for record in ordered]
    arms = list(TREATMENTS)[1:]
    if len(set(choices)) == 1 and choices[0] in arms:
        arms.remove('selected')

    real_history = report['real_history_counts']
    late = {'recorded': late_probabilities(real_history)}
    short = {'recorded': short_interval_rate(report['real_history_events_per_unit_s'])}
    timing = {'recorded': timing_probabilities(real_history, report['real_late_timing_counts'])}
    for arm in arms:
        data = report['overall'][arm]
        late[arm] = late_probabilities(data['history_counts'])
        short[arm] = short_interval_rate(data['history_events_per_unit_s'])
        if arm in FIXED_MODELS:
            timing[arm] = timing_probabilities(data['history_counts'], data['late_timing_counts'])

    fig = plt.figure(figsize=(13.2, 8.1), layout='constrained', facecolor='white')
    fig.suptitle('Earlier recovery and the timing of the next spike', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.12, 1.02, 1., .23), width_ratios=(1.2, 1.))
    large = fig.add_subplot(grid[1, 0])
    style(large, 'A   Late next spikes by preceding interval', 'Next spike at 10–20 ms')
    draw_bars(large, {arm: measurements.ravel() for arm, measurements in late.items()}, '.1f')
    large.set_xticks(range(4), [f'{region}\n{gap} ms' for region in AREA for gap in HISTORY])
    large.axvline(1.5, color='#dce4ea', linewidth=1.)
    large.set_xlim(-.55, 3.55)
    large.set_ylim(0., max(1., 1.24 * np.nanmax(np.stack(list(late.values())), initial=0.)))
    large.yaxis.set_major_formatter(PercentFormatter(xmax=100))

    short_ax = fig.add_subplot(grid[1, 1])
    style(short_ax, 'B   All 2–5 ms intervals', 'Intervals per unit per second')
    draw_bars(short_ax, short, '.2f')
    short_ax.set_ylim(0., max(.1, 1.24 * np.max(np.stack(list(short.values())))))

    upper = max(1., 1.17 * np.nanmax(np.stack(list(timing.values()))[:, 1], initial=0.))
    for gap in range(len(HISTORY)):
        draw_timing(fig.add_subplot(grid[2, gap]), timing, gap, upper)

    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles, labels = large.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=len(handles), frameon=False, fontsize=8.3,
                  handlelength=1.26, columnspacing=1.22)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .79, 'CIP 4 / V3A 4 · Four held-out folds · A, C and D require 20 ms of follow-up.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    footer.text(.5, .50, 'Fixed simulation variants use the same short-interval shunt and match each late pulse for peak and charge.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    picks = ' · '.join(TREATMENTS[arm][0] for arm in choices)
    footer.text(.5, .21, f'Training choices by fold   {picks}',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    output = args.output or args.summary.with_name('recovery_latency_validation.png')
    draw(report, output)
    print(output)


if __name__ == '__main__':
    main()
