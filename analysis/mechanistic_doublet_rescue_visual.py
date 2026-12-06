"""Plot held-out spike timing after supplemental doublet outward conductance."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_visual import (AREA, INK, MUTED, PercentFormatter, late_probabilities,
                                              plt, short_interval_rate, style)


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_doublet_rescue'
TREATMENTS = {
    'recorded': ('Recorded', INK),
    'prior_selected': ('Previous training choice', '#82909b'),
    'history_early': ('Earlier pulse baseline', '#b47830'),
    'compact_shunt': ('Compact outward pulse', '#7362a7'),
    'extended_shunt': ('Extended outward pulse', '#167b81'),
    'selected': ('New training choice', '#a15080'),
}
COMPARATORS = ('compact_shunt', 'extended_shunt')
MATCHED_EDGES_MS = (2.5, 4.5, 5, 6.5, 9, 10, 20)


def early_probability(history):
    """Probability of a 2–5 ms next gap after a 1–2 ms interval."""
    counts = np.asarray(history, dtype=float)[:, 1]
    total = counts.sum(axis=-1)
    return np.divide(100. * counts[:, 2], total, out=np.full_like(total, np.nan), where=total > 0.)


def verify_doublet_bins(history, timing):
    history = np.asarray(history, dtype=float)[:, 1, :]
    timing = np.asarray(timing, dtype=float)
    if timing.shape != (2, len(MATCHED_EDGES_MS) + 1) or not np.isfinite(timing).all() or (timing < 0).any():
        raise ValueError('Expected non-negative doublet timing bins by area')
    np.testing.assert_array_equal(timing.sum(axis=-1), history.sum(axis=-1), err_msg='Doublet anchor counts')
    np.testing.assert_array_equal(timing[:, -2:], history[:, -2:], err_msg='Doublet late and censored counts')


def draw_bars(ax, values, xlabel, digits):
    width = .9 / len(values)
    x = np.arange(len(xlabel))
    for index, (arm, measured) in enumerate(values.items()):
        label, color = TREATMENTS[arm]
        offset = (index - (len(values) - 1) / 2) * width
        bars = ax.bar(x + offset, np.nan_to_num(measured), width * .86, color=color, label=label, zorder=2)
        annotation = [format(value, digits) if np.isfinite(value) else '—' for value in measured]
        ax.bar_label(bars, labels=annotation, padding=3.5, color=INK, fontsize=7.6)
    ax.set_xticks(x, xlabel)
    ax.set_xlim(-.55, len(xlabel) - .45)
    ax.set_ylim(0., max(.1, 1.24 * np.nanmax(np.stack(list(values.values())), initial=0.)))


def draw_matched(ax, matrix, edges):
    """Show the matched short and late probability differences in percentage points."""
    if any(boundary not in edges for boundary in (2.5, 5, 10, 20)):
        raise ValueError('Matched intervals must include 2.5, 5, 10 and 20 ms boundaries')
    short = slice(edges.index(2.5) + 1, edges.index(5) + 1)
    late = slice(edges.index(10) + 1, edges.index(20) + 1)
    cls = ('2.5–5 ms', '10–20 ms')
    labels = [f'{region}\n{window}' for region in AREA for window in cls]
    x = np.arange(len(labels))
    for index, arm in enumerate(COMPARATORS):
        counts = np.asarray(matrix[arm], dtype=float)
        if counts.shape != (2, 2, len(edges) + 1) or not np.isfinite(counts).all() or (counts < 0).any():
            raise ValueError(f'Unexpected paired outcome counts for {arm}')
        totals = counts.sum(axis=-1)
        np.testing.assert_array_equal(totals[0], totals[1], err_msg=f'{arm} paired denominators')
        outcomes = np.stack([counts[..., subset].sum(axis=-1) for subset in (short, late)], axis=-1)
        delta = outcomes[1] - outcomes[0]
        difference = np.divide(100. * delta, totals[0, :, None], out=np.full_like(delta, np.nan),
                               where=totals[0, :, None] > 0.)
        color = TREATMENTS[arm][1]
        bars = ax.bar(x + (index - .5) * .26, np.nan_to_num(difference).ravel(), .23, color=color, zorder=2)
        annotation = [f'{value:+.1f}' if np.isfinite(value) else '—' for value in difference.ravel()]
        ax.bar_label(bars, labels=annotation, padding=3., color=INK, fontsize=7.6)
    ax.axhline(0., color='#8495a3', linewidth=.9, zorder=1)
    ax.axvline(1.5, color='#dce4ea', linewidth=1., zorder=1)
    ax.set_xticks(x, labels)
    ax.set_xlim(-.48, 3.48)
    low, high = ax.get_ylim()
    ax.set_ylim(min(-.5, low * 1.17), max(.5, high * 1.17))


def draw(report, output):
    ordered = sorted(report['records'], key=lambda item: item['fold'])
    if report['status'] != 'complete' or [item['fold'] for item in ordered] != list(range(4)):
        raise ValueError('Expected a complete four-fold comparison')
    picks = [record['selected'] for record in ordered]
    arms = list(TREATMENTS)[1:]
    if len(set(picks)) == 1 and picks[0] in arms:
        arms.remove('selected')

    real_history = report['real_history_counts']
    histories = {'recorded': real_history, **{arm: report['overall'][arm]['history_counts'] for arm in arms}}
    verify_doublet_bins(real_history, report['real_doublet_timing_counts'])
    for arm in arms:
        verify_doublet_bins(histories[arm], report['overall'][arm]['doublet_timing_counts'])
    late = {arm: late_probabilities(history).ravel() for arm, history in histories.items()}
    early = {arm: early_probability(history) for arm, history in histories.items()}
    all_short = {'recorded': short_interval_rate(report['real_history_events_per_unit_s'])}
    all_short.update({arm: short_interval_rate(report['overall'][arm]['history_events_per_unit_s']) for arm in arms})

    fig = plt.figure(figsize=(13.5, 8.0), layout='constrained', facecolor='white')
    fig.suptitle('Can a brief outward current restore timing after a doublet?', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(4, 2, height_ratios=(.13, 1.04, 1., .23), width_ratios=(1., 1.22))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    a, b = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    c, d = fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 1])
    style(a, 'A   Short next interval after a doublet', 'Next spike at 2–5 ms')
    draw_bars(a, early, AREA, '.1f')
    style(b, 'B   Late next interval by preceding history', 'Next spike at 10–20 ms')
    draw_bars(b, late, [f'{region}\n{gap} ms prior' for region in AREA for gap in ('1–2', '2–5')], '.1f')
    b.axvline(1.5, color='#dce4ea', linewidth=1., zorder=1)
    for ax in (a, b):
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    style(c, 'C   All 2–5 ms intervals', 'Intervals per unit per second')
    draw_bars(c, all_short, AREA, '.2f')
    style(d, 'D   First matched outward intervention in each trial', 'Change vs. baseline (percentage points)')
    draw_matched(d, report['matched'], tuple(report.get('matched_edges_ms', MATCHED_EDGES_MS)))

    handles, names = a.get_legend_handles_labels()
    legend.legend(handles, names, loc='center', ncol=len(handles), frameon=False, fontsize=8.6,
                  columnspacing=1.35, handlelength=1.27)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .79, 'CIP 4 / V3A 4 · Four held-out folds · A, B and D require 20 ms of follow-up.',
                ha='center', va='center', fontsize=9, color=MUTED, transform=footer.transAxes)
    footer.text(.5, .50, 'The compact and extended waveforms match conductance area for an uninterrupted pulse.',
                ha='center', va='center', fontsize=9, color=MUTED, transform=footer.transAxes)
    footer.text(.5, .21, 'Training choices by fold   ' + ' · '.join(TREATMENTS[arm][0] for arm in picks),
                ha='center', va='center', fontsize=9, color=MUTED, transform=footer.transAxes)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    output = args.output or args.summary.with_name('doublet_rescue_validation.png')
    draw(report, output)
    print(output)


if __name__ == '__main__':
    main()
