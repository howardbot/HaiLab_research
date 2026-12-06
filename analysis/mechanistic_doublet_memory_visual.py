"""Plot late spike timing against the previous interval and early firing rates."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


OUT = Path(__file__).resolve().parents[1] / 'results' / 'simulation_network' / 'mechanistic_doublet_memory'
INK = '#243648'
MUTED = '#526475'
AREA = ('CIP', 'V3A')
TREATMENTS = {
    'recorded': ('Recorded', INK),
    'prior_selected': ('Previous model', '#6686af'),
    'pair_320': ('Fast-pair gate', '#949eaa'),
    'last_gap': ('Last interval', '#167b81'),
    'spike_trace': ('Accumulated history', '#d47942'),
    'selected': ('Training-selected', '#8e577a'),
}


def late_probabilities(counts):
    """Use all complete-follow-up anchors of the given preceding interval."""
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (2, 6, 6) or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Expected non-negative counts by area, prior interval and next interval')
    selected = counts[:, [1, 2], :]
    total = selected.sum(axis=-1)
    return np.divide(100. * selected[:, :, 4], total, out=np.full_like(total, np.nan), where=total > 0.)


def short_interval_rate(rates):
    """Sum across earlier history categories in the published short-interval profile."""
    rates = np.asarray(rates, dtype=float)
    if rates.shape != (2, 5, 2) or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError('Expected non-negative short interval rates by area and earlier history')
    return rates[:, :, 1].sum(axis=-1)


def style(ax, title, ylabel):
    ax.set_title(title, loc='left', color=INK, weight='bold', fontsize=12, pad=10)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.set_xticks(range(len(AREA)), AREA)
    ax.tick_params(axis='both', length=0, colors=INK, labelsize=9)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#dce4ea')
    ax.grid(axis='y', color='#e8eef2', zorder=0)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set_xlim(-.54, 1.54)


def draw_bars(ax, values, digits):
    width = .9 / len(values)
    for index, (arm, measured) in enumerate(values.items()):
        label, color = TREATMENTS[arm]
        offset = (index - (len(values) - 1) / 2) * width
        bars = ax.bar(np.arange(len(AREA)) + offset, np.nan_to_num(measured), width * .86,
                      color=color, label=label, zorder=2)
        labels = [format(value, digits) if np.isfinite(value) else '—' for value in measured]
        ax.bar_label(bars, labels=labels, padding=3.5, color=INK, fontsize=7.7)


def draw(report, output):
    if report['status'] != 'complete' or {f['fold'] for f in report['records']} != set(range(4)):
        raise ValueError('Expected a complete four-fold comparison')
    overall = report['overall']
    ordered = sorted(report['records'], key=lambda fold: fold['fold'])
    choices = [fold['selected'] for fold in ordered]
    arms = list(TREATMENTS)[1:]
    if len(set(choices)) == 1 and choices[0] in arms:
        arms.remove('selected')

    late = {'recorded': late_probabilities(report['real_history_counts'])}
    short = {'recorded': short_interval_rate(report['real_history_events_per_unit_s'])}
    for arm in arms:
        late[arm] = late_probabilities(overall[arm]['history_counts'])
        short[arm] = short_interval_rate(overall[arm]['history_events_per_unit_s'])
    late_ylim = max(1., 1.24 * np.nanmax(np.stack(list(late.values()))))
    short_ylim = max(.1, 1.24 * np.max(np.stack(list(short.values()))))

    fig = plt.figure(figsize=(14.4, 5.0), layout='constrained', facecolor='white')
    fig.suptitle('Can recent firing history restore the next spike at 10–20 ms?', color=INK, fontsize=17, weight='bold')
    grid = fig.add_gridspec(3, 3, height_ratios=(.13, 1., .23), width_ratios=(1.1, 1.1, 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    first = fig.add_subplot(grid[1, 0])
    second = fig.add_subplot(grid[1, 1], sharey=first)
    early = fig.add_subplot(grid[1, 2])
    for index, (ax, title) in enumerate(((first, 'A   After a 1–2 ms interval'), (second, 'B   After a 2–5 ms interval'))):
        style(ax, title, 'Next spike at 10–20 ms')
        draw_bars(ax, {arm: measured[:, index] for arm, measured in late.items()}, '.1f')
        ax.set_ylim(0., late_ylim)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    style(early, 'C   All 2–5 ms intervals', 'Intervals per unit per second')
    draw_bars(early, short, '.2f')
    early.set_ylim(0., short_ylim)
    handles, labels = first.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=len(handles), frameon=False, fontsize=9,
                  handlelength=1.35, columnspacing=1.55)

    footer = fig.add_subplot(grid[2, :])
    footer.set_axis_off()
    footer.text(.5, .79, 'CIP 4 / V3A 4 · Four held-out folds · Each anchor in A and B has 20 ms of follow-up.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    config = report['config']
    cap, delay_ms = config['peak_pa'], config['delay_s'] * 1000.
    footer.text(.5, .50, f'New models share a {cap:g} pA peak limit. Current arrives after {delay_ms:g} ms without another spike.',
                transform=footer.transAxes, ha='center', va='center', fontsize=9, color=MUTED)
    pick_labels = ' · '.join(TREATMENTS.get(arm, (arm, None))[0] for arm in choices)
    footer.text(.5, .21, f'Training choices by fold   {pick_labels}', transform=footer.transAxes,
                ha='center', va='center', fontsize=9, color=MUTED)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    output = args.output or args.summary.with_name('doublet_memory_validation.png')
    draw(report, output)
    print(output)


if __name__ == '__main__':
    main()
