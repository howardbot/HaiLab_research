"""Plot pair-4 interval rates for the inhibitory aftercurrent comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_burst_history_metrics import CURRENT_INTERVALS, PREVIOUS_INTERVALS, history_profile
from mechanistic_inhibitory_aftercurrent_experiment import ARMS, OUT, burst, short_rates
from mechanistic_quiet_doublet_visual import AREAS, compare, heading, validate_spike_bands
from mechanistic_structure_pi_visual import INK, MUTED, prettify, sha


MODELS = {
    'recorded': ('Recorded', INK),
    'protect_first': ('Inherited model', '#65869c'),
    'faster_decay': ('Faster decay', '#168277'),
    'charge_matched_amplitude': ('Charge-matched amplitude', '#b46339'),
}
QUIET = PREVIOUS_INTERVALS.index('>=15')
SHORT = CURRENT_INTERVALS.index('2-5')


def load_summary(path):
    report = json.loads(path.read_text())
    records = report['records']
    if (report['status'] != 'complete' or report['pair'] != burst.PAIR
            or len(records) != 4 or {case['fold'] for case in records} != set(range(4))
            or set(report['overall']) != set(ARMS)
            or tuple(report['previous_interval_ms']) != PREVIOUS_INTERVALS
            or tuple(report['current_interval_ms']) != CURRENT_INTERVALS):
        raise ValueError('Expected the four held-out pair-4 inhibitory aftercurrent folds')

    by_arm = {arm: [] for arm in ARMS}
    for case in records:
        fold = case['fold']
        rows = {(row['arm'], row['graph']): row for row in case['outer']}
        graphs = case['graphs']
        if (len(graphs) != 2 or {graph['graph'] for graph in graphs} != {0, 1}
                or len(case['outer']) != len(rows) or set(rows) != {(arm, g) for arm in ARMS for g in range(2)}):
            raise ValueError(f'Invalid model-by-graph design in fold {fold}')
        for graph in graphs:
            index = graph['graph']
            filename = path.parent / graph['raw_path']
            if sha(filename) != graph['raw_sha256']:
                raise ValueError(f'Native archive hash differs: {filename}')
            with np.load(filename, allow_pickle=False) as archive:
                if (str(archive['pair']), int(archive['fold']), int(archive['graph'])) != (burst.PAIR, fold, index):
                    raise ValueError(f'Archive identity differs: {filename}')
                for arm in ARMS:
                    row = rows[arm, index]
                    validate_spike_bands(archive, index, row)
                    validate_history(archive, index, row)
                    by_arm[arm].append(row)

    compare(np.mean([short_rates(case['real_bands']) for case in records], axis=0),
            short_rates(report['real_bands']), 'Recorded short bands')
    compare(np.mean([case['real_history']['events_per_unit_s'] for case in records], axis=0),
            report['real_history_events_per_unit_s'], 'Recorded history')
    for arm, rows in by_arm.items():
        overall = report['overall'][arm]
        compare(np.mean([short_rates(row['bands']) for row in rows], axis=0),
                short_rates(overall['bands']), f'{arm} short bands')
        for name in ('history', 'inhibitory_history'):
            compare(np.mean([row[name]['events_per_unit_s'] for row in rows], axis=0),
                    overall[f'{name}_events_per_unit_s'], f'{arm} {name}')
    return report


def validate_history(archive, graph, row):
    prefix = f'{row["arm"]}_graph{graph}_'
    hz = round(1. / float(archive['dt_s']))
    tick = archive[prefix + 'spike_step'] + round(float(archive['start_s']) * hz)
    trial, unit = (archive[prefix + field] for field in ('spike_trial', 'spike_unit'))
    events = tick, trial, unit
    weights, area = archive['weights'], archive['area']
    is_inhibitory = archive['synthetic_inhibitory'][unit]
    for name, observed in (('history', events),
                           ('inhibitory_history', tuple(column[is_inhibitory] for column in events))):
        compare(history_profile(observed, weights, area, hz)['events_per_unit_s'],
                row[name]['events_per_unit_s'], name)


def draw_panel(ax, values, title, inhibitory=None, label_format='%.2f'):
    slots = np.arange(len(AREAS))
    for (arm, (label, color)), offset in zip(MODELS.items(), np.linspace(-.3, .3, len(MODELS)), strict=True):
        displayed = ax.bar(slots + offset, values[arm], width=.18, color=color, label=label, zorder=3)
        if inhibitory is not None and arm in inhibitory:
            ax.bar(slots + offset, inhibitory[arm], width=.18, edgecolor='white', linewidth=0.,
                   color='none', hatch='///', zorder=4)
        ax.bar_label(displayed, fmt=label_format, padding=3, fontsize=8.5, color=INK)
    ax.set(xticks=slots, xticklabels=AREAS, ylim=(0., max(float(x.max()) for x in values.values()) * 1.22))
    prettify(ax)
    heading(ax, title)


def draw(report, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = report['overall']
    short = {'recorded': short_rates(report['real_bands']),
             **{arm: short_rates(models[arm]['bands']) for arm in ARMS}}
    history = {'recorded': np.asarray(report['real_history_events_per_unit_s'])[:, QUIET, SHORT],
               **{arm: np.asarray(models[arm]['history_events_per_unit_s'])[:, QUIET, SHORT] for arm in ARMS}}
    inhibitory = {arm: np.asarray(models[arm]['inhibitory_history_events_per_unit_s'])[:, QUIET, SHORT] for arm in ARMS}

    fig = plt.figure(figsize=(13.2, 4.55), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(2, 3, height_ratios=(.13, 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    start, later, bouts = (fig.add_subplot(grid[1, col]) for col in range(3))
    draw_panel(start, {arm: rates[:, 0] for arm, rates in short.items()}, 'A  1–2 ms intervals', label_format='%.3f')
    draw_panel(later, {arm: rates[:, 1] for arm, rates in short.items()}, 'B  2–5 ms intervals')
    draw_panel(bouts, history, 'C  2–5 ms intervals after ≥15 ms', inhibitory=inhibitory)
    start.set_ylabel('Intervals per unit per second')
    handles, labels = start.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(MODELS), fontsize=9.5)
    fig.suptitle('Shortening inhibitory-cell inward aftercurrent in CIP 4 and V3A 4',
                 fontsize=16, color=INK, weight='semibold')
    fig.supxlabel('Four held-out folds with two simulated graphs per fold. Hatching shows the modeled inhibitory contribution per unit across the full region.\n'
                  'Recorded cell types are unknown. Both spikes of the scored intervals fall within 0–500 ms after onset.',
                  fontsize=8.7, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = load_summary(args.summary)
    target = args.output or args.summary.with_name('inhibitory_aftercurrent_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, target)
    print(target)


if __name__ == '__main__':
    main()
