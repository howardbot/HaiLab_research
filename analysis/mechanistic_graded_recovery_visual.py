"""Validate and plot pair-4 interval rates for the graded E-cell recovery experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_burst_history_metrics import CURRENT_INTERVALS, PREVIOUS_INTERVALS
from mechanistic_graded_recovery_experiment import ARMS, BASE, OUT, burst, short_history
from mechanistic_inhibitory_aftercurrent_experiment import short_rates
from mechanistic_inhibitory_aftercurrent_visual import validate_history
from mechanistic_quiet_doublet_visual import AREAS, compare, heading, validate_spike_bands
from mechanistic_structure_pi_visual import INK, MUTED, prettify, sha


RECORDED = 'recorded'
MODELS = {
    RECORDED: ('Recorded', INK),
    BASE: ('Binary recovery', '#65869c'),
    'graded_clock': ('Graded clock', '#168277'),
    'graded_clock_and_inward': ('Graded clock + inward current', '#b46339'),
}


def load_summary(path):
    report = json.loads(path.read_text())
    records = report['records']
    if (report['status'] != 'complete' or report['pair'] != burst.PAIR
            or len(records) != 4 or {case['fold'] for case in records} != set(range(4))
            or set(report['overall']) != {*ARMS, 'selected'}
            or tuple(report['previous_interval_ms']) != PREVIOUS_INTERVALS
            or tuple(report['current_interval_ms']) != CURRENT_INTERVALS):
        raise ValueError('Expected the four held-out pair-4 graded recovery folds')

    by_arm = {arm: [] for arm in (*ARMS, 'selected')}
    for case in records:
        fold = case['fold']
        rows = {(row['arm'], row['graph']): row for row in case['outer']}
        if (len(case['graphs']) != 2 or {graph['graph'] for graph in case['graphs']} != {0, 1}
                or len(case['outer']) != len(rows) or set(rows) != {(arm, g) for arm in ARMS for g in range(2)}
                or case['selected'] not in ARMS or (case['selected'] == BASE) != (case['tau_s'] == 0.)):
            raise ValueError(f'Invalid graded recovery design in fold {fold}')

        for graph in case['graphs']:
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
                by_arm['selected'].append(rows[case['selected'], index])

    compare(np.mean([short_rates(case['real_bands']) for case in records], axis=0),
            short_rates(report['real_bands']), 'Recorded short bands')
    compare(np.mean([case['real_history']['events_per_unit_s'] for case in records], axis=0),
            report['real_history_events_per_unit_s'], 'Recorded history')
    for arm, rows in by_arm.items():
        overall = report['overall'][arm]
        compare(np.mean([short_rates(row['bands']) for row in rows], axis=0),
                short_rates(overall['bands']), f'{arm} short bands')
        compare(np.mean([row['history']['events_per_unit_s'] for row in rows], axis=0),
                overall['history_events_per_unit_s'], f'{arm} history')
    return report


def panel(ax, values, title, precision):
    slots = np.arange(len(AREAS))
    for (key, (label, color)), offset in zip(MODELS.items(), np.linspace(-.3, .3, len(MODELS)), strict=True):
        bars = ax.bar(slots + offset, values[key], width=.18, color=color, label=label, zorder=3)
        ax.bar_label(bars, fmt=f'%.{precision}f', padding=3, fontsize=8.5, color=INK)
    ax.set(xticks=slots, xticklabels=AREAS, ylim=(0., max(value.max() for value in values.values()) * 1.22))
    prettify(ax)
    heading(ax, title)


def draw(report, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = report['overall']
    rates = {RECORDED: short_rates(report['real_bands']),
             **{arm: short_rates(models[arm]['bands']) for arm in ARMS}}
    history = {RECORDED: short_history(report['real_history_events_per_unit_s']),
               **{arm: short_history(models[arm]['history_events_per_unit_s']) for arm in ARMS}}
    fig = plt.figure(figsize=(13.4, 4.55), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(2, 3, height_ratios=(.13, 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    target_history, all_ultra, all_short = (fig.add_subplot(grid[1, col]) for col in range(3))
    panel(target_history, history, 'A  1–2 ms after a 2–15 ms interval', 3)
    panel(all_ultra, {arm: values[:, 0] for arm, values in rates.items()}, 'B  All 1–2 ms intervals', 3)
    panel(all_short, {arm: values[:, 1] for arm, values in rates.items()}, 'C  All 2–5 ms intervals', 2)
    target_history.set_ylabel('Intervals per unit per second')
    handles, labels = target_history.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(MODELS), fontsize=9.5)
    fig.suptitle('Graded recovery after a spike in CIP 4 and V3A 4', fontsize=16, color=INK, weight='semibold')
    active = sum(record['selected'] != BASE for record in report['records'])
    fig.supxlabel(f'Four held-out folds, two simulated graphs per fold. Graded recovery was selected in {active} folds.\n'
                  'The graded arms share a training-selected time constant and use binary recovery in any unselected fold.',
                  fontsize=8.7, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = load_summary(args.summary)
    target = args.output or args.summary.with_name('graded_recovery_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, target)
    print(target)


if __name__ == '__main__':
    main()
