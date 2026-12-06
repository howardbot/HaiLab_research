"""Plot held-out coverage and timing for the pair-4 recovery allocations."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_distributed_recovery_experiment as experiment
from mechanistic_graded_recovery_experiment import short_history
from mechanistic_inhibitory_aftercurrent_experiment import short_rates
from mechanistic_quiet_doublet_visual import AREAS, compare, heading, validate_spike_bands
from mechanistic_structure_pi_visual import INK, MUTED, prettify, sha
import mechanistic_unit_recovery_metrics as units


RECORDED = 'recorded'
SELECTED = 'selected'
MODELS = {
    RECORDED: ('Recorded', INK),
    experiment.BASE: ('Inherited sparse', '#65869c'),
    'diluted_recovery': ('Diluted', '#168277'),
    'trial_varying_recovery': ('Trial-varying', '#b46339'),
    SELECTED: ('Train-selected', '#745385'),
}
SIMULATED = (*experiment.ARMS, SELECTED)


def verified_summary(path):
    report = json.loads(path.read_text())
    records = report['records']
    if (report['status'] != 'complete' or report['pair'] != experiment.burst.PAIR
            or len(records) != 4 or {case['fold'] for case in records} != set(range(4))
            or set(report['overall']) != set(SIMULATED)):
        raise ValueError('Expected the four held-out pair-4 recovery allocation folds')

    by_arm = {arm: [] for arm in SIMULATED}
    region_counts = None
    for case in records:
        fold = case['fold']
        rows = {(row['arm'], row['graph']): row for row in case['outer']}
        if (len(case['graphs']) != 2 or {graph['graph'] for graph in case['graphs']} != {0, 1}
                or len(case['outer']) != len(rows) or set(rows) != {(arm, i) for arm in experiment.ARMS for i in (0, 1)}
                or case['selected'] not in experiment.ARMS):
            raise ValueError(f'Invalid allocation design in fold {fold}')

        for graph in case['graphs']:
            index = graph['graph']
            filename = path.parent / graph['raw_path']
            if sha(filename) != graph['raw_sha256']:
                raise ValueError(f'Spike archive hash differs: {filename}')
            with np.load(filename, allow_pickle=False) as archive:
                if (str(archive['pair']), int(archive['fold']), int(archive['graph'])) != (experiment.burst.PAIR, fold, index):
                    raise ValueError(f'Spike archive identity differs: {filename}')
                weights, area = archive['weights'], archive['area']
                counts = np.bincount(area, minlength=2)
                if region_counts is None:
                    region_counts = counts
                np.testing.assert_array_equal(region_counts, counts)
                hz = round(1. / float(archive['dt_s']))
                shift = round(float(archive['start_s']) * hz)
                real = case['real_units']
                compare([np.asarray(real['unit_events_per_s'])[area == region].mean() for region in (0, 1)],
                        short_history(case['real_history']['events_per_unit_s']), 'Recorded target interval rate')
                for arm in experiment.ARMS:
                    row = rows[arm, index]
                    validate_spike_bands(archive, index, row)
                    prefix = f'{arm}_graph{index}_'
                    events = (archive[prefix + 'spike_step'] + shift,
                              archive[prefix + 'spike_trial'], archive[prefix + 'spike_unit'])
                    profile = units.profile(events, weights, area, hz)
                    for key, value in profile.items():
                        compare(value, row['unit_profile'][key], key)
                    for key, value in units.compare(real, profile, area).items():
                        compare(value, row['unit_error'][key], key)
                    compare([np.asarray(profile['unit_events_per_s'])[area == region].mean() for region in (0, 1)],
                            short_history(row['history']['events_per_unit_s']), 'Simulated target interval rate')
                    by_arm[arm].append(row)
                by_arm[SELECTED].append(rows[case['selected'], index])

    compare(np.mean([case['real_units']['coverage'] for case in records], axis=0),
            report['real_units']['coverage'], 'Recorded coverage')
    compare(np.mean([short_history(case['real_history']['events_per_unit_s']) for case in records], axis=0),
            short_history(report['real_history_events_per_unit_s']), 'Recorded target interval rate')
    compare(np.mean([short_rates(case['real_bands']) for case in records], axis=0),
            short_rates(report['real_bands']), 'Recorded short bands')
    for arm, rows in by_arm.items():
        model = report['overall'][arm]
        for key, values in experiment.mean_unit_scores(rows).items():
            compare(values, model['units'][key], f'{arm} {key}')
        compare(np.mean([short_history(row['history']['events_per_unit_s']) for row in rows], axis=0),
                short_history(model['history_events_per_unit_s']), f'{arm} target interval rate')
        compare(np.mean([short_rates(row['bands']) for row in rows], axis=0),
                short_rates(model['bands']), f'{arm} short bands')
    return report, region_counts


def coverage_by_fold(records):
    coverage = {arm: [] for arm in MODELS}
    for fold in sorted(records, key=lambda row: row['fold']):
        coverage[RECORDED].append(fold['real_units']['coverage'])
        graph_means = {arm: np.mean([row['unit_profile']['coverage'] for row in fold['outer'] if row['arm'] == arm], axis=0)
                       for arm in experiment.ARMS}
        for arm in experiment.ARMS:
            coverage[arm].append(graph_means[arm])
        coverage[SELECTED].append(graph_means[fold['selected']])
    return coverage


def panel(ax, values, title, label, precision, *, fold_points=None, xticklabels=AREAS):
    centers = np.arange(len(AREAS))
    visible = [arm for arm in MODELS if arm in values]
    offsets = (np.arange(len(visible)) - (len(visible) - 1) / 2.) * .17
    upper = max(float(np.max(v)) for v in values.values())
    if fold_points is not None:
        upper = max(upper, *(float(np.max(v)) for v in fold_points.values()))
    ax.set(xticks=centers, xticklabels=xticklabels, ylim=(0., max(upper, 1.e-6) * 1.25), ylabel=label)
    for arm, offset in zip(visible, offsets, strict=True):
        name, color = MODELS[arm]
        x = centers + offset
        bars = ax.bar(x, values[arm], width=.145, color=color, label=name, zorder=3)
        if fold_points is not None:
            points = np.asarray(fold_points[arm])
            jitter = np.linspace(-.044, .044, len(points))
            ax.scatter((x + jitter[:, None]).ravel(), points.ravel(), s=10, color='white',
                       edgecolor=color, linewidth=.6, zorder=4, clip_on=False)
            for slot, top, mean in zip(x, points.max(axis=0), values[arm], strict=True):
                ax.annotate(f'{mean:.{precision}f}', (slot, top), xytext=(0, 4), textcoords='offset points',
                            ha='center', va='bottom', fontsize=8.6, color=INK, zorder=5)
        else:
            ax.bar_label(bars, fmt=f'%.{precision}f', padding=3, fontsize=8.6, color=INK, zorder=5)
    prettify(ax)
    heading(ax, title)


def draw(report, region_counts, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = report['overall']
    coverage = {RECORDED: report['real_units']['coverage'], **{arm: models[arm]['units']['coverage'] for arm in SIMULATED}}
    target_rate = {RECORDED: short_history(report['real_history_events_per_unit_s']),
                   **{arm: short_history(models[arm]['history_events_per_unit_s']) for arm in SIMULATED}}
    rank_error = {arm: models[arm]['units']['rank_w1'] for arm in SIMULATED}
    short = {RECORDED: short_rates(report['real_bands'])[:, 1],
             **{arm: short_rates(models[arm]['bands'])[:, 1] for arm in SIMULATED}}
    points = coverage_by_fold(report['records'])
    panels = (coverage, target_rate, rank_error, short, points)
    equivalent = next((arm for arm in experiment.ARMS
                       if all(np.allclose(data[arm], data[SELECTED], rtol=0., atol=1.e-12) for data in panels)), None)
    if equivalent is not None:
        for data in panels:
            del data[SELECTED]

    fig = plt.figure(figsize=(11.4, 7.1), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.14, 1., 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    a, b, c, d = (fig.add_subplot(grid[row, column]) for row, column in ((1, 0), (1, 1), (2, 0), (2, 1)))
    panel(a, coverage, 'A  Coverage of target intervals', 'Units with ≥1 interval', 2,
          fold_points=points,
          xticklabels=[f'{name} ({count} units)' for name, count in zip(AREAS, region_counts, strict=True)])
    panel(b, target_rate, 'B  1–2 ms after a 2–15 ms interval', 'Intervals per unit per second', 3)
    panel(c, rank_error, 'C  Per-unit rate distribution error', 'Wasserstein distance (lower is better)', 3)
    panel(d, short, 'D  All 2–5 ms intervals', 'Intervals per unit per second', 2)
    handles, labels = a.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(MODELS), fontsize=9.5)
    fig.suptitle('Redistributing spike recovery in CIP 4 and V3A 4', fontsize=16, color=INK, weight='semibold')
    distributed = sum(fold['selected'] != experiment.BASE for fold in report['records'])
    alignment = f' Train-selected results coincide with {MODELS[equivalent][0].lower()}.' if equivalent else ''
    fig.supxlabel('Bars are held-out fold means. Coverage dots show individual folds, averaging paired graphs for simulated arms.\n'
                  f'Training selected a distributed allocation in {distributed} of {len(report["records"])} folds.{alignment}',
                  fontsize=8.9, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=experiment.OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report, region_counts = verified_summary(args.summary)
    target = args.output or args.summary.with_name('distributed_recovery_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, region_counts, target)
    print(target)


if __name__ == '__main__':
    main()
