"""Validate and plot held-out effects of allowing pre-release voltage integration."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import mechanistic_preintegrating_reset_experiment as experiment
from mechanistic_quiet_doublet_visual import AREAS, compare, heading, validate_spike_bands
from mechanistic_structure_pi_visual import INK, MUTED, prettify, sha


RECORDED, SELECTED = 'recorded', 'selected'
MODELS = {
    RECORDED: ('Recorded', INK),
    experiment.BASE: ('Inherited clamp', '#65869c'),
    'gate_bypass': ('Gate bypass', '#b46339'),
    'advance_clamp': ('Earlier reset release', '#168277'),
    'advance_and_bypass': ('Earlier release + bypass', '#6f5a8f'),
    SELECTED: ('Train-selected', '#ac5067'),
}
SIMULATED = (*experiment.ARMS, SELECTED)


def verify_release(archive, index, row):
    fields = experiment.release_metrics.RELEASE_FIELDS
    prefix = f'{row["arm"]}_graph{index}_release_'
    if 'trial_access' not in archive:
        if row['release_voltage'] is not None or any(prefix + field in archive for field in fields):
            raise ValueError('Inactive fold unexpectedly has release diagnostics')
        return
    result = {field: archive[prefix + field] for field in fields}
    p = SimpleNamespace(**{key: float(archive[key]) for key in ('dt_s', 'start_s', 'end_s', 'reset_mv', 'threshold_mv')})
    access = archive['trial_access']
    width = max(access.shape[1], int(result['spike_unit'].max(initial=-1)) + 1)
    access = np.pad(access, ((0, 0), (0, width - access.shape[1])))
    profile = experiment.release_metrics.release_profile(result, p, archive['area'], archive['weights'], trial_access=access)
    if profile != row['release_voltage']:
        raise ValueError(f'{row["arm"]} release statistics differ from the archived traces')


def verified_summary(path):
    report = json.loads(path.read_text())
    records = report['records']
    if (report['status'] != 'complete' or report['pair'] != experiment.burst.PAIR
            or len(records) != 4 or {case['fold'] for case in records} != set(range(4))
            or set(report['overall']) != set(SIMULATED)):
        raise ValueError('Expected all four held-out pair-4 voltage preparation folds')
    for source, expected in (report['config']['source_sha256'] | report['config']['sources']).items():
        if sha(Path(source)) != expected:
            raise ValueError(f'Source hash differs: {source}')

    cases, manifest = experiment.phase.prior.prepare()
    if manifest != report['config']['recovery_manifest']:
        raise ValueError('The frozen recording manifest differs')
    cases = {row['fold']: row for row in cases if row['pair'] == experiment.burst.PAIR}
    timing = experiment.timing
    sessions = [timing.native_trial_spikes(timing.load(name)) for name in experiment.burst.PAIR.split('/')]
    by_arm = {arm: [] for arm in SIMULATED}
    for case in records:
        fold = case['fold']
        rows = {(row['arm'], row['graph']): row for row in case['outer']}
        graphs = case['graphs']
        if (len(graphs) != 2 or {graph['graph'] for graph in graphs} != {0, 1}
                or len(case['outer']) != len(rows) or set(rows) != {(arm, i) for arm in experiment.ARMS for i in (0, 1)}
                or case['selected'] not in experiment.ARMS):
            raise ValueError(f'Invalid held-out design in fold {fold}')
        fit_path = Path(cases[fold]['parent_fit_path'])
        experiment.phase.assert_hash(fit_path, cases[fold]['parent_fit_sha256'])
        with np.load(fit_path, allow_pickle=False) as fit:
            events = timing.trial_events(sessions, fit['test_rows'])
            weights, area = fit['real_weights'], fit['area']
            native_history = experiment.history.history_profile(events, weights, area, timing.TICK_HZ)
            native_bands = experiment.quiet.bands(events, weights, area, timing.TICK_HZ)
            compare(native_history['events_per_unit_s'], case['real_history']['events_per_unit_s'], f'Recorded history in fold {fold}')
            compare(native_bands['events_per_unit_s'], case['real_bands']['events_per_unit_s'], f'Recorded bands in fold {fold}')

        for graph in graphs:
            index = graph['graph']
            archive_path = path.parent / graph['raw_path']
            if sha(archive_path) != graph['raw_sha256']:
                raise ValueError(f'Spike archive hash differs: {archive_path}')
            with np.load(archive_path, allow_pickle=False) as archive:
                if (str(archive['pair']), int(archive['fold']), int(archive['graph'])) != (experiment.burst.PAIR, fold, index):
                    raise ValueError(f'Spike archive identity differs: {archive_path}')
                weights, area = archive['weights'], archive['area']
                hz = round(1. / float(archive['dt_s']))
                shift = round(float(archive['start_s']) * hz)
                for arm in experiment.ARMS:
                    row = rows[arm, index]
                    validate_spike_bands(archive, index, row)
                    verify_release(archive, index, row)
                    prefix = f'{arm}_graph{index}_'
                    events = (archive[prefix + 'spike_step'] + shift,
                              archive[prefix + 'spike_trial'], archive[prefix + 'spike_unit'])
                    observed = experiment.history.history_profile(events, weights, area, hz)
                    compare(observed['events_per_unit_s'], row['history']['events_per_unit_s'], f'{arm} history in fold {fold}')
                    by_arm[arm].append(row)
                by_arm[SELECTED].append(rows[case['selected'], index])

    compare(np.mean([r['real_history']['events_per_unit_s'] for r in records], axis=0),
            report['real_history_events_per_unit_s'], 'Recorded pooled history')
    compare(np.mean([r['real_bands']['events_per_unit_s'] for r in records], axis=0),
            report['real_bands']['events_per_unit_s'], 'Recorded pooled bands')
    for arm, rows in by_arm.items():
        summary = report['overall'][arm]
        compare(np.mean([r['history']['events_per_unit_s'] for r in rows], axis=0),
                summary['history_events_per_unit_s'], f'{arm} pooled history')
        compare(np.mean([r['bands']['events_per_unit_s'] for r in rows], axis=0),
                summary['bands']['events_per_unit_s'], f'{arm} pooled bands')
        pooled_release = experiment.pool_release(rows)
        if pooled_release != summary['release_voltage']:
            raise ValueError(f'{arm} pooled release differs from its graph-level breakdown')
    return report


def focus_by_fold(records):
    points = {arm: [] for arm in MODELS}
    for fold in sorted(records, key=lambda row: row['fold']):
        points[RECORDED].append(np.asarray(fold['real_history']['events_per_unit_s'])[:, 2, 0])
        graph_means = {
            arm: np.mean([np.asarray(row['history']['events_per_unit_s'])[:, 2, 0]
                          for row in fold['outer'] if row['arm'] == arm], axis=0)
            for arm in experiment.ARMS
        }
        for arm, mean in graph_means.items():
            points[arm].append(mean)
        points[SELECTED].append(graph_means[fold['selected']])
    return points


def panel(ax, values, title, fmt, ylabel, *, fold_points=None, limits=None):
    centers = np.arange(len(AREAS))
    visible = [arm for arm in MODELS if arm in values]
    offsets = (np.arange(len(visible)) - (len(visible) - 1) / 2.) * .15
    if limits is None:
        upper = max(float(np.max(v)) for v in values.values())
        if fold_points is not None:
            upper = max(upper, *(float(np.max(v)) for v in fold_points.values()))
        limits = (0., max(upper, 1.e-6) * 1.27)
    ax.set(xticks=centers, xticklabels=AREAS, xlim=(-.53, len(AREAS) - .47), ylim=limits, ylabel=ylabel)
    for arm, offset in zip(visible, offsets, strict=True):
        name, color = MODELS[arm]
        x = centers + offset
        bars = ax.bar(x, values[arm], width=.12, color=color, label=name, zorder=3)
        if fold_points is None:
            ax.bar_label(bars, labels=[format(value, fmt) if np.isfinite(value) else '' for value in values[arm]],
                         padding=3, fontsize=7.8, color=INK, zorder=5)
            continue
        points = np.asarray(fold_points[arm])
        jitter = np.linspace(-.035, .035, len(points))
        ax.scatter((x + jitter[:, None]).ravel(), points.ravel(), s=11, color='white',
                   edgecolor=color, linewidth=.7, zorder=4, clip_on=False)
        for slot, top, mean in zip(x, points.max(axis=0), values[arm], strict=True):
            ax.annotate(format(mean, fmt) if mean else '0', (slot, top), xytext=(0, 4), textcoords='offset points',
                        ha='center', va='bottom', fontsize=7.8, color=INK, zorder=5)
    prettify(ax)
    heading(ax, title)


def draw(report, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    models = report['overall']
    history = {RECORDED: np.asarray(report['real_history_events_per_unit_s']),
               **{arm: np.asarray(models[arm]['history_events_per_unit_s']) for arm in SIMULATED}}
    ordinary = {RECORDED: np.asarray(report['real_bands']['events_per_unit_s'])[:, -1],
                **{arm: np.asarray(models[arm]['bands']['events_per_unit_s'])[:, -1] for arm in SIMULATED}}
    focus = {arm: values[:, 2, 0] for arm, values in history.items()}
    continuation = {arm: values[:, 2, 1] for arm, values in history.items()}
    at_reset = {arm: np.asarray([row['at_reset_fraction'] for row in models[arm]['release_voltage']], dtype=float)
                for arm in SIMULATED}
    points = focus_by_fold(report['records'])
    panels = (focus, continuation, at_reset, ordinary, points)
    equivalent = next((arm for arm in experiment.ARMS
                       if all(np.allclose(data[arm], data[SELECTED], rtol=0., atol=1.e-12, equal_nan=True) for data in panels)), None)
    if equivalent is not None:
        for data in panels:
            del data[SELECTED]

    fig = plt.figure(figsize=(12.1, 7.3), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.14, 1., 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    a, b, c, d = (fig.add_subplot(grid[row, column]) for row, column in ((1, 0), (1, 1), (2, 0), (2, 1)))
    rate = 'Intervals per unit per second'
    panel(a, focus, 'A  1–2 ms after a 2–5 ms interval', '.4f', rate, fold_points=points)
    panel(b, at_reset, 'B  Voltage still at reset at the last held step', '.0%', 'Share of eligible releases', limits=(0., 1.))
    b.yaxis.set_major_formatter(PercentFormatter(1.))
    panel(c, continuation, 'C  2–5 ms after a 2–5 ms interval', '.3f', rate)
    panel(d, ordinary, 'D  All 2–5 ms intervals', '.3f', rate)
    handles, labels = a.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(labels), fontsize=8.9)
    fig.suptitle('Voltage preparation before refractory release in CIP 4 and V3A 4',
                 fontsize=16, color=INK, weight='semibold')
    n_folds = len(report['records'])
    n_active = sum(case['inherited_tau_s'] > 0. for case in report['records'])
    n_selected = sum(case['selected'] != experiment.BASE for case in report['records'])
    alignment = f' Train-selected values coincide with {MODELS[equivalent][0].lower()}.' if equivalent else ''
    fig.supxlabel(f'Spike rates average {n_folds} held-out folds. Dots show individual fold means across paired graphs. '
                  f'Reset fractions pool model releases across {n_active} active folds.\n'
                  f'Training selected an intervention in {n_selected} of {n_folds} folds.{alignment}',
                  fontsize=8.7, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=experiment.OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = verified_summary(args.summary)
    target = args.output or args.summary.with_name('preintegrating_reset_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, target)
    print(target)


if __name__ == '__main__':
    main()
