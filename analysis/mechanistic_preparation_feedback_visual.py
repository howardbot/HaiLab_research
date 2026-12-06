"""Verify and plot held-out voltage preparation and delayed-feedback effects."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_preparation_feedback_experiment as experiment
from mechanistic_preintegrating_reset_visual import focus_by_fold, panel, verify_release
from mechanistic_quiet_doublet_visual import compare, validate_spike_bands
from mechanistic_structure_pi_visual import INK, MUTED, sha


RECORDED, SELECTED = 'recorded', 'selected'
MODELS = {
    RECORDED: ('Recorded', INK),
    experiment.BASE: ('Inherited preparation', '#65869c'),
    'late_gate_opening': ('Late gate opening', '#b46339'),
    'delayed_feedback': ('Delayed feedback', '#168277'),
    'opening_and_feedback': ('Opening + feedback', '#6f5a8f'),
    SELECTED: ('Train-selected', '#ac5067'),
}
SIMULATED = (*experiment.ARMS, SELECTED)


def verify_summary(path):
    report = json.loads(path.read_text())
    records = report['records']
    if (report['status'] != 'complete' or report['pair'] != experiment.burst.PAIR
            or len(records) != 4 or {case['fold'] for case in records} != set(range(4))
            or set(report['overall']) != set(SIMULATED)):
        raise ValueError('Expected four complete pair-4 preparation and feedback folds')
    for source, digest in (report['config']['source_sha256'] | report['config']['sources']).items():
        experiment.phase.assert_hash(Path(source), digest)
    parent_path = experiment.prior.OUT / 'summary.json'
    experiment.phase.assert_hash(parent_path, report['config']['sources'][str(parent_path)])
    previous = {row['fold']: row for row in json.loads(parent_path.read_text())['records']}
    cases, manifest = experiment.phase.prior.prepare()
    if manifest != report['config']['recovery_manifest']:
        raise ValueError('The frozen recording manifest differs')
    cases = {case['fold']: case for case in cases if case['pair'] == experiment.burst.PAIR}
    timing = experiment.timing
    sessions = [timing.native_trial_spikes(timing.load(name)) for name in experiment.burst.PAIR.split('/')]
    by_arm = {arm: [] for arm in SIMULATED}
    for record in records:
        fold = record['fold']
        rows = {(row['arm'], row['graph']): row for row in record['outer']}
        if (len(record['graphs']) != 2 or {d['graph'] for d in record['graphs']} != {0, 1}
                or len(record['outer']) != len(rows) or set(rows) != {(arm, i) for arm in experiment.ARMS for i in (0, 1)}
                or record['selected'] not in experiment.ARMS):
            raise ValueError(f'Invalid held-out design in fold {fold}')
        fit_path = Path(cases[fold]['parent_fit_path'])
        experiment.phase.assert_hash(fit_path, cases[fold]['parent_fit_sha256'])
        with np.load(fit_path, allow_pickle=False) as fit:
            events = timing.trial_events(sessions, fit['test_rows'])
            area, weights = fit['area'], fit['real_weights']
            native = experiment.history.history_profile(events, weights, area, timing.TICK_HZ)
            bands = experiment.quiet.bands(events, weights, area, timing.TICK_HZ)
            compare(native['events_per_unit_s'], record['real_history']['events_per_unit_s'], f'Recorded history, fold {fold}')
            compare(bands['events_per_unit_s'], record['real_bands']['events_per_unit_s'], f'Recorded interval rates, fold {fold}')

        inherited = previous[fold]
        parent_graphs = {d['graph']: d for d in inherited['graphs']}
        parent_rows = {row['graph']: row for row in inherited['outer'] if row['arm'] == inherited['selected']}
        for descriptor in record['graphs']:
            graph = descriptor['graph']
            archive_path = path.parent / descriptor['raw_path']
            old_path = parent_path.parent / parent_graphs[graph]['raw_path']
            for source, digest in ((archive_path, descriptor['raw_sha256']), (old_path, parent_graphs[graph]['raw_sha256'])):
                if sha(source) != digest:
                    raise ValueError(f'Archive hash differs: {source}')
            with np.load(archive_path, allow_pickle=False) as raw, np.load(old_path, allow_pickle=False) as old:
                if (str(raw['pair']), int(raw['fold']), int(raw['graph'])) != (experiment.burst.PAIR, fold, graph):
                    raise ValueError(f'Archive identity differs: {archive_path}')
                area, weights = raw['area'], raw['weights']
                hz = round(1. / float(raw['dt_s']))
                shift = round(float(raw['start_s']) * hz)
                for arm in experiment.ARMS:
                    row = rows[arm, graph]
                    validate_spike_bands(raw, graph, row)
                    prefix = f'{arm}_graph{graph}_'
                    events = (raw[prefix + 'spike_step'] + shift, raw[prefix + 'spike_trial'], raw[prefix + 'spike_unit'])
                    profile = experiment.history.history_profile(events, weights, area, hz)
                    compare(profile['events_per_unit_s'], row['history']['events_per_unit_s'], f'{arm} interval history, fold {fold}')
                    if arm == experiment.BASE or record['inherited_tau_s'] == 0.:
                        parent_row = parent_rows[graph]
                        parent_prefix = f'{parent_row["arm"]}_graph{graph}_'
                        for key in experiment.phase.EVENTS:
                            np.testing.assert_array_equal(raw[prefix + key], old[parent_prefix + key], err_msg=key)
                        verify_release(old, graph, parent_row)
                        if row['release_voltage'] != parent_row['release_voltage']:
                            raise ValueError('Baseline release summary differs from the inherited arm')
                    else:
                        verify_release(raw, graph, row)
                    by_arm[arm].append(row)
                by_arm[SELECTED].append(rows[record['selected'], graph])

    compare(np.mean([r['real_history']['events_per_unit_s'] for r in records], axis=0),
            report['real_history_events_per_unit_s'], 'Recorded pooled history')
    compare(np.mean([r['real_bands']['events_per_unit_s'] for r in records], axis=0),
            report['real_bands']['events_per_unit_s'], 'Recorded pooled interval rates')
    for arm, rows in by_arm.items():
        summary = report['overall'][arm]
        compare(np.mean([r['history']['events_per_unit_s'] for r in rows], axis=0),
                summary['history_events_per_unit_s'], f'{arm} pooled history')
        compare(np.mean([r['bands']['events_per_unit_s'] for r in rows], axis=0),
                summary['bands']['events_per_unit_s'], f'{arm} pooled interval rates')
        if experiment.prior.pool_release(rows) != summary['release_voltage']:
            raise ValueError(f'{arm} pooled release differs from its fold records')
    return report


def draw(report, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    # Reuse the earlier figure's layout helpers without mutating its global arm definitions.
    rebind = experiment.engine.rebind
    draw_panel = rebind(panel, 'MODELS', MODELS)
    fold_points = rebind(rebind(focus_by_fold, 'MODELS', MODELS), 'experiment', experiment)
    models = report['overall']
    history = {RECORDED: np.asarray(report['real_history_events_per_unit_s']),
               **{arm: np.asarray(models[arm]['history_events_per_unit_s']) for arm in SIMULATED}}
    ordinary = {RECORDED: np.asarray(report['real_bands']['events_per_unit_s'])[:, -1],
                **{arm: np.asarray(models[arm]['bands']['events_per_unit_s'])[:, -1] for arm in SIMULATED}}
    focus = {arm: values[:, 2, 0] for arm, values in history.items()}
    continuation = {arm: values[:, 2, 1] for arm, values in history.items()}
    at_reset = {arm: np.asarray([row['at_reset_fraction'] for row in models[arm]['release_voltage']], dtype=float)
                for arm in SIMULATED}
    points = fold_points(report['records'])
    panels = (focus, continuation, ordinary, at_reset, points)
    equivalent = next((arm for arm in experiment.ARMS
                       if all(np.allclose(data[arm], data[SELECTED], rtol=0., atol=1.e-12, equal_nan=True) for data in panels)), None)
    if equivalent is not None:
        for data in panels:
            del data[SELECTED]

    fig = plt.figure(figsize=(12.2, 7.3), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.13, 1., 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    a, b, c, d = (fig.add_subplot(grid[row, column]) for row, column in ((1, 0), (1, 1), (2, 0), (2, 1)))
    rate = 'Intervals per unit per second'
    draw_panel(a, focus, 'A  1–2 ms after a 2–5 ms interval', '.4f', rate, fold_points=points)
    draw_panel(b, continuation, 'B  2–5 ms after a 2–5 ms interval', '.3f', rate)
    draw_panel(c, ordinary, 'C  All 2–5 ms intervals', '.3f', rate)
    draw_panel(d, at_reset, 'D  Voltage at reset at the last held step', '.0%', 'Share of eligible releases', limits=(0., 1.))
    d.yaxis.set_major_formatter(PercentFormatter(1.))
    handles, labels = a.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(labels), fontsize=8.6)
    fig.suptitle('Early voltage preparation and delayed feedback in CIP 4 and V3A 4',
                 fontsize=16, color=INK, weight='semibold')
    n_active = sum(case['inherited_tau_s'] > 0. for case in report['records'])
    n_selected = sum(case['selected'] != experiment.BASE for case in report['records'])
    alignment = f' Train-selected values match {MODELS[equivalent][0].lower()}.' if equivalent else ''
    fig.supxlabel(f'Bars average {len(report["records"])} held-out folds. Dots show fold means across paired graphs. '
                  f'Reset fractions pool simulated releases across {n_active} active folds.\n'
                  f'Training selected a new arm in {n_selected} of {len(report["records"])} folds.{alignment}',
                  fontsize=8.6, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=experiment.OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = verify_summary(args.summary)
    target = args.output or args.summary.with_name('preparation_feedback_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, target)
    print(target)


if __name__ == '__main__':
    main()
