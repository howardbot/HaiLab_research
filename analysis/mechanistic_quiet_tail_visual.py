"""Verify and plot held-out history-specific late-conductance effects."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_quiet_tail_experiment as experiment
from mechanistic_preintegrating_reset_visual import panel
from mechanistic_quiet_doublet_visual import compare, validate_spike_bands
from mechanistic_structure_pi_visual import INK, MUTED


RECORDED = 'recorded'
SELECTED = 'selected'
SIMULATED = (*experiment.ARMS, SELECTED)
MODELS = {
    RECORDED: ('Recorded', INK),
    experiment.BASE: ('Inherited model', '#65869c'),
    'e_late_feedback': ('Late E feedback', '#b46339'),
    'i_quiet_cutoff': ('I tail cutoff', '#168277'),
    'both_tail_controls': ('Both controls', '#6f5a8f'),
    SELECTED: ('Train-selected', '#ac5067'),
}


def count_tail(events, weights, area, hz):
    """Count each history-window pair directly from successive spikes in a train."""
    trains = {}
    for tick, trial, unit in zip(*events, strict=True):
        trains.setdefault((int(trial), int(unit)), []).append(int(tick))
    two, split, three, five, ten, fifteen = (round(value * hz / 1000) for value in (2, 2.5, 3, 5, 10, 15))
    end = round(.5 * hz)
    counts = np.zeros((2, 2, 3))
    for (trial, unit), spikes in trains.items():
        spikes.sort()
        for before, source, target in zip(spikes[:-2], spikes[1:-1], spikes[2:], strict=True):
            if source < 0 or target >= end:
                continue
            previous, current = source - before, target - source
            if not two <= current < five or not (five <= previous < ten or previous >= fifteen):
                continue
            counts[area[unit], int(previous >= fifteen), int(current >= split) + int(current >= three)] += weights[trial]
    return counts / (.5 * weights.sum() * np.bincount(area)[:, None, None])


def verify_summary(path):
    report = json.loads(path.read_text())
    records = report['records']
    if (report['status'] != 'complete' or report['pair'] != experiment.burst.PAIR
            or len(records) != 4 or {case['fold'] for case in records} != set(range(4))
            or set(report['overall']) != set(SIMULATED)):
        raise ValueError('Expected all four held-out quiet-tail folds')
    for source, digest in (report['config']['source_sha256'] | report['config']['sources']).items():
        experiment.phase.assert_hash(Path(source), digest)
    parent_path = experiment.prior.OUT / 'summary.json'
    parents = {row['fold']: row for row in json.loads(parent_path.read_text())['records']}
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
                or len(record['outer']) != len(rows) or set(rows) != {(arm, g) for arm in experiment.ARMS for g in (0, 1)}
                or record['selected'] not in experiment.ARMS):
            raise ValueError(f'Invalid held-out design in fold {fold}')
        fit_path = Path(cases[fold]['parent_fit_path'])
        experiment.phase.assert_hash(fit_path, cases[fold]['parent_fit_sha256'])
        with np.load(fit_path, allow_pickle=False) as fit:
            events = timing.trial_events(sessions, fit['test_rows'])
            area, weights = fit['area'], fit['real_weights']
            compare(count_tail(events, weights, area, timing.TICK_HZ), record['real_tail_bands'], 'Recorded tail rates')
            bands = experiment.quiet.bands(events, weights, area, timing.TICK_HZ)
            compare(bands['events_per_unit_s'], record['real_bands']['events_per_unit_s'], 'Recorded interval rates')

        inherited = parents[fold]
        parent_graphs = {d['graph']: d for d in inherited['graphs']}
        for descriptor in record['graphs']:
            graph = descriptor['graph']
            archive_path = path.parent / descriptor['raw_path']
            old_path = parent_path.parent / parent_graphs[graph]['raw_path']
            for source, digest in ((archive_path, descriptor['raw_sha256']), (old_path, parent_graphs[graph]['raw_sha256'])):
                experiment.phase.assert_hash(source, digest)
            with np.load(archive_path, allow_pickle=False) as raw, np.load(old_path, allow_pickle=False) as old:
                if (str(raw['pair']), int(raw['fold']), int(raw['graph'])) != (experiment.burst.PAIR, fold, graph):
                    raise ValueError(f'Archive identity differs: {archive_path}')
                for key in ('area', 'conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw[key], old[key], err_msg=key)
                area, weights = raw['area'], raw['weights']
                hz = round(1. / float(raw['dt_s']))
                shift = round(float(raw['start_s']) * hz)
                for arm in experiment.ARMS:
                    row = rows[arm, graph]
                    validate_spike_bands(raw, graph, row)
                    prefix = f'{arm}_graph{graph}_'
                    events = (raw[prefix + 'spike_step'] + shift, raw[prefix + 'spike_trial'], raw[prefix + 'spike_unit'])
                    compare(count_tail(events, weights, area, hz), row['tail_bands'], f'{arm} tail rates')
                    if arm == experiment.BASE:
                        parent_prefix = f'{inherited["selected"]}_graph{graph}_'
                        for key in experiment.phase.EVENTS:
                            np.testing.assert_array_equal(raw[prefix + key], old[parent_prefix + key], err_msg=key)
                    by_arm[arm].append(row)
                by_arm[SELECTED].append(rows[record['selected'], graph])

    compare(np.mean([row['real_tail_bands'] for row in records], axis=0), report['real_tail_bands'], 'Recorded pooled tail rates')
    compare(np.mean([row['real_bands']['events_per_unit_s'] for row in records], axis=0),
            report['real_bands']['events_per_unit_s'], 'Recorded pooled interval rates')
    for arm, rows in by_arm.items():
        summary = report['overall'][arm]
        compare(np.mean([row['tail_bands'] for row in rows], axis=0), summary['tail_bands'], f'{arm} pooled tail rates')
        compare(np.mean([row['bands']['events_per_unit_s'] for row in rows], axis=0),
                summary['bands']['events_per_unit_s'], f'{arm} pooled interval rates')
    return report


def long_by_fold(records):
    result = {arm: [] for arm in MODELS}
    for fold in sorted(records, key=lambda row: row['fold']):
        result[RECORDED].append(np.asarray(fold['real_tail_bands'])[:, 1, 2])
        means = {arm: np.mean([np.asarray(row['tail_bands'])[:, 1, 2] for row in fold['outer'] if row['arm'] == arm], axis=0)
                 for arm in experiment.ARMS}
        for arm, mean in means.items():
            result[arm].append(mean)
        result[SELECTED].append(means[fold['selected']])
    return result


def draw(report, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    draw_panel = experiment.engine.rebind(panel, 'MODELS', MODELS)
    overall = report['overall']
    tails = {RECORDED: np.asarray(report['real_tail_bands']),
             **{arm: np.asarray(overall[arm]['tail_bands']) for arm in SIMULATED}}
    ordinary = {RECORDED: np.asarray(report['real_bands']['events_per_unit_s']),
                **{arm: np.asarray(overall[arm]['bands']['events_per_unit_s']) for arm in SIMULATED}}
    early_e = {arm: score[:, 0, 1] for arm, score in tails.items()}
    late_i = {arm: score[:, 1, 2] for arm, score in tails.items()}
    all_short = {arm: score[:, -1] for arm, score in ordinary.items()}
    all_ultra = {arm: score[:, :-1].sum(axis=1) for arm, score in ordinary.items()}
    points = long_by_fold(report['records'])
    panels = (early_e, late_i, all_short, all_ultra, points)
    equivalent = next((arm for arm in experiment.ARMS
                       if all(np.allclose(d[arm], d[SELECTED], rtol=0., atol=1e-12) for d in panels)), None)
    if equivalent is not None:
        for data in panels:
            del data[SELECTED]

    fig = plt.figure(figsize=(12.6, 7.25), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.13, 1., 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    a, b, c, d = (fig.add_subplot(grid[row, col]) for row, col in ((1, 0), (1, 1), (2, 0), (2, 1)))
    units = 'Intervals per unit per second'
    draw_panel(a, early_e, 'A  2.5–3 ms after a 5–10 ms interval', '.3f', units)
    peak = max(float(np.max(values)) for values in points.values())
    draw_panel(b, late_i, 'B  3–5 ms after an interval of at least 15 ms', '.3f', units, limits=(0., 1.12 * peak))
    draw_panel(c, all_short, 'C  All 2–5 ms intervals', '.3f', units)
    draw_panel(d, all_ultra, 'D  All 1–2 ms intervals', '.3f', units)
    visible = [arm for arm in MODELS if arm in late_i]
    offsets = .15 * (np.arange(len(visible)) - (len(visible) - 1) / 2.)
    for arm, offset in zip(visible, offsets, strict=True):
        b.scatter(np.arange(2) + offset, points[arm][2], marker='D', s=20, color=MODELS[arm][1],
                  edgecolor='white', linewidth=.6, zorder=6)
    handles, labels = a.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(labels), fontsize=8.6)
    fig.suptitle('Late controls on short intervals in CIP 4 and V3A 4', fontsize=16, color=INK, weight='semibold')
    alignment = f' Train-selected values match {MODELS[equivalent][0].lower()}.' if equivalent else ''
    selected = sum(row['selected'] != experiment.BASE for row in report['records'])
    fig.supxlabel('Bars average four held-out folds. Panel B diamonds show fold 2.\n'
                  f'Training selected a new arm in {selected} of 4 folds.{alignment}', fontsize=8.6, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=experiment.OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = verify_summary(args.summary)
    target = args.output or args.summary.with_name('quiet_tail_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, target)
    print(target)


if __name__ == '__main__':
    main()
