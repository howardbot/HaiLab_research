"""Verify the paired spikes and plot inward interruption after completed doublets."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_inward_experiment as experiment
from mechanistic_doublet_feedback_visual import compare_profiles, independently_pool, recount
from mechanistic_preintegrating_reset_visual import heading, panel, prettify
from mechanistic_structure_pi_visual import INK, MUTED


RECORDED, SELECTED = 'recorded', 'selected'
MODEL_ARMS = (*experiment.ARMS, SELECTED)
MODELS = {
    RECORDED: ('Recorded', INK),
    experiment.ABLATED: ('Neither post-pair change', '#a1a8af'),
    experiment.BASE: ('Outward feedback', '#4a7fa1'),
    'inward_interruption': ('Inward interruption', '#b46339'),
    'interruption_and_feedback': ('Both', '#168277'),
    SELECTED: ('Train-selected', '#ac5067'),
}
SHORT_LABELS = ('Recorded', 'Neither', 'Outward', 'Inward', 'Both', 'Selected')
FOLLOW_LABELS = ('<2 ms', '2–5 ms', '5–10 ms', '10–20 ms', 'No spike <20 ms')
FOLLOW_COLORS = ('#ad5f65', '#de9462', '#b6b880', '#6fa3ad', '#d0dce4')


def recount_following(events, weights, area, hz):
    """Independently count the six next-spike bins on complete 20-ms opportunities."""
    trains = {}
    counts = np.zeros((2, 6))
    edges = np.rint(np.array([1., 2., 5., 10., 20.]) * hz / 1000).astype(int)
    one, two, _, _, twenty = edges
    end = round(.5 * hz)
    for tick, trial, unit in zip(*events, strict=True):
        trains.setdefault((int(trial), int(unit)), []).append(int(tick))
    for (trial, unit), ticks in trains.items():
        ticks.sort()
        for index in range(1, len(ticks)):
            second = ticks[index]
            if not (0 <= second <= end - twenty and one <= second - ticks[index - 1] < two):
                continue
            after = ticks[index + 1] - second if index + 1 < len(ticks) else twenty
            band = sum(after >= edge for edge in edges)
            counts[area[unit], band] += weights[trial]
    return counts


def verify(path):
    report = json.loads(path.read_text())
    phase = experiment.phase
    if (report['status'] != 'complete' or report['pair'] != experiment.burst.PAIR
            or {row['fold'] for row in report['records']} != set(range(4))
            or len(report['records']) != 4 or set(report['overall']) != set(MODEL_ARMS)):
        raise ValueError('Expected the complete pair-4 inward interruption comparison')
    for name, sha in (report['config']['sources'] | report['config']['source_sha256']).items():
        phase.assert_hash(Path(name), sha)
    cases, manifest = phase.prior.prepare()
    if manifest != report['config']['recovery_manifest']:
        raise ValueError('The frozen parent manifest differs from this comparison')
    cases = {row['fold']: row for row in cases if row['pair'] == experiment.burst.PAIR}
    prior = experiment.prior
    old_report = json.loads((prior.OUT / 'summary.json').read_text())
    old_cases = {row['fold']: row for row in old_report['records']}
    timing = experiment.timing
    sessions = [timing.native_trial_spikes(timing.load(area)) for area in experiment.burst.PAIR.split('/')]
    pool = {arm: [] for arm in MODELS}
    for record in report['records']:
        fold = record['fold']
        case = cases[fold]
        ancestor = old_cases[fold]
        rows = {(row['arm'], row['graph']): row for row in record['outer']}
        if (len(rows) != len(record['outer']) or len(record['graphs']) != 2
                or {item['graph'] for item in record['graphs']} != {0, 1}
                or set(rows) != {(arm, index) for arm in experiment.ARMS for index in (0, 1)}
                or record['inherited_arm'] != ancestor['selected']
                or record['selected'] not in experiment.ARMS):
            raise ValueError(f'Invalid frozen paired comparison in fold {fold}')
        fit_path = Path(case['parent_fit_path'])
        phase.assert_hash(fit_path, case['parent_fit_sha256'])
        with np.load(fit_path, allow_pickle=False) as fit:
            events = timing.trial_events(sessions, fit['test_rows'])
            weights, area = fit['real_weights'], fit['area']
            values, short = recount(events, weights, area, timing.TICK_HZ)
            counts = recount_following(events, weights, area, timing.TICK_HZ)
            compare_profiles(values, record['real_doublets'], f'Recorded fold {fold}')
            np.testing.assert_allclose(counts, record['real_following_counts'], rtol=0., atol=1e-12)
            pool[RECORDED].append((values, short, counts))
        old_graphs = {item['graph']: item for item in ancestor['graphs']}
        anchors = {experiment.BASE: ancestor['selected'], experiment.ABLATED: prior.BASE}
        for desc in record['graphs']:
            index = desc['graph']
            source = path.parent / desc['raw_path']
            frozen = prior.OUT / old_graphs[index]['raw_path']
            phase.assert_hash(source, desc['raw_sha256'])
            phase.assert_hash(frozen, old_graphs[index]['raw_sha256'])
            with np.load(source, allow_pickle=False) as raw, np.load(frozen, allow_pickle=False) as old:
                identity = str(raw['pair']), int(raw['fold']), int(raw['graph'])
                if identity != (experiment.burst.PAIR, fold, index):
                    raise ValueError(f'Spike file belongs to a different experiment: {source}')
                for key in ('area', 'conditions', 'groups', 'weights', 'seed', 'dt_s', 'start_s', 'end_s'):
                    np.testing.assert_array_equal(raw[key], old[key], err_msg=key)
                area, weights = raw['area'], raw['weights']
                hz = round(1. / float(raw['dt_s']))
                shift = round(float(raw['start_s']) * hz)
                for arm in experiment.ARMS:
                    prefix = f'{arm}_graph{index}_'
                    if arm in anchors:
                        old_prefix = f'{anchors[arm]}_graph{index}_'
                        for key in phase.EVENTS:
                            np.testing.assert_array_equal(raw[prefix + key], old[old_prefix + key], err_msg=key)
                    events = raw[prefix + 'spike_step'] + shift, raw[prefix + 'spike_trial'], raw[prefix + 'spike_unit']
                    values, short = recount(events, weights, area, hz)
                    counts = recount_following(events, weights, area, hz)
                    row = rows[arm, index]
                    compare_profiles(values, row['doublets'], f'{arm}, fold {fold} graph {index}')
                    np.testing.assert_allclose(short, np.asarray(row['bands']['events_per_unit_s'])[:, -1], rtol=0., atol=1e-12)
                    np.testing.assert_allclose(counts, row['following_counts'], rtol=0., atol=1e-12)
                    pool[arm].append((values, short, counts))
                    if arm == record['selected']:
                        pool[SELECTED].append((values, short, counts))
    for arm, items in pool.items():
        prefix = 'real_' if arm == RECORDED else ''
        expected = report if arm == RECORDED else report['overall'][arm]
        values, short, counts = zip(*items, strict=True)
        compare_profiles(independently_pool(values), expected[prefix + 'doublets'], f'{arm} pooled')
        np.testing.assert_allclose(np.mean(short, axis=0), np.asarray(expected[prefix + 'bands']['events_per_unit_s'])[:, -1],
                                   rtol=0., atol=1e-12)
        np.testing.assert_allclose(np.sum(counts, axis=0), expected[prefix + 'following_counts'], rtol=0., atol=1e-12)
    return report


def draw_following(ax, counts):
    from matplotlib.ticker import PercentFormatter

    visible = [(arm, label) for arm, label in zip(MODELS, SHORT_LABELS, strict=True) if arm in counts]
    width = len(visible) + 1.4
    handles = []
    for region, name in enumerate(('CIP', 'V3A')):
        offset = region * width
        for index, (arm, label) in enumerate(visible):
            values = np.asarray(counts[arm])[region]
            merged = np.r_[values[:2].sum(), values[2:]]
            shares = 100. * merged / merged.sum() if merged.sum() else np.zeros(5)
            bottom = 0.
            for band, (share, color) in enumerate(zip(shares, FOLLOW_COLORS, strict=True)):
                handle = ax.bar(offset + index, share, width=.8, bottom=bottom, color=color, zorder=3)
                if region == index == 0:
                    handles.append(handle)
                bottom += share
        ax.text(offset + (len(visible) - 1) / 2., 104, name, ha='center', va='bottom', fontsize=8.5, color=INK)
    locations = np.r_[np.arange(len(visible)), width + np.arange(len(visible))]
    names = [name for _, name in visible]
    ax.set(xticks=locations, xticklabels=names * 2, ylim=(0., 113.), ylabel='Share of eligible pairs')
    ax.tick_params(axis='x', labelsize=7.25, rotation=28)
    ax.yaxis.set_major_formatter(PercentFormatter())
    prettify(ax)
    heading(ax, 'D  Next spike after a pair with 20 ms follow-up')
    ax.legend(handles, FOLLOW_LABELS, ncol=3, fontsize=7, loc='lower center', bbox_to_anchor=(.5, -.39),
              frameon=False, handlelength=1.2, columnspacing=1.)


def draw(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    equivalent = next((arm for arm in experiment.ARMS if all(row['selected'] == arm for row in report['records'])), None)
    displayed = {arm: report if arm == RECORDED else report['overall'][arm] for arm in MODELS
                 if arm != SELECTED or equivalent is None}
    profiles = {arm: row['real_doublets' if arm == RECORDED else 'doublets'] for arm, row in displayed.items()}
    ordinary = {arm: np.asarray(row['real_bands' if arm == RECORDED else 'bands']['events_per_unit_s'])[:, -1]
                for arm, row in displayed.items()}
    counts = {arm: row['real_following_counts' if arm == RECORDED else 'following_counts']
              for arm, row in displayed.items()}
    probability = {arm: 100. * np.asarray(row['continuation_probability'], dtype=float) for arm, row in profiles.items()}
    maximum = max(1., *(float(np.max(row[np.isfinite(row)], initial=0.)) for row in probability.values()))
    draw_panel = experiment.engine.rebind(panel, 'MODELS', MODELS)
    fig = plt.figure(figsize=(13.5, 8.25), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(4, 2, height_ratios=(.14, 1., 1.05, .09))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    a, b, c, d = (fig.add_subplot(grid[row, col]) for row, col in ((1, 0), (1, 1), (2, 0), (2, 1)))
    draw_panel(a, probability, 'A  2–5 ms continuation after a 1–2 ms pair', '.1f', 'Eligible pairs continued (%)',
               limits=(0., 1.22 * maximum))
    draw_panel(b, {arm: row['pair_rate'] for arm, row in profiles.items()},
               'B  Eligible 1–2 ms source pairs', '.3f', 'Pairs per unit per second')
    draw_panel(c, ordinary, 'C  All 2–5 ms intervals', '.3f', 'Intervals per unit per second')
    draw_following(d, counts)
    handles, labels = a.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(labels), fontsize=8.8, columnspacing=1.5)
    fig.suptitle('Interrupting inward drive after a fast spike pair in CIP 4 and V3A 4',
                 fontsize=16, color=INK, weight='semibold')
    num = sum(row['selected'] in experiment.engine.MODES for row in report['records'])
    choice = (f'Training selected {MODELS[equivalent][0].lower()} in all four folds.' if equivalent else
              f'Training selected inward interruption in {num} of 4 folds.')
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.text(.5, .5, 'Four held-out folds. A and B require 5 ms of follow-up. D pools pairs with 20 ms of follow-up.\n'
                + choice, ha='center', va='center',
                transform=footer.transAxes, fontsize=8.6, color=MUTED)
    fig.savefig(output, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=experiment.OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    actual = verify(args.summary)
    destination = args.output or args.summary.with_name('doublet_inward_validation.png')
    draw(actual, destination)
    print(destination)


if __name__ == '__main__':
    main()
