"""Recount delayed-recovery outcomes and plot the paired route comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_recovery_experiment as experiment
from mechanistic_doublet_feedback_visual import compare_profiles, independently_pool, recount
from mechanistic_doublet_inward_visual import recount_following
from mechanistic_preintegrating_reset_visual import panel
from mechanistic_structure_pi_visual import INK, MUTED


RECORDED, SELECTED = 'recorded', 'selected'
BASE, ARMS = experiment.BASE, experiment.ARMS
SOURCE, PARTNER, REPEATED = experiment.engine.MODES
MODELS = {
    RECORDED: ('Recorded', INK),
    BASE: ('Inherited', '#718597'),
    SOURCE: ('First pair, source cell', '#168277'),
    PARTNER: ('First pair, same-area partner', '#6385b1'),
    REPEATED: ('Repeated, source cell', '#b46339'),
    SELECTED: ('Train-selected', '#a14d6e'),
}


def traces(events):
    """Index source-cell trains for one raw simulation run."""
    by_cell = {}
    for step, trial, unit in zip(*events, strict=True):
        by_cell.setdefault((int(trial), int(unit)), []).append(int(step))
    return {key: np.sort(ticks) for key, ticks in by_cell.items()}


def recount_deliveries(by_cell, is_inhibitory, hz, onset, end, repeat):
    bounds = [round(ms * hz / 1000) for ms in (1., 2., 10.)]
    one, two, delay = bounds
    opportunities = []
    for (trial, unit), ticks in by_cell.items():
        if is_inhibitory[unit]:
            continue
        gaps = np.diff(ticks)
        hit = np.flatnonzero((gaps >= one) & (gaps < two) & (ticks[1:] >= onset))
        for i in hit:
            next_gap = gaps[i + 1] if i + 1 < len(gaps) else np.inf
            opportunities.append((trial, ticks[i + 1], unit, next_gap))
    opportunities.sort()
    if not repeat:
        opportunities = [row for i, row in enumerate(opportunities) if i == 0 or row[0] != opportunities[i - 1][0]]
    delivery = [(step, trial, unit) for trial, step, unit, gap in opportunities if step + delay <= end and gap > delay]
    pending = sum(step + delay > end for _, step, _, _ in opportunities)
    result = dict(recovery_scheduled=len(opportunities), recovery_delivered=len(delivery),
                  recovery_canceled=len(opportunities) - len(delivery) - pending, recovery_pending=pending)
    return np.asarray(sorted(delivery), dtype=int).reshape(-1, 3), result


def matched_continuation(by_arm, anchors, weights, area, hz, onset):
    """Compare the same delivered source episodes through a complete 20 ms."""
    fractions = {arm: np.zeros((2, 2)) for arm in (BASE, SOURCE, PARTNER)}
    ten, twenty = (round(ms * hz / 1000) for ms in (10., 20.))
    for step, trial, unit in anchors:
        if step - onset + twenty > round(.5 * hz):
            continue
        region = area[unit]
        for arm, counts in fractions.items():
            tick = by_arm[arm][int(trial), int(unit)]
            location = np.searchsorted(tick, step)
            if location < 1 or location >= len(tick) or tick[location] != step:
                raise ValueError('A commonly delivered episode is absent from the inherited source train')
            if not round(.001 * hz) <= step - tick[location - 1] < round(.002 * hz):
                raise ValueError('Matched source episode has an invalid preceding interval')
            next_gap = tick[location + 1] - step if location + 1 < len(tick) else np.inf
            if next_gap <= ten:
                raise ValueError('Delivered episode violates the common silent period before delivery')
            counts[region, 0] += weights[trial]
            counts[region, 1] += weights[trial] * (next_gap < twenty)
    return fractions


def verify(path):
    report = json.loads(path.read_text())
    phase, timing = experiment.phase, experiment.timing
    rows = report['records']
    if (report['status'] != 'complete' or report['pair'] != experiment.burst.PAIR or len(rows) != 4
            or {row['fold'] for row in rows} != set(range(4)) or set(report['overall']) != {*ARMS, SELECTED}):
        raise ValueError('Expected all four completed pair-4 delayed-recovery comparisons')
    for name, sha in (report['config']['sources'] | report['config']['source_sha256']).items():
        phase.assert_hash(Path(name), sha)
    cases, manifest = phase.prior.prepare()
    if manifest != report['config']['recovery_manifest']:
        raise ValueError('The frozen recording manifest differs')
    cases = {row['fold']: row for row in cases if row['pair'] == experiment.burst.PAIR}
    parent = experiment.prior
    old = {row['fold']: row for row in json.loads((parent.OUT / 'summary.json').read_text())['records']}
    sessions = [timing.native_trial_spikes(timing.load(area)) for area in experiment.burst.PAIR.split('/')]
    pool = {arm: [] for arm in MODELS}
    matched = {arm: np.zeros((2, 2)) for arm in (BASE, SOURCE, PARTNER)}
    for row in rows:
        fold = row['fold']
        prior = old[fold]
        if (len(row['graphs']) != 2 or {item['graph'] for item in row['graphs']} != {0, 1}
                or len(row['outer']) != len(ARMS) * 2 or row['selected'] not in ARMS):
            raise ValueError(f'Expected both raw network instances in fold {fold}')
        with np.load(cases[fold]['parent_fit_path'], allow_pickle=False) as fit:
            events = timing.trial_events(sessions, fit['test_rows'])
            weights, area, hz = fit['real_weights'], fit['area'], timing.TICK_HZ
            pair, short = recount(events, weights, area, hz)
            counts = recount_following(events, weights, area, hz)
            np.testing.assert_allclose(counts, row['real_following_counts'], atol=1e-12, rtol=0.)
            pool[RECORDED].append((pair, short, counts))
        for desc in row['graphs']:
            graph = desc['graph']
            archived = next(item for item in prior['graphs'] if item['graph'] == graph)
            new_file, old_file = path.parent / desc['raw_path'], parent.OUT / archived['raw_path']
            phase.assert_hash(new_file, desc['raw_sha256'])
            phase.assert_hash(old_file, archived['raw_sha256'])
            with np.load(new_file, allow_pickle=False) as raw, np.load(old_file, allow_pickle=False) as frozen:
                if (str(raw['pair']), int(raw['fold']), int(raw['graph'])) != (report['pair'], fold, graph):
                    raise ValueError('Archive belongs to a different experimental run')
                for key in ('seed', 'area', 'conditions', 'groups', 'weights', 'dt_s', 'start_s', 'end_s', 'synthetic_inhibitory'):
                    np.testing.assert_array_equal(raw[key], frozen[key], err_msg=key)
                hz = round(1. / float(raw['dt_s']))
                onset = round(-float(raw['start_s']) * hz)
                end = round((float(raw['end_s']) - float(raw['start_s'])) * hz)
                area, weights, is_i = raw['area'], raw['weights'], raw['synthetic_inhibitory']
                by_arm, anchors = {}, {}
                for arm in ARMS:
                    match, = (item for item in row['outer'] if item['graph'] == graph and item['arm'] == arm)
                    prefix = f'{arm}_graph{graph}_'
                    if arm == BASE:
                        for key in (*phase.EVENTS, 'curve', 'lag'):
                            np.testing.assert_array_equal(raw[prefix + key], frozen[f'{prior["selected"]}_graph{graph}_' + key])
                    event = tuple(raw[prefix + key] for key in ('spike_step', 'spike_trial', 'spike_unit'))
                    shifted = event[0] - onset, *event[1:]
                    pair, short = recount(shifted, weights, area, hz)
                    counts = recount_following(shifted, weights, area, hz)
                    compare_profiles(pair, match['doublets'], f'{arm}, fold {fold} graph {graph}')
                    np.testing.assert_allclose(counts, match['following_counts'], atol=1e-12, rtol=0.)
                    np.testing.assert_allclose(short, np.asarray(match['bands']['events_per_unit_s'])[:, -1], atol=1e-12, rtol=0.)
                    pool[arm].append((pair, short, counts))
                    if arm == row['selected']:
                        pool[SELECTED].append((pair, short, counts))
                    by_arm[arm] = traces(event)
                    if arm == BASE:
                        continue
                    delivery, tally = recount_deliveries(by_arm[arm], is_i, hz, onset, end, arm == REPEATED)
                    s, t, u, recipient = (raw[prefix + key] for key in experiment.engine.DELIVERY_FIELDS)
                    np.testing.assert_array_equal(delivery, np.column_stack((s, t, u)))
                    if any(count != match['recovery'][key] for key, count in tally.items()):
                        raise ValueError('Recorded recovery ledger differs from actual events')
                    if arm == PARTNER:
                        if np.any(u == recipient) or np.any(is_i[recipient]):
                            raise ValueError('The partner route must target another E cell')
                        np.testing.assert_array_equal(area[u], area[recipient])
                        routes = set(zip(u, recipient, strict=True))
                        if len(routes) != len(set(u)) or len(routes) != len(set(recipient)):
                            raise ValueError('The partner route is not a permutation')
                    else:
                        np.testing.assert_array_equal(u, recipient)
                    anchors[arm] = delivery
                np.testing.assert_array_equal(anchors[SOURCE], anchors[PARTNER])
                for arm, counts in matched_continuation(by_arm, anchors[SOURCE], weights, area, hz, onset).items():
                    matched[arm] += counts
    for arm, collection in pool.items():
        prefix = 'real_' if arm == RECORDED else ''
        expected = report if arm == RECORDED else report['overall'][arm]
        pair, short, counts = zip(*collection, strict=True)
        compare_profiles(independently_pool(pair), expected[prefix + 'doublets'], f'{arm} pooled')
        interval_rate = (np.asarray(report['real_history_events_per_unit_s'])[:, :, 1].sum(axis=1) if arm == RECORDED
                         else np.asarray(expected['bands']['events_per_unit_s'])[:, -1])
        np.testing.assert_allclose(np.mean(short, axis=0), interval_rate,
                                   atol=1e-12, rtol=0.)
        total = np.sum(counts, axis=0)
        np.testing.assert_allclose(total, expected[prefix + 'following_counts'], atol=1e-12, rtol=0.)
        if arm != RECORDED:
            np.testing.assert_allclose(experiment.fractions(total), expected['following_fraction'], atol=1e-12, rtol=0.)
    return report, matched


def draw(report, matched, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    equivalent = next((arm for arm in ARMS if all(row['selected'] == arm for row in report['records'])), None)
    shown = {arm: report['overall'][arm] for arm in MODELS if arm != RECORDED and (arm != SELECTED or equivalent is None)}
    distribution = {RECORDED: 100. * experiment.fractions(report['real_following_counts']),
                    **{arm: 100. * experiment.fractions(row['following_counts']) for arm, row in shown.items()}}
    ordinary = {RECORDED: np.asarray(report['real_history_events_per_unit_s'])[:, :, 1].sum(axis=1),
                **{arm: np.asarray(row['bands']['events_per_unit_s'])[:, -1] for arm, row in shown.items()}}
    paired = {arm: 100. * np.divide(count[:, 1], count[:, 0], out=np.full(2, np.nan), where=count[:, 0] > 0)
              for arm, count in matched.items()}
    draw_panel = experiment.engine.parent.rebind(panel, 'MODELS', MODELS)
    fig = plt.figure(figsize=(13.7, 8.3), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(4, 2, height_ratios=(.15, 1., 1., .14))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    a, b, c, d = [fig.add_subplot(grid[r, col]) for r, col in ((1, 0), (1, 1), (2, 0), (2, 1))]
    draw_panel(a, {arm: values[:, 4] for arm, values in distribution.items()}, 'A  Next spike at 10–20 ms',
               '.1f', 'Share of eligible pairs')
    draw_panel(b, {arm: values[:, 2] for arm, values in distribution.items()}, 'B  Next spike at 2–5 ms',
               '.1f', 'Share of eligible pairs')
    maximum = float(np.nanmax(np.stack(list(paired.values())), initial=1.))
    draw_panel(c, paired, 'C  Next spike at 10–20 ms in matched delivered episodes',
               '.1f', 'Share of matched episodes', limits=(0., maximum * 1.27))
    for ax in (a, b, c):
        ax.yaxis.set_major_formatter(PercentFormatter())
    draw_panel(d, ordinary, 'D  All 2–5 ms intervals in the response',
               '.3f', 'Intervals per unit per second')
    handles, labels = a.get_legend_handles_labels()
    legend.legend(handles, labels, loc='center', ncol=len(labels), frameon=False, fontsize=8.5, columnspacing=1.4)
    fig.suptitle('Delayed current after a fast spike pair in CIP 4 and V3A 4', fontsize=17, color=INK, weight='semibold')
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    choices = (f'Training selected {MODELS[equivalent][0].lower()} in all four folds.' if equivalent else
               'The train-selected arm pools the independently chosen model for each fold.')
    annotation = ('A–B pool completed 1–2 ms pairs with 20 ms of follow-up. C compares the same source pairs, silent through 10 ms.\n'
                  + choices)
    footer.text(.5, .5, annotation, transform=footer.transAxes, ha='center', va='center', fontsize=8.7, color=MUTED)
    fig.savefig(output, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=experiment.OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report, matched = verify(args.summary)
    destination = args.output or args.summary.with_name('doublet_recovery_validation.png')
    draw(report, matched, destination)
    print(json.dumps({arm: {'eligible_weight': counts[:, 0].tolist(), 'returned_weight': counts[:, 1].tolist()}
                      for arm, counts in matched.items()}))
    print(destination)


if __name__ == '__main__':
    main()
