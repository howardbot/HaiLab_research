"""Recount doublet continuation from native spikes and plot the paired holdout."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_feedback_experiment as experiment
from mechanistic_preintegrating_reset_visual import panel
from mechanistic_quiet_doublet_visual import compare
from mechanistic_structure_pi_visual import INK, MUTED, sha


RECORDED, SELECTED = 'recorded', 'selected'
ARMS = (*experiment.ARMS, SELECTED)
MODELS = {
    RECORDED: ('Recorded', INK),
    experiment.BASE: ('Inherited quiet-tail model', '#65869c'),
    'feedback_at_pair': ('Immediate feedback', '#b46339'),
    'feedback_after_1p9ms': ('Feedback at +1.9 ms', '#168277'),
    SELECTED: ('Train-selected', '#ac5067'),
}
KEYS = ('pair_count', 'continuation_count', 'pair_rate', 'continuation_rate', 'continuation_probability')


def recount(events, weights, area, hz):
    trains = {}
    for tick, trial, unit in zip(*events, strict=True):
        trains.setdefault((int(trial), int(unit)), []).append(int(tick))
    one, two, five = (round(ms * hz / 1000) for ms in (1, 2, 5))
    end = round(.5 * hz)
    pairs, continuation, short = np.zeros((3, 2))
    for (trial, unit), ticks in trains.items():
        ticks.sort()
        previous = np.diff(ticks)
        if np.any(previous <= 0):
            raise ValueError('Expected distinct timestamps within each train')
        second = np.asarray(ticks[1:])
        first = np.asarray(ticks[:-1])
        source = (previous >= one) & (previous < two) & (second >= 0) & (second + five <= end)
        following = np.r_[previous[1:], -1][:len(previous)]
        region = area[unit]
        pairs[region] += weights[trial] * int(source.sum())
        continuation[region] += weights[trial] * int((source & (following >= two) & (following < five)).sum())
        short[region] += weights[trial] * int(((first >= 0) & (second < end) & (previous >= two) & (previous < five)).sum())
    exposure = .5 * weights.sum() * np.bincount(area, minlength=2)
    profile = dict(pair_count=pairs, continuation_count=continuation, pair_rate=pairs / exposure,
                   continuation_rate=continuation / exposure,
                   continuation_probability=[float(h / n) if n else None for h, n in zip(continuation, pairs, strict=True)])
    return profile, short / exposure


def compare_profiles(actual, expected, label):
    for key in KEYS:
        if key == 'continuation_probability':
            a, b = (np.asarray(row[key], dtype=float) for row in (actual, expected))
            np.testing.assert_allclose(a, b, atol=1e-12, rtol=0., equal_nan=True, err_msg=label)
        else:
            compare(actual[key], expected[key], f'{label} {key}')


def independently_pool(rows):
    result = {key: np.mean([row[key] for row in rows], axis=0) for key in KEYS[2:4]}
    pairs, hits = (np.sum([row[key] for row in rows], axis=0) for key in KEYS[:2])
    result.update(pair_count=pairs, continuation_count=hits,
                  continuation_probability=[float(h / n) if n else None for h, n in zip(hits, pairs, strict=True)])
    return result


def verify(path):
    report = json.loads(path.read_text())
    records = report['records']
    if (report['status'] != 'complete' or report['pair'] != experiment.burst.PAIR
            or len(records) != 4 or {row['fold'] for row in records} != set(range(4))
            or set(report['overall']) != set(ARMS)):
        raise ValueError('Expected all four completed pair-4 doublet feedback folds')
    for source, expected in (report['config']['sources'] | report['config']['source_sha256']).items():
        experiment.phase.assert_hash(Path(source), expected)
    cases, fingerprint = experiment.phase.prior.prepare()
    if fingerprint != report['config']['recovery_manifest']:
        raise ValueError('The frozen recording manifest differs')
    cases = {case['fold']: case for case in cases if case['pair'] == experiment.burst.PAIR}
    previous_path = experiment.prior.OUT / 'summary.json'
    reference = {case['fold']: case for case in json.loads(previous_path.read_text())['records']}
    timing = experiment.timing
    sessions = [timing.native_trial_spikes(timing.load(name)) for name in experiment.burst.PAIR.split('/')]
    data = {arm: [] for arm in MODELS}
    for case in records:
        fold = case['fold']
        rows = {(row['arm'], row['graph']): row for row in case['outer']}
        graphs = case['graphs']
        if (len(graphs) != 2 or {item['graph'] for item in graphs} != {0, 1}
                or len(rows) != len(case['outer'])
                or set(rows) != {(arm, index) for arm in experiment.ARMS for index in (0, 1)}
                or case['selected'] not in experiment.ARMS):
            raise ValueError(f'Invalid paired design in fold {fold}')
        fit_source = Path(cases[fold]['parent_fit_path'])
        experiment.phase.assert_hash(fit_source, cases[fold]['parent_fit_sha256'])
        with np.load(fit_source, allow_pickle=False) as fit:
            events = timing.trial_events(sessions, fit['test_rows'])
            values, short = recount(events, fit['real_weights'], fit['area'], timing.TICK_HZ)
            compare_profiles(values, case['real_doublets'], f'Recorded fold {fold}')
            compare(short, np.asarray(case['real_bands']['events_per_unit_s'])[:, -1], 'Recorded 2–5 ms rates')
            data[RECORDED].append((values, short))
        previous = reference[fold]
        previous_graphs = {graph['graph']: graph for graph in previous['graphs']}
        for descriptor in graphs:
            index = descriptor['graph']
            filename = path.parent / descriptor['raw_path']
            old = previous_path.parent / previous_graphs[index]['raw_path']
            if sha(filename) != descriptor['raw_sha256'] or sha(old) != previous_graphs[index]['raw_sha256']:
                raise ValueError(f'Doublet or inherited archive hash differs in fold {fold}, graph {index}')
            with np.load(filename, allow_pickle=False) as raw, np.load(old, allow_pickle=False) as frozen:
                if (str(raw['pair']), int(raw['fold']), int(raw['graph'])) != (experiment.burst.PAIR, fold, index):
                    raise ValueError(f'Spike archive identity differs: {filename}')
                for key in ('area', 'conditions', 'groups', 'weights', 'seed'):
                    np.testing.assert_array_equal(raw[key], frozen[key], err_msg=key)
                hz = round(1. / float(raw['dt_s']))
                shift = round(float(raw['start_s']) * hz)
                for arm in experiment.ARMS:
                    prefix = f'{arm}_graph{index}_'
                    events = (raw[prefix + 'spike_step'] + shift, raw[prefix + 'spike_trial'], raw[prefix + 'spike_unit'])
                    values, short = recount(events, raw['weights'], raw['area'], hz)
                    row = rows[arm, index]
                    compare_profiles(values, row['doublets'], f'{arm} fold {fold}, graph {index}')
                    compare(short, np.asarray(row['bands']['events_per_unit_s'])[:, -1], 'Modeled 2–5 ms rates')
                    if arm == experiment.BASE:
                        ancestor = f'{previous["selected"]}_graph{index}_'
                        for key in experiment.phase.EVENTS:
                            np.testing.assert_array_equal(raw[prefix + key], frozen[ancestor + key], err_msg=key)
                    data[arm].append((values, short))
                    if arm == case['selected']:
                        data[SELECTED].append((values, short))
    for arm, items in data.items():
        comparison = report if arm == RECORDED else report['overall'][arm]
        expected = comparison['real_doublets' if arm == RECORDED else 'doublets']
        expected_short = np.asarray(comparison['real_bands' if arm == RECORDED else 'bands']['events_per_unit_s'])[:, -1]
        compare_profiles(independently_pool([values for values, _ in items]), expected, f'{arm} pooled')
        compare(np.mean([short for _, short in items], axis=0), expected_short, f'{arm} pooled 2–5 ms rates')
    return report


def draw(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    values = {RECORDED: report['real_doublets'], **{arm: report['overall'][arm]['doublets'] for arm in ARMS}}
    ordinary = {RECORDED: np.asarray(report['real_bands']['events_per_unit_s'])[:, -1],
                **{arm: np.asarray(report['overall'][arm]['bands']['events_per_unit_s'])[:, -1] for arm in ARMS}}
    equivalent = next((arm for arm in experiment.ARMS if all(row['selected'] == arm for row in report['records'])), None)
    if equivalent is not None:
        del values[SELECTED], ordinary[SELECTED]
    probability = {arm: 100. * np.asarray(row['continuation_probability'], dtype=float) for arm, row in values.items()}
    draw_panel = experiment.engine.rebind(panel, 'MODELS', MODELS)
    fig = plt.figure(figsize=(12.6, 7.25), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.13, 1., 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    a, b, c, d = (fig.add_subplot(grid[row, column]) for row, column in ((1, 0), (1, 1), (2, 0), (2, 1)))
    conditional_top = max(1., *(float(np.max(row[np.isfinite(row)], initial=0.)) for row in probability.values()))
    draw_panel(a, probability, 'A  2–5 ms continuation after a 1–2 ms pair', '.1f', 'Eligible pairs continued (%)',
               limits=(0., 1.28 * conditional_top))
    draw_panel(b, {arm: row['pair_rate'] for arm, row in values.items()},
               'B  Eligible 1–2 ms source pairs', '.3f', 'Pairs per unit per second')
    draw_panel(c, {arm: row['continuation_rate'] for arm, row in values.items()},
               'C  Absolute rate of 1–2 → 2–5 ms sequences', '.3f', 'Sequences per unit per second')
    draw_panel(d, ordinary, 'D  All 2–5 ms intervals', '.3f', 'Intervals per unit per second')
    handles, labels = a.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(labels), fontsize=8.8)
    fig.suptitle('Outward feedback after 1–2 ms spike pairs in CIP 4 and V3A 4', fontsize=16, color=INK, weight='semibold')
    selected = sum(row['selected'] != experiment.BASE for row in report['records'])
    alignment = f' Train-selected values match {MODELS[equivalent][0].lower()}.' if equivalent else ''
    fig.supxlabel('Four held-out folds. A pools eligible-pair counts. B–D average per-unit rates. '
                  'Eligible pairs leave 5 ms for follow-up.\n'
                  f'Training selected feedback in {selected} of 4 folds.{alignment}', fontsize=8.6, color=MUTED)
    fig.savefig(output, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=experiment.OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = verify(args.summary)
    output = args.output or args.summary.with_name('doublet_feedback_validation.png')
    draw(report, output)
    print(output)


if __name__ == '__main__':
    main()
