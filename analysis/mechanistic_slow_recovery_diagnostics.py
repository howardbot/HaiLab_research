"""Verify and stratify 20–40 ms spike return from complete 50 ms follow-up."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_late_gain_diagnostics import FOLLOWING_MS, HORIZON_MS
from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS, SEED, simulated_trains
from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording
from mechanistic_recovery_latency_native import verify_archive, write


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_slow_recovery'
PRECEDING_MS = (0., 1., 2., 5., 10., 20., 40., 80., 160.)
PHASE_MS = (-250., -100., 0., 50., 100., 200., 300., 450.)
RANGES = {'2.5–4.5': (2.5, 4.5), '10–20': (10., 20.), '20–25': (20., 25.), '25–30': (25., 30.),
          '30–40': (30., 40.), '20–40': (20., 40.), '40–50': (40., 50.)}
CONTROL = 'extended_shunt'
TEST_ARMS = ('pair_slow', 'broad_slow')


def followup(trials, weights, conditions, area, hz):
    """Pool weighted counts by condition, area, predecessor, phase, and outcome."""
    prior, phase, edges = (np.rint(np.asarray(ms) * hz / 1000.).astype(int)
                           for ms in (PRECEDING_MS, PHASE_MS, FOLLOWING_MS))
    counts = np.zeros((N_CONDITIONS, 2, len(prior) + 1, len(phase) - 1, len(edges) + 1))
    for row, weight, condition in zip(trials, weights, conditions, strict=True):
        for spikes, region in zip(row, area, strict=True):
            train = spikes[(spikes >= phase[0]) & (spikes < round(.5 * hz))]
            if not len(train):
                continue
            gaps = np.diff(train)
            eligible = train <= phase[-1]
            before = np.searchsorted(prior, np.r_[-1, gaps][eligible], side='right')
            during = np.minimum(np.searchsorted(phase, train[eligible], side='right') - 1, len(phase) - 2)
            after = np.searchsorted(edges, np.r_[gaps, edges[-1]][eligible], side='right')
            np.add.at(counts[condition, region], (before, during, after), weight)
    return counts


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, where=denominator != 0, out=np.full_like(denominator, np.nan))


def metrics(counts):
    twenty = FOLLOWING_MS.index(20.) + 1
    mass = counts.sum(axis=-1)
    rates = {}
    for name, (lo, hi) in RANGES.items():
        start, end = (FOLLOWING_MS.index(edge) + 1 for edge in (lo, hi))
        numerator = counts[..., start:end].sum(axis=-1)
        rates[name] = ratio(numerator, mass)
        if name == '20–40':
            rates['20–40 | interval ≥20'] = ratio(numerator, counts[..., twenty:].sum(axis=-1))
    return rates


def views(counts):
    post = counts[..., 2:, :]
    return {'post_all': post.sum(axis=(-3, -2)), 'post_by_predecessor': post.sum(axis=-2),
            'by_phase': counts.sum(axis=-3)}


def summarize(counts):
    return {group: {'denominator': data.sum(axis=-1), 'rates': metrics(data)} for group, data in views(counts).items()}


def check_start_and_target(counts, standard):
    here = counts.sum(axis=0)[:, 2:6, 2:, :].sum(axis=-2)
    np.testing.assert_array_equal(here, standard)


def inspect_native(recordings):
    individual = {}
    for name, (meta, events, selection, conditions, _, weights, _) in recordings.items():
        area = np.zeros(len(meta['labels']), dtype=int)
        rows = [events[i] for i in selection]
        counts = followup(rows, weights[selection], conditions[selection], area, TICK_HZ).sum(axis=0)[0]
        individual[name] = dict(counts=counts, summaries=summarize(counts))
    return individual


def collect(report, recordings):
    rescue_path = OUT.with_name('mechanistic_doublet_rescue')
    latest_path = OUT.with_name('mechanistic_doublet_late_gain')
    rescue = json.loads((rescue_path / 'summary.json').read_text())
    latest = json.loads((latest_path / 'summary.json').read_text())
    native_sessions = tuple(recordings[n] for n in report['pair'].split('/'))
    arms = tuple(a for a in report['overall'] if a != 'selected')
    folds = []
    for record, frozen, recent in zip(report['records'], rescue['records'], latest['records'], strict=True):
        fold = record['fold']
        if {frozen['fold'], recent['fold']} != {fold}:
            raise ValueError('Frozen reference folds are misordered')
        fit_path = FITS / f'{report["pair"].replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids, area, cond, weights = (fit[k] for k in ('test_rows', 'area', 'real_conditions', 'real_weights'))
            events = [native_sessions[0][1][i] + native_sessions[1][1][i] for i in ids]
            for recording in native_sessions:
                np.testing.assert_array_equal(recording[3][ids], cond)
                np.testing.assert_array_equal(recording[5][ids], weights)
            by_arm = {'native': followup(events, weights, cond, area, TICK_HZ)}
            check_start_and_target(by_arm['native'], record['real_long_counts'])
            by_arm.update({arm: np.zeros_like(by_arm['native']) for arm in arms})
            for now, old, last in zip(record['graphs'], frozen['graphs'], recent['graphs'], strict=True):
                graph = now['graph']
                locations = [(OUT, now), (rescue_path, old), (latest_path, last)]
                paths = [directory / desc['raw_path'] for directory, desc in locations]
                for path, (_, desc) in zip(paths, locations, strict=True):
                    verify_archive(path, desc['raw_sha256'])
                with (np.load(paths[0], allow_pickle=False) as raw,
                      np.load(paths[1], allow_pickle=False) as parent,
                      np.load(paths[2], allow_pickle=False) as prior):
                    if (int(raw['fold']), int(raw['graph'])) != (fold, graph):
                        raise ValueError('Archive does not match the stated treatment graph')
                    for key, expected in (('area', area), ('conditions', fit['sim_conditions']), ('weights', fit['sim_weights'])):
                        np.testing.assert_array_equal(raw[key], expected)
                    for arm, comparison, original in ((CONTROL, CONTROL, parent), ('prior_selected', recent['selected'], prior)):
                        for suffix in ('spike_step', 'spike_trial', 'spike_unit', 'n_trials'):
                            np.testing.assert_array_equal(raw[f'{arm}_graph{graph}_{suffix}'], original[f'{comparison}_graph{graph}_{suffix}'])
                    hz = round(1 / float(raw['dt_s']))
                    for arm in arms:
                        trains = simulated_trains(raw, arm, graph)
                        counts = followup(trains, raw['weights'], raw['conditions'], area, hz)
                        row = next(x for x in record['outer'] if x['arm'] == arm and x['graph'] == graph)
                        check_start_and_target(counts, row['long_counts'])
                        by_arm[arm] += counts
        by_arm['selected'] = by_arm[record['selected']]
        folds.append(by_arm)
    if len(folds) != 4:
        raise ValueError('Expected four held-out folds')
    return folds


def condition_intervals(totals):
    rng = np.random.default_rng(SEED)
    multiplicities = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=10_000)
    checks = (*((arm, CONTROL) for arm in TEST_ARMS), ('selected', 'prior_selected'))
    all_views = {arm: views(counts) for arm, counts in totals.items()}
    output = {arm: {'reference': reference} for arm, reference in checks}
    for group in ('post_all', 'post_by_predecessor', 'by_phase'):
        point = {arm: metrics(x[group].sum(axis=0)) for arm, x in all_views.items()}
        replicas = {arm: metrics(np.tensordot(multiplicities, x[group], axes=(1, 0))) for arm, x in all_views.items()}
        for arm, reference in checks:
            output[arm][group] = {}
            for metric in point[arm]:
                draws = replicas[arm][metric] - replicas[reference][metric]
                supported = np.any(np.isfinite(draws), axis=0)
                interval = np.full((2, *supported.shape), np.nan)
                if supported.any():
                    interval[:, supported] = np.nanpercentile(draws[:, supported], (2.5, 97.5), axis=0)
                output[arm][group][metric] = dict(change=point[arm][metric] - point[reference][metric],
                                                  percentile_95=interval)
    return output


def json_nonfinite(obj):
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating):
            return np.where(np.isfinite(obj), obj, None).tolist()
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: json_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_nonfinite(x) for x in obj]
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-only', action='store_true')
    parser.add_argument('--output', type=Path, default=OUT / 'all_history_followup.json')
    args = parser.parse_args()
    recordings = {name: load_recording(name) for pair in PAIRS for name in pair}
    result = dict(area_order=['CIP', 'V3A'], recording_pairs=PAIRS, seed=SEED, draws=10_000, condition_count=N_CONDITIONS,
                  followup_ms=HORIZON_MS, phase_edges_ms=PHASE_MS, preceding_edges_ms=PRECEDING_MS,
                  following_edges_ms=FOLLOWING_MS, predecessor_order=['unknown', '<1', '1–2', '2–5', '5–10', '10–20',
                                                                      '20–40', '40–80', '80–160', '≥160'],
                  scope='Anchors from −250 to 450 ms relative to visual onset, with full 50 ms outcome '
                        'observation. Predecessors can be left-censored in the common −250 ms archive. '
                        'Unknown means first observed spike in the archive. The final interval bin includes '
                        'both a gap of 50 ms or longer and the absence of any spike within 50 ms. '
                        'Intervals describe variation across paired visual conditions within pair 4, '
                        'not population uncertainty across animals.',
                  native_recordings=inspect_native(recordings))
    if not args.native_only:
        report = json.loads((OUT / 'summary.json').read_text())
        if report['status'] != 'complete':
            raise ValueError('Slow-recovery simulations are incomplete')
        folds = collect(report, recordings)
        totals = {arm: sum(fold[arm] for fold in folds) for arm in folds[0]}
        check_start_and_target(totals['native'], report['real_long_counts'])
        for arm, row in report['overall'].items():
            check_start_and_target(totals[arm], row['long_counts'])
        for i, session in enumerate(report['pair'].split('/')):
            np.testing.assert_array_equal(totals['native'].sum(axis=0)[i], result['native_recordings'][session]['counts'])
        result.update(counts={arm: data.sum(axis=0) for arm, data in totals.items()},
                      summaries={arm: summarize(data.sum(axis=0)) for arm, data in totals.items()},
                      fold_order=[x['fold'] for x in report['records']],
                      by_fold=[{arm: summarize(data.sum(axis=0)) for arm, data in fold.items()} for fold in folds],
                      condition_intervals=condition_intervals(totals))
    write(args.output, json_nonfinite(result))


if __name__ == '__main__':
    main()
