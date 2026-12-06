"""Recount the burst-initiation experiment and resample matched condition blocks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_memory_stability import FITS, N_CONDITIONS
from mechanistic_doublet_native_structure import PAIRS, ROOT, TICK_HZ, load_recording
from mechanistic_postreturn_transfer_audit import ratio
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite
from mechanistic_transfer_background_experiment import TEST_SEED_OFFSET


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_burst_initiation'
BASE, SPREAD, FAST = ARMS = ('equal_charge_state', 'spread_current', 'fast_packet')
CONTRASTS = ((SPREAD, BASE), (FAST, BASE), (FAST, SPREAD))
SEED = 20261204
EXPOSURE, SPIKES, SHORT, ENTRY_RISK, ENTRY_HIT, REPEAT_RISK, REPEAT_HIT = range(7)
AREAS = ('CIP', 'V3A')


def count_trains(trials, conditions, weights, area, hz):
    """Count opportunities and outcomes from time-ordered same-unit trains."""
    two, five, eight, end = (round(seconds * hz) for seconds in (.002, .005, .008, .500))
    table = np.zeros((N_CONDITIONS, len(AREAS), 7))
    units_per_area = np.bincount(area, minlength=len(AREAS))
    for row, condition, weight in zip(trials, conditions, weights, strict=True):
        counts = np.zeros_like(table[condition])
        counts[:, EXPOSURE] = .5 * units_per_area
        for train, region in zip(row, area, strict=True):
            gaps = np.diff(train)
            if np.any(gaps <= 0):
                raise ValueError('Expected strictly ordered spikes within each trace')
            short_gaps = (gaps >= two) & (gaps < five)
            counts[region, SPIKES] += np.count_nonzero((train >= 0) & (train < end))
            counts[region, SHORT] += np.count_nonzero(short_gaps & (train[:-1] >= 0) & (train[1:] < end))
            complete = (train[1:] >= 0) & (train[1:] <= end - five)
            next_short = np.r_[short_gaps[1:], False][:len(gaps)]
            for at_risk, risk, hit in ((complete & (gaps >= eight), ENTRY_RISK, ENTRY_HIT),
                                      (complete & short_gaps, REPEAT_RISK, REPEAT_HIT)):
                counts[region, risk] += np.count_nonzero(at_risk)
                counts[region, hit] += np.count_nonzero(at_risk & next_short)
        table[condition] += weight * counts
    return table


def unpack_trains(raw, arm):
    fields = ('spike_step', 'spike_trial', 'spike_unit')
    ticks, trials, units = (raw[f'{arm}_{field}'] for field in fields)
    n_trials, n_units = len(raw['conditions']), len(raw['area'])
    if np.any((trials < 0) | (trials >= n_trials)) or np.any((units < 0) | (units >= n_units)):
        raise ValueError('Spike identifies a trial or unit outside the archive')
    dt = raw['dt_s'].item()
    start = round(-raw['start_s'].item() / dt)
    result = [[[] for _ in range(n_units)] for _ in range(n_trials)]
    for tick, trial, unit in zip(ticks, trials, units, strict=True):
        result[trial][unit].append(int(tick) - start)
    return [[np.asarray(train, dtype=int) for train in row] for row in result]


def audit_journal(trials, raw, arm, hz, config):
    """Rebuild the packet schedule from observed spike histories alone."""
    origin = round(-raw['start_s'].item() * hz)
    lockout = round(config['outward_s'][1] * hz)
    quiet = round(config['quiet_s'] * hz)
    finish = round(raw['end_s'].item() * hz) - lockout
    inhibitory = raw['inhibitory']
    expected = []
    for trial, row in enumerate(trials):
        for unit, train in enumerate(row):
            if inhibitory[unit]:
                continue
            next_ready = 0
            previous = -origin
            for step in train:
                if step > finish:
                    break
                if step >= next_ready and (previous == -origin or step - previous >= quiet):
                    expected.append((step + origin, trial, unit, previous + origin))
                    next_ready = step + lockout
                previous = step
    journal = raw[f'{arm}_anchors']
    normalized = journal.copy()
    # A nonpositive predecessor denotes no prior emitting spike.
    normalized[:, 3] = np.maximum(normalized[:, 3], 0)
    np.testing.assert_array_equal(np.asarray(sorted(expected), dtype=int).reshape(-1, 4), normalized)
    first = {}
    for step, trial, unit, _ in journal:
        if trial not in first:
            first[trial] = (step, [unit])
        elif step == first[trial][0]:
            first[trial][1].append(unit)
    return first


def first_matched(traces, raw, hz, config):
    journals = [audit_journal(traces[arm], raw, arm, hz, config) for arm in (SPREAD, FAST)]
    if journals[0] != journals[1]:
        raise ValueError('The two treatments have different first packet admissions')
    origin = round(-raw['start_s'].item() * hz)
    guard, two, five = (round(s * hz) for s in (config['inward_begin_s'], .002, .005))
    area, conditions, weights = (raw[key] for key in ('area', 'conditions', 'weights'))
    result = np.zeros((N_CONDITIONS, len(ARMS), len(AREAS), 2))
    for trial in range(len(weights)):
        absolute, units = journals[0].get(trial, (np.iinfo(np.int32).max, ()))
        relative = absolute - origin
        control = traces[BASE][trial]
        for index, arm in enumerate(ARMS):
            candidate = traces[arm][trial]
            for values, reference in zip(candidate, control, strict=True):
                np.testing.assert_array_equal(values[values <= relative + guard], reference[reference <= relative + guard])
            for unit in units:
                ordered = candidate[unit]
                following = np.searchsorted(ordered, relative, side='right')
                if not following or ordered[following - 1] != relative:
                    raise ValueError('First packet anchor missing in a matched trace')
                gap = ordered[following] - relative if following < len(ordered) else five
                result[conditions[trial], index, area[unit]] += weights[trial] * np.array([1., two <= gap < five])
    return result


def metrics(table):
    return dict(short_rate=ratio(table[..., SHORT], table[..., EXPOSURE]),
                spike_rate=ratio(table[..., SPIKES], table[..., EXPOSURE]),
                entry_probability=ratio(table[..., ENTRY_HIT], table[..., ENTRY_RISK]),
                recurrence_probability=ratio(table[..., REPEAT_HIT], table[..., REPEAT_RISK]))


def check_totals(tables, summary):
    for field in ('short_rate', 'spike_rate'):
        np.testing.assert_allclose(metrics(tables)[field], summary[field], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(tables[..., ENTRY_RISK:].reshape(*tables.shape[:-1], 2, 2),
                                  summary['opportunities_hits'])


def collect_pair(pair, records, config):
    sessions = [load_recording(name) for name in pair.split('/')]
    for data, *_ in sessions:
        np.testing.assert_equal(data['sha256'], config['mat_sha256'][f"{data['name']}.mat"])
    area = np.repeat([0, 1], [len(data['labels']) for data, *_ in sessions])
    records = sorted(records, key=lambda entry: entry['fold'])
    np.testing.assert_array_equal([entry['fold'] for entry in records], np.arange(4))
    native_counts, comparisons, native_ids = [], [], []
    for row in records:
        fold = row['fold']
        fit_path = FITS / f'{pair.replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            ids, conditions, weights = (fit[key] for key in ('test_rows', 'real_conditions', 'real_weights'))
            np.testing.assert_array_equal(fit['area'], area)
            native_ids.extend(ids)
            np.testing.assert_array_equal(np.bincount(conditions, weights=weights), np.full(N_CONDITIONS, 2.))
            for _, _, valid, native_conditions, _, native_weights, cells in sessions:
                cell_groups = {index: group for (group, _), members in cells.items() for index in members}
                np.testing.assert_array_equal(np.intersect1d(ids, valid), np.sort(ids))
                np.testing.assert_array_equal(native_conditions[ids], conditions)
                np.testing.assert_array_equal(native_weights[ids], weights)
                np.testing.assert_array_equal([cell_groups[index] for index in ids], fit['real_groups'])
            traces = [sessions[0][1][index] + sessions[1][1][index] for index in ids]
            native = count_trains(traces, conditions, weights, area, TICK_HZ)
            check_totals(native.sum(axis=0), row['recorded'])
            native_counts.append(native)
            np.testing.assert_array_equal(sorted(item['graph'] for item in row['graphs']), [0, 1])
            for item in sorted(row['graphs'], key=lambda entry: entry['graph']):
                path, graph = Path(item['raw_path']), item['graph']
                verify_archive(path, item['raw_sha256'])
                with np.load(path, allow_pickle=False) as raw:
                    np.testing.assert_equal(raw['pair'].item(), pair)
                    np.testing.assert_array_equal([raw['fold'].item(), raw['graph'].item(), raw['seed'].item()],
                                                  [fold, graph, fit['test_seeds'][graph] + TEST_SEED_OFFSET])
                    np.testing.assert_array_equal(raw['area'], area)
                    for key in ('conditions', 'groups', 'weights'):
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                    hz = round(1. / raw['dt_s'].item())
                    traces = {arm: unpack_trains(raw, arm) for arm in ARMS}
                    counts = {arm: count_trains(trials, raw['conditions'], raw['weights'], area, hz)
                              for arm, trials in traces.items()}
                    for arm, table in counts.items():
                        expected = next(score for score in row['arms'] if (score['arm'], score['graph']) == (arm, graph))
                        check_totals(table.sum(axis=0), expected)
                    matched = first_matched(traces, raw, hz, config)
                    np.testing.assert_array_equal(matched.sum(axis=0), item['matched'])
                    comparisons.append(dict(fold=fold, graph=graph, counts=counts, first=matched, native=native))
    for _, _, valid, *_ in sessions:
        np.testing.assert_array_equal(np.sort(native_ids), valid)
    return np.sum(native_counts, axis=0), comparisons


def resample(blocks, table):
    flat = table.reshape(N_CONDITIONS, -1)
    return (blocks @ flat).reshape(len(blocks), *table.shape[1:])


def uncertainty(draws, point, by_graph):
    return dict(estimate=point, percentile95=np.moveaxis(np.nanpercentile(draws, (2.5, 97.5), axis=0), 0, -1),
                by_fold_graph=by_graph, valid_draws=np.isfinite(draws).sum(axis=0))


def differences(scores, target, control):
    errors = {arm: {key: abs(value - scores['recorded'][key]) for key, value in scores[arm].items()}
              for arm in (target, control)}
    raw = {key: scores[target][key] - scores[control][key] for key in scores['recorded']}
    return dict(raw, **{f'{key}_absolute_error': errors[target][key] - errors[control][key] for key in raw})


def stability(native, comparisons, expected, blocks):
    raw = dict(recorded=native, **{arm: np.sum([row['counts'][arm] for row in comparisons], axis=0) for arm in ARMS})
    for arm, table in raw.items():
        check_totals(table.sum(axis=0), expected[arm])
    matched = np.sum([row['first'] for row in comparisons], axis=0)
    np.testing.assert_array_equal(matched.sum(axis=0), expected['first_matched'])
    values = {arm: metrics(resample(blocks, table)) for arm, table in raw.items()}
    by_graph = [dict(recorded=metrics(row['native'].sum(axis=0)),
                     **{arm: metrics(row['counts'][arm].sum(axis=0)) for arm in ARMS}) for row in comparisons]
    rates = resample(blocks, matched)
    probability = ratio(rates[..., 1], rates[..., 0])
    per_graph = np.stack([row['first'].sum(axis=0) for row in comparisons])
    per_graph_probability = ratio(per_graph[..., 1], per_graph[..., 0])
    contrasts = {}
    for target, control in CONTRASTS:
        diff = differences(values, target, control)
        graph = [differences(scores, target, control) for scores in by_graph]
        first = probability[:, ARMS.index(target)] - probability[:, ARMS.index(control)]
        graph_first = per_graph_probability[:, ARMS.index(target)] - per_graph_probability[:, ARMS.index(control)]
        contrasts[f'{target}_minus_{control}'] = {
            key: uncertainty(value[1:], value[0], np.stack([row[key] for row in graph])) for key, value in diff.items()}
        contrasts[f'{target}_minus_{control}']['first_matched_probability'] = uncertainty(first[1:], first[0], graph_first)
    return dict(points={arm: {key: value[0] for key, value in scores.items()} for arm, scores in values.items()},
                first_matched_counts=rates[0], first_matched_probabilities=probability[0], contrasts=contrasts,
                fold_graph_pairs=[[row['fold'], row['graph']] for row in comparisons])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path, default=OUT / 'condition_stability.json')
    parser.add_argument('--draws', type=int, default=10000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    contents = args.summary.read_bytes()
    report = json.loads(contents)
    pairs = {'/'.join(pair) for pair in PAIRS}
    if report['status'] != 'complete' or set(report['pairs']) != pairs or tuple(report['config']['arms']) != ARMS:
        raise ValueError('Expected all four pairs and the three fixed arms')
    rng = np.random.default_rng(SEED)
    sampled = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=args.draws)
    blocks = np.vstack((np.ones(N_CONDITIONS), sampled))
    output = {}
    for pair in sorted(pairs):
        native, comparisons = collect_pair(pair, [row for row in report['records'] if row['pair'] == pair], report['config'])
        output[pair] = stability(native, comparisons, report['pairs'][pair], blocks)
        print(f'Verified native timestamps, 24 arm/graph traces and matched first packets for {pair}', flush=True)
    result = dict(summary_sha256=hashlib.sha256(contents).hexdigest(), conditions=N_CONDITIONS, draws=args.draws,
                  seed=SEED, areas=AREAS, arms=ARMS, pairs=output,
                  scope='The same condition resample is applied to the native and all simulated traces in every fold and '
                        'graph of a pair. Percentile ranges measure within-pair condition sensitivity. Fold and graph scores '
                        'are descriptive paired comparisons. Each opportunity has complete 5 ms follow-up. Positive absolute '
                        'error differences mean worse agreement with native timestamps.')
    write(args.output, json_nonfinite(result))
    print(args.output)


if __name__ == '__main__':
    main()
