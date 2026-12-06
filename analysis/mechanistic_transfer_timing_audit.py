"""Rescore held-out single-unit timing from native recorded and simulated events."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from mechanistic_clockrefine_experiment import assert_hash, digest, save_json
from mechanistic_fast_background_experiment import prepare
from mechanistic_structure_timing_sensitivity import TICK_HZ, native_trial_spikes
from paired_area_followup import ROOT, load


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_transfer_background'
ARMS = ('frozen', 'fast_only', 'partitioned')
ISI_MS = np.array([1, 2, 5, 10, 20])
FIRST_MS = np.array([25, 50, 100, 200])
MIN_UNIT_INTERVALS = 10


def trial_events(sessions, rows):
    columns = [[], [], []]
    for row, source in enumerate(rows):
        timings = [events for session in sessions for events in session[source]]
        for unit, spikes in enumerate(timings):
            columns[0].append(spikes)
            columns[1].append(np.full(len(spikes), row, dtype=int))
            columns[2].append(np.full(len(spikes), unit, dtype=int))
    return tuple(np.concatenate(column) for column in columns)


def timing_profile(events, weights, area, tick_hz):
    tick, trial, unit = events
    if len(tick) != len(trial) or len(tick) != len(unit):
        raise ValueError('Spike columns have inconsistent lengths')
    if (np.any(trial < 0) or np.any(trial >= len(weights)) or np.any(unit < 0)
            or np.any(unit >= len(area)) or np.any(weights < 0) or not np.sum(weights) > 0):
        raise ValueError('Spike identities or trial weights are invalid')
    keep = (tick >= 0) & (tick < round(.5 * tick_hz))
    tick, trial, unit = tick[keep], trial[keep], unit[keep]
    order = np.lexsort((tick, unit, trial))
    tick, trial, unit = tick[order], trial[order], unit[order]
    consecutive = (trial[1:] == trial[:-1]) & (unit[1:] == unit[:-1])
    gap = np.diff(tick)[consecutive]
    if np.any(gap <= 0):
        raise ValueError('A recorded or simulated train has duplicate spike times')
    gap_unit = unit[1:][consecutive]
    gap_weight = weights[trial[1:][consecutive]]
    n_units = len(area)
    gap_den = np.bincount(gap_unit, weights=gap_weight, minlength=n_units)
    raw_gap_count = np.bincount(gap_unit[gap_weight > 0], minlength=n_units)
    gap_hits = np.column_stack([
        np.bincount(gap_unit, weights=gap_weight * (gap < round(ms * tick_hz / 1_000)), minlength=n_units)
        for ms in ISI_MS
    ])
    first = np.r_[True, ~consecutive] if len(tick) else np.empty(0, dtype=bool)
    first_tick, first_trial, first_unit = tick[first], trial[first], unit[first]
    first_weight = weights[first_trial]
    first_den = np.bincount(first_unit, weights=first_weight, minlength=n_units)
    first_hits = np.column_stack([
        np.bincount(first_unit, weights=first_weight * (first_tick < round(ms * tick_hz / 1_000)), minlength=n_units)
        for ms in FIRST_MS
    ])
    profiles = []
    for region in range(2):
        units = area == region
        valid = units & (raw_gap_count >= MIN_UNIT_INTERVALS)
        if not np.any(valid) or not first_den[units].sum() > 0:
            raise ValueError('Insufficient single-unit intervals or first spikes in an area')
        gap_cdf = gap_hits[units].sum(axis=0) / gap_den[units].sum()
        profiles.append(dict(
            isi_cdf=gap_cdf,
            isi_bands=np.diff(np.r_[0., gap_cdf, 1.]),
            unit_isi_cdf=gap_hits[valid] / gap_den[valid, None],
            unit_interval_profiles=int(valid.sum()),
            first_spike_cdf=first_hits[units].sum(axis=0) / first_den[units].sum(),
            no_post_spike=float(1. - first_den[units].sum() / (units.sum() * weights.sum())),
        ))
    return profiles


def errors(real, simulated):
    combined = []
    for observed, generated in zip(real, simulated, strict=True):
        cdf_error = abs(observed['isi_cdf'] - generated['isi_cdf'])
        unit_error = np.mean([wasserstein_distance(left, right) for left, right in
                             zip(observed['unit_isi_cdf'].T, generated['unit_isi_cdf'].T, strict=True)])
        first_error = np.mean(abs(observed['first_spike_cdf'] - generated['first_spike_cdf']))
        combined.append(dict(
            real_isi_cdf=observed['isi_cdf'].tolist(), sim_isi_cdf=generated['isi_cdf'].tolist(),
            real_isi_bands=observed['isi_bands'].tolist(), sim_isi_bands=generated['isi_bands'].tolist(),
            isi_cdf_mae=float(cdf_error.mean()), unit_isi_cdf_w1=float(unit_error),
            real_unit_interval_profiles=observed['unit_interval_profiles'],
            sim_unit_interval_profiles=generated['unit_interval_profiles'],
            real_first_spike_cdf=observed['first_spike_cdf'].tolist(),
            sim_first_spike_cdf=generated['first_spike_cdf'].tolist(), first_spike_cdf_mae=float(first_error),
            real_no_post_spike=observed['no_post_spike'], sim_no_post_spike=generated['no_post_spike'],
            no_post_spike_abs_error=abs(observed['no_post_spike'] - generated['no_post_spike']),
        ))
    return combined


def read_simulated(archive, arm):
    stem = f'{arm}_graph0_'
    dt = float(archive['dt_s'])
    tick_hz = round(1. / dt)
    if not np.isclose(dt * tick_hz, 1., rtol=0., atol=1e-12):
        raise ValueError('Expected an integer simulation sample clock')
    origin = round(-float(archive['start_s']) * tick_hz)
    if int(archive[stem + 'n_trials']) != len(archive['weights']):
        raise ValueError('Simulated trial count differs from scoring weights')
    return ((archive[stem + 'spike_step'] - origin, archive[stem + 'spike_trial'], archive[stem + 'spike_unit']),
            tick_hz)


def mean_profiles(records):
    return [{key: np.mean([row['areas'][region][key] for row in records], axis=0).tolist()
             for key in records[0]['areas'][region]} for region in range(2)]


def mean_by_area(records):
    return {arm: mean_profiles([row for row in records if row['arm'] == arm]) for arm in ARMS}


def audit(summary_path):
    experiment = json.loads(summary_path.read_text())
    cases, parent_digest = prepare()
    if experiment['status'] != 'complete' or experiment['config']['recovery_manifest'] != parent_digest:
        raise ValueError('Expected completed cases from the frozen recovery archive')
    archive_cases = {(case['pair'], case['fold']): case for case in cases}
    records, raw_hashes, fit_hashes, mat_hashes, names = [], {}, {}, {}, set()
    sessions = {}
    real_by_pair = defaultdict(dict)
    for case in experiment['records']:
        identity = case['pair'], case['fold']
        if identity in names:
            raise ValueError(f'Duplicate recorded fold: {identity}')
        names.add(identity)
        pair, fold = identity
        parent = archive_cases[identity]
        fit_path, fit_sha = parent['parent_fit_path'], parent['parent_fit_sha256']
        assert_hash(fit_path, fit_sha)
        fit_hashes[fit_path] = fit_sha
        if pair not in sessions:
            recordings = [load(area) for area in pair.split('/')]
            mat_hashes.update({recording['name']: recording['sha256'] for recording in recordings})
            for recording in recordings:
                if experiment['config']['mat_sha256'][recording['name'] + '.mat'] != recording['sha256']:
                    raise ValueError(f"Recording changed: {recording['name']}")
            sessions[pair] = [native_trial_spikes(recording) for recording in recordings]
        with np.load(fit_path, allow_pickle=False) as fit:
            events = trial_events(sessions[pair], fit['test_rows'])
            area = fit['area']
            tick, trial, unit = events
            bins = (tick + TICK_HZ // 4) // (TICK_HZ // 200)
            replay = np.zeros(fit['real_counts5ms'].shape, dtype=np.int16)
            np.add.at(replay, (trial, bins, unit), 1)
            np.testing.assert_array_equal(replay, fit['real_counts5ms'], err_msg=f'Native inputs for {identity}')
            real = timing_profile(events, fit['real_weights'], area, TICK_HZ)
            real_by_pair[pair][fold] = (fit['test_rows'], real)
            layout = {key: fit['sim_' + key] for key in ('conditions', 'groups', 'weights')}
        if sorted(item['graph'] for item in case['graphs']) != [0, 1]:
            raise ValueError(f'Expected two distinct held-out graphs: {identity}')
        reported = {(row['graph'], row['arm']): row['short_isi_abs_error'] for row in case['outer']}
        for graph in case['graphs']:
            tag = pair.replace('/', '_') + f"_fold{fold}_graph{graph['graph']}.npz"
            path = summary_path.parent / 'raw' / tag
            assert_hash(path, graph['raw_sha256'])
            raw_hashes[str(path)] = graph['raw_sha256']
            with np.load(path, allow_pickle=False) as archive:
                archived_id = (str(archive['pair']), int(archive['fold']), int(archive['graph']), int(archive['fresh_seed']))
                if archived_id != (pair, fold, graph['graph'], graph['seed']):
                    raise ValueError(f'Spike archive identity differs: {path}')
                np.testing.assert_array_equal(archive['area'], area)
                for key, expected in layout.items():
                    np.testing.assert_array_equal(archive[key], expected, err_msg=key)
                for arm in ARMS:
                    simulated, tick_hz = read_simulated(archive, arm)
                    profile = timing_profile(simulated, layout['weights'], area, tick_hz)
                    np.testing.assert_allclose(
                        [abs(obs['isi_cdf'][2] - gen['isi_cdf'][2]) for obs, gen in zip(real, profile, strict=True)],
                        reported[graph['graph'], arm], rtol=0., atol=1e-12, err_msg=f'Short-interval replay of {tag}',
                    )
                    records.append(dict(pair=pair, fold=fold, graph=graph['graph'], arm=arm,
                                        areas=errors(real, profile)))
    if not records:
        raise ValueError('Expected completed simulation cases')
    by_pair = defaultdict(list)
    for row in records:
        by_pair[row['pair']].append(row)
    empirical = {}
    for pair, folds in sorted(real_by_pair.items()):
        references = []
        for (left, (left_rows, first)), (right, (right_rows, second)) in combinations(sorted(folds.items()), 2):
            if np.intersect1d(left_rows, right_rows).size:
                raise ValueError(f'Empirical fold trials overlap for {pair}, folds {left} and {right}')
            references.append(dict(folds=[left, right], areas=errors(first, second)))
        if references:
            empirical[pair] = dict(comparisons=references, mean=mean_profiles(references))
    return dict(status='complete', timing_window_ms=[0, 500], areas=['CIP', 'V3A'], isi_thresholds_ms=ISI_MS.tolist(),
                first_spike_thresholds_ms=FIRST_MS.tolist(), min_unit_intervals=MIN_UNIT_INTERVALS,
                source_sha256=digest(__file__), experiment_sha256=digest(summary_path),
                recovery_manifest_sha256=parent_digest, raw_sha256=raw_hashes, fit_sha256=fit_hashes,
                mat_sha256=mat_hashes, cases=len(names), records=records, overall=mean_by_area(records),
                by_pair={pair: mean_by_area(rows) for pair, rows in sorted(by_pair.items())},
                empirical_repeatability=empirical,
                scope='Interval CDFs use successive same-unit spikes within each trial and strict left thresholds. '
                      'Pooled interval summaries retain condition weights. Unit Wasserstein distances compare '
                      'unpaired equal-weight unit-CDF distributions in each area. First-spike CDFs condition on '
                      'having a post-onset spike, while recording the no-spike fraction separately. '
                      'These measures compare generated timing distributions on held-out folds. '
                      'Empirical fold contrasts reuse recordings and are descriptive.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.summary)
    save_json(args.output or args.summary.with_name('single_unit_timing_audit.json'), result)
    print(json.dumps(dict(cases=result['cases'], overall=result['overall'])), flush=True)


if __name__ == '__main__':
    main()
