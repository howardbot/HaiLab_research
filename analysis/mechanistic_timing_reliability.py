"""Compare repeated native-clock recordings on the same endpoints as the simulation."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

import mechanistic_refractorywindow_visual as reference
from mechanistic_clockrefine_experiment import digest, save_json
from mechanistic_clockrefine_visual import ROOT


timing = reference.timing
OUT = ROOT / 'results' / 'mechanistic_timing_reliability' / 'summary.json'
DT = 1. / 30_000.
METRICS = ('focal_density', 'early_2_4_ms_density', 'late_2_4_ms_density', 'first_spike_cdf_pp')


def matched_rows(fit):
    """Keep the earliest source row per condition and group, before inspecting its spikes."""
    rows = fit['test_rows']
    conditions, groups = fit['real_conditions'], fit['real_groups']
    cells = np.column_stack((conditions, groups))
    order = np.argsort(rows)
    _, first = np.unique(cells[order], axis=0, return_index=True)
    selected = order[first]
    expected_cells = np.column_stack([fit['sim_conditions'], fit['sim_groups']])
    np.testing.assert_array_equal(cells[selected], np.unique(expected_cells, axis=0))
    assert len(np.unique(conditions)) == 96 and len(np.unique(groups)) == 2
    assert len(selected) == len(expected_cells) == 192
    weights = np.zeros(len(rows))
    weights[selected] = 1. / len(selected)
    return weights, rows[weights == 0.]


def pack(focal, fast_by_phase, cdf):
    return dict(focal_density=np.asarray(focal), early_2_4_ms_density=np.asarray(fast_by_phase[1]),
                late_2_4_ms_density=np.asarray(fast_by_phase[2]), first_spike_cdf_pp=100. * np.asarray(cdf))


def recorded_profile(events, weights, area):
    focal = timing.localization.scaled_events(*events, weights, len(area), DT, 0.)
    unit_density = focal['density'][timing.TARGET_BIN]
    full = timing.clock.profiles(*events, weights, area, DT, 0.)
    by_area = timing.prior.regional(unit_density, area)
    fast = np.asarray([phase['regional'] for phase in full['phases']])[..., timing.clock.FAST]
    return pack(by_area, fast, full['first_spike_cdf']), unit_density


def archived_profile(scores):
    fast = timing.prior.TIMING_METRICS.index(timing.clock.FAST)
    return pack(np.asarray(scores['primary_bins'])[timing.TARGET_BIN], np.asarray(scores['phase_metrics'])[..., fast],
                scores['first_spike_cdf'])


def score_fold(case, sources, model_rows):
    path = timing.archive.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    with np.load(path, allow_pickle=False) as fit:
        assert (case['pair'], case['fold']) == (str(fit['pair']), int(fit['fold']))
        events = timing.localization.recorded_events(fit, sources)
        conditions, groups, rows, area = (fit[name] for name in ('real_conditions', 'real_groups', 'test_rows', 'area'))
        assert len(rows) == len(np.unique(rows))
        original_weights = timing.clock.balanced_weights(conditions, groups, fit['real_weights'])
        matched_weights, excluded = matched_rows(fit)
        original, unit_density = recorded_profile(events, original_weights, area)
        matched = recorded_profile(events, matched_weights, area)[0] if len(excluded) else original
        models = []
        for scores in model_rows:
            real = scores[reference.RECORDING]
            np.testing.assert_allclose(unit_density, real['per_unit_primary_bin'], rtol=0., atol=1e-10)
            saved = archived_profile(real)
            for metric in METRICS:
                np.testing.assert_allclose(original[metric], saved[metric], rtol=0., atol=1e-10, err_msg=metric)
            models.append(archived_profile(scores[reference.WINDOW]))
        return dict(fold=case['fold'], all_rows=rows, omitted_rows=excluded, area=area,
                    group_ids=np.unique(groups), condition_ids=np.unique(conditions),
                    matched=matched, original=original, models=models)


def difference(left, right):
    absolute = {metric: abs(left[metric] - right[metric]) for metric in METRICS}
    absolute['first_spike_cdf_pp'] = absolute['first_spike_cdf_pp'].mean(axis=-1)
    return absolute


def summarized(comparisons):
    return {name: dict(mae=float(np.asarray([row[name] for row in comparisons]).mean()),
                       by_area=np.asarray([row[name] for row in comparisons]).mean(axis=0).tolist())
            for name in METRICS}


def comparisons(folds):
    """A pair of held-out folds has disjoint rows and identical condition support."""
    ordered = sorted(folds, key=lambda entry: entry['fold'])
    assert [entry['fold'] for entry in ordered] == list(range(4))
    result = defaultdict(list)
    for first, second in combinations(ordered, 2):
        assert not np.intersect1d(first['all_rows'], second['all_rows']).size
        assert not np.intersect1d(first['group_ids'], second['group_ids']).size
        np.testing.assert_array_equal(first['condition_ids'], second['condition_ids'])
        np.testing.assert_array_equal(first['area'], second['area'])
        for design in ('matched', 'original'):
            result['recording_vs_recording_' + design].append(difference(first[design], second[design]))
    for row in ordered:
        for model in row['models']:
            for design in ('matched', 'original'):
                result['window_vs_recording_' + design].append(difference(model, row[design]))
    return result


def main():
    sources = {}
    read = timing.archive.read
    delivery_path = reference.SOURCE / 'delivery_manifest.json'
    delivery = read(delivery_path, None, sources)
    assert delivery['status'] == 'complete' and delivery['validation'] == 'PASS'
    manifest_path = reference.SOURCE / 'manifest.json'
    score_path = reference.DIAGNOSTICS / 'summary.json'
    manifest, scored = [read(path, delivery['artifact_sha256'][str(path.relative_to(ROOT))], sources)
                        for path in (manifest_path, score_path)]
    model_rows = defaultdict(list)
    for row in scored['graphs']:
        model_rows[row['pair'], row['fold']].append(row)
    assert len(model_rows) == 16 and all(len(values) == 2 for values in model_rows.values())
    records = defaultdict(list)
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        case = read(reference.SOURCE / name, checksum, sources)
        key = case['pair'], case['fold']
        records[case['pair']].append(score_fold(case, sources, model_rows[key]))
    assert len(records) == 4
    by_pair, overall = {}, defaultdict(list)
    for pair, folds in records.items():
        rows = comparisons(folds)
        by_pair[pair] = dict(metrics={name: summarized(values) for name, values in rows.items()},
                             folds=[dict(fold=row['fold'], recording_trials_original=len(row['all_rows']),
                                         omitted_source_rows_zero_based=row['omitted_rows'].tolist(),
                                         original_profile={key: values.tolist() for key, values in row['original'].items()
                                                           if key != 'first_spike_cdf_pp'},
                                         matched_profile={key: values.tolist() for key, values in row['matched'].items()
                                                          if key != 'first_spike_cdf_pp'})
                                    for row in folds])
        for name, values in rows.items():
            overall[name].extend(values)
    combined = {name: summarized(values) for name, values in overall.items()}
    window = combined['window_vs_recording_original']
    archived = scored['all_graphs']['arms'][reference.WINDOW]
    for actual, expected in zip(
            [window[name]['mae'] for name in METRICS],
            [archived['primary_mae'], archived['phase_mae'][1][1], archived['phase_mae'][2][1],
             100. * archived['first_spike_cdf_mae']], strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-10)
    result = dict(
        status='complete', areas=timing.clock.AREAS, recording_tick_hz=30_000,
        matched_set_trials=192, condition_count=96, groups_per_set=2,
        comparisons_per_recording_pair=dict(real_real=6, model_real=8), by_pair=by_pair, overall=combined,
        focal='50–100 ms gap start, 2.0–2.2 ms duration, preceding ISI <12 ms, endpoints inside 0–250 ms.',
        other_endpoints='2–4 ms ISI densities within 0–250 and 250–500 ms, first-spike CDF at 10–250 ms in 10 ms steps.',
        units='Gap density differences are per observed unit per second. CDF differences are percentage points.',
        sampling='Compare all six unordered pairs of distinct original outer folds within each recording pair; '
                 'each pair has disjoint trials and independently matched visual condition support. Preserve equal '
                 'condition and group weights. For exact-192 comparisons keep the earliest source row per '
                 'condition–group cell; the original-weight sensitivity includes source repeats with split weights.',
        interpretation='A descriptive repeatability reference for averages in these recordings, including '
                       'differences in trial blocks. Folds recur across comparisons. The differences provide '
                       'neither an independent-sample significance test nor an irreducible prediction floor.',
        source_sha256={str(Path(__file__).resolve()): digest(Path(__file__))}, input_sha256=sources,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_json(OUT, result)
    for name, scores in combined.items():
        print(name, {key: round(value['mae'], 6) for key, value in scores.items()}, flush=True)


if __name__ == '__main__':
    main()
