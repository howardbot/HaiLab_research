"""Recount CIP/V3A population timing and near-coincident pairs from native events."""

import hashlib
import json
from pathlib import Path

import numpy as np

from paired_area_followup import PAIRS, ROOT, load


SOURCE = ROOT / 'results/simulation_network/mechanistic_crossarea'
OUT = ROOT / 'results/mechanistic_structure_timing_sensitivity/summary.json'
TICK_HZ = 30_000
WINDOWS_MS = {'pre': (-250, 0), 'post': (0, 500), 'early': (0, 250), 'late': (250, 500)}
GRIDS_MS = ((2, 0.), (5, 0.), (5, 2.5), (10, 0.))


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def native_trial_spikes(recording):
    """Return valid integer-clock unit spikes relative to the visual event."""
    events = recording['ev']
    anchor = events[118]
    assert np.all((events[111] <= anchor - .250) & (events[112] >= anchor + .500))
    rows = []
    for first, last, onset, units in zip(events[111], events[112], anchor, recording['spikes'], strict=True):
        trial = []
        for absolute in units:
            valid = absolute[(absolute >= first) & (absolute < last)]
            phase = (valid - onset) * TICK_HZ
            native = np.rint(phase).astype(int)
            np.testing.assert_allclose(phase, native, atol=1e-4, rtol=0.)
            assert np.all(np.diff(native) > 0)
            trial.append(native[(native >= -7500) & (native < 15000)])
        rows.append(trial)
    return rows


def matched_order(fit):
    """Use the earliest source row once per recorded condition-by-group cell."""
    rows = fit['test_rows']
    conditions = fit['real_conditions']
    groups = fit['real_groups']
    cells = np.column_stack((groups, conditions))
    order = np.argsort(rows)
    complete_cells, first = np.unique(cells[order], axis=0, return_index=True)
    unique_conditions = np.unique(conditions)
    unique_groups = np.unique(groups)
    expected = np.array([(g, c) for g in unique_groups for c in unique_conditions])
    np.testing.assert_array_equal(complete_cells, expected)
    np.testing.assert_array_equal(complete_cells, np.unique(
        np.column_stack((fit['sim_groups'], fit['sim_conditions'])), axis=0))
    assert (len(unique_groups), len(unique_conditions)) == (2, 96)
    return order[first]


def bin_edges(window_ms, width_ms, offset_ms):
    """Keep only full bins fully inside the listed half-open time window."""
    start, end = np.rint(np.asarray(window_ms) * TICK_HZ / 1000).astype(int)
    width = round(width_ms * TICK_HZ / 1000)
    offset = round(offset_ms * TICK_HZ / 1000)
    first = -(-(start - offset) // width)
    last = (end - offset) // width
    return offset + width * np.arange(first, last + 1)


def count_spikes(trials, edges):
    return np.array([[np.diff(np.searchsorted(spikes, edges)) for spikes in trial]
                     for trial in trials], dtype=np.int16).transpose(0, 2, 1)


def residual_populations(counts, area):
    populations = np.stack([counts[..., area == region].mean(axis=-1) for region in (0, 1)], axis=-1)
    shape = populations.shape
    cells = populations.reshape(2, 96, *shape[1:])
    residual = cells - cells.mean(0) - cells.mean(1, keepdims=True) + cells.mean((0, 1))
    return populations, residual.reshape(shape)


def lag_curve(residual, width_ms):
    max_ticks = int(50 // width_ms)
    ticks = np.arange(-max_ticks, max_ticks + 1)
    values = []
    for offset in ticks:
        lag = int(offset)
        if lag < 0:
            cip, v3a = residual[:, -lag:, 0], residual[:, :lag, 1]
        elif lag > 0:
            cip, v3a = residual[:, :-lag, 0], residual[:, lag:, 1]
        else:
            cip, v3a = residual[..., 0], residual[..., 1]
        denom = np.linalg.norm(cip) * np.linalg.norm(v3a)
        assert denom > 0
        values.append(float(np.sum(cip * v3a) / denom))
    return ticks * width_ms, np.array(values)


def curve_summary(lags_ms, curve):
    index = int(np.argmax(curve))
    v3a = (lags_ms >= -20) & (lags_ms <= -5)
    cip = (lags_ms >= 5) & (lags_ms <= 20)
    return dict(lag_ms=lags_ms.tolist(), lag_r=curve.tolist(),
                peak_lag_ms=int(lags_ms[index]), r_peak=float(curve[index]),
                zero_lag_r=float(curve[lags_ms == 0].item()),
                v3a_minus_cip_5_to_20_ms=float(curve[v3a].mean() - curve[cip].mean()))


def near_pairs(trials, area, edges, tolerance_ticks):
    """Count actual same-trial cross-area spike pairs in the same correlation bin."""
    n_pairs = 0
    for trial in trials:
        a, b = (np.sort(np.concatenate([trial[j] for j in np.flatnonzero(area == region)]))
                for region in (0, 1))
        a = a[(a >= edges[0]) & (a < edges[-1])]
        bin_id = np.searchsorted(edges, a, side='right') - 1
        lower = np.maximum(a - tolerance_ticks, edges[bin_id])
        upper = np.minimum(a + tolerance_ticks + 1, edges[bin_id + 1])
        n_pairs += int((np.searchsorted(b, upper) - np.searchsorted(b, lower)).sum())
    return n_pairs


def zero_lag_decomposition(trials, area, edges, residual):
    start, stop = int(edges[0]), int(edges[-1])
    unit_counts = np.bincount(area, minlength=2)
    trace = np.empty((2, 192, stop - start), dtype=np.int16)
    for region in (0, 1):
        members = np.flatnonzero(area == region)
        for row, trial in enumerate(trials):
            events = np.concatenate([trial[j] for j in members])
            events = events[(events >= start) & (events < stop)]
            trace[region, row] = np.bincount(events - start, minlength=stop - start)
    grouped = trace.reshape(2, 2, 96, stop - start).astype(float)
    delta = (grouped[:, 0] - grouped[:, 1]) / unit_counts[:, None, None]
    delta -= delta.mean(axis=1, keepdims=True)
    native = delta.reshape(2, 96, len(edges) - 1, int(edges[1] - edges[0]))
    binned = native.sum(axis=-1)
    np.testing.assert_allclose(binned.transpose(1, 2, 0), 2. * residual[:96], rtol=0., atol=1e-12)
    np.testing.assert_allclose(residual[96:], -residual[:96], rtol=0., atol=1e-12)
    x, y = binned
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    numerator = float(np.sum(x * y))
    a, b = native
    exact_residual = float(np.sum(a * b))
    near_residual = exact_residual + float(np.sum(a[..., :-1] * b[..., 1:]) +
                                           np.sum(a[..., 1:] * b[..., :-1]))
    exact = near_pairs(trials, area, edges, 0)
    one_tick = near_pairs(trials, area, edges, 1)
    raw_bins = trace.reshape(2, 192, len(edges) - 1, int(edges[1] - edges[0])).sum(axis=-1)
    raw_same_bin = int(np.sum(raw_bins[0] * raw_bins[1]))
    assert exact <= one_tick <= raw_same_bin
    return dict(near_exact_pairs=one_tick, exact_tick_pairs=exact,
                all_same_bin_pairs=raw_same_bin,
                residual_numerator=numerator, retained_norm=float(norm),
                native_exact_numerator_term=exact_residual,
                near_exact_numerator_term=near_residual,
                near_exact_r_term=float(near_residual / norm),
                zero_lag_all=float(numerator / norm),
                zero_lag_after_subtracting_near_exact_term=float((numerator - near_residual) / norm))


def deletion_checks(counts, area, labels):
    """Recompute nominal zero-lag correlations after one observed unit/tetrode omission."""
    deletions = dict(unit={}, tetrode={})
    for deletion, memberships in (('unit', labels), ('tetrode', [key.rsplit('_u', 1)[0] for key in labels])):
        memberships = np.asarray(memberships)
        for key in np.unique(memberships):
            keep = memberships != key
            if not all(np.any(area[keep] == region) for region in (0, 1)):
                continue
            _, residual = residual_populations(counts[..., keep], area[keep])
            zero, lag = lag_curve(residual, 5)
            deletions[deletion][str(key)] = float(lag[zero == 0].item())
    return deletions


def score_fold(trials, area, labels, archived):
    scores = {}
    omission = None
    native = None
    for width, offset in GRIDS_MS:
        for key, window in WINDOWS_MS.items():
            edges = bin_edges(window, width, offset)
            counts = count_spikes(trials, edges)
            _, residual = residual_populations(counts, area)
            lags, corr = lag_curve(residual, width)
            name = f'{width}ms_origin_{offset:g}ms_{key}'
            scores[name] = curve_summary(lags, corr)
            scores[name]['scored_bins'] = len(edges) - 1
            scores[name]['complete_window_ms'] = (edges[[0, -1]] * 1000. / TICK_HZ).tolist()
            if (width, offset, key) == (5, 0., 'post'):
                np.testing.assert_array_equal(counts, archived[:, 50:])
                omission = deletion_checks(counts, area, labels)
                native = zero_lag_decomposition(trials, area, edges, residual)
                np.testing.assert_allclose(native['zero_lag_all'], scores[name]['zero_lag_r'], rtol=0., atol=1e-12)
            if (width, offset, key) == (5, 0., 'pre'):
                np.testing.assert_array_equal(counts, archived[:, :50])
    assert omission is not None and native is not None
    return dict(grids=scores, near_exact=native, deletion=omission)


def combine(entries):
    results = {}
    for key in entries[0]['grids']:
        curves = [fold['grids'][key] for fold in entries]
        lags = np.array(curves[0]['lag_ms'])
        results[key] = curve_summary(lags, np.mean([curve['lag_r'] for curve in curves], axis=0))
        fold_peaks = np.sign([curve['peak_lag_ms'] for curve in curves])
        results[key]['fold_peak_sign_counts'] = {str(sign): int(np.sum(fold_peaks == sign)) for sign in (-1, 0, 1)}
    exact = [fold['near_exact'] for fold in entries]
    near_exact = {key: float(np.mean([value[key] for value in exact]))
                  for key in ('zero_lag_all', 'near_exact_r_term', 'zero_lag_after_subtracting_near_exact_term')}
    near_exact.update({key: sum(value[key] for value in exact)
                       for key in ('near_exact_pairs', 'exact_tick_pairs', 'all_same_bin_pairs')})
    omissions = {}
    for kind, members in entries[0]['deletion'].items():
        if all(fold['deletion'][kind].keys() == members.keys() for fold in entries):
            means = {name: float(np.mean([row['deletion'][kind][name] for row in entries])) for name in members}
            omissions[kind] = dict(averaged_correlations=means,
                                   range_of_averaged_correlations=[min(means.values()), max(means.values())])
    return dict(grids=results, near_exact=near_exact, deletion=omissions)


def main():
    manifest_path = SOURCE / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'complete'
    inputs = {str(manifest_path.relative_to(ROOT)): digest(manifest_path)}
    by_pair = {}
    for names in PAIRS:
        recordings = [load(name) for name in names]
        before = [native_trial_spikes(recording) for recording in recordings]
        for key in (111, 112, 118):
            np.testing.assert_array_equal(*(recording['ev'][key] for recording in recordings))
        np.testing.assert_array_equal(*(recording['cond'] for recording in recordings))
        source_hashes = {r['name']: r['sha256'] for r in recordings}
        inputs.update({f'data/{name}.mat': fp for name, fp in source_hashes.items()})
        area = np.repeat([0, 1], [len(r['labels']) for r in recordings])
        labels = [f"{r['name']}:{label}" for r in recordings for label in r['labels']]
        entries, used_rows = [], set()
        for fold in range(4):
            path = SOURCE / f'{"_".join(names)}_fold{fold}_fit.npz'
            actual = digest(path)
            assert actual == manifest['output_fit_sha256'][path.name]
            inputs[str(path.relative_to(ROOT))] = actual
            with np.load(path, allow_pickle=False) as fit:
                assert json.loads(str(fit['mat_sources_json'])) == source_hashes
                assert int(fit['fold']) == fold and str(fit['pair']) == '/'.join(names)
                np.testing.assert_array_equal(fit['area'], area)
                np.testing.assert_array_equal(fit['readout_indices'], np.arange(len(area)))
                order = matched_order(fit)
                selected = fit['test_rows'][order]
                assert len(selected) == len(np.unique(selected)) == 192 and used_rows.isdisjoint(selected)
                used_rows.update(selected)
                trials = [before[0][r] + before[1][r] for r in selected]
                scored = score_fold(trials, area, labels, fit['real_counts5ms'][order])
                entries.append(dict(fold=fold, n_trials=len(selected), **scored))
        pair = '/'.join(names)
        by_pair[pair] = dict(folds=entries, **combine(entries))
        print(pair, by_pair[pair]['near_exact'], flush=True)
    all_entries = [fold for section in by_pair.values() for fold in section['folds']]
    inputs[str(Path(__file__).resolve().relative_to(ROOT))] = digest(Path(__file__))
    inputs['analysis/paired_area_followup.py'] = digest(ROOT / 'analysis/paired_area_followup.py')
    summary = dict(
        status='complete', matched_trials_per_fold=192, matched_recordings=len(by_pair),
        windows_ms=WINDOWS_MS, bin_width_and_origin_ms=GRIDS_MS, timestamp_tick_hz=TICK_HZ,
        observed_count_5ms_exact_replay=True, input_sha256=inputs,
        lag_convention='corr(CIP(t), V3A(t + lag)); negative lags are associated with V3A at earlier bins.',
        scope='Observed-only, equal condition and export-group cells, 4 pairs from one animal. '
              'Remove additive condition and group means at each bin inside each fold. '
              'Aggregate curves equally by fold and pair. All comparisons are descriptive.',
        near_exact_estimand='For each region form the native-time difference between the two matched groups, '
                            'demean across conditions, and verify that binning gives the original residual contrast. '
                            'Subtract the native residual products at −1, 0 and +1 tick within the same 5 ms bin '
                            'from the zero-lag numerator, keeping both residual norms fixed. No spikes are deleted.',
        by_pair=by_pair, overall=combine(all_entries),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print('Equal-pair result', summary['overall']['near_exact'])


if __name__ == '__main__':
    main()
