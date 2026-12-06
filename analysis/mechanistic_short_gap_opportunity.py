"""Recount early short intervals per spike preceded by a gap shorter than 12 ms."""

import json
from pathlib import Path

import numpy as np

from mechanistic_clockrefine_experiment import ROOT, assert_hash, digest, read_json, save_json
from mechanistic_earlygap_localization import recorded_events
from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_recoverycomponents_experiment import CLAMP, OUT as SOURCE


OUT = ROOT / 'results/mechanistic_short_gap_opportunity'
BENCHMARK = ROOT / 'results/mechanistic_recoverycomponents_diagnostics/summary.json'
WINDOW_S = (.05, .10)
BANDS_S = ((.002, .0022), (.0018, .0024), (.002, .004))
VARIANTS = ('recording', CLAMP)


def count(events, weights, area, dt, origin):
    step, trial, unit = events
    observed = (unit >= 0) & (unit < len(area))
    step, trial, unit = (values[observed] for values in (step, trial, unit))
    order = np.lexsort((step, unit, trial))
    step, trial, unit = (values[order] for values in (step, trial, unit))
    gaps = np.diff(step)
    same_train = (trial[1:] == trial[:-1]) & (unit[1:] == unit[:-1])
    start, stop = np.rint((np.asarray(WINDOW_S) - origin) / dt).astype(int)
    eligible = same_train & (gaps < round(.012 / dt)) & (step[1:] >= start) & (step[1:] < stop)
    next_gap = np.r_[gaps[1:], -1]
    continuation = np.r_[same_train[1:], False]
    selected = [eligible]
    for lo, hi in BANDS_S:
        selected.append(eligible & continuation & (next_gap >= round(lo / dt)) & (next_gap < round(hi / dt)))
    return np.asarray([np.bincount(area[unit[1:][mask]], weights=weights[trial[1:][mask]], minlength=2)
                       / np.bincount(area, minlength=2) for mask in selected])


def summarize(rows):
    means = np.mean(rows, axis=0)
    duration = WINDOW_S[1] - WINDOW_S[0]
    return dict(eligible_spike_density=(means[:, 0] / duration).tolist(),
                target_gap_density=(means[:, 1:] / duration).tolist(),
                intervals_per_thousand_eligible_spikes=(1000 * means[:, 1:] / means[:, :1]).tolist())


def main():
    manifest_path = SOURCE / 'manifest.json'
    manifest = json.loads(read_json(manifest_path))
    sources = {str(manifest_path): digest(manifest_path), str(BENCHMARK): digest(BENCHMARK)}
    rows_by_pair = {}
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = SOURCE / name
        assert_hash(path, checksum)
        sources[str(path)] = checksum
        case = json.loads(read_json(path))
        fit_path = case['parent_fit_path']
        assert_hash(fit_path, case['parent_fit_sha256'])
        sources[fit_path] = case['parent_fit_sha256']
        with np.load(fit_path, allow_pickle=False) as fit:
            area = fit['area']
            np.testing.assert_array_equal(fit['readout_indices'], np.arange(len(area)))
            real_weights, sim_weights = (balanced_weights(*(fit[prefix + k] for k in ('conditions', 'groups', 'weights')))
                                         for prefix in ('real_', 'sim_'))
            real = count(recorded_events(fit, sources), real_weights, area, 1. / 30_000., 0.)
        arm, = (item for item in case['variants'] if item['name'] == CLAMP)
        assert_hash(arm['raw_path'], arm['raw_sha256'])
        sources[arm['raw_path']] = arm['raw_sha256']
        with np.load(arm['raw_path'], allow_pickle=False) as raw:
            params = json.loads(str(raw['parameters_json']))
            simulated = []
            for graph in range(2):
                stem = f'outer_graph{graph}_'
                np.testing.assert_array_equal(raw[stem + 'network_readout_indices'], np.arange(len(area)))
                events = tuple(raw[stem + 'spike_' + field] for field in ('step', 'trial', 'unit'))
                simulated.append(count(events, sim_weights, area, params['dt_s'], params['start_s']))
        rows_by_pair.setdefault(case['pair'], []).append([real, np.mean(simulated, axis=0)])
    groups = list(rows_by_pair.values())
    if len(groups) != 4 or any(len(rows) != 4 for rows in groups):
        raise ValueError('Expected four recording pairs and four evaluation folds per pair')
    pooled = summarize([row for rows in groups for row in rows])
    comparison = json.loads(read_json(BENCHMARK))['all_graphs']['arms']
    reference = [np.asarray(comparison[arm]['contextual_gap_density'])[1, :, 1] for arm in VARIANTS]
    np.testing.assert_allclose(np.asarray(pooled['target_gap_density'])[:, 0], reference, atol=1e-9, rtol=0)
    report = dict(areas=['CIP', 'V3A'], variants=VARIANTS, window_s=WINDOW_S, bands_s=BANDS_S,
                  preceding_gap_upper_s=.012, pooled=pooled,
                  by_pair={key: summarize(rows) for key, rows in rows_by_pair.items()},
                  scope='Descriptive ratio of balanced counts. Eligible anchors include spikes with no later spike.',
                  input_sha256=sources, source_sha256=digest(__file__))
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / 'summary.json', report)
    print(json.dumps(pooled, indent=2))


if __name__ == '__main__':
    main()
