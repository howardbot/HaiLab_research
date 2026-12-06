"""Same-unit coverage by both PRE interval bands from raw clocks."""

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from paired_area_followup import load


BANDS_MS = np.array([[2., 4.], [5., 10.]])
ROBUST_DENSITY = .5


def profile(counts, area):
    densities = np.asarray(counts) / .25
    present = np.all(densities > 0., axis=1)
    frequent = np.all(densities >= ROBUST_DENSITY - 1e-12, axis=1)
    coverage = np.array([[present[area == label].mean(), frequent[area == label].mean()]
                         for label in (0, 1)])
    return dict(pre_joint_coverage=coverage, pre_joint_density=densities)


def real_reference(names, data, mask):
    weights = balanced_weights(data['condition'][mask], data['group'][mask], data['weights'][mask])
    counts = np.zeros((len(data['area']), 2))
    area = np.asarray(data['area'])
    band_ticks = (30 * BANDS_MS).astype(np.int64)
    for region, name in enumerate(names):
        session = load(name)
        if session['sha256'] != data['sources'][name]:
            raise ValueError('Raw recording fingerprint changed')
        indices = np.flatnonzero(area == region)
        if len(session['labels']) != len(indices):
            raise ValueError('Recorded area and unit labels disagree')
        for source, weight in zip(data['source_rows'][mask], weights):
            for unit, events in zip(indices, session['spikes'][source]):
                clock = (events - session['ev'][118][source]) * 30000
                ticks = np.rint(clock).astype(np.int64)
                if np.max(abs(clock - ticks), initial=0.) > 1e-4:
                    raise ValueError('Expected a 30-kHz recording clock')
                gaps = np.diff(ticks[(ticks >= -7500) & (ticks < 0)])
                if np.any(gaps < 0):
                    raise ValueError('Recorded spike times must be sorted')
                counts[unit] += weight * np.sum((gaps[:, None] >= band_ticks[:, 0])
                                               & (gaps[:, None] < band_ticks[:, 1]), axis=0)
    return profile(counts, area)


def generated(result, network, conditions, groups, weights, p):
    weights = balanced_weights(conditions, groups, weights)
    readout = np.asarray(network['readout_indices'])
    lookup = np.full(len(network['area']), -1, dtype=int)
    lookup[readout] = np.arange(len(readout))
    units = lookup[result['spike_unit']]
    steps = result['spike_step']
    lo, hi = np.rint((np.array([-.25, 0.]) - p.start_s) / p.dt_s).astype(np.int64)
    np.testing.assert_allclose(p.start_s + np.array([lo, hi]) * p.dt_s, [-.25, 0.], rtol=0., atol=1e-12)
    select = (steps >= lo) & (steps < hi) & (units >= 0)
    steps, units, trials = steps[select], units[select], result['spike_trial'][select]
    keys = trials * len(readout) + units
    order = np.lexsort((steps, keys))
    same = np.diff(keys[order]) == 0
    gaps = np.diff(steps[order])[same]
    right = order[1:][same]
    counts = np.zeros((len(readout), 2))
    boundaries = np.round(BANDS_MS / (1000 * p.dt_s), 10)
    for i, (lower, upper) in enumerate(boundaries):
        select = (gaps >= lower) & (gaps < upper)
        end = right[select]
        counts[:, i] = np.bincount(units[end], weights=weights[trials[end]], minlength=len(readout))
    return profile(counts, np.asarray(network['area'])[readout])
