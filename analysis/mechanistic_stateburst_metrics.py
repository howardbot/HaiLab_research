"""Raw PRE interval profiles scored with identical half-open boundaries."""

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from paired_area_followup import load


EDGES_MS = np.array([2., 3., 4., 5.])


def profile(counts, totals, number_units):
    probability = np.divide(counts, totals[:, None], out=np.full_like(counts, np.nan),
                            where=totals[:, None] > 0)
    return dict(pre_fine_probability=probability,
                pre_fine_density=counts / (.25 * np.asarray(number_units)[:, None]),
                pre_fine_interval_count=totals)


def real_reference(names, data, mask):
    """Use group/condition balanced exposure and the raw 30-kHz recording clock."""
    weights = balanced_weights(data['condition'][mask], data['group'][mask], data['weights'][mask])
    counts = np.zeros((2, 3))
    totals = np.zeros(2)
    units = []
    edges = (30. * EDGES_MS).astype(np.int64)
    for area, name in enumerate(names):
        session = load(name)
        if session['sha256'] != data['sources'][name]:
            raise ValueError('Raw recording fingerprint changed')
        units.append(len(session['labels']))
        for source, weight in zip(data['source_rows'][mask], weights):
            for events in session['spikes'][source]:
                clock = (events - session['ev'][118][source]) * 30000
                ticks = np.rint(clock).astype(np.int64)
                if np.max(abs(clock - ticks), initial=0.) > 1e-4:
                    raise ValueError('Expected a 30-kHz recording clock')
                gaps = np.diff(ticks[(ticks >= -7500) & (ticks < 0)])
                if np.any(gaps < 0):
                    raise ValueError('Recorded spike times must be sorted')
                totals[area] += weight * len(gaps)
                indices = np.searchsorted(edges, gaps, side='right') - 1
                counts[area] += weight * np.bincount(indices[(indices >= 0) & (indices < 3)], minlength=3)
    return profile(counts, totals, units)


def generated(result, network, conditions, groups, weights, p):
    """Collect adjacent same-unit, same-trial events with both endpoints in PRE."""
    weights = balanced_weights(conditions, groups, weights)
    readout = np.asarray(network['readout_indices'])
    area = np.asarray(network['area'])[readout]
    lookup = np.full(len(network['area']), -1, dtype=int)
    lookup[readout] = np.arange(len(readout))
    step, trial = result['spike_step'], result['spike_trial']
    unit = lookup[result['spike_unit']]
    lo, hi = np.rint((np.array([-.25, 0.]) - p.start_s) / p.dt_s).astype(np.int64)
    np.testing.assert_allclose(p.start_s + np.array([lo, hi]) * p.dt_s, [-.25, 0.], rtol=0., atol=1e-12)
    keep = (step >= lo) & (step < hi) & (unit >= 0)
    step, trial, unit = step[keep], trial[keep], unit[keep]
    key = trial * len(readout) + unit
    order = np.lexsort((step, key))
    same = np.diff(key[order]) == 0
    gaps = np.diff(step[order])[same]
    right = order[1:][same]
    interval_weights = weights[trial[right]]
    interval_areas = area[unit[right]]
    edges = np.round(EDGES_MS / (1000 * p.dt_s), 10)
    indices = np.searchsorted(edges, gaps, side='right') - 1
    counts = np.zeros((2, 3))
    totals = np.bincount(interval_areas, weights=interval_weights, minlength=2)
    for region in (0, 1):
        take = (interval_areas == region) & (indices >= 0) & (indices < 3)
        counts[region] = np.bincount(indices[take], weights=interval_weights[take], minlength=3)
    return profile(counts, totals, np.bincount(area, minlength=2))
