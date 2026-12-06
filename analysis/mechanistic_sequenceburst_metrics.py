"""Measure consecutive intraburst intervals on the acquisition and simulation clocks."""

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from paired_area_followup import load


WINDOW_S = .25
BANDS_S = np.array([[.002, .004], [.005, .010]])


def count_intervals(steps, trials, units, weights, n_units, dt):
    """Return weighted [fast, slow, fast immediately followed by slow] counts per unit."""
    key = trials * n_units + units
    order = np.lexsort((steps, key))
    gaps = np.diff(steps[order])
    same = np.diff(key[order]) == 0
    bounds = np.round(BANDS_S / dt, 10)
    fast = same & (gaps >= bounds[0, 0]) & (gaps < bounds[0, 1])
    slow = same & (gaps >= bounds[1, 0]) & (gaps < bounds[1, 1])
    sequence = np.r_[fast[:-1] & slow[1:], False][:len(gaps)]
    later = order[1:]
    return np.column_stack([
        np.bincount(units[later[mask]], weights=weights[trials[later[mask]]], minlength=n_units)
        for mask in (fast, slow, sequence)
    ])


def density_profile(counts):
    density = counts / WINDOW_S
    return dict(pre_sequence_density=density[:, 2], pre_sequence_band_density=density[:, :2])


def real_reference(names, data, mask):
    weights = balanced_weights(data['condition'][mask], data['group'][mask], data['weights'][mask])
    area = np.asarray(data['area'])
    counts = np.zeros((len(area), 3))
    for region, name in enumerate(names):
        session = load(name)
        if session['sha256'] != data['sources'][name]:
            raise ValueError('Raw recording fingerprint changed')
        indices = np.flatnonzero(area == region)
        if len(session['labels']) != len(indices):
            raise ValueError('Recorded area and unit labels disagree')
        steps, trials, units = [], [], []
        for trial, source in enumerate(data['source_rows'][mask]):
            for unit, events in zip(indices, session['spikes'][source], strict=True):
                clock = (events - session['ev'][118][source]) * 30000
                ticks = np.rint(clock).astype(np.int64)
                if np.max(abs(clock - ticks), initial=0.) > 1e-4 or np.any(np.diff(ticks) < 0):
                    raise ValueError('Expected sorted spikes on a 30-kHz recording clock')
                ticks = ticks[(ticks >= -7500) & (ticks < 0)]
                steps.append(ticks)
                trials.append(np.full(len(ticks), trial, dtype=np.intp))
                units.append(np.full(len(ticks), unit, dtype=np.intp))
        counts += count_intervals(np.concatenate(steps), np.concatenate(trials), np.concatenate(units),
                                  weights, len(area), 1 / 30000.)
    return density_profile(counts)


def generated(result, network, conditions, groups, weights, p):
    weights = balanced_weights(conditions, groups, weights)
    readout = np.asarray(network['readout_indices'])
    lookup = np.full(len(network['area']), -1, dtype=np.intp)
    lookup[readout] = np.arange(len(readout))
    units = lookup[result['spike_unit']]
    steps = result['spike_step']
    lo, hi = np.rint((np.array([-WINDOW_S, 0.]) - p.start_s) / p.dt_s).astype(np.int64)
    np.testing.assert_allclose(p.start_s + np.array([lo, hi]) * p.dt_s, [-WINDOW_S, 0.], rtol=0., atol=1e-12)
    keep = (steps >= lo) & (steps < hi) & (units >= 0)
    return density_profile(count_intervals(steps[keep], result['spike_trial'][keep], units[keep],
                                           weights, len(readout), p.dt_s))
