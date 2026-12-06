"""Measure short spike intervals conditional on the immediately preceding interval."""

import numpy as np

from mechanistic_burst_control_experiment import event_order


PREVIOUS_INTERVALS = ('unknown', '<2', '2-5', '5-15', '>=15')
CURRENT_INTERVALS = ('1-2', '2-5')


def history_profile(events, weights, area, hz):
    """Return weighted rates indexed by area, previous interval, and current interval.

    Both spikes of the current interval must occur in [0, 500) ms. The
    previous interval may begin before onset when its first spike is recorded.
    Conditional fractions use observed current intervals as the denominator.
    Fractions are None when no interval of that preceding category is observed.
    """
    tick, trial, unit, same = event_order(events)
    gap = np.diff(tick)
    prior = np.full(gap.shape, -1, dtype=gap.dtype)
    prior[1:] = np.where(same[:-1], gap[:-1], -1)
    valid = same & (tick[:-1] >= 0) & (tick[1:] < round(.5 * hz))

    one, two, five, fifteen = np.rint(np.array([1, 2, 5, 15]) * hz / 1_000).astype(int)
    previous = np.searchsorted([0, two, five, fifteen], prior[valid], side='right')
    current = gap[valid]
    region = area[unit[1:][valid]]
    mass = weights[trial[1:][valid]]
    n_previous = len(PREVIOUS_INTERVALS)
    cells = region * n_previous + previous

    def counts(mask):
        return np.bincount(cells[mask], weights=mass[mask], minlength=2 * n_previous).reshape(2, n_previous)

    observed = counts(np.ones(current.shape, dtype=bool))
    hits = np.stack([counts((current >= lo) & (current < hi)) for lo, hi in ((one, two), (two, five))], axis=-1)
    exposure = .5 * weights.sum() * np.bincount(area, minlength=2)
    conditional = [[(n / total).tolist() if total > 0 else [None] * len(CURRENT_INTERVALS)
                    for n, total in zip(by_area, totals, strict=True)]
                   for by_area, totals in zip(hits, observed, strict=True)]
    return dict(events_per_unit_s=(hits / exposure[:, None, None]).tolist(),
                eligible_intervals_per_unit_s=(observed / exposure[:, None]).tolist(),
                conditional_fraction=conditional)
