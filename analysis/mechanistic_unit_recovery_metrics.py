"""Measure short-history recovery across individual observed units."""

import numpy as np

from mechanistic_burst_control_experiment import event_order


BAND_EDGES_MS = (1., 1.4, 1.8, 2.)


def profile(events, weights, area, hz):
    """Count 1–2 ms intervals with a known preceding 2–15 ms interval.

    Both spikes of the current interval must occur in [0, 500) ms. The
    preceding interval may begin before onset. Per-unit rates use the full
    weighted trial exposure, including trials with zero hits.
    """
    tick, trial, unit, same = event_order(events)
    gap = np.diff(tick)
    prior = np.full(gap.shape, -1, dtype=gap.dtype)
    prior[1:] = np.where(same[:-1], gap[:-1], -1)
    edges = np.rint(np.asarray(BAND_EDGES_MS) * hz / 1_000).astype(int)
    eligible = (same & (tick[:-1] >= 0) & (tick[1:] < round(.5 * hz))
                & (prior >= edges[-1]) & (prior < round(.015 * hz)))
    unit = unit[1:][eligible]
    mass = weights[trial[1:][eligible]]
    gap = gap[eligible]

    def counts(mask):
        return np.bincount(unit[mask], weights=mass[mask], minlength=len(area))

    bands = np.column_stack([counts((gap >= lo) & (gap < hi))
                             for lo, hi in zip(edges[:-1], edges[1:], strict=True)])
    hits = bands.sum(axis=1)
    eligible_hits = np.bincount(unit, weights=mass, minlength=len(area))
    exposure = .5 * weights.sum()
    if exposure <= 0:
        raise ValueError('Unit recovery rates require positive weighted trial exposure')
    totals_by_area = np.bincount(area, weights=hits, minlength=2)
    squared_by_area = np.bincount(area, weights=hits ** 2, minlength=2)
    effective = np.divide(totals_by_area ** 2, squared_by_area, out=np.zeros(2), where=squared_by_area > 0)
    return dict(unit_events_per_s=(hits / exposure).tolist(),
                coverage=np.bincount(area[hits > 0], minlength=2).tolist(),
                effective_units=effective.tolist(), unit_hits=hits.tolist(),
                unit_band_events_per_s=(bands / exposure).tolist(),
                unit_eligible_hits=eligible_hits.tolist(),
                eligible_coverage=np.bincount(area[eligible_hits > 0], minlength=2).tolist())


def compare(real, sim, area):
    """Compare unit rate distributions without identifying model cells with recorded cells."""
    real_rates, sim_rates = (np.asarray(item['unit_events_per_s']) for item in (real, sim))
    real_bands, sim_bands = (np.asarray(item['unit_band_events_per_s']) for item in (real, sim))
    rank_w1, band_rank_w1, peak_rate_error = [], [], []
    for region in (0, 1):
        use = area == region
        error = np.abs(np.sort(real_rates[use]) - np.sort(sim_rates[use]))
        band_error = np.abs(np.sort(real_bands[use], axis=0) - np.sort(sim_bands[use], axis=0))
        rank_w1.append(float(error.mean()))
        band_rank_w1.append(band_error.mean(axis=0).tolist())
        peak_rate_error.append(float(error[-1]))
    return dict(rank_w1=rank_w1, band_rank_w1=band_rank_w1, peak_rate_error=peak_rate_error)
