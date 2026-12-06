"""Measure membrane voltage at the end of the last held integration step."""

import numpy as np


RELEASE_FIELDS = (
    'spike_step', 'spike_trial', 'spike_unit', 'spike_refractory_steps',
    'recovery_voltage_release_step', 'recovery_voltage_release_trial',
    'recovery_voltage_release_unit', 'recovery_voltage_release_mv',
    'recovery_input_release_active', 'recovery_input_release_drive_pa',
)
QUANTILES = (.05, .25, .50, .75, .95)


def weighted_quantiles(values, weights):
    include = weights > 0.
    if not np.any(include):
        return [None] * len(QUANTILES)
    values, weights = values[include], weights[include]
    order = np.argsort(values, kind='stable')
    values, weights = values[order], weights[order]
    mass = np.cumsum(weights)
    return values[np.searchsorted(mass, np.asarray(QUANTILES) * mass[-1])].tolist()


def summarize(voltage, gate, drive, risk, next_hit, weight, threshold, reset):
    at_reset = np.isclose(voltage, reset, atol=1e-10, rtol=0.)
    gap = threshold - voltage
    weighted_count = float(weight.sum())
    weighted_risk = float(weight[risk].sum())
    weighted_hits = float(weight[next_hit].sum())

    def fraction(mask):
        return float(weight[mask].sum() / weighted_count) if weighted_count > 0. else None

    def mean(value):
        return float(np.dot(weight, value) / weighted_count) if weighted_count > 0. else None

    quantiles = weighted_quantiles(gap, weight)
    return dict(observed_releases=len(voltage), weighted_observed_releases=weighted_count,
                at_reset_releases=int(at_reset.sum()), weighted_at_reset_releases=float(weight[at_reset].sum()),
                at_reset_fraction=fraction(at_reset), input_active_releases=int(gate.sum()),
                input_active_fraction=fraction(gate), mean_input_drive_pa=mean(drive),
                mean_release_mv=mean(voltage), median_release_mv=threshold - quantiles[2] if weighted_count else None,
                threshold_gap_quantile_levels=list(QUANTILES), threshold_gap_quantiles_mv=quantiles,
                near_threshold_fraction=fraction(np.abs(gap) <= 1.), at_or_above_threshold_fraction=fraction(gap <= 0.),
                next_window_sources=int(risk.sum()), weighted_next_window_sources=weighted_risk,
                next_1_2_spikes=int(next_hit.sum()), weighted_next_1_2_spikes=weighted_hits,
                next_1_2_fraction=weighted_hits / weighted_risk if weighted_risk > 0. else None)


def release_profile(result, p, area, trial_weights, *, trial_access=None,
                    source_history_ms=(2., 5.), window_ms=(0., 500.)):
    """Summarize rotating-access source spikes with a qualifying prior gap.

    A spike at step s with a hold of h releases at sample s+h, the end
    of the last held integration step. Previous spikes may precede the
    scoring window. The following 1–2 ms interval rate uses only sources
    with a complete 2 ms opportunity within the scoring window.
    """
    if trial_access is None:
        trial_access = result['allocation'].trial_access
    trial_access = np.asarray(trial_access, dtype=bool)
    weight = np.asarray(trial_weights, dtype=float)
    area = np.asarray(area)
    if (trial_access.ndim != 2 or weight.shape != (len(trial_access),)
            or not np.isfinite(weight).all() or np.any(weight < 0.) or weight.sum() <= 0.):
        raise ValueError('Expected an access matrix and finite nonnegative trial weights with positive sum')
    if area.ndim != 1 or area.size > trial_access.shape[1]:
        raise ValueError('Expected area codes indexed by recorded unit')
    dt = p.dt_s
    lower, upper = np.rint(np.asarray(source_history_ms) * .001 / dt).astype(np.int64)
    begin, end = np.rint((np.asarray(window_ms) * .001 - p.start_s) / dt).astype(np.int64)
    one, two = np.rint(np.asarray((.001, .002)) / dt).astype(np.int64)
    simulation_end = round((p.end_s - p.start_s) / dt)
    if not 0 <= begin < end <= simulation_end or not 0 < lower < upper or not 0 < one < two:
        raise ValueError('Expected nonempty history, 1–2 ms and evaluation windows on the simulation clock')

    spike_columns = [np.asarray(result[key], dtype=np.int64) for key in RELEASE_FIELDS[:4]]
    step, trial, unit, hold = spike_columns
    if (np.any(step < 1) or np.any(step > simulation_end) or np.any(hold < 1)
            or np.any(trial < 0) or np.any(trial >= trial_access.shape[0])
            or np.any(unit < 0) or np.any(unit >= trial_access.shape[1])):
        raise ValueError('Spike steps, holds and indices must fall on the simulation grid')
    order = np.lexsort((step, unit, trial))
    step, trial, unit, hold = (vector[order] for vector in spike_columns)
    same_train = (trial[:-1] == trial[1:]) & (unit[:-1] == unit[1:])
    gap = np.diff(step)
    if np.any(gap[same_train] <= hold[:-1][same_train]):
        raise ValueError('A spike occurred at or before its own refractory-release sample')
    prior_qualifies = np.zeros(len(step), dtype=bool)
    prior_qualifies[1:] = same_train & (gap >= lower) & (gap < upper)
    succeeding_hit = np.zeros(len(step), dtype=bool)
    succeeding_hit[:-1] = same_train & (gap >= one) & (gap < two)
    source = prior_qualifies & (step >= begin) & (step < end) & trial_access[trial, unit]
    source_step, source_trial, source_unit, source_hold = (vector[source] for vector in (step, trial, unit, hold))
    if np.any(source_unit >= len(area)) or not np.isin(area[source_unit], (0, 1)).all():
        raise ValueError('An assigned release source is outside the two observed areas')
    source_region = area[source_unit]
    release_at = source_step + source_hold

    def key(record_step, record_trial, record_unit):
        n_trials, n_units = trial_access.shape
        return (record_step * n_trials + record_trial) * n_units + record_unit

    release_step, release_trial, release_unit = [np.asarray(result[name], dtype=np.int64) for name in RELEASE_FIELDS[4:7]]
    if (np.any(release_step < 1) or np.any(release_step > simulation_end)
            or np.any(release_trial < 0) or np.any(release_trial >= trial_access.shape[0])
            or np.any(release_unit < 0) or np.any(release_unit >= trial_access.shape[1])):
        raise ValueError('Release steps and indices must fall on the simulation grid')
    voltage, active, drive = (np.asarray(result[name], dtype=dtype)
                              for name, dtype in zip(RELEASE_FIELDS[7:], (float, bool, float), strict=True))
    release_key = key(release_step, release_trial, release_unit)
    source_key = key(release_at, source_trial, source_unit)
    ordering = np.argsort(release_key, kind='stable')
    sorted_key = release_key[ordering]
    if np.any(sorted_key[1:] == sorted_key[:-1]) or len(np.unique(source_key)) != len(source_key):
        raise ValueError('A release sample cannot be linked to more than one source spike')
    offsets = np.searchsorted(sorted_key, source_key)
    observed = offsets < len(sorted_key)
    observed[observed] = sorted_key[offsets[observed]] == source_key[observed]
    if not np.array_equal(observed, release_at <= simulation_end):
        raise ValueError('Eligible source spikes do not align with their expected release samples')
    rows = ordering[offsets[observed]]
    voltage, active, drive = voltage[rows], active[rows], drive[rows]
    if not np.isfinite(voltage).all() or not np.isfinite(drive).all():
        raise ValueError('Release voltage and input drive must be finite')
    observed_region = source_region[observed]
    observed_weight = weight[source_trial[observed]]
    risk = source_step[observed] + two <= end
    next_hit = succeeding_hit[source][observed] & risk

    def describe(mask):
        return summarize(voltage[mask], active[mask], drive[mask], risk[mask], next_hit[mask], observed_weight[mask],
                         p.threshold_mv, p.reset_mv)

    output = []
    for region in (0, 1):
        all_sources = source_region == region
        mask = observed_region == region
        output.append(dict(source_spikes=int(all_sources.sum()), weighted_source_spikes=float(weight[source_trial[all_sources]].sum()),
                           **describe(mask), by_input_gate={'active': describe(mask & active), 'inactive': describe(mask & ~active)}))
    return output
