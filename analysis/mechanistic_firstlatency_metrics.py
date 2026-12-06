"""First post-event spike CDFs and fixed inner selection rules."""

import numpy as np

from mechanistic_weakstate_experiment import add_guards as add_rate_fano_guards


THRESHOLDS_S = np.arange(1, 101) * .005
LEGACY_INDICES = np.array([5, 10, 15, 20, 30, 40, 60, 100]) - 1
MARGINS = {
    'mmd': .001,
    'cross_r_error': .02,
    'covariance_error': .05,
    'peak_time_error_ms': 2.5,
    'peak_amplitude_error': .04,
    'postpeak_error': .04,
    'first_legacy_mae': .0005,
    'first_no_spike_mae': .005,
}


def first_cdf(first, area, weights):
    """Cumulative probability over equally weighted units within each area."""
    first, area, weights = np.asarray(first), np.asarray(area), np.asarray(weights, float)
    if first.shape != (len(weights), len(area)) or set(area) != {0, 1}:
        raise ValueError('Expected trial by observed unit first-spike times in two areas')
    if np.any(np.isnan(first)) or not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('Invalid first-spike times or weights')
    weights = weights / weights.sum()
    output = []
    for label in (0, 1):
        values = first[:, area == label]
        row_probabilities = (values[:, :, None] <= THRESHOLDS_S + 1e-12).mean(axis=1)
        output.append(weights @ row_probabilities)
    return np.asarray(output)


def first_metrics(sim_cdf, real_cdf):
    """Compute absolute errors within draws before averaging graphs."""
    simulated, recorded = np.asarray(sim_cdf), np.asarray(real_cdf)
    if simulated.ndim != 3 or simulated.shape[1:] != (2, 100) or recorded.shape != (2, 100):
        raise ValueError('Expected simulation graph by area by threshold and real area by threshold')
    absolute = abs(simulated - recorded)
    errors = {
        'first_early_mae': absolute[:, :, :30].mean(axis=(1, 2)),
        'first_legacy_mae': absolute[:, :, LEGACY_INDICES].mean(axis=(1, 2)),
        'first_full_mae': absolute.mean(axis=(1, 2)),
        'first_no_spike_mae': absolute[:, :, -1].mean(axis=1),
    }
    with np.errstate(divide='ignore', invalid='ignore'):
        def conditional(values):
            base = values[..., 4:5]
            return (values[..., 5:30] - base) / (1 - base)

        errors['first_cond25_mae'] = abs(conditional(simulated) - conditional(recorded)).mean(axis=(1, 2))
    result = {name: float(values.mean()) for name, values in errors.items()}
    result.update({f'graph_{name}': values for name, values in errors.items()})
    return result


def apply_baseline_spread(network, sd_pa):
    """Apply fixed, centered synthetic excitability ranks to the observed circuit."""
    if not np.isfinite(sd_pa) or sd_pa < 0:
        raise ValueError('Baseline spread must be finite and nonnegative')
    if sd_pa == 0:
        return network
    random = np.random.default_rng(int(network['graph_seed']) + 88100001)
    area = np.asarray(network['observed_area'])
    indices = np.asarray(network['readout_indices'])
    currents = np.asarray(network['baseline_current_pa']).copy()
    for region in (0, 1):
        take = indices[area == region]
        if len(take) < 2:
            raise ValueError('At least two observed units per region are required')
        ranks = np.arange(len(take), dtype=float) - (len(take) - 1) / 2
        offsets = sd_pa * random.permutation(ranks / ranks.std())
        currents[take] += offsets
    return dict(network, baseline_current_pa=currents)


def choose(rows, target_rates):
    """Filter bounded collateral changes, then minimize early CDF error."""
    if not rows:
        raise ValueError('The first candidate must be the no-change control')
    guarded = add_rate_fano_guards([dict(row) for row in rows], target_rates)
    reference = guarded[0]
    for row in guarded:
        passes = {}
        for field, margin in MARGINS.items():
            value, base = row[field], reference[field]
            passes[field + '_within_margin'] = bool(
                value is not None and base is not None and np.isfinite([value, base]).all()
                and value <= base + margin + 1e-10
            )
        row.update(passes)
        primary = row['first_early_mae']
        row['eligible'] = bool(
            row['relative_rate_guard_pass'] and row['fano_valid'] and row['fano_guard_pass']
            and row['dependency_valid'] and row['shape_valid'] and all(passes.values())
            and primary is not None and np.isfinite(primary)
        )
    eligible = [index for index, row in enumerate(guarded) if row['eligible']]
    if not eligible:
        return guarded, 0, True
    return guarded, min(eligible, key=lambda index: guarded[index]['first_early_mae']), False
