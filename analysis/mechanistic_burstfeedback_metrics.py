"""Short-window event counts and the predeclared burst-feedback selection."""

import numpy as np

from mechanistic_firstlatency_diagnosis import START_MS, WINDOW_MS, recorded_counts
from mechanistic_firstlatency_metrics import choose as first_latency_choose


def real_window_counts(names, design):
    """Raw MAT counts in trial × observed unit × half-open window order."""
    return np.concatenate(recorded_counts(names, design), axis=1)


def generated_window_counts(result, p, n_trials, n_observed):
    """Use exact integer integration steps for short-window membership."""
    counts = np.zeros((n_trials, n_observed, len(START_MS)), dtype=np.int32)
    step, trial, unit = (result[f'spike_{field}'] for field in ('step', 'trial', 'unit'))
    for index, start_ms in enumerate(START_MS):
        start, end = (round((ms / 1000 - p.start_s) / p.dt_s)
                      for ms in (start_ms, start_ms + WINDOW_MS))
        take = (unit < n_observed) & (step >= start) & (step < end)
        np.add.at(counts[..., index], (trial[take], unit[take]), 1)
    return counts


def cluster_profile(counts, area, weights):
    """Each region's window probabilities and mean count, averaging units equally."""
    counts, area, weights = np.asarray(counts), np.asarray(area), np.asarray(weights, float)
    if counts.shape != (len(weights), len(area), len(START_MS)) or set(area) != {0, 1}:
        raise ValueError('Expected trial by observed unit by five-window counts in two areas')
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('Invalid trial weights')
    weights = weights / weights.sum()
    output = []
    for label in (0, 1):
        region = counts[:, area == label]
        output.append(np.stack([weights @ value.mean(axis=1)
                                for value in (region >= 1, region >= 2, region)], axis=-1))
    return np.asarray(output)


def cluster_metrics(sim_profiles, real_profile):
    """Average within-draw absolute error of the two-or-more-spike probability."""
    simulated, real = np.asarray(sim_profiles), np.asarray(real_profile)
    if simulated.ndim != 4 or simulated.shape[1:] != (2, 5, 3) or real.shape != (2, 5, 3):
        raise ValueError('Expected draw × area × window × statistic and real area × window × statistic')
    error = abs(simulated[..., 1] - real[..., 1])
    pre = error[:, :, :4].mean(axis=(1, 2))
    post = error[:, :, 4].mean(axis=1)
    return dict(cluster_mae=float(pre.mean()), cluster_post25_mae=float(post.mean()),
                graph_cluster_mae=pre, graph_cluster_post25_mae=post)


def choose(rows, target_rates):
    """Require short-window nonworsening and select the best early first-spike CDF."""
    guarded, _, _ = first_latency_choose(rows, target_rates)
    baseline = guarded[0]['cluster_mae']
    for row in guarded:
        error = row['cluster_mae']
        row['cluster_guard_pass'] = bool(error is not None and baseline is not None
                                          and np.isfinite([error, baseline]).all()
                                          and error <= baseline + 1e-10)
        row['eligible'] = bool(row['eligible'] and row['cluster_guard_pass'])
    eligible = [index for index, row in enumerate(guarded) if row['eligible']]
    if not eligible:
        return guarded, 0, True
    index = min(eligible, key=lambda index: guarded[index]['first_early_mae'])
    return guarded, index, False
