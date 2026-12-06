"""Audit native post-doublet continuation and simultaneous local recruitment."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from mechanistic_structure_timing_sensitivity import TICK_HZ, native_trial_spikes
from paired_area_followup import PAIRS, ROOT, load


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_doublet_loop' / 'native_structure.json'
INTERVAL_BIN_MS = (1, 2, 5, 10, 20)
SUBWINDOW_EDGES_MS = (10, 12.5, 15, 17.5, 20)
SURROUNDING_WINDOWS_MS = ((0, 10), (-10, 0), (1, 10), (2, 8))
STRATUM_WIDTH_MS = 125
END_MS = 500
SEED = 20261201


def ticks(ms):
    return round(ms * TICK_HZ / 1000)


def load_recording(name):
    recording = load(name)
    native = native_trial_spikes(recording)
    _, condition = np.unique(recording['cond'], axis=0, return_inverse=True)
    group = []
    for trial in recording['trials']:
        markers = trial.EID[(trial.EID >= 2200) & (trial.EID < 2500)]
        group.append(int(markers.item()) - 2201)
    group = np.asarray(group)
    rows = np.flatnonzero((group >= 0) & (group < 8))
    design = [(g, c) for g, c in zip(group[rows], condition[rows], strict=True)]
    cells = defaultdict(list)
    for row, key in zip(rows, design, strict=True):
        cells[key].append(row)
    if len(cells) != 8 * 96:
        raise ValueError(f'Incomplete group and visual condition design in {name}')
    weights = np.zeros(len(native))
    for cell in cells.values():
        weights[cell] = 1.0 / len(cell)
    condition_rows = [rows[condition[rows] == c] for c in range(96)]
    return recording, native, rows, condition, condition_rows, weights, cells


def spike_history(native, rows):
    qualifying = []
    for row in rows:
        for unit, stamps in enumerate(native[row]):
            gaps = np.diff(stamps)
            selected = (stamps[1:] >= 0) & (stamps[1:] <= ticks(END_MS - 20))
            selected &= (gaps >= ticks(1)) & (gaps < ticks(2))
            # A missing next spike contributes to survival through 20 ms.
            next_gap = np.r_[gaps, ticks(20)][1:]
            qualifying.extend((row, unit, anchor, gap) for anchor, gap
                              in zip(stamps[1:][selected], next_gap[selected], strict=True))
    if not qualifying:
        raise ValueError('No qualifying doublets in recording')
    return np.asarray(qualifying).T


def history_controls(native, rows, weights, n_units):
    edges = np.array([ticks(ms) for ms in INTERVAL_BIN_MS])
    bands = len(edges) + 1
    table = np.zeros((n_units, 4, bands, bands))
    for row in rows:
        for unit, stamps in enumerate(native[row]):
            gaps = np.diff(stamps)
            eligible = (stamps[1:] >= 0) & (stamps[1:] <= ticks(END_MS - 20))
            phase = stamps[1:][eligible] // ticks(STRATUM_WIDTH_MS)
            before = np.searchsorted(edges, gaps[eligible], side='right')
            after = np.searchsorted(edges, np.r_[gaps, ticks(20)][1:][eligible], side='right')
            np.add.at(table[unit], (phase, before, after), weights[row])
    doublet = table[:, :, 1, 4:]
    doublet_at_risk = doublet.sum(axis=-1)
    result = {}
    for label, bins in [('2_to_5_ms', [2]), ('at_least_20_ms', [5]), ('all_non_doublet_intervals', [0, 2, 3, 4, 5])]:
        counts = table[:, :, bins, 4:].sum(axis=2)
        at_risk = counts.sum(axis=-1)
        overlap = at_risk > 0
        comparison = np.divide(counts[..., 0], at_risk, where=overlap, out=np.zeros_like(at_risk))
        mass = doublet_at_risk[overlap].sum()
        result[label] = dict(control_probability=float((comparison * doublet_at_risk).sum() / mass),
                             doublet_probability=float(doublet[..., 0][overlap].sum() / mass),
                             doublet_weight_sum_with_control=float(mass))
    return result


def recruitment_features(native, labels, anchor, conditions, condition_rows):
    row, unit, stamp, _ = anchor
    tetrodes = np.asarray([label.split('_')[0] for label in labels])
    _, tetrode = np.unique(tetrodes, return_inverse=True)
    unit_positions = np.arange(len(labels))
    masks = (
        tuple(tetrode != electrode for electrode in np.unique(tetrode)),
        tuple(unit_positions != position for position in unit_positions),
    )
    window_edges = stamp[:, None] + [ticks(ms) for window in SURROUNDING_WINDOWS_MS for ms in window]
    max_repeats = max(map(len, condition_rows))
    features = []
    for excluded, key in zip(masks, (tetrode[unit], unit), strict=True):
        # Keep all included cells together in every shuffled donor trial.
        population = [[np.sort(np.concatenate([spikes for spikes, take in zip(trial, mask, strict=True) if take]))
                       for mask in excluded] for trial in native]
        counts = np.zeros((len(row), max_repeats, len(SURROUNDING_WINDOWS_MS)), dtype=np.int32)
        for i, (source_row, population_index) in enumerate(zip(row, key, strict=True)):
            for j, donor in enumerate(condition_rows[conditions[source_row]]):
                positions = np.searchsorted(population[donor][population_index], window_edges[i]).reshape(-1, 2)
                counts[i, j] = positions[:, 1] - positions[:, 0]
        features.append(counts)
    counts = np.concatenate(features, axis=2)
    return np.concatenate((counts > 0, counts), axis=2)


def recruitment(native, labels, anchor, conditions, condition_rows, weights, permutations):
    rows, units, stamp, nxt = anchor
    late = nxt < ticks(20)
    weights = weights[rows]
    features = recruitment_features(native, labels, anchor, conditions, condition_rows)
    positions = np.zeros(len(native), dtype=int)
    for pool in condition_rows:
        positions[pool] = np.arange(len(pool))
    index = np.arange(len(rows))
    observed_features = features[index, positions[rows]]

    n_strata = 4 * len(labels)
    strata = 4 * units + stamp // ticks(STRATUM_WIDTH_MS)
    mass = np.bincount(strata, weights=weights, minlength=n_strata)
    late_mass = np.bincount(strata, weights=weights * late, minlength=n_strata)
    baseline = np.divide(late_mass, mass, where=mass > 0, out=np.zeros_like(mass))
    # Residual weighting compares outcomes within recorded unit and onset phase.
    contrasts = weights * np.stack([late - np.average(late, weights=weights), late - baseline[strata]])
    contrasts /= contrasts[:, late].sum(axis=1, keepdims=True)
    obs = contrasts @ observed_features
    means = [np.average(observed_features[flag], weights=weights[flag], axis=0)
             for flag in (~late, late)]
    rng = np.random.default_rng(SEED)
    null = np.empty((permutations, *obs.shape))
    assignment = np.empty(len(native), dtype=int)
    for i in range(permutations):
        for pool in condition_rows:
            assignment[pool] = rng.permutation(len(pool))
        null[i] = contrasts @ features[index, assignment[rows]]
    null_mean = null.mean(axis=0)
    # Treat contrasts separated only by floating-point rounding as ties.
    at_least_observed = np.abs(null - null_mean) >= np.abs(obs - null_mean) - 1e-12
    p_values = (1 + at_least_observed.sum(axis=0)) / (permutations + 1)

    measurements = []
    for j, (measure, population, window) in enumerate(
        (measure, population, window) for measure in ('any_spike', 'spike_count')
        for population in ('different_tetrodes', 'all_other_same_area_units') for window in SURROUNDING_WINDOWS_MS
    ):
        measurements.append(dict(measure=measure, population=population, window_ms=window,
                                 mean_no_late=float(means[0][j]), mean_late=float(means[1][j]),
                                 raw_contrast=float(obs[0, j]), adjusted_contrast=float(obs[1, j]),
                                 shuffled_adjusted_contrast=float(null_mean[1, j]),
                                 adjusted_permutation_p=float(p_values[1, j])))
    population_names = ('different_tetrodes', 'all_other_same_area_units')
    no_other_spike = []
    for window in ((0, 10), (2, 8)):
        window_column = SURROUNDING_WINDOWS_MS.index(window)
        no_other_spike.append({
            name: float(weights[late & (observed_features[:, offset + window_column] == 0)].sum())
            for offset, name in zip((0, len(SURROUNDING_WINDOWS_MS)), population_names, strict=True)
        })
    return dict(measurements=measurements, late_weight_sum_without_other_spikes=no_other_spike[0],
                late_weight_sum_without_other_spikes_2_to_8_ms=no_other_spike[1])


def audit(name, permutations):
    recording, native, rows, conditions, condition_rows, weights, cells = load_recording(name)
    labels = recording['labels']
    anchor = spike_history(native, rows)
    trial, unit, _, nxt = anchor
    event_weights = weights[trial]
    at_risk = nxt >= ticks(10)
    late = at_risk & (nxt < ticks(20))
    n_pairs = float(event_weights.sum())
    n_at_risk = float(event_weights[at_risk].sum())
    n_late = float(event_weights[late].sum())
    late_bands = np.searchsorted([ticks(ms) for ms in SUBWINDOW_EDGES_MS[1:-1]], nxt[late], side='right')
    return dict(
        recording=name, recording_sha256=recording['sha256'], trial_rows=len(rows), condition_group_cells=len(cells),
        units=len(labels), units_with_doublets=len(np.unique(unit)), units_with_late_return=len(np.unique(unit[late])),
        row_weights_sum=float(weights.sum()), doublet_weight_sum=n_pairs,
        at_risk_10ms_weight_sum=n_at_risk, late_weight_sum=n_late,
        late_probability=n_late / n_pairs, late_probability_given_quiet_10ms=n_late / n_at_risk,
        late_window_weight_sums=np.bincount(late_bands, weights=event_weights[late], minlength=4).tolist(),
        late_weight_sums_by_unit=dict(zip(labels, np.bincount(unit[late], weights=event_weights[late],
                                                             minlength=len(labels)).tolist(), strict=True)),
        previous_interval_controls=history_controls(native, rows, weights, len(labels)),
        local_recruitment=recruitment(native, labels, anchor[:, at_risk], conditions, condition_rows,
                                      weights, permutations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--permutations', type=int, default=1999)
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error('--permutations must be positive')
    result = dict(
        recording_pairs=PAIRS, alignment='visual onset event 118', native_sampling_hz=TICK_HZ,
        doublet_gap_ms=[1, 2], second_spike_onset_window_ms=[0, END_MS - 20],
        risk_window_end_inclusion='Second spike at +480 ms is allowed; follow-up intervals are half-open.',
        late_followup_window_ms=[10, 20], late_followup_subwindow_edges_ms=SUBWINDOW_EDGES_MS,
        weighting='Each of the 8 repeats by 96 stimulus-condition cells contributes one total trial weight, divided equally across duplicate rows.',
        shuffle='For each recording, permute the donor population trial within exact slant, tilt and fixation-distance condition. Hold the source event, time, unit, outcome and weight fixed. Keep all donor cells together.',
        recruitment_contrast='Late versus no-late after surviving the first 10 ms. Adjust for source unit and 125 ms stimulus-phase bin. Two-sided p values use deviation around the mean of the donor-permutation null and are exploratory, without multiplicity correction.',
        limitations='Only simultaneous recorded cells are visible. Shared trial-level fluctuations, drift and unobserved relays remain possible. Recording pairs are not assumed to be separate animals. Multiple events can occur within a trial.',
        permutations=args.permutations, seed=SEED,
        recordings=[audit(name, args.permutations) for pair in PAIRS for name in pair])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
