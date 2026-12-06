"""Recount late continuation by same-unit spike history on the native clock."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_doublet_native_structure import END_MS, PAIRS, ROOT, STRATUM_WIDTH_MS, TICK_HZ, load_recording, ticks


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_doublet_memory' / 'native_history.json'
GAP_EDGES = (1, 2, 5, 10, 20)
OLDER_EDGES = (20, 50)
GAPS = ('below_1', '1_to_2', '2_to_5', '5_to_10', '10_to_20', 'at_least_20')
OLDER = ('below_20', '20_to_50', 'no_spike_within_50')


def history_tables(native, rows, weights, n_units):
    """Aggregate event weights by unit, onset phase, preceding interval, and outcome."""
    by_gap = np.zeros((n_units, 4, len(GAPS), 3))
    doublets_by_older = np.zeros((n_units, 4, len(OLDER), 3))
    gap_edges = np.array([ticks(ms) for ms in GAP_EDGES])
    older_edges = np.array([ticks(ms) for ms in OLDER_EDGES])
    for row in rows:
        for unit, times in enumerate(native[row]):
            eligible = np.flatnonzero((times >= 0) & (times <= ticks(END_MS - 20)))
            anchors = eligible[eligible > 0]
            phase = times[anchors] // ticks(STRATUM_WIDTH_MS)
            previous = np.searchsorted(gap_edges, times[anchors] - times[anchors - 1], side='right')
            following = np.r_[np.diff(times), ticks(20)][anchors]
            outcome = np.searchsorted(gap_edges[-2:], following, side='right')
            np.add.at(by_gap[unit], (phase, previous, outcome), weights[row])
            fast = previous == 1
            pair_ends = anchors[fast]
            older = np.full(len(pair_ends), ticks(50))
            known = pair_ends >= 2
            older[known] = times[pair_ends[known]] - times[pair_ends[known] - 2]
            history = np.searchsorted(older_edges, older, side='right')
            np.add.at(doublets_by_older[unit], (phase[fast], history, outcome[fast]), weights[row])
    return by_gap, doublets_by_older


def divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def unadjusted(table, labels):
    rows = {}
    for label, (early, late, quiet) in zip(labels, table.sum(axis=(0, 1)), strict=True):
        anchors = early + late + quiet
        at_risk = late + quiet
        rows[label] = dict(anchor_weight=float(anchors), at_risk_weight=float(at_risk), late_weight=float(late),
                           probability=divide(late, anchors), conditional_probability=divide(late, at_risk))
    return rows


def standardized(table, labels, reference):
    """Use reference history weights within overlapping unit-by-phase strata."""
    adjusted = {}
    for label in labels:
        if label == reference:
            continue
        row = {}
        for mode, outcomes in [('all', table), ('conditional', table[..., 1:])]:
            reference_counts = outcomes[:, :, labels.index(reference)]
            other_counts = outcomes[:, :, labels.index(label)]
            anchor_mass = reference_counts.sum(axis=-1)
            other_mass = other_counts.sum(axis=-1)
            overlap = (anchor_mass > 0) & (other_mass > 0)
            mass = anchor_mass[overlap].sum()
            late_index = 1 if mode == 'all' else 0
            other_late = other_counts[..., late_index][overlap]
            expected_late = (other_late / other_mass[overlap] * anchor_mass[overlap]).sum()
            ref = divide(reference_counts[..., late_index][overlap].sum(), mass)
            other = divide(expected_late, mass)
            row[mode] = dict(reference_probability=ref, comparison_probability=other,
                             comparison_minus_reference=None if ref is None else other - ref,
                             reference_weight_with_overlap=float(mass))
        adjusted[label] = row
    return adjusted


def audit(recording_name):
    recording, native, rows, _, _, weights, cells = load_recording(recording_name)
    gaps, older = history_tables(native, rows, weights, len(recording['labels']))
    np.testing.assert_array_equal(gaps[:, :, GAPS.index('1_to_2'), :], older.sum(axis=2))
    return dict(recording=recording_name, recording_sha256=recording['sha256'], n_units=len(recording['labels']),
                balanced_cells=len(cells), prior_gap=unadjusted(gaps, GAPS),
                prior_gap_standardized_to_doublet=standardized(gaps, GAPS, '1_to_2'),
                older_spike_among_doublets=unadjusted(older, OLDER),
                older_spike_standardized_to_no_spike_within_50=standardized(older, OLDER, 'no_spike_within_50'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    data = dict(recording_pairs=PAIRS, native_sampling_hz=TICK_HZ, onset_event=118, anchor_window_ms=[0, 480],
                anchor_window_end_inclusive=True, late_next_spike_ms=[10, 20],
                interval_convention='All history and outcome bins are left-closed, right-open.',
                older_spike='The spike before the first spike of the doublet. Its age is measured from the second spike.',
                weighting='Eight by 96 group-condition cells with unit total trial weight in each cell, split for duplicate trials.',
                standardization=f'Use reference event weights over same-unit and same-{STRATUM_WIDTH_MS} ms onset-phase strata '
                                'where both history groups have anchors in the relevant denominator.',
                limitations='Descriptive contrasts on reused recordings. Spikes within trials and units can be dependent. '
                            'An earlier spike can mark persistent input or a different firing regime.',
                recordings=[audit(name) for pair in PAIRS for name in pair])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + '\n')


if __name__ == '__main__':
    main()
