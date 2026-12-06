"""Audit the fast-pair continuation target on native and archived model ticks."""

from collections import defaultdict
import json

import numpy as np

from mechanistic_doublet_memory_stability import simulated_trains
from mechanistic_recovery_latency_native import OUT as PREVIOUS, PAIRS, TICK_HZ, load_recording, verify_archive, write


OUT = PREVIOUS.with_name('mechanistic_doublet_rescue')
FOLLOWING = (*np.arange(.5, 7.5, .5).tolist(), 8., 9., 10., 12.5, 15., 17.5, 20.)
PRECEDING = ('less_than_5', '5_to_10', '10_to_20', '20_to_50', 'at_least_50')


def next_after_doublet(stamps, hz):
    """Return indices of 1–2 ms pair ends and their next observed interval."""
    one, two, twenty, end = (round(s * hz) for s in (.001, .002, .020, .500))
    gaps = np.diff(stamps)
    anchors = np.flatnonzero((gaps >= one) & (gaps < two) & (stamps[1:] >= 0) & (stamps[1:] + twenty <= end)) + 1
    return anchors, np.r_[gaps, twenty][anchors]


def audit(trials, weights, hz, area, deliveries=None, onset=0):
    edges = np.rint(np.array(FOLLOWING) * hz / 1_000).astype(int)
    preceding_edges = np.rint(np.array([5., 10., 20., 50.]) * hz / 1_000).astype(int)
    counts = defaultdict(lambda: np.zeros((max(area) + 1, len(edges) + 1)))
    for trial, (row, weight) in enumerate(zip(trials, weights, strict=True)):
        for unit, (stamps, region) in enumerate(zip(row, area, strict=True)):
            anchors, following = next_after_doublet(stamps, hz)
            bands = np.searchsorted(edges, following, side='right')
            for k, band in zip(anchors, bands, strict=True):
                phase = stamps[k] // round(.125 * hz)
                before = PRECEDING[np.searchsorted(preceding_edges, stamps[k - 1] - stamps[k - 2], side='right')] if k >= 2 else 'unknown'
                recent = k >= 2 and stamps[k] - stamps[k - 2] < round(.020 * hz)
                labels = ['all', f'phase_{phase}', f'gap_before_pair_{before}', f'third_spike_within_20ms_{recent}']
                if deliveries is not None:
                    delivered = (int(stamps[k] + onset), trial, unit) in deliveries
                    labels.append(f'history_pulse_delivered_{delivered}')
                for label in labels:
                    counts[label][region, band] += weight
    return counts


def verify(counts, reference):
    prior_edges = (1, 2, 5, 10, 20)
    offsets = np.searchsorted(FOLLOWING, prior_edges, side='right')
    bins = np.stack([segment.sum(axis=-1) for segment in np.split(counts, offsets, axis=-1)], axis=-1)
    np.testing.assert_array_equal(bins, reference)


def main():
    report = json.loads((PREVIOUS / 'summary.json').read_text())
    native = {}
    for pair in PAIRS:
        for session in pair:
            data, spikes, rows, _, _, weights, _ = load_recording(session)
            area = np.zeros(len(data['labels']), dtype=int)
            counts = audit([spikes[i] for i in rows], weights[rows], TICK_HZ, area)
            native[session] = {label: row[0] for label, row in counts.items()}
    real = np.stack([native[name]['all'] for name in report['pair'].split('/')])
    verify(real, np.asarray(report['real_history_counts'])[:, 1])

    combined = {}
    for fold in report['records']:
        for graph in fold['graphs']:
            path = PREVIOUS / graph['raw_path']
            verify_archive(path, graph['raw_sha256'])
            with np.load(path, allow_pickle=False) as raw:
                number, dt = int(raw['graph']), float(raw['dt_s'])
                hz = round(1 / dt)
                onset = round(-float(raw['start_s']) * hz)
                pulse = raw[f'history_early_graph{number}_memory_deliveries']
                deliveries = {(int(due) - round(.009 * hz), int(trial), int(unit)) for due, trial, unit, gap, _ in pulse
                              if round(.001 * hz) <= gap < round(.002 * hz)}
                spikes = simulated_trains(raw, 'history_early', number)
                strata = audit(spikes, raw['weights'], hz, raw['area'], deliveries, onset)
                outer = next(row for row in fold['outer'] if row['graph'] == number and row['arm'] == 'history_early')
                verify(strata['all'], np.asarray(outer['history_counts'])[:, 1])
                for label, matrix in strata.items():
                    combined[label] = combined.get(label, 0.) + matrix
    verify(combined['all'], np.asarray(report['overall']['history_early']['history_counts'])[:, 1])

    write(OUT / 'native_fates.json', dict(
        following_edges_ms=FOLLOWING, reference_model='history_early', area_order=['CIP', 'V3A'],
        scope='Counts are condition-weighted and require a same-unit 1–2 ms pair with its second spike in '
              '[0,480] ms. Last bin includes no next spike before 20 ms. Real timestamps use the native '
              '30 kHz grid. Earlier history can be unobserved before the archive. Model pulse classification '
              'uses actual delivered events. It is descriptive because arrival depends on prior spikes.',
        native=native, simulated=combined))


if __name__ == '__main__':
    main()
