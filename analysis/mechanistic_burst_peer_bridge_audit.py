"""Compare observed and same-condition peer activity before short continuations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_burst_initiation_stability import ARMS, FITS, OUT, unpack_trains
from mechanistic_doublet_native_structure import PAIRS, TICK_HZ, load_recording
from mechanistic_postreturn_transfer_audit import ratio
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite


WINDOWS = ((-5., 0.), (.5, 2.), (.5, 'next_spike'))
PEER_TYPES = ('all_peers', 'different_tetrodes', 'same_tetrode')
PHASE_MS = (50., 150., 300.)
N_CONDITIONS = 96


def peer_lists(trials, labels):
    tetrode = np.array([label.partition('_')[0] for label in labels])
    groups = [np.flatnonzero((np.arange(len(labels)) != i) & mask)
              for i, key in enumerate(tetrode) for mask in (np.ones(len(labels), dtype=bool), tetrode != key, tetrode == key)]
    empty = np.array([], dtype=int)
    pools = [[np.sort(np.concatenate([row[j] for j in group])) if len(group) else empty for group in groups] for row in trials]
    return pools, np.asarray([len(group) for group in groups]).reshape(-1, len(PEER_TYPES))


def window_counts(spikes, lower, upper):
    return np.searchsorted(spikes, upper) - np.searchsorted(spikes, lower)


def recount(trials, conditions, weights, labels, hz):
    """Index by condition, lead unit, phase, outcome, peers, window, statistic."""
    eight, two, five, half, end = (round(t * hz) for t in (.008, .002, .005, .0005, .500))
    stats = np.zeros((N_CONDITIONS, len(labels), len(PHASE_MS) + 1, 2, len(PEER_TYPES), len(WINDOWS), 6))
    phase_edges = np.rint(np.asarray(PHASE_MS) * hz / 1000).astype(int)
    peer_spikes, peer_sizes = peer_lists(trials, labels)
    cohorts = [np.flatnonzero(conditions == label) for label in range(N_CONDITIONS)]
    for trial, (row, condition, weight) in enumerate(zip(trials, conditions, weights, strict=True)):
        donors = cohorts[condition][cohorts[condition] != trial]
        donor_weight = weights[donors] / weights[donors].sum()
        for unit, spikes in enumerate(row):
            gaps = np.diff(spikes)
            eligible = (spikes[1:] >= 0) & (spikes[1:] <= end - five) & (gaps >= eight)
            next_gaps = np.r_[gaps[1:], five][:len(gaps)]
            eligible &= next_gaps >= two
            if not eligible.any():
                continue
            lead = spikes[1:][eligible]
            next_gaps = next_gaps[eligible]
            short = next_gaps < five
            lower = lead[:, None] + np.array([-five, half, half])
            upper = lead[:, None] + np.column_stack((np.zeros_like(lead), np.full_like(lead, two), np.minimum(next_gaps, five)))
            duration = (upper - lower) / hz
            phases = np.searchsorted(phase_edges, lead, side='right')
            for kind, n_peer in enumerate(peer_sizes[unit]):
                if not n_peer:
                    continue
                pool = unit * len(PEER_TYPES) + kind
                observed = window_counts(peer_spikes[trial][pool], lower, upper)
                shifted = np.asarray([window_counts(peer_spikes[donor][pool], lower, upper) for donor in donors])
                expected = np.tensordot(donor_weight, shifted, axes=1)
                expected_any = np.tensordot(donor_weight, shifted > 0, axes=1)
                values = np.stack((np.ones_like(observed), observed, expected, observed > 0,
                                   expected_any, duration * n_peer), axis=-1) * weight
                values[~short, -1] = 0
                np.add.at(stats[condition, unit, :, :, kind, :, :], (phases, short.astype(int)), values)
    return stats


def verify_outcomes(table, target):
    """The short outcome branch must equal the original entry hit count."""
    expected = np.asarray(target['opportunities_hits'])[:, 0, 1]
    np.testing.assert_allclose([part[:, :, :, 1, 0, 0, 0].sum() for part in table], expected, rtol=0, atol=1e-9)


def collect_pair(pair, records, only_native):
    sessions = [load_recording(name) for name in pair.split('/')]
    labels = [data['labels'] for data, *_ in sessions]
    index = len(labels[0])
    result = {'recorded': []}
    for row in sorted(records, key=lambda item: item['fold']):
        archived = FITS / f'{pair.replace("/", "_")}_fold{row["fold"]}_fit.npz'
        with np.load(archived, allow_pickle=False) as fit:
            ids, weights, conditions = (fit[key] for key in ('test_rows', 'real_weights', 'real_conditions'))
            same_reg = [[session[1][i] for i in ids] for session in sessions]
            native = [recount(trials, conditions, weights, channel, TICK_HZ)
                      for trials, channel in zip(same_reg, labels, strict=True)]
            verify_outcomes(native, row['recorded'])
            result['recorded'].append(native)
        if only_native:
            continue
        for graph in row['graphs']:
            path = Path(graph['raw_path'])
            verify_archive(path, graph['raw_sha256'])
            with np.load(path, allow_pickle=False) as raw:
                np.testing.assert_equal(raw['pair'].item(), pair)
                np.testing.assert_array_equal([raw['fold'].item(), raw['graph'].item()], [row['fold'], graph['graph']])
                weights, conditions = raw['weights'], raw['conditions']
                hz = round(1. / raw['dt_s'].item())
                for arm in ARMS:
                    spikes = unpack_trains(raw, arm)
                    tables = [recount([trials[part] for trials in spikes], conditions, weights, channel, hz)
                              for part, channel in zip((slice(0, index), slice(index, None)), labels, strict=True)]
                    target = next(item for item in row['arms'] if (item['arm'], item['graph']) == (arm, graph['graph']))
                    verify_outcomes(tables, target)
                    result.setdefault(arm, []).append(tables)
    return {arm: [sum(areas) for areas in zip(*tables, strict=True)] for arm, tables in result.items()}


def measure(table):
    """Compare short and quiet outcomes within condition, lead unit and phase."""
    aggregate = table.sum(axis=(0, 1, 2))
    exposure, observed, shifted, any_obs, any_shifted, seconds = np.moveaxis(aggregate, -1, 0)
    rate = ratio(observed, seconds)
    background = ratio(shifted, seconds)
    fixed = table[..., :2, :]
    rec = fixed[..., 1] - fixed[..., 2]
    nsec = fixed[..., 5]
    r = np.divide(rec, nsec, out=np.zeros_like(rec), where=nsec > 0)
    common = np.minimum(nsec[..., 0, :, :], nsec[..., 1, :, :])
    contrast = (r[..., 1, :, :] - r[..., 0, :, :]) * common
    pooled_contrast = ratio(contrast.sum(axis=(0, 1, 2)), common.sum(axis=(0, 1, 2)))
    return dict(exposure=exposure, observed_hz_per_peer=rate, trial_shift_hz_per_peer=background,
                observed_in_excess_of_trial_shift=rate - background,
                observed_any=ratio(any_obs, exposure), trial_shift_any=ratio(any_shifted, exposure),
                adjusted_short_minus_quiet_excess_hz=pooled_contrast)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path, default=OUT.with_name('mechanistic_burst_relay') / 'peer_bridge_intrinsic_controls.json')
    parser.add_argument('--native-only', action='store_true')
    args = parser.parse_args()
    summary_bytes = args.summary.read_bytes()
    source = json.loads(summary_bytes)
    result = {}
    for labels in PAIRS:
        pair = '/'.join(labels)
        by_case = [record for record in source['records'] if record['pair'] == pair]
        arms = collect_pair(pair, by_case, args.native_only)
        result[pair] = {label: {arm: measure(areas[index]) for arm, areas in arms.items()}
                        for index, label in enumerate(labels)}
        print(f'Recounted peer bridges for {pair}', flush=True)
    report = dict(summary_sha256=hashlib.sha256(summary_bytes).hexdigest(), branches=['next_gap_at_least_5_ms', 'next_gap_2_to_5_ms'],
                  peer_groups=PEER_TYPES, windows_ms=WINDOWS, results=result,
                  restricted_source_prior_gap_ms=8, source_duration_ms=[0, 495], overlap_strata='visual condition, unit, lead epoch',
                  scope='Lead spikes have a known prior gap of at least eight milliseconds. Peer activity is counted in '
                        'the same area. The shift uses another trial of the same condition and fold. Fixed post-lead windows '
                        'close before the outcome. Actual bridges begin 0.5 ms after the lead and stop at the continuation. '
                        'Peer spike associations are compatible with shared fluctuations and hidden inputs.')
    write(args.output, json_nonfinite(report))
    print(args.output)


if __name__ == '__main__':
    main()
