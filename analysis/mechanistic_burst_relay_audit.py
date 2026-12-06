"""Independently recount first relay returns in the saved simulation trajectories."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_burst_initiation_stability import OUT as INITIATION, unpack_trains
from mechanistic_doublet_native_structure import ROOT, load_recording
from mechanistic_postreturn_transfer_audit import ratio
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite


OUT = ROOT / 'results' / 'simulation_network' / 'mechanistic_burst_relay'
ARMS = ('forward_only', 'relay_packet')
N_CONDITIONS = 96
SEED = 20261204


def route_audit(traces, anchors, routes, hz, config):
    """Reconstruct the first partner emission in each eligible relay window."""
    forward = round(config['forward_s'][0] * hz)
    deadline = round(config['relay_deadline_s'] * hz)
    peer = dict(routes)
    rows = []
    for tick, trial, unit, _ in anchors:
        partner = peer[unit]
        spikes = traces[trial][partner]
        index = np.searchsorted(spikes, tick + forward, side='right')
        if index < len(spikes) and spikes[index] <= tick + deadline:
            rows.append((tick, trial, unit, partner, spikes[index]))
    return np.asarray(rows, dtype=int).reshape(-1, 5)


def first_returns(traces, ledger, raw, labels, hz, config):
    """Condition on the first feedback onset and source survival to that time."""
    onset_delay = round(config['return_delay_s'] * hz)
    two, five = (round(s * hz) for s in (.002, .005))
    weights, conditions, area = raw['weights'], raw['conditions'], raw['area']
    first = np.full(len(weights), np.iinfo(np.int32).max, dtype=int)
    np.minimum.at(first, ledger[:, 1], ledger[:, 4] + onset_delay)
    relative_onset = round(-raw['start_s'].item() * hz)
    fields = ('spike_step', 'spike_trial', 'spike_unit')
    events = [tuple(raw[f'{arm}_{field}'] for field in fields) for arm in ARMS]
    for a, b in zip(*(tuple(value[event[0] - relative_onset <= first[event[1]]] for value in event) for event in events), strict=True):
        np.testing.assert_array_equal(a, b)
    selected = ledger[ledger[:, 4] + onset_delay == first[ledger[:, 1]]]
    counts = np.zeros((N_CONDITIONS, len(ARMS), 2, 2, 2))
    for source, trial, unit, peer, _ in selected:
        follow = []
        for arm in ARMS:
            spikes = traces[arm][trial][unit]
            index = np.searchsorted(spikes, source, side='right')
            follow.append(spikes[index] if index < len(spikes) else np.inf)
        if follow[0] <= first[trial]:
            continue
        category = int(labels[unit].partition('_')[0] != labels[peer].partition('_')[0])
        for i, tick in enumerate(follow):
            counts[conditions[trial], i, area[unit], category] += weights[trial] * np.array([1, two <= tick - source < five])
    return counts


def verify_graph(raw, graph, prior, labels, config):
    hz = round(1. / raw['dt_s'].item())
    onset = round(-raw['start_s'].item() * hz)
    layout = raw['weights'], raw['conditions'], raw['groups'], raw['area'], raw['seed']
    for key, expected in zip(('weights', 'conditions', 'groups', 'area', 'seed'), layout, strict=True):
        np.testing.assert_array_equal(prior[key], expected)
    routes = raw['relay_routes']
    area = raw['area']
    np.testing.assert_array_equal(np.sort(routes[:, 0]), np.flatnonzero(~raw['inhibitory']))
    np.testing.assert_array_equal(np.sort(routes[:, 1]), np.flatnonzero(~raw['inhibitory']))
    if np.any((routes[:, 0] == routes[:, 1]) | (area[routes[:, 0]] != area[routes[:, 1]])):
        raise ValueError('Unexpected self-route or cross-area route')
    traces = {arm: unpack_trains(raw, arm) for arm in ARMS}
    weights = raw['weights']
    counts = {}
    for arm in ARMS:
        anchors = raw[f'{arm}_anchors'].copy()
        anchors[:, 0] -= onset
        ledger = route_audit(traces[arm], anchors, routes, hz, config)
        archived = raw[f'{arm}_relay_spikes'].copy()
        archived[:, [0, 4]] -= onset
        np.testing.assert_array_equal(sorted(map(tuple, ledger)), sorted(map(tuple, archived)))
        route_counts = [np.bincount(area[items[:, 2]], weights=weights[items[:, 1]], minlength=2)
                        for items in (anchors, ledger)]
        if graph:
            np.testing.assert_array_equal(route_counts, graph['route_counts'][arm])
        counts[arm] = first_returns(traces, ledger, raw, labels, hz, config)
    np.testing.assert_array_equal(counts[ARMS[0]], counts[ARMS[1]])
    result = counts[ARMS[0]]
    if graph:
        np.testing.assert_array_equal(result.sum(axis=(0, 3)), graph['matched_return'])
    return result


def aggregate(tables, blocks):
    totals = sum(tables)
    cohorts = {'all': totals.sum(axis=3), 'different_tetrodes': totals[..., 1, :],
               'same_tetrode': totals[..., 0, :]}
    result = {}
    for group, census in cohorts.items():
        weighted = np.einsum('dc,casn->dasn', blocks, census)
        exposure, hits = np.moveaxis(weighted, -1, 0)
        rates = ratio(hits, exposure)
        delta = rates[:, 1] - rates[:, 0]
        limits = np.full((2, 2), np.nan)
        for area in range(2):
            valid = delta[1:, area][np.isfinite(delta[1:, area])]
            if len(valid):
                limits[:, area] = np.percentile(valid, (2.5, 97.5))
        result[group] = dict(exposure=exposure[0], hits=hits[0], rates=rates[0], delta=delta[0],
                             percentile95=limits, valid_draws=np.isfinite(delta[1:]).sum(axis=0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path, default=OUT / 'first_return_audit.json')
    parser.add_argument('--draws', type=int, default=10000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error('--draws must be positive')
    summary_bytes = args.summary.read_bytes()
    source = json.loads(summary_bytes)
    baseline = INITIATION / 'summary.json'
    verify_archive(baseline, source['config']['previous_sha256'])
    random = np.random.default_rng(SEED)
    choices = random.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=args.draws)
    blocks = np.vstack((np.ones(N_CONDITIONS, dtype=int), choices))
    result = {}
    for pair, expected in sorted(source['pairs'].items()):
        labels = [label for name in pair.split('/') for label in load_recording(name)[0]['labels']]
        matches = []
        records = sorted((row for row in source['records'] if row['pair'] == pair), key=lambda row: row['fold'])
        np.testing.assert_array_equal([row['fold'] for row in records], np.arange(4))
        for row in records:
            np.testing.assert_array_equal(sorted(item['graph'] for item in row['graphs']), [0, 1])
            for graph in sorted(row['graphs'], key=lambda item: item['graph']):
                raw, prior = (Path(graph[f'{prefix}raw_path']) for prefix in ('', 'prior_'))
                verify_archive(raw, graph['raw_sha256'])
                verify_archive(prior, graph['prior_raw_sha256'])
                with np.load(raw, allow_pickle=False) as current, np.load(prior, allow_pickle=False) as previous:
                    np.testing.assert_equal(current['pair'].item(), pair)
                    np.testing.assert_array_equal([current['fold'].item(), current['graph'].item()], [row['fold'], graph['graph']])
                    matches.append(verify_graph(current, graph, previous, labels, source['config']))
        np.testing.assert_array_equal(sum(matches).sum(axis=(0, 3)), expected['matched_return'])
        result[pair] = aggregate(matches, blocks)
        print(f'Verified first effective relay returns for {pair}', flush=True)
    report = dict(summary_sha256=hashlib.sha256(summary_bytes).hexdigest(), draws=args.draws, seed=SEED,
                  arms=ARMS, area_order=['CIP', 'V3A'], results=result,
                  scope='First matched return cuts the trial at the first possible feedback onset and keeps source spikes '
                        'with no continuation by that time. Condition resampling jointly across both model arms describes '
                        'within-pair technical sensitivity. Tetrode labels refer to the recorded channel positions '
                        'represented by the simulated units.')
    write(args.output, json_nonfinite(report))
    print(args.output)


if __name__ == '__main__':
    main()
