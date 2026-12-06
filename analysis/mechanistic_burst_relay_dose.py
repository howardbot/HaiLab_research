"""Measure how much same-cell excitation reaches the source before 5 ms."""

import hashlib
import json

import numpy as np

import mechanistic_burst_relay_experiment as experiment


def exposed_charge(raw, arm):
    """Sum weighted packet/admission counts and delivered inward charge by source area."""
    dt = raw['dt_s'].item()
    onset = round(-raw['start_s'].item() / dt)
    area, weights = raw['area'], raw['weights']
    anchors = raw[f'{arm}_anchors']
    trains = experiment.memory.prior.spike_trains(tuple(raw[f'{arm}_{field}'] for field in experiment.phase.EVENTS[:3]))
    direct_start = round(experiment.engine.initiation.BEGIN_S / dt)
    direct_end = round(experiment.engine.initiation.INWARD_END['fast_packet'] / dt)
    direct_wave = experiment.engine.initiation.waveform(dt, 'fast_packet')[direct_start:direct_end]
    integrated = dt * np.r_[0., np.cumsum(direct_wave)]
    five = round(.005 / dt)
    columns = ('admissions', 'delivered', 'inward_pc_by_5ms', 'not_yet_repeated', 'pc_by_next_spike_or_5ms')
    table = np.zeros((2, len(columns)))
    table[:, 0] = np.bincount(area[anchors[:, 2]], weights=weights[anchors[:, 1]], minlength=2)
    if arm == experiment.INTRINSIC:
        packets = np.column_stack((anchors[:, :3], anchors[:, 0] + direct_start))
    else:
        delay = round(experiment.engine.RETURN_DELAY_S / dt)
        ledger = raw[f'{arm}_relay_spikes']
        packets = np.column_stack((ledger[:, :3], ledger[:, 4] + delay))
    for anchor, trial, unit, arrival in packets:
        train = trains[trial, unit]
        next_index = np.searchsorted(train, anchor, side='right')
        timer = anchor + five
        stop = min(timer, train[next_index]) if next_index < len(train) else timer
        amount = integrated[np.clip(timer - arrival, 0, len(direct_wave))]
        before_next = integrated[np.clip(stop - arrival, 0, len(direct_wave))]
        table[area[unit], 1:] += weights[trial] * np.array([1., amount, arrival < stop, before_next])
    if (packets[:, 0] < onset).any():
        raise ValueError('Found an admission before stimulus onset')
    return columns, table


def main():
    out = experiment.OUT
    path = out / 'summary.json'
    payload = path.read_bytes()
    summary = json.loads(payload)
    if summary['status'] != 'complete':
        raise ValueError('Use the complete four-pair contrast')
    arms = experiment.INTRINSIC, experiment.RELAY
    output = {}
    for pair, values in summary['pairs'].items():
        totals = {arm: np.zeros((2, 5)) for arm in arms}
        for record in (row for row in summary['records'] if row['pair'] == pair):
            for graph in record['graphs']:
                for arm, prefix in zip(arms, ('prior_', ''), strict=True):
                    raw_path = graph[f'{prefix}raw_path']
                    experiment.phase.assert_hash(raw_path, graph[f'{prefix}raw_sha256'])
                    with np.load(raw_path, allow_pickle=False) as raw:
                        columns, table = exposed_charge(raw, arm)
                    totals[arm] += table
        for arm, table in totals.items():
            np.testing.assert_array_less(0., table[:, 0])
            np.testing.assert_array_less(-1e-12, table[:, 2] - table[:, 4])
            if arm == experiment.RELAY:
                np.testing.assert_array_equal(table[:, :2].T, values['route_counts'][arm])
        output[pair] = {arm: dict(total=table.tolist(), by_5ms_pc_per_admission=(table[:, 2] / table[:, 0]).tolist(),
                                  effective_pc_per_admission=(table[:, 4] / table[:, 0]).tolist())
                        for arm, table in totals.items()}
    experiment.phase.save_json(out / 'pre5_charge.json', dict(summary_sha256=hashlib.sha256(payload).hexdigest(),
                               columns=columns, areas=['CIP', 'V3A'], pairs=output,
                               scope='Inward command current on the source, integrated before either 5 ms or its next spike. '
                                     'Includes membrane clamp time if any. Counts are descriptive across repeated graph runs.'))


if __name__ == '__main__':
    main()
