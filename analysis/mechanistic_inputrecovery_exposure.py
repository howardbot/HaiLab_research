"""Measure how often the synaptic-input gate opens and what follows its own releases."""

import json
from pathlib import Path

import numpy as np

from mechanistic_clockrefine_visual import WINDOWS_S, integer_edges
from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_inputrecovery_experiment import OUT, assert_hash, digest, save_json


FEATURES = ('window_spikes', 'fast_2_to_2_2', 'broad_2_to_4', 'low_1_8_to_2')
TRACK = (.002, .0022, .004, .0018)


def exposure(raw, graph, weights, parameters):
    stem = f'outer_graph{graph}_'
    dt, origin = parameters['dt_s'], parameters['start_s']
    n_total = len(raw[stem + 'network_area'])
    stride = int(round((parameters['end_s'] - origin) / dt)) + 1
    release = stem + 'recovery_voltage_release_'
    rs, rt, ru = [raw[release + key].astype(np.int64) for key in ('step', 'trial', 'unit')]
    active = raw[stem + 'recovery_input_release_active']
    trigger = rs - round(parameters['refractory_s'] / dt)
    steps, trials, units = [raw[stem + 'spike_' + key].astype(np.int64) for key in ('step', 'trial', 'unit')]
    group = trials * n_total + units
    event_keys = stride * group + steps
    order = np.argsort(event_keys)
    event_keys, group, steps = (x[order] for x in (event_keys, group, steps))
    release_keys = stride * (rt * n_total + ru) + trigger
    index = np.searchsorted(event_keys, release_keys)
    assert np.all(index < len(event_keys)) and np.array_equal(event_keys[index], release_keys)
    successor = np.minimum(index + 1, len(event_keys) - 1)
    same = (successor > index) & (group[successor] == group[index])
    gaps = np.where(same, steps[successor] - trigger, np.inf)
    lo, mid, hi, low_isi = integer_edges(TRACK, dt)
    flags = (np.ones_like(same), (gaps >= lo) & (gaps < mid),
             (gaps >= lo) & (gaps < hi), (gaps >= low_isi) & (gaps < lo))
    areas = raw[stem + 'network_area'][ru]
    assert not np.any(raw[stem + 'network_inhibitory'][ru])
    rows = []
    for left, right in integer_edges(np.asarray(WINDOWS_S) - origin, dt):
        # All anchors have a fully observable 4 ms follow-up in the same phase.
        window = (trigger >= left) & (trigger + hi <= right)
        rows.append([[[float(weights[rt[window & (areas == a) & (active == enabled) & flag]].sum())
                       for flag in flags] for enabled in (False, True)] for a in (0, 1)])
    return rows


def main():
    manifest_path = OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'complete' and len(manifest['case_files_sha256']) == 16
    cases = []
    for name, expected in sorted(manifest['case_files_sha256'].items()):
        case_file = OUT / name
        assert_hash(case_file, expected)
        case = json.loads(case_file.read_text())
        arm, = [value for value in case['variants'] if value['name'] == 'synaptic_recovery_e']
        path = Path(arm['raw_path'])
        assert_hash(path, arm['raw_sha256'])
        with np.load(path, allow_pickle=False) as raw:
            weights = balanced_weights(*(raw['sim_' + key] for key in ('conditions', 'groups', 'weights')))
            parameters = json.loads(str(raw['parameters_json']))
            rows = [exposure(raw, graph, weights, parameters) for graph in range(2)]
        cases.append(dict(pair=case['pair'], fold=case['fold'], graphs=rows))
    def aggregate(collection):
        combined = np.asarray([case['graphs'] for case in collection]).sum(axis=(0, 1))
        count = combined[..., 0].sum(axis=-1)
        opener = np.divide(combined[..., 1, 0], count, out=np.zeros_like(count), where=count > 0)
        anchors = combined[..., :1]
        fractions = np.divide(combined[..., 1:], anchors, out=np.zeros_like(combined[..., 1:]), where=anchors > 0)
        return dict(weighted_counts=combined.tolist(), recruited_fraction=np.where(count > 0, opener, None).tolist(),
                    interval_probability_by_gate=np.where(anchors > 0, fractions, None).tolist())
    overview = aggregate(cases)
    pairs = {pair: aggregate([case for case in cases if case['pair'] == pair])
             for pair in sorted({case['pair'] for case in cases})}
    payload = dict(status='complete', windows_s=WINDOWS_S, areas=['CIP', 'V3A'], gates=['closed', 'open'],
        features=FEATURES, all_graphs=overview, by_pair=pairs, cases=cases,
        manifest_sha256=digest(manifest_path), source_sha256=digest(Path(__file__)))
    save_json(OUT / 'gate_exposure.json', payload)
    print('Gate open fraction by phase × area', np.asarray(overview['recruited_fraction']).round(4))
    print('Target follow by phase × area × gate', np.asarray(overview['interval_probability_by_gate'])[..., 0].round(5))


if __name__ == '__main__':
    main()
