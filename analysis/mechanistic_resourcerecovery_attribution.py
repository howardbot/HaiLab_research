"""Link short simulated intervals to prior same-cell spikes and aftercurrents."""

import json
from pathlib import Path

import numpy as np

from mechanistic_clockrefine_visual import WINDOWS_S, integer_edges
from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_resourcerecovery_experiment import OUT, assert_hash, digest, save_json


BRANCHES = ('synaptic_recovery_e', 'resource_recovery_e')
FIELDS = ('weighted_target_events', 'own_aftercurrent', 'own_aftercurrent_and_previous_gap_below_12ms',
          'own_aftercurrent_and_previous_gap_at_least_12ms', 'previous_gap_below_12ms')


def counts(raw, graph, weights, parameters):
    stem = f'outer_graph{graph}_'
    dt, origin = parameters['dt_s'], parameters['start_s']
    regions = raw[stem + 'network_area']
    inhibitory = raw[stem + 'network_inhibitory']
    observed_e = np.zeros(len(regions), dtype=bool)
    readout = raw[stem + 'network_readout_indices']
    observed_e[readout] = ~inhibitory[readout]
    width = 1 + round((parameters['end_s'] - origin) / dt)
    step, trial, unit = [raw[stem + 'spike_' + key].astype(np.int64) for key in ('step', 'trial', 'unit')]
    select = observed_e[unit]
    step, trial, unit = (v[select] for v in (step, trial, unit))
    cell = trial * len(regions) + unit
    order = np.lexsort((step, cell))
    step, trial, unit, cell = (v[order] for v in (step, trial, unit, cell))
    same = np.diff(cell) == 0
    gaps = np.diff(step)
    lower, upper, isolation = integer_edges([.002, .0022, .012], dt)
    valid = same & (gaps >= lower) & (gaps < upper)
    prior_gap = np.r_[-1, np.where(same, gaps, -1)][:-1]
    close = (prior_gap >= 0) & (prior_gap < isolation)
    long = prior_gap >= isolation
    trigger_step, trigger_trial, trigger_unit = [raw[stem + 'marginalburst_' + key].astype(np.int64)
                                                for key in ('step','trial','unit')]
    spike_keys = width * cell + step
    trigger_keys = width * (trigger_trial * len(regions) + trigger_unit) + trigger_step
    indices = np.searchsorted(spike_keys, trigger_keys)
    assert np.all(indices < len(step)) and np.array_equal(spike_keys[indices], trigger_keys)
    kick = np.zeros(len(step), bool)
    kick[indices] = True
    kick = kick[:-1]
    masks = (np.ones(len(valid), bool), kick, kick & close, kick & long, close)
    profile = []
    for left, right in integer_edges(np.array(WINDOWS_S) - origin, dt):
        in_window = valid & (step[:-1] >= left) & (step[1:] < right)
        profile.append([[float(weights[trial[:-1][in_window & (regions[unit[:-1]] == a) & mask]].sum())
                         for mask in masks] for a in (0, 1)])
    return profile


def main():
    manifest_path = OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'complete' and len(manifest['case_files_sha256']) == 16
    cases = []
    for name, expected in sorted(manifest['case_files_sha256'].items()):
        case_path = OUT / name
        assert_hash(case_path, expected)
        case = json.loads(case_path.read_text())
        data = {}
        for arm in case['variants']:
            if arm['name'] not in BRANCHES:
                continue
            raw_path = Path(arm['raw_path'])
            assert_hash(raw_path, arm['raw_sha256'])
            with np.load(raw_path, allow_pickle=False) as raw:
                weights = balanced_weights(*(raw['sim_' + key] for key in ('conditions', 'groups', 'weights')))
                parameters = json.loads(str(raw['parameters_json']))
                data[arm['name']] = [counts(raw, graph, weights, parameters) for graph in range(2)]
        cases.append(dict(pair=case['pair'], fold=case['fold'], graphs=data))
    pooled = {name: np.asarray([case['graphs'][name] for case in cases]).sum((0,1)).tolist() for name in BRANCHES}
    payload = dict(status='complete', phases_s=WINDOWS_S, areas=['CIP','V3A'], fields=FIELDS,
                   totals=pooled, cases=cases, manifest_sha256=digest(manifest_path), source_sha256=digest(Path(__file__)))
    save_json(OUT / 'aftercurrent_attribution.json', payload)
    for name, values in pooled.items():
        matrix = np.asarray(values)
        denom = matrix[..., :1]
        print(name, 'fraction of target E intervals', np.divide(matrix[..., 1:], denom,
                   out=np.zeros_like(matrix[..., 1:]), where=denom > 0).round(4).tolist())


if __name__ == '__main__':
    main()
