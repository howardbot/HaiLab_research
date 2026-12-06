"""Attribute early target gaps to observed excitatory spikes in the simulated circuit."""

import json
from pathlib import Path

import numpy as np

from mechanistic_clockrefine_experiment import assert_hash, digest, save_json
from mechanistic_clockrefine_visual import balanced_weights, integer_edges
from mechanistic_localconvergence_experiment import ARMS, OUT


METRICS = ('spike_density_hz', 'aftercurrent_trigger_density_hz', 'contiguous_short_gap_density_hz',
           'contiguous_short_gap_aftercurrent_trigger_density_hz', 'contiguous_short_gap_open_gate_density_hz')
WINDOW = (.05, .10)
GROUPS = ('targeted_e', 'other_e')


def summarize_graph(raw, graph, targets, p, weights):
    pre = f'outer_graph{graph}_'
    area = raw[pre + 'network_area']
    observed_e = np.zeros(len(area), dtype=bool)
    readout = raw[pre + 'network_readout_indices']
    observed_e[readout] = ~raw[pre + 'network_inhibitory'][readout]
    is_target = np.isin(np.arange(len(area)), targets)
    assert np.all(observed_e[is_target])
    steps, trials, units = [raw[pre + 'spike_' + name].astype(np.int64) for name in ('step', 'trial', 'unit')]
    keep = observed_e[units]
    steps, trials, units = steps[keep], trials[keep], units[keep]
    train = trials * len(area) + units
    order = np.lexsort((steps, train))
    steps, trials, units, train = (value[order] for value in (steps, trials, units, train))
    dt = p['dt_s']
    nsteps = round((p['end_s'] - p['start_s']) / dt)
    stride = nsteps + 1
    event_keys = train * stride + steps
    start, stop = integer_edges(np.asarray(WINDOW) - p['start_s'], dt)
    onset, early_end = integer_edges(np.asarray([0., .25]) - p['start_s'], dt)
    gap_start, gap_stop, prior_stop = integer_edges([.002, .0022, .012], dt)
    same = np.diff(train) == 0
    gap = np.diff(steps)
    previous = np.r_[-1, np.where(same, gap, -1)][:-1]
    focal = (steps >= start) & (steps < stop)
    chained = np.r_[same & (gap >= gap_start) & (gap < gap_stop) & (previous >= 0)
                    & (previous < prior_stop) & (steps[:-1] >= onset) & (steps[1:] < early_end), False]

    def keys(stem, subtract=0):
        s, t, u = [raw[pre + stem + field].astype(np.int64) for field in ('step', 'trial', 'unit')]
        return (t * len(area) + u) * stride + s - subtract

    trigger_keys = keys('marginalburst_')
    triggered = np.isin(event_keys, trigger_keys)
    assert int(triggered.sum()) == len(trigger_keys)
    release = keys('recovery_voltage_release_', round(p['refractory_s'] / dt))
    active = raw[pre + 'recovery_input_release_active']
    gate_opened = np.isin(event_keys, release[active])
    rate = []
    for region in range(2):
        subsets = (is_target, ~is_target)
        regional = observed_e & (area == region)
        rows = []
        for member in subsets:
            population = regional & member
            event = focal & population[units]
            normalizer = population.sum() * (WINDOW[1] - WINDOW[0])
            rows.append([float(weights[trials[event & flag]].sum() / normalizer)
                         for flag in (np.ones_like(focal), triggered, chained, chained & triggered, chained & gate_opened)])
        rate.append(rows)
    return rate


def main():
    manifest_path = OUT / 'manifest.json'
    run = json.loads(manifest_path.read_text())
    assert run['status'] == 'complete' and tuple(run['variant_names']) == ARMS
    records = []
    for filename, checksum in sorted(run['case_files_sha256'].items()):
        case_path = OUT / filename
        assert_hash(case_path, checksum)
        case = json.loads(case_path.read_text())
        targets = case['variants'][-1]['targets_by_graph']
        assert targets == case['variants'][1]['targets_by_graph']
        result = {}
        for arm in case['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
            with np.load(arm['raw_path'], allow_pickle=False) as raw:
                weights = balanced_weights(*(raw['sim_' + key] for key in ('conditions', 'groups', 'weights')))
                physical = json.loads(str(raw['parameters_json']))
                result[arm['name']] = [summarize_graph(raw, g, target, physical, weights)
                                       for g, target in enumerate(targets)]
        records.append(dict(pair=case['pair'], fold=case['fold'], arms=result))
    assert len(records) == 16
    means = {name: np.asarray([r['arms'][name] for r in records]).mean((0, 1)).tolist() for name in ARMS}
    save_json(OUT / 'event_attribution.json', dict(status='complete', manifest_sha256=digest(manifest_path),
              script_sha256=digest(Path(__file__)), window_s=WINDOW, areas=('CIP', 'V3A'), groups=GROUPS,
              metrics=METRICS, group_means=means, cases=records,
              scope='Observed synthetic E only, with fixed target membership in all arms. Links anchor spikes to '
                    'own aftercurrent triggers and gate status at the subsequent refractory release. Association '
                    'inside the model; all spike timing remains generated by the membrane dynamics.'))
    print(json.dumps(means, indent=2))


if __name__ == '__main__':
    main()
