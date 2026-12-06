"""Track short-gap redistribution among spikes recruiting the simulated aftercurrent."""

import json
from pathlib import Path

import numpy as np

from mechanistic_aftercurrentheterogeneity_experiment import ARMS, OUT, RANKED
from mechanistic_clockrefine_experiment import assert_hash, digest, save_json
from mechanistic_clockrefine_visual import balanced_weights, integer_edges


WINDOW = (.05, .10)
REGIONS = ('CIP', 'V3A')
SUBGROUPS = ('high_gain_in_visual_rank_arm', 'remaining_observed_e')
GAPS_MS = (1.8, 2., 2.2, 4., 12.)


def graph_counts(raw, index, chosen):
    prefix = f'outer_graph{index}_'
    area = raw[prefix + 'network_area']
    e = raw[prefix + 'marginalburst_units']
    steps, trials, units = [raw[prefix + 'spike_' + kind].astype(np.int64) for kind in ('step', 'trial', 'unit')]
    take = np.isin(units, e)
    steps, trials, units = steps[take], trials[take], units[take]
    cell = trials * len(area) + units
    order = np.lexsort((steps, cell))
    steps, trials, units, cell = (value[order] for value in (steps, trials, units, cell))
    p = json.loads(str(raw['parameters_json']))
    dt = p['dt_s']
    nsteps = round((p['end_s'] - p['start_s']) / dt)
    stride = nsteps + 1
    keys = cell * stride + steps
    event, event_trial, event_unit = [raw[prefix + 'marginalburst_' + kind].astype(np.int64)
                                     for kind in ('step', 'trial', 'unit')]
    triggers = (event_trial * len(area) + event_unit) * stride + event
    matched = np.searchsorted(keys, triggers)
    assert np.array_equal(keys[matched], triggers)
    triggered = np.zeros(len(keys), bool)
    triggered[matched] = True
    weights = balanced_weights(*(raw['sim_' + kind] for kind in ('conditions', 'groups', 'weights')))
    lo, hi = integer_edges(np.asarray(WINDOW) - p['start_s'], dt)
    same = np.diff(cell) == 0
    upcoming_gap = np.where(np.r_[same, False], np.r_[np.diff(steps), 0], -1)
    previous_gap = np.r_[-1, np.where(same, np.diff(steps), -1)]
    bins = integer_edges(np.asarray(GAPS_MS) / 1000., dt)
    early_stop = integer_edges(np.asarray(.25 - p['start_s']), dt)
    previous_short = (previous_gap >= 0) & (previous_gap < bins[-1])
    target = (lo <= steps) & (steps < hi) & triggered & previous_short
    valid_gap = (upcoming_gap >= bins[0]) & (steps + upcoming_gap < early_stop)
    categories = [valid_gap & (upcoming_gap >= low) & (upcoming_gap < high)
                  for low, high in zip(bins[:-1], bins[1:], strict=True)]
    selected = np.isin(e, chosen)
    result = []
    for region in range(2):
        stats = []
        for classification in (selected, ~selected):
            cells = e[classification & (area[e] == region)]
            chosen_anchors = target & np.isin(units, cells)
            exposure = len(cells) * (WINDOW[1] - WINDOW[0])
            counts = [weights[trials[chosen_anchors]].sum()]
            counts.extend(weights[trials[chosen_anchors & category]].sum() for category in categories)
            stats.append((np.asarray(counts) / exposure).tolist())
        result.append(stats)
    return result


def main():
    manifest_path = OUT / 'manifest.json'
    run = json.loads(manifest_path.read_text())
    assert run['status'] == 'complete' and tuple(run['variant_names']) == ARMS
    observations = []
    for name, expected in sorted(run['case_files_sha256'].items()):
        path = OUT / name
        assert_hash(path, expected)
        case = json.loads(path.read_text())
        ranked, = [arm for arm in case['variants'] if arm['name'] == RANKED]
        groups = ranked['high_gain_units_by_graph']
        measured = {}
        for arm in case['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
            with np.load(arm['raw_path'], allow_pickle=False) as raw:
                measured[arm['name']] = [graph_counts(raw, i, chosen) for i, chosen in enumerate(groups)]
        observations.append(dict(pair=case['pair'], fold=case['fold'], event_density_hz=measured))
    assert len(observations) == 16
    means = {name: np.asarray([r['event_density_hz'][name] for r in observations]).mean((0, 1)).tolist() for name in ARMS}
    save_json(OUT / 'interval_attribution.json', dict(status='complete', manifest_sha256=digest(manifest_path),
              script_sha256=digest(Path(__file__)), anchor_window_s=WINDOW, gap_edges_ms=GAPS_MS, areas=REGIONS,
              subgroups=SUBGROUPS, first_column='All E aftercurrent-triggering spikes with a preceding gap below 12 ms',
              following_columns='Subsets of those anchors by next gap; successful next spike must occur before 250 ms.',
              arm_density_hz=means, cases=observations))
    print(json.dumps(means, indent=2), flush=True)


if __name__ == '__main__':
    main()
