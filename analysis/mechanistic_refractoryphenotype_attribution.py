"""Locate early timing changes in the same frozen cell groups across interventions."""

import json
from pathlib import Path

import numpy as np

import mechanistic_refractoryphenotype_experiment as experiment
from mechanistic_aftercurrenttiming_visual import clock, simulated_events
from mechanistic_clockrefine_experiment import assert_hash, digest, save_json


OUT = experiment.OUT / 'interval_attribution.json'
GROUPS = ('sparse_designated_E', 'other_E', 'I')
FEATURES = ('spikes_0_to_250_ms', 'unconditional_1_6_to_1_8_ms', 'unconditional_1_8_to_2_0_ms',
            'unconditional_2_0_to_2_2_ms', 'unconditional_2_2_to_4_0_ms',
            'contextual_2_0_to_2_2_ms_at_50_to_100_ms', 'subtwo_at_first_allowed_tick', 'all_subtwo')


def features(data, graph, readout, weights, area, groups, start_s):
    prefix = f'outer_graph{graph}_'
    step, trial, unit = simulated_events(data, graph, readout)
    n_units = len(readout)
    key = trial.astype(np.int64) * n_units + unit
    order = np.lexsort((step, key))
    step, trial, unit, key = (a[order] for a in (step, trial, unit, key))
    limits = clock.integer_edges(np.asarray([0., .05, .10, .25]) - start_s, .0001)
    onset, start, stop, end = limits
    this_phase = (step >= onset) & (step < end)
    gap = np.diff(step)
    adjacent = np.diff(key) == 0
    within = adjacent & this_phase[:-1] & this_phase[1:]
    conditions = [within & (gap >= lower) & (gap < upper) for lower, upper in [(16, 18), (18, 20), (20, 22), (22, 40)]]
    target = (conditions[2][1:] & adjacent[:-1] & (gap[:-1] < 120)
              & (step[1:-1] >= start) & (step[1:-1] < stop))
    ref_name = prefix + 'phenotype_refractory_steps_by_unit'
    ref = data[ref_name][readout] if ref_name in data else np.full(n_units, experiment.STANDARD_STEPS)
    at_floor = gap == ref[unit[:-1]] + 1
    sub = within & (gap < 20)

    def weighted(units, trials, keep, duration):
        count = np.bincount(units[keep], weights=weights[trials[keep]], minlength=n_units)
        return count / duration

    rates = np.column_stack([weighted(unit, trial, this_phase, .25),
                             *(weighted(unit[:-1], trial[:-1], flag, .25) for flag in conditions),
                             weighted(unit[1:-1], trial[1:-1], target, .05),
                             weighted(unit[:-1], trial[:-1], sub & at_floor, .25),
                             weighted(unit[:-1], trial[:-1], sub, .25)])
    return [[rates[(area == region) & (groups == group)].mean(axis=0).tolist()
             if np.any((area == region) & (groups == group)) else None for group in range(len(GROUPS))]
            for region in range(2)]


def main():
    manifest = experiment.OUT / 'manifest.json'
    run = json.loads(manifest.read_text())
    assert run['status'] == 'complete' and tuple(run['variant_names']) == experiment.ARMS
    profiles = []
    for name, checksum in sorted(run['case_files_sha256'].items()):
        path = experiment.OUT / name
        assert_hash(path, checksum)
        case = json.loads(path.read_text())
        assert_hash(case['parent_fit_path'], case['parent_fit_sha256'])
        with np.load(case['parent_fit_path'], allow_pickle=False) as fit:
            weights = clock.balanced_weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
            readout, area = fit['readout_indices'], fit['area']
            params = json.loads(str(fit['parameters_json']))
        paths = {}
        for arm in case['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
            paths[arm['name']] = Path(arm['raw_path'])
        rows = [dict(pair=case['pair'], fold=case['fold'], graph=g) for g in range(2)]
        with np.load(paths[experiment.SPARSE], allow_pickle=False) as raw:
            grouping = []
            for graph in range(2):
                prefix = f'outer_graph{graph}_'
                shorthand = raw[prefix + 'phenotype_refractory_steps_by_unit'][readout] < experiment.STANDARD_STEPS
                inhibitory = raw[prefix + 'network_inhibitory'][readout]
                grouping.append(np.where(inhibitory, 2, np.where(shorthand, 0, 1)))
        for arm, filename in paths.items():
            with np.load(filename, allow_pickle=False) as raw:
                for graph, row in enumerate(rows):
                    row[arm] = features(raw, graph, readout, weights, area, grouping[graph], params['start_s'])
        profiles.extend(rows)
    assert len(profiles) == 32
    aggregate = {}
    for arm in experiment.ARMS:
        areas = []
        for region in range(2):
            groups = []
            for group in range(len(GROUPS)):
                values = [row[arm][region][group] for row in profiles if row[arm][region][group] is not None]
                groups.append(dict(graphs=len(values), mean=np.mean(values, axis=0).tolist() if values else None))
            areas.append(groups)
        aggregate[arm] = areas
    save_json(OUT, dict(status='complete', graphs=profiles, aggregate=aggregate, groups=GROUPS, features=FEATURES,
                       areas=clock.AREAS, source_sha256=digest(Path(__file__)), run_sha256=digest(manifest),
                       scope='Simulation-only cell groups are defined by the sparse arm and carried across all arms. '
                             'Values in each graph group are intervals or spikes per synthetic unit per second. '
                             'No recording unit is labeled burst-prone by this analysis.'))
    print(f'Attributed early intervals across {len(profiles)} paired graphs.', flush=True)


if __name__ == '__main__':
    main()
