"""Read the simulated membrane state at the release of focal refractory clocks."""

import json
from pathlib import Path

import numpy as np

import mechanistic_recoverycomponents_experiment as experiment
from mechanistic_clockrefine_experiment import assert_hash, digest, save_json
from mechanistic_clockrefine_visual import balanced_weights, integer_edges


OUT = experiment.OUT / 'release_diagnostics.json'
METRICS = ('launches', 'mean_permissive_window_ms', 'mean_release_voltage_mv',
           'fraction_release_above_threshold', 'fraction_next_gap_under_2ms', 'fraction_next_gap_2_to_2_2ms')


def profile(raw, graph, weights, settings):
    prefix = f'outer_graph{graph}_'
    unit, trial, time = [raw[prefix + 'spike_' + key] for key in ('unit', 'trial', 'step')]
    recovery_units = raw[prefix + 'recovery_voltage_units']
    choose = np.isin(unit, recovery_units)
    unit, trial, time = unit[choose], trial[choose], time[choose]
    dt, start = settings['dt_s'], settings['start_s']
    nominal = int(integer_edges(settings['refractory_s'], dt))
    ref_key, clamp_key = (prefix + 'spike_' + key for key in ('refractory_steps', 'reset_clamp_steps'))
    refractory = raw[ref_key][choose] if ref_key in raw else np.full(len(unit), nominal)
    if clamp_key in raw:
        clamp = raw[clamp_key][choose]
    else:
        clamp = refractory - (nominal - int(raw[prefix + 'recovery_voltage_reset_steps']))
    last_step = round((settings['end_s'] - start) / dt)
    release = time + refractory
    within_run = np.flatnonzero(release <= last_step)
    order = np.lexsort((unit[within_run], trial[within_run], release[within_run]))
    released = within_run[order]
    for key, values in zip(('step', 'trial', 'unit'), (release, trial, unit), strict=True):
        np.testing.assert_array_equal(raw[prefix + 'recovery_voltage_release_' + key], values[released])
    selected = np.zeros(len(unit), dtype=bool)
    selected[released] = raw[prefix + 'recovery_input_release_active']
    release_voltage = np.full(len(unit), np.nan)
    release_voltage[released] = raw[prefix + 'recovery_voltage_release_mv']
    area = raw[prefix + 'network_area'][unit]
    strongly_driven = raw[prefix + 'aftercurrent_state_exc_drive'][time - 1, area] >= experiment.THRESHOLD

    train = trial.astype(np.int64) * len(raw[prefix + 'network_area']) + unit
    order = np.lexsort((time, train))
    same = np.diff(train[order]) == 0
    gaps = np.diff(time[order])
    previous = np.full(len(unit), np.inf)
    following = np.full(len(unit), np.inf)
    previous[order[1:][same]] = gaps[same]
    following[order[:-1][same]] = gaps[same]
    a, b = integer_edges(np.array([.05, .10]) - start, dt)
    contextual = (time >= a) & (time < b) & (previous < integer_edges(.012, dt))
    assert np.all(np.isfinite(release_voltage[contextual]))
    results = []
    for region in range(2):
        use = contextual & strongly_driven & selected & (area == region)
        n = int(use.sum())
        local_weights = weights[trial[use]]
        if not n:
            results.append([n, *([None] * (len(METRICS) - 1))])
            continue
        values = (1000. * dt * (refractory[use] - clamp[use]), release_voltage[use],
                  release_voltage[use] >= settings['threshold_mv'], following[use] < integer_edges(.002, dt),
                  (following[use] >= integer_edges(.002, dt)) & (following[use] < integer_edges(.0022, dt)))
        results.append([n, *(float(np.average(value, weights=local_weights)) for value in values)])
    return results


def main():
    run_path = experiment.OUT / 'manifest.json'
    run = json.loads(run_path.read_text())
    assert run['status'] == 'complete' and tuple(run['variant_names']) == experiment.ARMS
    rows = []
    for name, expected in sorted(run['case_files_sha256'].items()):
        filename = experiment.OUT / name
        assert_hash(filename, expected)
        case = json.loads(filename.read_text())
        assert_hash(case['parent_fit_path'], case['parent_fit_sha256'])
        with np.load(case['parent_fit_path'], allow_pickle=False) as fit:
            weights = balanced_weights(*(fit['sim_' + key] for key in ('conditions', 'groups', 'weights')))
        graphs = [dict(pair=case['pair'], fold=case['fold'], graph=idx) for idx in range(2)]
        for arm in case['variants']:
            archive = Path(arm['raw_path'])
            assert_hash(archive, arm['raw_sha256'])
            with np.load(archive, allow_pickle=False) as raw:
                settings = json.loads(str(raw['parameters_json']))
                for index, graph in enumerate(graphs):
                    graph[arm['name']] = profile(raw, index, weights, settings)
        rows.extend(graphs)
    assert len(rows) == 32
    aggregate = {}
    for arm in experiment.ARMS:
        profiles = np.asarray([row[arm] for row in rows], dtype=float)
        aggregate[arm] = dict(launches=profiles[..., 0].sum(axis=0).astype(int).tolist(),
                              equal_graph_mean=np.nanmean(profiles[..., 1:], axis=0).tolist())
    save_json(OUT, dict(status='complete', areas=('CIP', 'V3A'), source_sha256=digest(Path(__file__)),
              run_sha256=digest(run_path), metrics=METRICS, aggregate=aggregate, graphs=rows,
              scope='The group consists of simulated observed E spike launches at 50–100 ms with a preceding gap '
                    'under 12 ms, strong visual drive at START and an active synaptic recovery gate. Voltage '
                    'is sampled at the END of the last held step. Selection is endogenous in each arm. '
                    'Group differences are descriptive and do not identify single-event treatment effects.'))
    print(f'Read the release state in {len(rows)} paired circuit graphs.', flush=True)


if __name__ == '__main__':
    main()
