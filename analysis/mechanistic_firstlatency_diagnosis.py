"""Measure short-window spike clustering in the frozen parent, using TRAIN only."""

import json

import numpy as np

import mechanistic_resourcebalance_experiment as resource
from mechanistic_factorial_timing_report import balanced_weights
from paired_area_followup import load


START_MS = np.array([-175, -125, -75, -25, 0])
WINDOW_MS = 25
FIELDS = ('probability_at_least_one', 'probability_at_least_two', 'mean_count')


def recorded_counts(names, design):
    by_area = []
    for name in names:
        session = load(name)
        if session['sha256'] != design['sources'][name]:
            raise ValueError('Unexpected recording source')
        rows = design['source_rows']
        counts = np.zeros((len(rows), len(session['labels']), len(START_MS)), dtype=int)
        for index, row in enumerate(rows):
            anchor = session['ev'][118][row]
            for unit, times in enumerate(session['spikes'][row]):
                ticks = np.rint(30000 * (times - anchor)).astype(int)
                in_windows = ((ticks[:, None] >= 30 * START_MS)
                              & (ticks[:, None] < 30 * (START_MS + WINDOW_MS)))
                counts[index, unit] = in_windows.sum(axis=0)
        by_area.append(counts)
    return by_area


def generated_counts(archive, prefix, p, trials, n_units):
    step = archive[prefix + 'spike_step']
    unit = archive[prefix + 'spike_unit']
    trial = archive[prefix + 'spike_trial']
    counts = np.zeros((trials, n_units, len(START_MS)), dtype=int)
    for index, left in enumerate(START_MS):
        start = round((left / 1000 - p.start_s) / p.dt_s)
        end = round(((left + WINDOW_MS) / 1000 - p.start_s) / p.dt_s)
        take = (step >= start) & (step < end) & (unit < n_units)
        np.add.at(counts[..., index], (trial[take], unit[take]), 1)
    return counts


def window_statistics(counts, weights):
    return np.array([weights @ values.mean(axis=1)
                     for values in (counts >= 1, counts >= 2, counts)])


def main():
    parent_manifest = resource.OUT / 'manifest.json'
    manifest = json.loads(parent_manifest.read_text())
    inputs = {str(parent_manifest): resource.fit.sha(parent_manifest)}
    cases = []
    for names in resource.fit.coarse.PAIRS:
        design = resource.fit.real_data(names)
        recorded = recorded_counts(names, design)
        for name, digest in design['sources'].items():
            inputs[str(resource.ROOT / 'data' / f'{name}.mat')] = digest
        for fold, held_out in enumerate(resource.fit.coarse.FOLDS):
            fit_path = resource.OUT / f'{"_".join(names)}_fold{fold}_fit.npz'
            inputs[str(fit_path)] = manifest['output_fit_sha256'][fit_path.name]
            if resource.fit.sha(fit_path) != inputs[str(fit_path)]:
                raise ValueError('Unexpected parent fit')
            train = ~np.isin(design['group'], held_out)
            weights = balanced_weights(design['condition'][train], design['group'][train], design['weights'][train])
            real = [window_statistics(value[train], weights) for value in recorded]
            with np.load(fit_path, allow_pickle=False) as fit:
                np.testing.assert_array_equal(fit['train_rows'], design['source_rows'][train])
                archive_path = str(fit['archive_paths'][1])
                inputs[archive_path] = str(fit['archive_sha256'][1])
                area = fit['area']
                sim_weights = balanced_weights(fit['sim_train_conditions'], fit['sim_train_groups'], fit['sim_train_weights'])
                p = resource.lif.Parameters(**json.loads(fit['parameters_json'].item()))
            if resource.fit.sha(archive_path) != inputs[archive_path]:
                raise ValueError('Unexpected parent spike archive')
            simulated = []
            with np.load(archive_path, allow_pickle=False) as archive:
                for graph in range(2):
                    counts = generated_counts(archive, f'train_graph{graph}_', p, len(sim_weights), len(area))
                    simulated.append([window_statistics(counts[:, area == label], sim_weights) for label in (0, 1)])
            cases.append(dict(pair='/'.join(names), fold=fold, recorded=np.asarray(real).tolist(),
                              simulated=np.asarray(simulated).mean(axis=0).tolist()))

    output = resource.ROOT / 'results/mechanistic_firstlatency_diagnosis.json'
    summary = {name: np.mean([case[name] for case in cases], axis=0).tolist()
               for name in ('recorded', 'simulated')}
    payload = dict(status='complete', areas=['CIP', 'V3A'], fields=FIELDS,
                   window_start_ms=START_MS.tolist(), window_width_ms=WINDOW_MS,
                   scope='Frozen resource-selected controls and real TRAIN rows only. Start inclusive, end exclusive.',
                   script_sha256=resource.fit.sha(__file__), input_sha256=inputs, summary=summary, cases=cases)
    output.write_text(json.dumps(payload, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
