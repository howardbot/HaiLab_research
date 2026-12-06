"""Localize the early short-antecedent gap deficit in native recorded and generated spikes."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import mechanistic_clockrefine_visual as clock
import mechanistic_terminaldepression_visual as parent
from mechanistic_clockrefine_experiment import digest, save_json


OUT = clock.ROOT / 'results/mechanistic_earlygap_localization/summary.json'
EDGES_S = np.arange(6) * .05
BIN_S = .05
PHASE_S = .25


def recorded_events(fit, sources):
    arrays = ([], [], [])
    area = fit['area']
    rows = fit['test_rows']
    fingerprints = json.loads(str(fit['mat_sources_json']))
    for region, name in enumerate(str(fit['pair']).split('/')):
        parent.verified(clock.ROOT / 'data' / f'{name}.mat', fingerprints[name], sources)
        recording = clock.load_recording(name, fingerprints[name])
        units = np.flatnonzero(area == region)
        for trial, row in enumerate(rows):
            onset = recording['ev'][118][row]
            for unit, times in zip(units, recording['spikes'][row], strict=True):
                ticks = (times - onset) * 30_000
                steps = np.rint(ticks).astype(np.int64)
                np.testing.assert_allclose(ticks, steps, rtol=0., atol=1e-4)
                for collection, values in zip(arrays, (steps, np.full(len(steps), trial, dtype=np.int64),
                                                       np.full(len(steps), unit, dtype=np.int64)), strict=True):
                    collection.append(values)
    return tuple(np.concatenate(parts) for parts in arrays)


def scaled_events(step, trial, unit, weights, n_units, dt, origin):
    train = trial.astype(np.int64) * n_units + unit
    order = np.lexsort((step, train))
    s, t, u, train = (values[order] for values in (step, trial, unit, train))
    gaps = np.diff(s)
    adjacent = np.diff(train) == 0
    narrow_begin, narrow_end, antecedent_end = clock.integer_edges([.002, .0022, .012], dt)
    boundaries = clock.integer_edges(EDGES_S - origin, dt)
    eligible = (adjacent[1:] & adjacent[:-1] & (gaps[1:] >= narrow_begin) & (gaps[1:] < narrow_end)
                & (gaps[:-1] < antecedent_end) & (s[1:-1] >= boundaries[0]) & (s[2:] < boundaries[-1]))
    starts, trials, units = s[1:-1][eligible], t[1:-1][eligible], u[1:-1][eligible]
    bins = np.searchsorted(boundaries, starts, side='right') - 1
    key = bins * n_units + units
    shape = len(boundaries) - 1, n_units
    counts = np.bincount(key, minlength=np.prod(shape)).reshape(shape)
    weighted = np.bincount(key, weights=weights[trials], minlength=np.prod(shape)).reshape(shape)
    trial_count = np.zeros(n_units, dtype=np.int64)
    unit_ids = np.unique(trials * n_units + units) % n_units
    np.add.at(trial_count, unit_ids, 1)
    return dict(density=weighted / BIN_S, counts=counts, trial_count=trial_count)


def score(case, sources, scores):
    fit_path = parent.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    arm = next(arm for arm in case['variants'] if arm['name'] == parent.BASE)
    raw_path = parent.verified(arm['raw_path'], arm['raw_sha256'], sources)
    with np.load(fit_path, allow_pickle=False) as fit, np.load(raw_path, allow_pickle=False) as raw:
        for data in (fit, raw):
            assert (str(data['pair']), int(data['fold'])) == (case['pair'], case['fold'])
        area, readout = fit['area'], fit['readout_indices']
        recording_rows = fit['test_rows'].tolist()
        clock_params = json.loads(str(raw['parameters_json']))
        weights = [clock.balanced_weights(*(fit[prefix + name] for name in ('conditions', 'groups', 'weights')))
                   for prefix in ('real_', 'sim_')]
        real = scaled_events(*recorded_events(fit, sources), weights[0], len(area), 1 / 30_000., 0.)
        outputs = []
        for graph in range(2):
            stem = f'outer_graph{graph}_'
            lookup = np.full(len(raw[stem + 'network_area']), -1, dtype=np.int64)
            lookup[readout] = np.arange(len(readout))
            step, trial, unit = (raw[stem + 'spike_' + k] for k in ('step', 'trial', 'unit'))
            unit = lookup[unit]
            keep = unit >= 0
            sim = scaled_events(step[keep], trial[keep], unit[keep], weights[1], len(area),
                                clock_params['dt_s'], clock_params['start_s'])
            previous = scores[case['pair'], case['fold'], graph]['profiles']
            for summary, name in ((real, parent.REAL), (sim, parent.BASE)):
                for region in range(2):
                    recount = summary['density'][:, area == region].sum() * BIN_S
                    np.testing.assert_allclose(recount, previous[name]['preceding_context'][1][region][0],
                                               rtol=0., atol=1e-10)
            outputs.append(sim)
    return dict(pair=case['pair'], fold=case['fold'], area=area.tolist(),
                recording_rows=recording_rows, recording=real, simulations=outputs)


def concentration(unit_rates):
    by_unit = unit_rates.mean(0)
    total = by_unit.sum()
    if not total:
        return dict(top_share=None, nonzero_fraction=0.)
    count = int(np.ceil(len(by_unit) / 4))
    return dict(top_share=float(np.sort(by_unit)[-count:].sum() / total),
                nonzero_fraction=float((by_unit > 0.).mean()))


def summarize_pair(records):
    areas = np.asarray(records[0]['area'])
    recording_rows = [idx for record in records for idx in record['recording_rows']]
    assert len(recording_rows) == len(set(recording_rows)), 'An outer-trial row recurs across folds'
    result = {}
    for region, name in enumerate(clock.AREAS):
        mask = areas == region
        real = [row['recording']['density'][:, mask] for row in records]
        sim = [graph['density'][:, mask] for row in records for graph in row['simulations']]
        real_mean = np.mean(real, axis=0)
        sim_concentration = [concentration(g) for g in sim]
        split_left, split_right = (np.mean(part, axis=(0, 1)) for part in (real[:2], real[2:]))
        split_all = spearmanr(split_left, split_right).statistic
        result[name] = dict(
            units=int(mask.sum()), recording_trials=len(recording_rows),
            recording_density_by_time=real_mean.mean(1).tolist(),
            simulation_density_by_time=np.mean(sim, axis=(0, 2)).tolist(),
            recording_raw_events_by_time=np.sum([row['recording']['counts'][:, mask].sum(1)
                                                 for row in records], axis=0).tolist(),
            simulation_raw_events_by_time=np.sum([graph['counts'][:, mask].sum(1) for row in records
                                                  for graph in row['simulations']], axis=0).tolist(),
            recording_top_quarter=concentration(real_mean), simulation_graph_top_quarters=sim_concentration,
            recording_early_density_each_real_unit=real_mean.mean(0).tolist(),
            recording_participants_at_least_one_target_trial=int((real_mean.sum(0) > 0.).sum()),
            recording_unit_train_event_count=int(sum(row['recording']['trial_count'][mask].sum()
                                                     for row in records)),
            split_half_spearman=float(split_all) if np.isfinite(split_all) else None,
        )
    return result


def summarize(records):
    pairs = sorted({row['pair'] for row in records})
    by_pair = {pair: summarize_pair([row for row in records if row['pair'] == pair]) for pair in pairs}
    by_area = {}
    for area in clock.AREAS:
        rows = [by_pair[pair][area] for pair in pairs]
        real, simulated = (np.asarray([row[name] for row in rows]).mean(0)
                           for name in ('recording_density_by_time', 'simulation_density_by_time'))
        real_concentration = [row['recording_top_quarter']['top_share'] for row in rows]
        sim_concentration = [graph['top_share'] for row in rows for graph in row['simulation_graph_top_quarters']]
        deficit = real - simulated
        by_area[area] = dict(
            recording_density_by_time=real.tolist(), simulation_density_by_time=simulated.tolist(),
            fraction_of_recording_by_time=(simulated / real).tolist(),
            fraction_of_early_deficit_by_time=(deficit / deficit.sum()).tolist(),
            recording_raw_events=sum(sum(row['recording_raw_events_by_time']) for row in rows),
            simulation_raw_events=sum(sum(row['simulation_raw_events_by_time']) for row in rows),
            mean_recording_top_quarter_share=float(np.mean(real_concentration)),
            mean_simulated_top_quarter_share=float(np.mean([val for val in sim_concentration if val is not None])),
        )
    return by_pair, by_area


def main():
    sources = {}
    delivery = parent.read(parent.OUT / 'delivery_manifest.json', None, sources)
    assert delivery['validation'] == 'PASS'
    manifest_path = parent.OUT / 'manifest.json'
    score_path = parent.DIAG / 'summary.json'
    manifest, diagnostics = [parent.read(path, delivery['artifact_sha256'][str(path.relative_to(clock.ROOT))],
                                         sources) for path in (manifest_path, score_path)]
    scores = {(row['pair'], row['fold'], row['graph']): row for row in diagnostics['graphs']}
    records = [score(parent.read(parent.OUT / name, sha, sources), sources, scores)
               for name, sha in sorted(manifest['case_files_sha256'].items())]
    assert len(records) == 16 == delivery['folds']
    by_pair, by_area = summarize(records)
    parent_density = diagnostics['all_graphs']['context_density']
    for source, arm in (('recording', parent.REAL), ('simulation', parent.BASE)):
        for region, name in enumerate(clock.AREAS):
            np.testing.assert_allclose(np.mean(by_area[name][source + '_density_by_time']),
                                       parent_density[arm][1][region][0], rtol=0., atol=1e-10)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_json(OUT, dict(status='complete', validation='PASS', folds=len(records), graphs=len(scores),
                        time_bin_edges_ms=(EDGES_S * 1000).astype(int).tolist(),
                        event_definition='Same-unit same-trial [2,2.2) ms interval preceded by an interval <12 ms. '
                                         'Both ends of [2,2.2) ms interval fall in [0,250) ms; 50 ms bin assigned '
                                         'by anchor spike. Previous spike can precede onset.',
                        scoring='Density per unit per second uses balanced condition and export-group weights. '
                                'Concentration is share from the most dense ceil(n/4) units within a recording '
                                'or graph, each independently ranked. Recorded rank repeatability is Spearman '
                                'correlation of per-unit mean densities in outer folds 0–1 vs 2–3 within a '
                                'single area and recording. Raw event counts use distinct recording outer '
                                'rows and sum repeated synthetic exposures across 32 graph instances.',
                        by_area=by_area, by_pair=by_pair, source_sha256=sources,
                        script_sha256=digest(Path(__file__))))
    print(json.dumps(by_area, indent=2), flush=True)


if __name__ == '__main__':
    main()
