"""Fixed pulse counterfactuals from selected fold-0 conductance-LIF fits.

This script consumes completed fits without refitting. No recording, empirical
PSTH, actual spike prefix or pulse-response target enters the simulator.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_lif as lif


FIT_DIR = lif.ROOT / 'results/simulation_network/mechanistic_lif_fit'
OUT = lif.ROOT / 'results/simulation_network/mechanistic_lif_fit_pulses'
PAIRS = (('CIP_1', 'V3A_3'), ('CIP_2', 'V3A_2'),
         ('CIP_3', 'V3A_1'), ('CIP_4', 'V3A_4'))
OBSERVED_COUNTS = ((9, 6), (10, 13), (8, 13), (7, 10))
FAMILIES = tuple(lif.FAMILIES)
TRIALS = 48
BIN_S = .010
ARRIVAL_S = .050
ONSET_SPACING_S = .250
SCORE_WINDOWS = ((-.25, 0., 'baseline'), (0., 1.1, 'response'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pulse_cases():
    cases = []
    for control in ('fixed_80ms_width', 'fixed_320ms_total_on'):
        for count in (1, 2, 4):
            width = .080 if control == 'fixed_80ms_width' else .320 / count
            stimulus = tuple((ONSET_SPACING_S * j, width) for j in range(count))
            inputs = tuple((onset + ARRIVAL_S, duration) for onset, duration in stimulus)
            cases.append(dict(case=f'{control}_N{count}', control=control,
                              pulse_count=count, width_s=width,
                              total_on_s=count * width,
                              stimulus_pulses=stimulus, input_pulses=inputs))
    return cases


def binned_counts(result, p, nunit, start_s, end_s, bin_s=BIN_S):
    """Count endpoint-stamped events in exact half-open step-index windows."""
    first = round((start_s - p.start_s) / p.dt_s)
    stop = round((end_s - p.start_s) / p.dt_s)
    width = round(bin_s / p.dt_s)
    nbin = round((end_s - start_s) / bin_s)
    if width < 1 or not np.isclose(width * p.dt_s, bin_s, atol=1e-12, rtol=0):
        raise ValueError('PSTH bin width must be an integer number of integration steps')
    if stop - first != nbin * width:
        raise ValueError('Score window must align with the PSTH grid')
    out = np.zeros((int(result['n_trials']), nbin, nunit), dtype=np.int16)
    steps = result['spike_step']
    include = (steps >= first) & (steps < stop)
    bins = (steps[include] - first) // width
    np.add.at(out, (result['spike_trial'][include], bins, result['spike_unit'][include]), 1)
    return out


def count_rows(counts, area, labels, duration_s, identity):
    totals = counts.sum(1).astype(float)
    means = totals.mean(0)
    variances = totals.var(0, ddof=1)
    fano = np.divide(variances, means, out=np.full_like(means, np.nan), where=means > 0)
    units, populations = [], []
    for u, label in enumerate(labels):
        units.append(dict(**identity, area=('CIP', 'V3A')[area[u]],
                          synthetic_unit=str(label), mean_count=float(means[u]),
                          variance_count=float(variances[u]),
                          fano=float(fano[u]) if np.isfinite(fano[u]) else '',
                          fano_defined=bool(np.isfinite(fano[u])),
                          mean_rate_hz=float(means[u] / duration_s)))
    for a, name in enumerate(('CIP', 'V3A')):
        take = area == a
        valid = np.isfinite(fano[take])
        ff = fano[take][valid]
        populations.append(dict(**identity, area=name, n_units=int(take.sum()),
                                mean_unit_count=float(means[take].mean()),
                                mean_unit_variance=float(variances[take].mean()),
                                median_unit_fano=float(np.median(ff)) if len(ff) else '',
                                mean_unit_fano=float(ff.mean()) if len(ff) else '',
                                n_fano_defined=int(valid.sum()),
                                population_mean_count_variance=float(totals[:, take].mean(1).var(ddof=1)),
                                mean_rate_hz=float(means[take].mean() / duration_s)))
    return populations, units


def read_fit(path, expected_sha):
    if sha(path) != expected_sha:
        raise AssertionError(f'Selected input fit changed: {path.name}')
    keys = ('pair', 'fold', 'family', 'area', 'selected_candidate', 'selected_currents',
            'selected_candidate_index', 'no_eligible_candidate', 'parameters_json',
            'test_graph_seeds', 'test_seeds', 'train_graph_seeds', 'test_inhibitory',
            'test_weights_exc_ns', 'test_weights_inh_ns', 'readout_indices',
            'visual_arrival_s', 'target_training_rates')
    with np.load(path, allow_pickle=False) as fitted:
        return {key: fitted[key].copy() for key in keys}


def reconstruct(fit, graph_index):
    """Rebuild the exact unselected outer graph and preserve trained currents."""
    p = lif.Parameters(**json.loads(fit['parameters_json'].item()))
    if p.dt_s != .0002 or p.start_s != -.5 or float(fit['visual_arrival_s']) != ARRIVAL_S:
        raise AssertionError('Expected frozen .2-ms, -.5-s, common-50-ms fit protocol')
    p = replace(p, end_s=1.1)
    area = fit['area']
    sizes = tuple(int((area == a).sum()) for a in (0, 1))
    graph_seed = int(fit['test_graph_seeds'][graph_index])
    if graph_seed in fit['train_graph_seeds']:
        raise AssertionError('Counterfactual graph must be an outer graph')
    network = lif.build_network(*sizes, p, seed=graph_seed)
    np.testing.assert_array_equal(network['area'], area)
    np.testing.assert_array_equal(network['inhibitory'], fit['test_inhibitory'][graph_index])
    np.testing.assert_array_equal(network['readout_indices'], fit['readout_indices'])
    family = fit['family'].item()
    exc, inh = lif.active_weights(network, family)
    np.testing.assert_array_equal(exc, fit['test_weights_exc_ns'][graph_index])
    np.testing.assert_array_equal(inh, fit['test_weights_inh_ns'][graph_index])
    currents = fit['selected_currents']
    network['baseline_current_pa'] = currents[:2][area].copy()
    network['visual_current_pa'] = currents[2:][area].copy()
    return p, network


def process_pair(job):
    pair_index, fit_dir, out, expected_hashes, trials = job
    names = PAIRS[pair_index]
    pair, tag = '/'.join(names), '_'.join(names)
    population_rows, unit_rows, psth_rows, inventory, files = [], [], [], [], []
    start = time.monotonic()
    for family in FAMILIES:
        filename = f'{tag}_fold0_{family}_fit.npz'
        fit = read_fit(fit_dir / filename, expected_hashes[filename])
        if (fit['pair'].item(), int(fit['fold']), fit['family'].item()) != (pair, 0, family):
            raise AssertionError('Selected fit identity differs')
        area = fit['area']
        if tuple(int((area == a).sum()) for a in (0, 1)) != OBSERVED_COUNTS[pair_index]:
            raise AssertionError('Observation count configuration differs')
        for graph_index in range(2):
            p, network = reconstruct(fit, graph_index)
            graph_seed = int(fit['test_graph_seeds'][graph_index])
            simulation_seed = 20261113 + 100 * pair_index + 8000000 + graph_index
            if simulation_seed in fit['test_seeds']:
                raise AssertionError('Pulse noise streams must be new')
            inventory.append(dict(pair=pair, family=family, graph_index=graph_index,
                                  graph_seed=graph_seed, simulation_seed=simulation_seed,
                                  n_cip=OBSERVED_COUNTS[pair_index][0], n_v3a=OBSERVED_COUNTS[pair_index][1],
                                  n_cip_inh=int(network['inhibitory'][area == 0].sum()),
                                  n_v3a_inh=int(network['inhibitory'][area == 1].sum())))
            cache = {}
            for case in pulse_cases():
                key = case['input_pulses']
                if key not in cache:
                    cache[key] = lif.simulate(network, p, family, key, trials, simulation_seed)
                result = cache[key]
                identity = dict(pair=pair, family=family, fold=0, graph_index=graph_index,
                                graph_seed=graph_seed, simulation_seed=simulation_seed,
                                case=case['case'], control=case['control'],
                                pulse_count=case['pulse_count'], pulse_width_s=case['width_s'],
                                total_on_s=case['total_on_s'], n_trials=trials,
                                selected_candidate=fit['selected_candidate'].item(),
                                fit_no_eligible_candidate=bool(fit['no_eligible_candidate']))
                for lo, hi, label in SCORE_WINDOWS:
                    counts = binned_counts(result, p, len(area), lo, hi)
                    context = dict(identity, window=label, window_start_s=lo, window_end_s=hi)
                    pop, units = count_rows(counts, area, network['labels'], hi - lo, context)
                    population_rows.extend(pop)
                    unit_rows.extend(units)
                counts = binned_counts(result, p, len(area), 0., 1.1)
                curve = counts.mean(0) / BIN_S
                centers = (np.arange(curve.shape[0]) + .5) * BIN_S
                area_curve = np.column_stack([curve[:, area == a].mean(1) for a in (0, 1)])
                for a, name in enumerate(('CIP', 'V3A')):
                    psth_rows.extend(dict(**identity, area=name, time_s=float(t), rate_hz=float(rate))
                                     for t, rate in zip(centers, area_curve[:, a]))
                output_name = f'{tag}_fold0_{family}_graph{graph_index}_{case["case"]}.npz'
                np.savez_compressed(out / output_name, **result, area=area,
                                    inhibitory=network['inhibitory'], labels=network['labels'],
                                    readout_indices=network['readout_indices'],
                                    weights_exc_ns=network['weights_exc_ns'], weights_inh_ns=network['weights_inh_ns'],
                                    baseline_current_pa=network['baseline_current_pa'],
                                    visual_current_pa=network['visual_current_pa'], selected_currents=fit['selected_currents'],
                                    parent_parameters_json=fit['parameters_json'],
                                    parameters_json=json.dumps(asdict(p), sort_keys=True),
                                    parent_fit_sha256=expected_hashes[filename], parent_fit_file=filename,
                                    selected_candidate=fit['selected_candidate'],
                                    fit_no_eligible_candidate=fit['no_eligible_candidate'],
                                    graph_seed=graph_seed, graph_index=graph_index, pair=pair, family=family,
                                    fold=0, case=case['case'], control=case['control'],
                                    pulse_count=case['pulse_count'], pulse_width_s=case['width_s'],
                                    total_on_s=case['total_on_s'], stimulus_pulses=np.array(case['stimulus_pulses']),
                                    input_pulses=np.array(case['input_pulses']), common_arrival_s=ARRIVAL_S,
                                    response_counts10ms=counts, psth_centers_s=centers,
                                    unit_psth_hz=curve, area_psth_hz=area_curve)
                files.append(dict(file=output_name, sha256=sha(out / output_name)))
        print(json.dumps(dict(pair=pair, family=family, elapsed_s=round(time.monotonic() - start, 2))), flush=True)
    return dict(populations=population_rows, units=unit_rows, psth=psth_rows,
                graphs=inventory, files=files)


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checks():
    cases = pulse_cases()
    assert len(cases) == 6 and len({c['input_pulses'] for c in cases}) == 5
    for case in cases:
        assert np.isclose(sum(width for onset, width in case['input_pulses']), case['total_on_s'])
        for stimulus, actual in zip(case['stimulus_pulses'], case['input_pulses']):
            np.testing.assert_allclose(actual, (stimulus[0] + ARRIVAL_S, stimulus[1]))
    p = replace(lif.Parameters(), dt_s=.001, start_s=-.01, end_s=.02,
                local_delay_s=.001, feedforward_delay_s=.002, feedback_delay_s=.003,
                baseline_current_pa=0., visual_current_pa=0., noise_sd_pa=0., record_every_n=1)
    network = lif.build_network(2, 2, p, seed=73)
    quiet = lif.simulate(network, p, n_trials=2, seed=91)
    assert not len(quiet['spike_step'])
    assert quiet['voltage_trace_mv'].shape[1] == 4
    # Independent synthetic endpoint events exercise score boundaries without any fit run.
    pp = replace(lif.Parameters(), dt_s=.0002, start_s=-.5, end_s=1.1)
    steps = np.array([2499, 2500, 2549, 2550, 7999, 8000])
    result = dict(n_trials=np.array(2), spike_step=steps,
                  spike_trial=np.zeros(len(steps), int), spike_unit=np.zeros(len(steps), int))
    counts = binned_counts(result, pp, 4, 0., 1.1)
    assert counts.sum() == 4 and counts[0, 0, 0] == 2 and counts[0, 1, 0] == 1 and counts[0, -1, 0] == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-dir', type=Path, default=FIT_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--trials', type=int, choices=(24, 48, 64), default=TRIALS)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    checks()
    if args.check_only:
        print('Toy core/API and fixed pulse/window contracts passed; no fit or pulse run started.')
        return
    main_manifest = args.fit_dir / 'manifest.json'
    if not main_manifest.is_file():
        raise RuntimeError('Main fit is incomplete: completion manifest must exist before pulse simulations start')
    parent = json.loads(main_manifest.read_text())
    expected = parent['output_fit_sha256']
    if parent['rows']['fit_files'] != 96 or len(expected) != 96:
        raise AssertionError('Expected completed four-pair/four-fold/six-family fit')
    fit_script = Path(__file__).with_name('mechanistic_lif_fit.py')
    if sha(fit_script) != parent['script_sha256']:
        raise AssertionError('Main fit source changed')
    paths = [Path(__file__), Path(lif.__file__), fit_script, main_manifest]
    paths.extend(args.fit_dir / f'{"_".join(names)}_fold0_{family}_fit.npz'
                 for names in PAIRS for family in FAMILIES)
    hashes = {str(path): sha(path) for path in paths}
    if parent['input_sha256'][str(Path(lif.__file__))] != hashes[str(Path(lif.__file__))]:
        raise AssertionError('Core differs from completed fit')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Choose an empty pulse output directory')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    jobs = [(pair_index, args.fit_dir, args.output_dir, expected, args.trials) for pair_index in range(4)]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(process_pair, jobs))
    else:
        results = [process_pair(job) for job in jobs]
    for name, key in (('area_count_metrics', 'populations'), ('unit_count_metrics', 'units'),
                      ('area_psth', 'psth'), ('graph_inventory', 'graphs')):
        write(args.output_dir / f'{name}.csv', [row for result in results for row in result[key]])
    protocol_rows = []
    for case in pulse_cases():
        for index, (stimulus, actual) in enumerate(zip(case['stimulus_pulses'], case['input_pulses'])):
            protocol_rows.append(dict(case=case['case'], control=case['control'], pulse_count=case['pulse_count'],
                                      pulse_index=index, stimulus_onset_s=stimulus[0],
                                      input_onset_s=actual[0], width_s=actual[1], total_on_s=case['total_on_s']))
    write(args.output_dir / 'pulse_protocol.csv', protocol_rows)
    for path in paths:
        if sha(path) != hashes[str(path)]:
            raise AssertionError(f'Frozen input changed during pulse run: {path.name}')
    files = [row for result in results for row in result['files']]
    manifest = dict(script_sha256=sha(__file__), input_sha256=hashes,
                    parent_fit_manifest_sha256=hashes[str(main_manifest)],
                    fold=0, pairs=PAIRS, observation_counts=OBSERVED_COUNTS, families=FAMILIES,
                    trials_per_graph=args.trials, graphs_per_pair=2, workers=args.workers,
                    cases=pulse_cases(), bin_s=BIN_S, score_windows=SCORE_WINDOWS,
                    elapsed_s=time.monotonic() - started, files=files,
                    graph_policy='Reuse exactly the two predeclared OUTER graphs from each selected fold0 fit, never a training graph; rebuild types/activeweights and assert exact equality. No graph selection.',
                    parameter_policy='Selected training currents/noise amplitude/noise timescale fixed. All membrane, conductance and delay parameters unchanged; only simulation end extends from.5 to1.1s. No extra fitting or mean correction.',
                    noise_policy='New seed=20261113+100*pair_index+8000000+graph_index, paired across all pulse schedules and families. Core RNG consumption independent of pulse outcomes.',
                    pulse_policy='Stimulus onsets0,.25,.5,.75 asneeded; common50ms current-arrival shift. Fixed80mswidth:total80/160/320ms. Fixed320mstotalon:width320/160/80ms. N4 schedules are physically identical and reuse the exact same simulation, saved under both control labels.',
                    metrics='PSTH10ms. Across-trial countmean/samplevariance/Fano by synthetic unit and area summaries; undefined silent-unit Fano retained with explicitflag/count. Populationmean countvariance separate. All sparse spikes including burnin saved; counts use halfopen integerstep windows.',
                    scope='Pure mechanistic pulse counterfactual from one fixed selectedfold. No recorded multipulse data exists here; these outputs neither validate multipulse biology nor show closer agreement with recordings. No empiricalspikes/PSTH/prefix/conditiontemplate input.',
                    checks=dict(main_completion_manifest_required=True, selected_fit_hashes=True,
                                outer_graph_types_weights_exact=True, pulse_energy_and_arrival=True,
                                halfopen_endpoint_counting=True, all_frozen_inputs_unchanged=True),
                    rows=dict(saved_npz=len(files), unique_simulations=4 * 6 * 2 * 5))
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='complete', output=str(args.output_dir), elapsed_s=manifest['elapsed_s'],
                          saved_npz=len(files), unique_simulations=manifest['rows']['unique_simulations'])), flush=True)


if __name__ == '__main__':
    main()
