"""Calibrate two V3A-to-CIP routes on sham TRAIN spikes and test fresh paired networks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

import mechanistic_v3a_matched_graphs as graphs
import mechanistic_v3a_perturbation_experiment as previous
from mechanistic_clockrefine_experiment import assert_hash, atomic_savez, digest, load_graph, read_json, save_json
from mechanistic_earlygap_localization import recorded_events
from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_recoveryvoltage_experiment import load_and_validate


OUT = previous.OUT.with_name('mechanistic_v3a_matched')
ROUTES = previous.routes.ROUTES[1:]
PROFILE_WINDOWS = np.array([(-.25, 0.), (.15, .5), (.070, .085),
                            *((k / 100, (k + 1) / 100) for k in range(15))])
FIT_WEIGHTS = np.sqrt([1., .30, 3., *([1. / 15.] * 15)])
MATCH_CRITERIA = dict(between_routes_primary_hz=2., between_routes_early_curve_rmse_hz=5.,
                      within_recording_primary_floor_hz=2., within_recording_primary_fraction=.10,
                      within_recording_early_curve_floor_hz=5., within_recording_early_curve_fraction=.15)
SCALE = np.array([50., .25])  # CIP DC offset in pA and multiplicative gain change.
LOWER = np.array([-120., -.75]) / SCALE
UPPER = np.array([120., 1.]) / SCALE
ITERATIONS = 3


def seeds(pair_index, slot):
    return 2076112700 + 100 * pair_index + slot, 2176112700 + 100 * pair_index + slot


def rate_profile(events, observed_area, weights, dt, origin):
    step, trial, unit = events
    bounds = np.rint((PROFILE_WINDOWS - origin) / dt).astype(np.int64)
    np.testing.assert_allclose(bounds * dt + origin, PROFILE_WINDOWS, rtol=0., atol=1e-12)
    durations = np.diff(PROFILE_WINDOWS, axis=1).ravel()
    rates = []
    for area in (0, 1):
        keep = np.isin(unit, np.flatnonzero(observed_area == area))
        order = np.argsort(step[keep])
        thresholds = np.searchsorted(step[keep][order], bounds, side='left')
        cumulative = np.r_[0., np.cumsum(weights[trial[keep][order]])]
        counts = np.diff(cumulative[thresholds], axis=1).ravel()
        rates.append(counts / (durations * np.count_nonzero(observed_area == area)))
    return np.column_stack(rates)


def recording_profile(case, stage):
    with np.load(case['parent_fit_path'], allow_pickle=False) as fit:
        training = stage == 'train'
        selected = fit['train_rows'] if training else fit['test_rows']
        if np.intersect1d(fit['train_rows'], fit['test_rows']).size:
            raise ValueError('Training and evaluation recording rows overlap')
        fields = {k: fit[k] for k in ('area', 'mat_sources_json', 'pair')}
        events = recorded_events(dict(fields, test_rows=selected), {})
        prefix = 'real_train_' if training else 'real_'
        weights = balanced_weights(*(fit[prefix + k] for k in ('conditions', 'groups', 'weights')))
        return rate_profile(events, fields['area'], weights, 1. / 30_000., 0.), selected


def fixture(case, pair_index, slot, training):
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['clamp_path'], allow_pickle=False) as clamp):
        p, mechanism, pulses, rise = load_and_validate(source, case)
        template, controls = load_graph(clamp, 0)
        graph_seed, noise_seed = seeds(pair_index, slot)
        network = graphs.build_matched_graph(template, p, graph_seed)
        if not graphs.has_forward_routes(network):
            raise ValueError(f'Fixed fresh graph does not support both routes: {graph_seed}')
        controls['seed'] = noise_seed
        metadata = {f'sim_{key}': clamp[f'sim_{key}'] for key in ('conditions', 'groups', 'weights')}
        if training:
            _, rows = np.unique(metadata['sim_conditions'], return_index=True)
            if len(rows) != 96:
                raise ValueError('Expected 96 known visual conditions')
            controls['n_trials'] = len(rows)
            controls['condition_gain_by_trial_area'] = controls['condition_gain_by_trial_area'][rows]
            weights = np.ones(len(rows)) / len(rows)
        else:
            weights = balanced_weights(*(metadata[f'sim_{k}'] for k in ('conditions', 'groups', 'weights')))
        visual = previous.parent.VISUAL
        waveform = visual.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], visual.SPEED)
        settings = dict(mechanism=mechanism, tau_by_area=rise, **visual.MODEL, **controls,
                        earlier_waveform=waveform, state_threshold=visual.state.THRESHOLD,
                        refractory_steps_by_unit=clamp['outer_graph0_phenotype_refractory_steps_by_unit'],
                        refractory_window_threshold=previous.parent.THRESHOLD, shorten_clamp=True,
                        shorten_refractory=False)
    return network, p, pulses, settings, weights, metadata


def calibrated_network(network, params):
    offset, gain = params
    cip = network['readout_indices'][network['observed_area'] == 0]
    baseline = network['baseline_current_pa'].copy()
    amplitude_e = network['visual_current_exc_pa'].copy()
    amplitude_i = network['visual_current_inh_pa'].copy()
    baseline[cip] += offset
    amplitude_e[cip] *= gain
    amplitude_i[cip] *= gain
    return dict(network, baseline_current_pa=baseline, visual_current_exc_pa=amplitude_e,
                visual_current_inh_pa=amplitude_i)


def calibrate(job):
    case, pair_index, route, output, signature = job
    tag = case['pair'].replace('/', '_')
    checkpoint = output / f'{tag}_{route}_fit.json'
    if checkpoint.exists():
        old = json.loads(read_json(checkpoint))
        if old['signature'] != signature:
            raise ValueError(f'Calibration checkpoint does not match frozen design: {checkpoint}')
        return old
    reference, source_rows = recording_profile(case, 'train')
    network, p, pulses, settings, weights, _ = fixture(case, pair_index, 0, training=True)
    network = previous.routes.configure_route(network, route, strength_ns=previous.STRENGTH_NS)
    history = []
    evaluated = {}

    def evaluate(x):
        x = np.round(np.clip(x, LOWER, UPPER), 8)
        key = tuple(x)
        if key not in evaluated:
            params = x * SCALE + (0., 1.)
            candidate = calibrated_network(network, params)
            result = previous.engine.simulate(candidate, p, pulses, **settings)
            profile = rate_profile(tuple(result[k] for k in previous.SPIKE_FIELDS),
                                   candidate['observed_area'], weights, p.dt_s, p.start_s)
            residual = (profile[:, 0] - reference[:, 0]) * FIT_WEIGHTS
            score = float(residual @ residual)
            row = dict(parameters=params.tolist(), profile_hz=profile.tolist(), loss=score)
            evaluated[key] = (x, residual, row)
            history.append(row)
        return evaluated[key]

    best = evaluate(np.zeros(2))
    for _ in range(ITERATIONS):
        x, residual, _ = best
        columns = []
        for axis in range(2):
            probe = x.copy()
            probe[axis] += .45 if x[axis] + .45 <= UPPER[axis] else -.45
            point, values, _ = evaluate(probe)
            columns.append((values - residual) / (point[axis] - x[axis]))
        jacobian = np.column_stack(columns)
        update = np.linalg.solve(jacobian.T @ jacobian + np.eye(2), -jacobian.T @ residual)
        evaluate(x + np.clip(update, -1.4, 1.4))
        best = min(evaluated.values(), key=lambda row: row[2]['loss'])
    fit = dict(pair=case['pair'], route=route, selected=best[2], candidates=history, signature=signature,
               recording_train_profile_hz=reference.tolist(), training_recording_rows=source_rows.tolist(),
               calibration_graph_seed=int(network['graph_seed']), calibration_noise_seed=settings['seed'])
    save_json(checkpoint, fit)
    print(json.dumps(dict(status='calibrated', pair=case['pair'], route=route,
                          initial_loss=history[0]['loss'], **best[2])), flush=True)
    return fit


def evaluate_graph(job):
    case, pair_index, graph, fits, output, signature = job
    tag = case['pair'].replace('/', '_') + f'_fold0_graph{graph}'
    path = output / 'raw' / f'{tag}.npz'
    checkpoint = output / f'{tag}_case.json'
    if checkpoint.exists():
        old = json.loads(read_json(checkpoint))
        if old['signature'] != signature:
            raise ValueError(f'Graph checkpoint does not match frozen design: {checkpoint}')
        assert_hash(path, old['raw_sha256'])
        return old
    network, p, pulses, settings, weights, metadata = fixture(case, pair_index, graph + 1, training=False)
    observed = network['readout_indices']
    v3a = observed[network['observed_area'] == 1]
    pool = network['hidden_pool_indices'][1]
    projector = pool[~network['inhibitory'][pool]]
    n_trials = settings['n_trials']
    n_units = len(network['area'])
    onset = round((previous.PERTURBATION['onset_s'] - p.start_s) / p.dt_s)
    reference, source_rows = recording_profile(case, 'outer')
    train_reference = fits[ROUTES[0]]['recording_train_profile_hz']
    np.testing.assert_array_equal(train_reference, fits[ROUTES[1]]['recording_train_profile_hz'])
    arrays = dict(pair=case['pair'], fold=0, graph=graph, dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s,
                  **previous.PERTURBATION, **metadata, area=network['area'], readout_indices=observed,
                  inhibitory=network['inhibitory'], perturbation_units=previous.engine.target_units(network),
                  source_projector_units=projector, graph_seed=network['graph_seed'],
                  channel_names=network['channel_names'], channel_delays_s=network['channel_delays_s'],
                  simulation_seed=settings['seed'], profile_windows_s=PROFILE_WINDOWS,
                  recording_train_profile_hz=train_reference, recording_outer_profile_hz=reference,
                  outer_recording_rows=source_rows)
    isolated_source_events = {}
    validations = {}
    for route in ROUTES:
        params = fits[route]['selected']['parameters']
        base = previous.routes.configure_route(network, route, strength_ns=previous.STRENGTH_NS)
        candidate = calibrated_network(base, params)
        results = {}
        for arm in previous.ARMS:
            pulse = previous.PERTURBATION if arm == 'suppress' else None
            result = previous.engine.simulate(candidate, p, pulses, perturbation=pulse, **settings)
            keys = previous.spike_keys(result, np.r_[v3a, pool], n_trials, n_units)
            if arm in isolated_source_events:
                np.testing.assert_array_equal(keys, isolated_source_events[arm], err_msg='Source responses differ')
            isolated_source_events[arm] = keys
            results[arm] = {k: result[k] for k in (*previous.SPIKE_FIELDS, *previous.NOISE_FIELDS)}
            arrays.update({f'{route}_{arm}_{k}': result[k] for k in previous.SPIKE_FIELDS})
            del result
        validated = previous.validate_pair(results['sham'], results['suppress'], candidate, tag, p, n_trials,
                                           onset, projector, route)
        arrays[f'{route}_fit_parameters'] = params
        arrays[f'{route}_sham_profile_hz'] = rate_profile(tuple(results['sham'][k] for k in previous.SPIKE_FIELDS),
                                                          network['observed_area'], weights, p.dt_s, p.start_s)
        validations[route] = validated
    atomic_savez(path, arrays)
    record = dict(pair=case['pair'], graph=graph, raw_path=str(path.relative_to(output)),
                  raw_sha256=digest(path), signature=signature, validations=validations,
                  graph_seed=int(network['graph_seed']), noise_seed=settings['seed'])
    save_json(checkpoint, record)
    print(json.dumps(dict(status='evaluated', pair=case['pair'], graph=graph)), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', default=8, type=int)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    cases, sources = previous.prepare()
    for case in cases:
        with np.load(case['parent_fit_path'], allow_pickle=False) as fit:
            for name, sha in json.loads(str(fit['mat_sources_json'])).items():
                path = previous.parent.ROOT / 'data' / f'{name}.mat'
                assert_hash(path, sha)
                sources[str(path)] = sha
    if args.check_only:
        for index, case in enumerate(cases):
            for slot in range(3):
                fixture(case, index, slot, training=slot == 0)
        print('Verified all four TRAIN archives and twelve fixed fresh graphs')
        return
    output = args.output_dir.resolve()
    (output / 'raw').mkdir(parents=True, exist_ok=True)
    modules = (__file__, graphs.__file__, previous.__file__, previous.engine.__file__, previous.routes.__file__)
    provenance = output / 'execution_provenance.json'
    config = dict(routes=list(ROUTES), profile_windows_s=PROFILE_WINDOWS.tolist(), perturbation=previous.PERTURBATION,
                  readout_window_s=[.010, .025], match_criteria=MATCH_CRITERIA,
                  calibration=dict(weights_squared=(FIT_WEIGHTS ** 2).tolist(), iterations=ITERATIONS,
                                   n_trials=96, bounds=[(LOWER * SCALE + (0., 1.)).tolist(),
                                                        (UPPER * SCALE + (0., 1.)).tolist()]),
                  input_sha256=sources, source_sha256={str(Path(path).resolve()): digest(path) for path in modules})
    if provenance.exists() and json.loads(read_json(provenance)) != config:
        raise ValueError(f'Output already belongs to a different run: {provenance}')
    save_json(provenance, config)
    signature = digest(provenance)
    started = monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fits = list(pool.map(calibrate, [(case, i, route, output, signature)
                                         for i, case in enumerate(cases) for route in ROUTES]))
        by_pair = {case['pair']: {fit['route']: fit for fit in fits if fit['pair'] == case['pair']} for case in cases}
        rows = list(pool.map(evaluate_graph, [(case, i, graph, by_pair[case['pair']], output, signature)
                                               for i, case in enumerate(cases) for graph in range(2)]))
    counts = sum(len(fit['candidates']) for fit in fits)
    manifest = dict(status='complete', config=config, calibration_runs=counts,
                    paired_graphs=len(rows), heldout_runs=len(rows) * len(ROUTES) * len(previous.ARMS),
                    raw_sha256={row['raw_path']: row['raw_sha256'] for row in rows},
                    cases=rows, elapsed_s=monotonic() - started)
    save_json(output / 'manifest.json', manifest)
    print(json.dumps(dict(status='complete', calibration_runs=counts, heldout_graphs=len(rows),
                          elapsed_s=manifest['elapsed_s'])), flush=True)


if __name__ == '__main__':
    main()
