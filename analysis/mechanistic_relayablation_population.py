"""Recount the paired terminal ablations and compare recorded population lags."""

import json
from pathlib import Path

import numpy as np

from mechanistic_clockrefine_experiment import ROOT, digest, save_json
from mechanistic_clockrefine_visual import integer_edges, load_recording
from mechanistic_lif_validation import lagged_correlation
from paired_area_followup import PAIRS
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals


SOURCE = ROOT / 'results/simulation_network/mechanistic_relayablation'
OUT = ROOT / 'results/mechanistic_relayablation_population/summary.json'
REFERENCE = 'resource_recovery_e'
FORWARD = ('direct_ff', 'ff_from_relay')
BACKWARD = ('direct_fb', 'fb_from_relay')
CUTS = {'without_v3a_to_cip': FORWARD, 'without_cip_to_v3a': BACKWARD,
        'without_crossarea': FORWARD + BACKWARD}
ARMS = (REFERENCE, *CUTS)
BIN_S = .01
WINDOW_S = .5
LAGS = np.arange(-5, 6)


def verified(path, expected, fingerprints):
    path = Path(path).resolve()
    key = str(path.relative_to(ROOT))
    if key not in fingerprints:
        fingerprints[key] = digest(path)
    if expected is not None and fingerprints[key] != expected:
        raise ValueError(f'Fingerprint changed for {path}')
    return path


def recorded_counts(fit):
    names = str(fit['pair']).split('/')
    fingerprints = json.loads(str(fit['mat_sources_json']))
    sessions = [load_recording(name, fingerprints[name]) for name in names]
    rows, area = fit['test_rows'], fit['area']
    onsets = sessions[0]['ev'][118][rows]
    np.testing.assert_array_equal(sessions[0]['cond'][rows], sessions[1]['cond'][rows])
    for code in (111, 112, 118):
        np.testing.assert_array_equal(sessions[0]['ev'][code][rows], sessions[1]['ev'][code][rows])
    if np.any(~np.isfinite(onsets)) or np.any(onsets < sessions[0]['ev'][111][rows] - 1e-9) or np.any(
            onsets + WINDOW_S > sessions[0]['ev'][112][rows] + 1e-9):
        raise ValueError('A paired recording trial does not cover the complete scoring window')

    width = round(BIN_S * 30_000)
    n_bins = round(WINDOW_S / BIN_S)
    counts = np.zeros((len(rows), n_bins, len(area)), dtype=np.int64)
    for region, session in enumerate(sessions):
        observed = np.flatnonzero(area == region)
        for trial, row in enumerate(rows):
            event_ids = np.atleast_1d(session['trials'][row].EID)
            marker = event_ids[(event_ids >= 2200) & (event_ids < 2500)]
            np.testing.assert_array_equal(marker, [2201 + fit['real_groups'][trial]])
            for unit, times in zip(observed, session['spikes'][row], strict=True):
                raw_ticks = (times - onsets[trial]) * 30_000
                ticks = np.rint(raw_ticks).astype(np.int64)
                np.testing.assert_allclose(raw_ticks, ticks, rtol=0., atol=1e-4)
                bins = ticks // width
                inside = (bins >= 0) & (bins < n_bins)
                counts[trial, :, unit] = np.bincount(bins[inside], minlength=n_bins)
    old_counts = fit['real_counts5ms'][:, 50:].reshape(len(rows), n_bins, 2, len(area)).sum(axis=2)
    np.testing.assert_array_equal(counts, old_counts)
    return counts


def simulated_counts(raw, graph, fit, parameters):
    stem = f'outer_graph{graph}_'
    network = stem + 'network_'
    area, readout = fit['area'], fit['readout_indices']
    np.testing.assert_array_equal(raw[network + 'readout_indices'], readout)
    np.testing.assert_array_equal(raw[network + 'area'][readout], area)
    np.testing.assert_equal(raw[network + 'graph_seed'], fit['test_graph_seeds'][graph])
    np.testing.assert_equal(raw[stem + 'simulation_seed'], fit['test_seeds'][graph])
    n_trials = int(raw[stem + 'n_trials'])
    np.testing.assert_equal(n_trials, len(fit['sim_conditions']))

    lookup = np.full(len(raw[network + 'area']), -1, dtype=np.int64)
    lookup[readout] = np.arange(len(area))
    steps, trials, units = [raw[stem + 'spike_' + k] for k in ('step', 'trial', 'unit')]
    unit = lookup[units]
    dt, origin = parameters['dt_s'], parameters['start_s']
    edges = np.arange(round(WINDOW_S / BIN_S) + 1) * BIN_S
    ticks = integer_edges(edges - origin, dt)
    np.testing.assert_allclose(ticks * dt + origin, edges, rtol=0., atol=1e-10)
    bins = np.searchsorted(ticks, steps, side='right') - 1
    inside = (unit >= 0) & (bins >= 0) & (bins < len(edges) - 1)
    counts = np.zeros((n_trials, len(edges) - 1, len(area)), dtype=np.int64)
    np.add.at(counts, (trials[inside], bins[inside], unit[inside]), 1)
    return counts


def lag_profile(counts, fit, prefix):
    condition, group, weight = (fit[prefix + k] for k in ('conditions', 'groups', 'weights'))
    cells = np.unique(np.column_stack((condition, group)), axis=0)
    if len(cells) != 192 or len(np.unique(condition)) != 96 or len(np.unique(group)) != 2:
        raise ValueError('Lag diagnostic requires complete balanced condition-by-group cells')
    population = np.stack([counts[:, :, fit['area'] == area].mean(axis=2) for area in (0, 1)], axis=-1)
    cells, condition, group, weight = collapse_group_condition_cells(
        population.reshape(len(counts), -1), condition, group, weight)
    residual = condition_group_residuals(cells, condition, group, weight).reshape(len(cells), counts.shape[1], 2)
    lag = lagged_correlation(residual, LAGS)
    if not np.all(np.isfinite(lag)):
        raise ValueError('Undefined cross-area residual correlation')
    return lag


def terminal_diagnostics(raw, graph, fit):
    stem = f'outer_graph{graph}_'
    network = stem + 'network_'
    names = list(raw[network + 'channel_names'])
    active = np.count_nonzero((raw[network + 'active_weights_exc_ns'] != 0) |
                              (raw[network + 'active_weights_inh_ns'] != 0), axis=(1, 2))
    delivered = raw[stem + 'delivered_conductance_ns']
    exposure = {}
    for channels, target in ((FORWARD, 0), (BACKWARD, 1)):
        readout = fit['readout_indices'][fit['area'] == target]
        for channel in channels:
            channel_idx = names.index(channel)
            exposure[channel] = dict(edge_count=int(active[channel_idx]),
                                     jump_ns_per_trial_target=float(delivered[channel_idx, readout].mean() /
                                                                    int(raw[stem + 'n_trials'])))
    return exposure


def score_case(case, manifest_ancestry, fingerprints):
    fit_path = Path(case['parent_fit_path']).resolve()
    verified(fit_path, manifest_ancestry[fit_path], fingerprints)
    np.testing.assert_equal(case['parent_fit_sha256'], manifest_ancestry[fit_path])
    resource_case_path = Path(case['parent_resource_case_path']).resolve()
    verified(resource_case_path, manifest_ancestry[resource_case_path], fingerprints)
    np.testing.assert_equal(case['parent_resource_case_sha256'], manifest_ancestry[resource_case_path])
    by_name = {arm['name']: arm for arm in case['variants']}
    if set(by_name) != set(ARMS) or len(case['variants']) != len(ARMS):
        raise ValueError(f'Unexpected arm names for {case["pair"]} fold {case["fold"]}')
    with np.load(fit_path, allow_pickle=False) as fit:
        np.testing.assert_equal(str(fit['pair']), case['pair'])
        np.testing.assert_equal(int(fit['fold']), case['fold'])
        for name, checksum in json.loads(str(fit['mat_sources_json'])).items():
            verified(ROOT / 'data' / f'{name}.mat', checksum, fingerprints)
        reference = lag_profile(recorded_counts(fit), fit, 'real_')
        rows = [dict(pair=case['pair'], fold=case['fold'], graph=graph, recording_lag_r=reference.tolist(),
                     treatments={}) for graph in range(2)]
        for name in ARMS:
            arm = by_name[name]
            path = Path(arm['raw_path']).resolve()
            verified(path, manifest_ancestry[path], fingerprints)
            np.testing.assert_equal(arm['raw_sha256'], manifest_ancestry[path])
            with np.load(path, allow_pickle=False) as raw:
                np.testing.assert_equal(str(raw['pair']), case['pair'])
                np.testing.assert_equal(int(raw['fold']), case['fold'])
                for key in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + key], fit['sim_' + key])
                parameters = json.loads(str(raw['parameters_json']))
                for graph, row in enumerate(rows):
                    counts = simulated_counts(raw, graph, fit, parameters)
                    lag = lag_profile(counts, fit, 'sim_')
                    exposure = terminal_diagnostics(raw, graph, fit)
                    row['treatments'][name] = dict(lag_r=lag.tolist(), terminal=exposure)
                    if name != REFERENCE:
                        base = row['treatments'][REFERENCE]
                        removed = {channel: base['terminal'][channel]['edge_count'] for channel in CUTS[name]}
                        np.testing.assert_equal(removed, arm['removed_edge_counts_by_graph'][graph])
                        active = sum(removed.values())
                        row['treatments'][name]['removed_edge_count'] = active
                        for channel in CUTS[name]:
                            np.testing.assert_equal(exposure[channel]['edge_count'], 0)
                            np.testing.assert_equal(exposure[channel]['jump_ns_per_trial_target'], 0.)
                        if not active:
                            np.testing.assert_array_equal(lag, base['lag_r'])
    return rows


def aggregate(rows, arm):
    if not rows:
        return dict(graph_count=0)
    real = np.asarray([row['recording_lag_r'] for row in rows])
    base = np.asarray([row['treatments'][REFERENCE]['lag_r'] for row in rows])
    sim = np.asarray([row['treatments'][arm]['lag_r'] for row in rows])
    zero = np.flatnonzero(LAGS == 0).item()
    base_abs = np.abs(base[:, zero] - real[:, zero])
    sim_abs = np.abs(sim[:, zero] - real[:, zero])
    base_rmse = np.sqrt(np.mean((base - real) ** 2, axis=1))
    sim_rmse = np.sqrt(np.mean((sim - real) ** 2, axis=1))
    removed_jump = [sum(row['treatments'][REFERENCE]['terminal'][channel]['jump_ns_per_trial_target']
                        for channel in CUTS[arm]) for row in rows]
    return dict(graph_count=len(rows), mean_recording_lag_r=real.mean(axis=0).tolist(),
                mean_parent_lag_r=base.mean(axis=0).tolist(), mean_ablation_lag_r=sim.mean(axis=0).tolist(),
                mean_zero_lag_parent_r=float(base[:, zero].mean()),
                mean_zero_lag_recording_r=float(real[:, zero].mean()),
                mean_zero_lag_ablation_r=float(sim[:, zero].mean()),
                mean_zero_lag_paired_r_change=float((sim[:, zero] - base[:, zero]).mean()),
                mean_zero_lag_abs_error_parent=float(base_abs.mean()),
                mean_zero_lag_abs_error_ablation=float(sim_abs.mean()),
                mean_zero_lag_paired_abs_error_change=float((sim_abs - base_abs).mean()),
                mean_zero_lag_paired_abs_error_improved_graphs=int(np.count_nonzero(sim_abs < base_abs - 1e-12)),
                mean_lag_curve_rmse_parent=float(base_rmse.mean()),
                mean_lag_curve_rmse_ablation=float(sim_rmse.mean()),
                mean_lag_curve_paired_rmse_change=float((sim_rmse - base_rmse).mean()),
                mean_parent_removed_terminal_jump_ns_per_trial_target=float(np.mean(removed_jump)))


def summarize(rows):
    if len(rows) != 32 or len({(row['pair'], row['fold'], row['graph']) for row in rows}) != 32:
        raise ValueError('Expected 32 unique paired graph instances')
    results = {}
    for arm in CUTS:
        active = [row for row in rows if row['treatments'][arm]['removed_edge_count']]
        inactive = [row for row in rows if not row['treatments'][arm]['removed_edge_count']]
        results[arm] = dict(all_graphs=aggregate(rows, arm), active_removed=aggregate(active, arm),
                            inactive_removed=aggregate(inactive, arm), by_pair_active_removed={
                                pair: aggregate([row for row in active if row['pair'] == pair], arm)
                                for pair in sorted({row['pair'] for row in rows})})
    return results


def main():
    fingerprints = {}
    manifest_path = verified(SOURCE / 'manifest.json', None, fingerprints)
    manifest = json.loads(manifest_path.read_text())
    if manifest['status'] != 'complete' or tuple(manifest['variant_names']) != ARMS:
        raise ValueError('The source run is incomplete or has different treatments')
    case_checksums = manifest['case_files_sha256']
    if set(case_checksums) != {path.name for path in SOURCE.glob('*_case.json')}:
        raise ValueError('Unexpected case inventory')
    cases = [verified(SOURCE / name, digest_value, fingerprints)
             for name, digest_value in sorted(case_checksums.items())]
    records = [json.loads(path.read_text()) for path in cases]
    expected = {('/'.join(names), fold) for names in PAIRS for fold in range(4)}
    if len(cases) != len(expected) or {(case['pair'], case['fold']) for case in records} != expected:
        raise ValueError('Expected all 16 paired case manifests before computing population statistics')
    manifest_ancestry = {Path(path).resolve(): checksum for path, checksum in manifest['input_sha256'].items()}
    manifest_ancestry.update({(SOURCE / path).resolve(): checksum
                              for path, checksum in manifest['raw_output_sha256'].items()})
    rows = [row for case in records for row in score_case(case, manifest_ancestry, fingerprints)]
    results = summarize(rows)
    assert [results[arm]['active_removed']['graph_count'] for arm in CUTS] == [22, 14, 26]
    payload = dict(status='complete', source_sha256=fingerprints, script_sha256=digest(__file__),
                   bin_ms=BIN_S * 1000, response_window_ms=[0., WINDOW_S * 1000],
                   lag_ms=(LAGS * BIN_S * 1000).astype(int).tolist(),
                   alignment='Same raw trial rows with exact within-pair stimulus conditions, onset event 118, '
                             'start/end events 111/112 and export-group markers; different session pairs remain separate.',
                   estimand='Observed spikes per unit in half-open 10 ms bins, 0–500 ms. '
                            'Within each arm/graph (or recording fold), duplicate rows average using archived cell weights. '
                            'In each bin and area, subtract additive stimulus-condition and export-group means. '
                            'At each lag, pool matched residual cells/time bins in corr(CIP(t), V3A(t+lag)); '
                            'negative lag means V3A leads. Compute graph errors before averaging.',
                   terminal_delivery='Sum of delayed terminal conductance jumps over the entire simulator run including '
                                     'burn-in, averaged per simulated trial and recipient observed unit; nS jump sum, not '
                                     'energy. For both directions the two recipient-area averages are summed.',
                   interpretation='Descriptive frozen-graph counterfactual on previously analyzed folds. '
                                  'Graph instances and folds are not independent biological replicates. '
                                  'Residual correlation is a population dependence statistic and cannot identify a connection.',
                   contrasts=results, graphs=rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_json(OUT, payload)
    print(json.dumps({arm: result['active_removed'] for arm, result in results.items()}, indent=2))


if __name__ == '__main__':
    main()
