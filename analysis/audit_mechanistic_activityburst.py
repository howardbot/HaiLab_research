"""Verify activity-dependent dendritic gates and exact effective-branch routing."""

import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

import audit_mechanistic_stateburst as prior_audit
from audit_mechanistic_stateburst import (
    CONSTANTS, MARGINS, PREFIXES, Parameters, area_trajectory, balanced_weights, check_stage_rows,
    close, csv_check, event_stats, events, exact, fine_arrays, journal_path, pre_dendritic_base,
    rate, raw_reports, read_json, recording_reference, recruitment_dynamics, sha, stage_weights,
    verify_no_cross_edges,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/mechanistic_activityburst_audit'
MODES = ('inherited_control', 'stateburst_diagnostic', 'activityburst_candidate', 'effective_selected')
ACTIVITY_TAU_S = .120
ACTIVITY_HALF_HZ = 11.
FACILITATION_FLOOR = .05


def exact_activity_dynamics(archive, prefix, result, parameters, replay_noise):
    """Reconstruct the causal slow own-spike trace, its gain and gate output."""
    def get(key):
        return archive[prefix + key]

    dt = parameters.dt_s
    steps = int(round((parameters.end_s - parameters.start_s) / dt))
    targets = get('dendritic_target_units')
    trials = int(get('n_trials'))
    observed = len(get('network_observed_area'))
    step, trial, unit = result
    own = np.isin(unit, targets)
    cell = trial[own].astype(np.int64) * observed + unit[own]
    end = step[own]
    order = np.lexsort((end, cell))
    ordered_cell, ordered_end = cell[order], end[order]
    own_key = ordered_cell * (steps + 1) + ordered_end
    assert np.all(np.diff(own_key) > 0)
    jump = -np.expm1(-dt / ACTIVITY_TAU_S) / dt
    decay = np.exp(-dt / ACTIVITY_TAU_S)
    after = np.zeros(len(order))
    final_activity = np.zeros((trials, observed))
    boundaries = np.r_[0, np.flatnonzero(np.diff(ordered_cell)) + 1, len(order)]
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi == lo:
            continue
        clock = ordered_end[lo:hi] * dt / ACTIVITY_TAU_S
        # Exact independent exponential sum over earlier same-cell ENDs.
        after[lo:hi] = jump * np.cumsum(np.exp(clock)) * np.exp(-clock)
        final_activity.flat[ordered_cell[lo]] = after[hi - 1] * np.exp(-(steps - ordered_end[hi - 1]) * dt / ACTIVITY_TAU_S)
    close(get('dendritic_activity_final_hz'), final_activity[:, targets], 'all-trial own-spike activity')
    own0 = own & (trial == 0)
    impulse = np.zeros((steps + 1, len(targets)))
    impulse[step[own0], np.searchsorted(targets, unit[own0])] = jump
    activity = lfilter([1.], [1., -decay], impulse, axis=0)
    trace_steps = np.rint((get('trace_times_s') - parameters.start_s) / dt).astype(int)
    close(get('dendritic_activity_trace_hz'), activity[trace_steps], 'first-trial START slow activity')

    rs, rt, ru = (get('dendritic_recruitment_' + key) for key in ('step', 'trial', 'unit'))
    rec_keys = (rt.astype(np.int64) * observed + ru) * (steps + 1) + rs
    at_event = np.searchsorted(own_key, rec_keys)
    exact(own_key[at_event], rec_keys, 'recorded recruitment keys')
    current = np.maximum((after[at_event] - jump) / decay, 0.)
    close(get('dendritic_recruitment_activity_hz'), current, 'pre-spike slow state, excluding recruited END spike')
    gain = FACILITATION_FLOOR + (1. - FACILITATION_FLOOR) / (
        1. + (ACTIVITY_HALF_HZ / np.maximum(current, 1e-12)) ** 5)
    saved_strength = get('dendritic_recruitment_strength')
    ratio = saved_strength / gain
    assert np.all((ratio >= CONSTANTS['RECRUITMENT_MIN'] - 1e-12) & (ratio <= 1. + 1e-12))
    if not replay_noise:
        return

    # Preserve immutable output times. Replay only the paired private RNG
    # stream and its causal projection into recruit/no-recruit decisions.
    rng = np.random.default_rng(int(get('simulation_seed')))
    private = rng.normal(size=(trials, observed))
    rng.normal(size=(trials, 1))
    rho = np.exp(-dt / parameters.noise_tau_s)
    sigma = np.sqrt(1. - rho * rho)
    last = np.full((trials, observed), -1, dtype=int)
    actual = dict(zip(rec_keys.tolist(), range(len(rec_keys))))
    bounds = np.searchsorted(end, np.arange(steps + 2))
    own_trials, own_units = trial[own], unit[own]
    for k in range(steps):
        private = rho * private + sigma * rng.normal(size=private.shape)
        rng.normal(size=(trials, 1))
        t, u = (x[bounds[k + 1]:bounds[k + 2]] for x in (own_trials, own_units))
        previous = last[t, u]
        readiness = np.where(previous >= 0, -np.expm1(-(k - previous) * dt / CONSTANTS['READINESS_TAU_S']), 1.)
        drive = private[t, u] - CONSTANTS['DRIVE_THRESHOLD']
        keep = (readiness >= CONSTANTS['READINESS_THRESHOLD']) & (drive >= 0.)
        indices = [(int(a) * observed + int(b)) * (steps + 1) + k + 1 for a, b in zip(t[keep], u[keep])]
        if indices:
            saved = np.asarray([actual.pop(key) for key in indices])
            base = CONSTANTS['RECRUITMENT_MIN'] + (1. - CONSTANTS['RECRUITMENT_MIN']) * (
                -np.expm1(-drive[keep] / CONSTANTS['DRIVE_SCALE']))
            close(saved_strength[saved], base * gain[saved], 'full OU, recovery and slow-state recruitment replay')
            last[t[keep], u[keep]] = k + 1
    assert not actual


def previous_inputs(fit, stage):
    if stage == 'inner':
        selected = json.loads(str(fit['matching_trajectory_json']))['selected']
        candidate = selected['archive_path'], selected['archive_sha256']
        target = candidate if bool(fit['promotion_pass']) else (
            str(fit['inner_comparator_archive_paths'][0]), str(fit['inner_comparator_archive_sha256'][0]))
        branches = target, candidate
    else:
        keys = ('train_archive_paths', 'train_archive_sha256') if stage == 'train' else ('archive_paths', 'archive_sha256')
        branches = [(str(fit[keys[0]][i]), str(fit[keys[1]][i])) for i in (3, 2)]
    for filename, digest in branches:
        assert sha(filename) == digest
    return [Path(file) for file, _ in branches], [digest for _, digest in branches]


def untuned_sources(fit):
    prior = Path(str(fit['parent_mixed_fit_path']))
    assert sha(prior) == str(fit['parent_mixed_fit_sha256'])
    with np.load(prior, allow_pickle=False) as z:
        return pre_dendritic_base(z)


def audit_raw(path, digest, parameters, effective_source, comparison_source, base_source,
              model_source, inspect_states=False, replay_noise=False):
    path = Path(path)
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    assert journal['provenance']['source_sha256'][str(model_source)] == sha(model_source)
    reports = []
    reconstructed_events = 0
    with (np.load(path, allow_pickle=False) as z, np.load(comparison_source, allow_pickle=False) as comparison,
          np.load(base_source, allow_pickle=False) as base):
        stage = str(z['stage'])
        setting = json.loads(str(z['setting_json']))
        assert journal['provenance']['stage'] == stage and journal['provenance']['setting'] == setting
        assert str(z['parent_effective_stage_archive_path']) == str(effective_source)
        assert str(z['parent_effective_stage_archive_sha256']) == sha(effective_source)
        offsets = np.asarray(setting['dc_offsets_pa'])
        assert offsets.shape == (2,) and np.all(np.isfinite(offsets)) and np.all(abs(offsets) <= 120.)
        for key in ('sim_conditions', 'sim_groups', 'sim_weights', 'graph_seeds', 'simulation_seeds'):
            exact(z[key], comparison[key], 'shared pairing ' + key)
        weights = balanced_weights(z)
        for g in (0, 1):
            prefix = f'{PREFIXES[stage]}{g}_'
            area = z['area']
            inhibitory = z[prefix + 'network_inhibitory']
            assert str(z[prefix + 'dendritic_mode']) == 'activityburst'
            exact(z[prefix + 'network_readout_indices'], np.arange(len(area)), 'observed readout identity')
            for key in ('area', 'inhibitory', 'active_weights_exc_ns', 'active_weights_inh_ns', 'readout_indices',
                        'graph_seed', 'channel_delays_s', 'visual_current_exc_pa', 'visual_current_inh_pa'):
                exact(z[prefix + 'network_' + key], comparison[prefix + 'network_' + key], 'retained graph ' + key)
            verify_no_cross_edges(z, prefix, area)
            additional = np.zeros(len(inhibitory))
            additional[:len(area)] = (~inhibitory[:len(area)]) * offsets[area]
            close(z[prefix + 'additional_dc_by_unit_pa'], additional, 'DC applied only to observed E')
            original = base[prefix + 'network_baseline_current_pa'].copy()
            delta_key = prefix + 'additional_dc_by_unit_pa'
            if delta_key in base:
                original -= base[delta_key]
            close(z[prefix + 'network_baseline_current_pa'], original + additional, 'frozen soma input plus bounded DC')
            result = events(z, prefix)
            reports.append(event_stats(result, area, inhibitory, parameters, weights))
            if inspect_states:
                for key in ('private_noise_trace', 'noise_trace', 'state_global_trace', 'state_regional_trace'):
                    exact(z[prefix + key], comparison[prefix + key], 'paired noise trace ' + key)
                constants = dict(CONSTANTS, RECRUITMENT_MIN=CONSTANTS['RECRUITMENT_MIN'] * FACILITATION_FLOOR)
                reconstructed_events += recruitment_dynamics(z, prefix, result, parameters, constants, False)
                exact_activity_dynamics(z, prefix, result, parameters, replay_noise and g == 0)
        for key, value in fine_arrays(reports).items():
            close(z['graph_pre_fine_' + key], value, 'saved raw fine interval ' + key)
        close(z['observed_e_pre_rates_hz'], rate(reports), 'saved raw observed E PRE rates')
    return dict(reports=reports, setting=setting, reconstructed_events=reconstructed_events, archive=path)


def audit_case(path, digest, inventory, parent_manifest, model_source, inspect_states, replay_noise):
    assert sha(path) == digest
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == digest
    with np.load(path, allow_pickle=False) as fit:
        p = Parameters(**json.loads(str(fit['parameters_json'])))
        previous = Path(str(fit['parent_stateburst_fit_path']))
        assert sha(previous) == parent_manifest['output_fit_sha256'][previous.name] == str(fit['parent_stateburst_fit_sha256'])
        with np.load(previous, allow_pickle=False) as old:
            former = {stage: previous_inputs(old, stage) for stage in ('inner', 'train', 'outer')}
            bases = untuned_sources(old)
            initial_slope = old['matching_initial_control_slope_hz_per_pa']
            incumbent_offsets = old['stateburst_dc_offsets_pa']
            for key in ('area', 'readout_indices', 'train_rows', 'test_rows', 'inner_fit_rows', 'inner_val_rows',
                        'sim_weights', 'sim_train_weights', 'inner_simulation_seeds', 'real_outer_fastburst_json',
                        'real_training_fastburst_json', 'real_outer_fine_json', 'real_training_fine_json'):
                exact(fit[key], old[key], 'frozen parent ' + key)
        exact(fit['variant_names'], MODES, 'public arms')
        exact(fit['fine_band_edges_ms'], [2., 3., 4., 5.], 'three locked timing bands')
        assert json.loads(str(fit['guard_margins_json'])) == MARGINS
        close(fit['matching_initial_control_slope_hz_per_pa'], initial_slope, 'frozen initial rate slopes')
        initial_offsets = fit['matching_initial_dc_offsets_pa']
        exact(initial_offsets, incumbent_offsets, 'initial DC from prior validated INNER offset')
        real = {stage: recording_reference(fit, stage) for stage in former}
        comp = {stage: [raw_reports(file, stage, p, stage_weights(fit, stage)) for file in paths]
                for stage, (paths, _) in former.items()}
        paths, digests = former['inner']
        exact(fit['inner_comparator_archive_paths'], list(map(str, paths)), 'actual INNER comparator paths')
        exact(fit['inner_comparator_archive_sha256'], digests, 'actual INNER comparator hashes')
        raw_paths = list(map(str, fit['inner_archive_paths']))
        probes = [audit_raw(name, inventory[name], p, *paths, bases['inner'], model_source) for name in raw_paths]
        targets = rate(comp['inner'][0]).mean(0)
        close(fit['matching_control_target_e_pre_rates_hz'], targets, 'cached effective raw INNER target')
        trajectory = json.loads(str(fit['matching_trajectory_json']))
        chosen = area_trajectory(probes, trajectory['history'], targets, initial_offsets, initial_slope)
        assert chosen == int(trajectory['selected_probe_index'])
        assert str(probes[chosen]['archive']) == trajectory['selected']['archive_path']
        selected = probes[chosen]['setting']['dc_offsets_pa']
        exact(fit['activityburst_dc_offsets_pa'], selected, 'selected INNER offset')
        with np.load(probes[chosen]['archive'], allow_pickle=False) as z:
            inner_coarse = json.loads(str(z['direct_reference_json']))
            for key, value in real['inner'].items():
                close(z['real_pre_fine_' + key], value, 'MAT-independent fine INNER target')
        inner = [*comp['inner'], probes[chosen]['reports']]
        inner_ok = check_stage_rows(json.loads(str(fit['inner_statistics_json'])), inner, real['inner'], inner_coarse)
        promoted = bool(fit['promotion_pass'])
        reconstructed = 0
        for stage, scope, key, hash_key in (('train', 'training', 'train_archive_paths', 'train_archive_sha256'),
                                             ('outer', 'outer', 'archive_paths', 'archive_sha256')):
            paths, digests = former[stage]
            exact(fit[key][:2], list(map(str, paths)), 'frozen cached comparator sources')
            exact(fit[hash_key][:2], digests, 'frozen cached comparator hashes')
            candidate = str(fit[key][2])
            raw_paths.append(candidate)
            assert str(fit[hash_key][2]) == inventory[candidate]
            output = audit_raw(candidate, inventory[candidate], p, *paths, bases[stage], model_source,
                               inspect_states=inspect_states and stage == 'outer',
                               replay_noise=replay_noise and stage == 'outer')
            reconstructed += output['reconstructed_events']
            exact(output['setting']['dc_offsets_pa'], selected, 'fixed INNER offsets in TRAIN/OUTER')
            draws = [*comp[stage], output['reports']]
            expected_use = 2 if promoted else 0
            assert str(fit[key][-1]) == str(fit[key][expected_use]) == str(fit[f'effective_{stage}_archive_path'])
            assert sha(str(fit[key][-1])) == str(fit[f'effective_{stage}_archive_sha256'])
            draws.append(draws[expected_use])
            for metric in ('probability', 'density', 'interval_count'):
                saved = json.loads(str(fit[f'real_{scope}_fine_json']))['pre_fine_' + metric]
                close(saved, real[stage][metric], 'independent MAT fine ' + metric)
                actual = [fine_arrays(arm)[metric] for arm in draws]
                close(fit[f'all_{scope}_pre_fine_{metric}'], actual, f'independent raw {scope} {metric}')
            close(fit[f'all_{scope}_observed_e_pre_rates_hz'], [rate(arm) for arm in draws], 'public observed-E PRE rates')
            if stage == 'train':
                coarse = json.loads(str(fit['real_training_fastburst_json']))
                train_ok = check_stage_rows(json.loads(str(fit['final_training_statistics_json'])), draws[:3], real[stage], coarse)
            else:
                for i, arm in enumerate(draws):
                    fine = fine_arrays(arm)['probability']
                    mae = abs(fine - real[stage]['probability']).mean((1, 2))
                    for g, row in enumerate(journal['result']['outer'][i*2:i*2+2]):
                        assert row['model'] == MODES[i]
                        close(row['pre_fine_mae'], mae[g], 'public OUTER PRE fine MAE')
        assert promoted == (inner_ok and train_ok)
        assert inner_ok == bool(fit['inner_activityburst_eligible'])
        assert train_ok == bool(fit['train_activityburst_eligible'])
        assert set(raw_paths) == set(journal['archive_sha256'])
        for name, digest in journal['archive_sha256'].items():
            assert inventory[name] == digest
        return dict(pair=str(fit['pair']), fold=int(fit['fold']), promotion=promoted, inner_eligible=inner_ok,
                    train_eligible=train_ok, number_of_probes=len(probes), state_events_audited=reconstructed), raw_paths, journal['result']


def main():
    import mechanistic_activityburst_experiment as experiment

    model_source = Path(experiment.engine.__file__)
    folder = experiment.OUT
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    assert manifest['status'] == 'complete' and manifest['script_sha256'] == sha(experiment.__file__)
    assert manifest['input_sha256'][str(model_source)] == sha(model_source)
    for name in ('ACTIVITY_TAU_S', 'ACTIVITY_HALF_HZ', 'FACILITATION_FLOOR'):
        assert float(getattr(experiment.engine, name)) == globals()[name]
    for name, value in CONSTANTS.items():
        if hasattr(experiment.engine, name):
            assert float(getattr(experiment.engine, name)) == value
    provenance = folder / 'execution_provenance.json'
    assert read_json(provenance) == {key: manifest[key] for key in ('script_sha256', 'input_sha256')}
    ancestor_manifest = read_json(experiment.previous.OUT / 'manifest.json')
    inventory = {str(folder / name): digest
                 for key in ('inner_output_sha256', 'train_output_sha256', 'raw_output_sha256')
                 for name, digest in manifest[key].items()}
    fits = manifest['output_fit_sha256']
    tables = {key: [] for key in ('inner_candidates', 'matching_probes', 'final_training', 'outer_metrics', 'selection')}
    cases, audited = [], set()
    for i, pair in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            name = f'{"_".join(pair)}_fold{fold}_fit.npz'
            case, archives, result = audit_case(folder / name, fits[name], inventory, ancestor_manifest, model_source,
                                                 inspect_states=fold == 0, replay_noise=i == 3 and fold == 0)
            cases.append(case)
            audited.update(archives)
            tables['selection'].append(result['choice'])
            for key in ('inner_candidates', 'matching_probes', 'final_training'):
                tables[key].extend(result[key])
            tables['outer_metrics'].extend(result['outer'])
            print(json.dumps(dict(status='activityburst_case_pass', **case)), flush=True)
    assert len(cases) == len(fits) == 16 and audited == set(inventory)
    assert 2 * len(inventory) == manifest['actual_network_runs']
    for key, rows in tables.items():
        csv_check(folder / (key + '.csv'), rows)

    inputs = dict(inventory)
    inputs.update({str(folder / name): digest for name, digest in fits.items()})
    for path in tuple(inputs):
        sidecar = journal_path(Path(path))
        inputs[str(sidecar)] = sha(sidecar)
    for path in (manifest_path, provenance, *[folder / (key + '.csv') for key in tables]):
        inputs[str(path)] = sha(path)
    summary = dict(all_checks_passed=True, fits=len(cases), raw_archives=len(inventory), physical_runs=2 * len(inventory),
                   representative_physics_graphs=8, full_private_rng_replays=1,
                   state_events_audited=sum(c['state_events_audited'] for c in cases),
                   promotion_count=sum(c['promotion'] for c in cases),
                   inner_eligible=sum(c['inner_eligible'] for c in cases),
                   train_eligible=sum(c['train_eligible'] for c in cases), cases=cases,
                   csv_rows={key: len(rows) for key, rows in tables.items()},
                   source_sha256={str(path): sha(path) for path in (
                       __file__, model_source, experiment.__file__, prior_audit.__file__)},
                   input_sha256=inputs,
                   scope='Independent original MAT and simulated PRE timing bands and E rates, fixed graph and bounded E DC, '
                         'rate-only probes, both train gates, exact cached diagnostic and effective source maps. '
                         'Eight representative OUTER graphs check causal slow own-spike activity, gated amplitudes, '
                         'readiness, NaP, bAP, axial and soma currents. One sparse-pair graph replays private-noise gating '
                         'and amplified recruitment on frozen spikes. Other collateral gate metrics use persisted values.')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'final_audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: summary[key] for key in ('all_checks_passed', 'fits', 'raw_archives', 'physical_runs',
                       'representative_physics_graphs', 'full_private_rng_replays', 'promotion_count')}), flush=True)


if __name__ == '__main__':
    main()
