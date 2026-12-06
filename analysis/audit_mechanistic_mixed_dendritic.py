"""Independent checks of mixed dendrite assignments, rates and saved state."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_adaptation import close, exact
from audit_mechanistic_fastburst import MARGINS, burst
from audit_mechanistic_firstlatency_cases import csv_check
from mechanistic_lif import Parameters


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/mechanistic_mixed_dendritic_audit'
ENGINE_SOURCE = ROOT / 'analysis/mechanistic_mixed_dendritic_model.py'
SEED_OFFSET = 93000001
PREFIXES = {'inner': 'graph', 'train': 'train_graph', 'outer': 'outer_graph'}
MODES = ('inherited_control', 'geometry_matched_passive', 'all_active_diagnostic',
         'mixed_candidate', 'effective_selected')


@lru_cache(maxsize=None)
def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def events(archive, prefix):
    return tuple(archive[prefix + 'spike_' + name] for name in ('step', 'trial', 'unit'))


def unit_groups(areas, inhibitory, graph_seed):
    """Independently reconstruct the declared observed-E assignment."""
    eligible = ~inhibitory[:len(areas)]
    children = np.random.SeedSequence([graph_seed, SEED_OFFSET]).spawn(2)
    assigned = np.full(len(inhibitory), -1, dtype=int)
    for region, child in enumerate(children):
        region_e = np.flatnonzero(eligible & (areas == region))
        assert len(region_e) >= 2
        n_active = (len(region_e) + 1) // 2
        assert 1 <= n_active < len(region_e)
        active = np.random.Generator(np.random.PCG64(child)).choice(region_e, n_active, replace=False)
        assigned[region_e] = 0
        assigned[active] = 1
    groups = np.array([[(assigned[:len(areas)] == is_active) & (areas == region)
                       for is_active in (0, 1)] for region in (0, 1)])
    return groups, assigned


def raw_metrics(result, areas, groups, weights, parameters):
    """Weighted same-cell intervals and PRE rates directly from integer event steps."""
    step, trial, unit = result
    dt, start = parameters.dt_s, parameters.start_s
    pre_first = round((-.25 - start) / dt)
    pre_last = round(-start / dt)
    take = (unit < len(areas)) & (step >= pre_first) & (step < pre_last)
    u, t, s = unit[take], trial[take], step[take]
    by_unit = np.bincount(u, weights=weights[t], minlength=len(areas)) / .25
    n = groups.sum(2)
    type_rates = (groups @ by_unit) / n
    pooled = (groups.sum(1) @ by_unit) / n.sum(1)
    order = np.lexsort((s, u, t))
    u, t, s = u[order], t[order], s[order]
    within = (u[1:] == u[:-1]) & (t[1:] == t[:-1])
    gap = np.diff(s)[within]
    region = areas[u[1:][within]]
    wg = weights[t[1:][within]]
    denominator = np.bincount(region, weights=wg, minlength=2)
    assert np.all(denominator > 0)
    take25 = (gap >= round(.002 / dt)) & (gap < round(.005 / dt))
    take10 = gap < round(.010 / dt)
    assert np.all(gap >= int(np.ceil(parameters.refractory_s / dt - 1e-12)))
    count25 = np.bincount(region[take25], weights=wg[take25], minlength=2)
    count10 = np.bincount(region[take10], weights=wg[take10], minlength=2)
    return dict(type_count=n, type_rate=type_rates, pooled_rate=pooled, band25=count25 / denominator,
                short10=count10 / denominator, density25=count25 / (.25 * np.bincount(areas)))


def dendritic_physics(archive, prefix, result, areas, inhibitory, labels, parameters):
    """Check masked NaP, same-event bAP, axial and soma current identities."""
    def get(key):
        return archive[prefix + key]

    targets = np.flatnonzero(~inhibitory[:len(areas)])
    exact(get('dendritic_target_units'), targets, 'two-compartment E targets')
    exact(get('dendritic_regenerative_mask'), labels[targets] == 1, 'target-space NaP enable flags')
    voltage = get('dendritic_voltage_trace_mv')
    h = get('dendritic_availability_trace')
    nap = get('dendritic_nap_trace_ns')
    assert np.all(np.isfinite(voltage)) and np.all((0 <= h) & (h <= 1))
    expected = np.where(labels[targets][None, :] == 1,
                        55. / (1. + np.exp(-(voltage + 43.) / 3.)) * h, 0.)
    close(nap, expected, 'NaP active mask', atol=1e-12)
    soma = get('voltage_trace_mv')[:, targets]
    axial = get('dendritic_axial_to_soma_trace_pa')
    atol = 28. * np.abs(np.spacing(soma)) * .5 + 1e-9
    assert np.all(abs(axial - 28. * (voltage - soma)) <= atol)
    step, trial, unit = result
    steps = round((parameters.end_s - parameters.start_s) / parameters.dt_s)
    saved = np.rint((get('trace_times_s') - parameters.start_s) / parameters.dt_s).astype(int)
    events0 = (trial == 0) & np.isin(unit, targets)
    impulses = np.zeros((steps + 1, len(targets)))
    np.add.at(impulses, (step[events0], np.searchsorted(targets, unit[events0])), 20.)
    expected = lfilter([1.], [1., -np.exp(-parameters.dt_s / .00045)], impulses, axis=0)
    close(get('dendritic_bap_trace_ns'), expected[saved], 'bAP own END-to-START recurrence', atol=1e-10)
    for last, trace in (('voltage_mv', voltage), ('availability', h)):
        exact(get('dendritic_final_' + last)[0], trace[-1], 'first trial saved endpoint')
    expected_current = (get('network_baseline_current_pa') + get('visual_current_trace_pa') +
                        parameters.noise_sd_pa * get('noise_trace') - get('adaptation_trace_pa') +
                        get('feedback_fast_trace_pa') - get('feedback_slow_trace_pa'))
    expected_current[:, targets] += axial
    np.testing.assert_allclose(get('current_trace_pa')[:-1], expected_current[:-1], atol=2e-4, rtol=2e-6)


def verify_no_cross_edges(archive, prefix, areas):
    cross = areas[:, None] != areas[None, :]
    nobs = len(areas)
    for key in ('active_weights_exc_ns', 'active_weights_inh_ns'):
        weights = archive[prefix + 'network_' + key]
        assert np.all(weights[..., :nobs, :nobs][..., cross] == 0.)


def balanced_weights(archive):
    return burst.first.weights(archive['sim_conditions'], archive['sim_groups'], archive['sim_weights'])


def journal_path(path):
    return path.with_name(path.name.replace('_raw.npz', '_journal.json').replace('_fit.npz', '_journal.json'))


def audit_raw(path, expected_sha256, parameters, original_path, verify_physics):
    """Check every draw's assignment, frozen route, DC and PRE spike metrics."""
    path = Path(path)
    assert sha(path) == expected_sha256
    journal = read_json(journal_path(path))
    assert journal['output_sha256'] == expected_sha256
    with np.load(path, allow_pickle=False) as z, np.load(original_path, allow_pickle=False) as original:
        areas = z['area']
        stage = str(z['stage'])
        setting = json.loads(str(z['setting_json']))
        assert journal['provenance']['stage'] == stage
        assert journal['provenance']['setting'] == setting
        assert journal['provenance']['source_sha256'][str(ENGINE_SOURCE)] == sha(ENGINE_SOURCE)
        offsets = np.asarray(setting['subtype_dc_offsets_pa'], float)
        assert offsets.shape == (2, 2) and np.all(np.isfinite(offsets)) and np.all(abs(offsets) <= 120.)
        for key in ('sim_conditions', 'sim_groups', 'sim_weights', 'graph_seeds', 'simulation_seeds'):
            exact(z[key], original[key], f'frozen {stage} {key}')
        weights = balanced_weights(z)
        reports = []
        for graph in (0, 1):
            prefix = f'{PREFIXES[stage]}{graph}_'
            inhibitory = z[prefix + 'network_inhibitory']
            seed = int(z[prefix + 'network_graph_seed'])
            groups, labels = unit_groups(areas, inhibitory, seed)
            exact(z[prefix + 'mixed_subtype_labels'], labels, 'locked graph-seeded active/passive labels')
            exact(z[prefix + 'dendritic_active_units'], np.flatnonzero(labels == 1), 'engine mask')
            assert int(z[prefix + 'dendritic_mask_seed_offset']) == SEED_OFFSET
            for key in ('area', 'inhibitory', 'active_weights_exc_ns', 'active_weights_inh_ns',
                        'readout_indices', 'graph_seed', 'channel_delays_s',
                        'visual_current_exc_pa', 'visual_current_inh_pa'):
                exact(z[prefix + 'network_' + key], original[prefix + 'network_' + key],
                      f'frozen network {key}')
            verify_no_cross_edges(z, prefix, areas)
            group_offsets = np.zeros(len(labels))
            group_offsets[:len(areas)] = np.einsum('ac,acu->u', offsets, groups)
            close(z[prefix + 'additional_dc_by_unit_pa'], group_offsets, 'assigned subtype/DC only')
            # Original path is a pre-mixed baseline. Any previously assigned
            # dendritic compensation is removed to reconstruct the base.
            baseline = original[prefix + 'network_baseline_current_pa'].copy()
            extra_key = prefix + 'additional_dc_by_unit_pa'
            if extra_key in original:
                baseline -= original[extra_key]
            close(z[prefix + 'network_baseline_current_pa'], baseline + group_offsets,
                  'mixed baseline equals pre-dendritic baseline plus locked subtype offsets')
            result = events(z, prefix)
            reports.append(raw_metrics(result, areas, groups, weights, parameters))
            if verify_physics:
                dendritic_physics(z, prefix, result, areas, inhibitory, labels, parameters)
        saved = journal['result']['row']
        close(saved['observed_e_pre_rates_hz'], [r['pooled_rate'] for r in reports], 'raw weighted E PRE rate')
        close(saved['subtype_pre_rates_hz'], [r['type_rate'] for r in reports], 'raw weighted subtype PRE rates')
        close(saved['graph_pre_band25_probability'], [r['band25'] for r in reports], 'raw PRE 2–5 ms probability')
        close(saved['graph_pre_band25_density'], [r['density25'] for r in reports], 'raw PRE 2–5 ms density')
        return dict(reports=reports, setting=setting, row=saved, stage=stage, raw_path=str(path))


def control_draws(path, stage, parameters, weights=None):
    """Measure matched-mask comparator rates without relying on persisted rates."""
    with np.load(path, allow_pickle=False) as z:
        if weights is None:
            weights = balanced_weights(z)
        prefix = PREFIXES[stage]
        result = []
        for g in (0, 1):
            graph = f'{prefix}{g}_'
            areas = z[graph + 'network_observed_area']
            inhibitory = z[graph + 'network_inhibitory']
            mask, _ = unit_groups(areas, inhibitory, int(z[graph + 'network_graph_seed']))
            result.append(raw_metrics(events(z, graph), areas, mask, weights, parameters))
    return result


def rate_stats(draws):
    return np.array([r['pooled_rate'] for r in draws]), np.array([r['type_rate'] for r in draws])


def gate(control, candidate, pooled_delta, subtype_delta, primary_margin=.01):
    """Independently reapply the prespecified advancement gate."""
    return bool(np.all(abs(pooled_delta) <= 1. + 1e-10)
                and np.all(abs(subtype_delta) <= 2. + 1e-10)
                and all(candidate[k] for k in ('relative_rate_guard_pass', 'fano_valid', 'fano_guard_pass',
                                               'dependency_valid', 'shape_valid', 'direct_timing_valid'))
                and all(np.isfinite([candidate[k], control[k]]).all()
                        and candidate[k] <= control[k] + limit + 1e-10 for k, limit in MARGINS.items())
                and candidate['pre_isi10_mae'] <= control['pre_isi10_mae'] + primary_margin + 1e-10
                and control['pre_band25_mae'] - candidate['pre_band25_mae'] > 1e-10)


def worst_normalized_error(pooled_delta, subtype_delta):
    return max(float(np.max(abs(pooled_delta))), float(np.max(abs(subtype_delta)) * .5))


def independent_correction(offsets, current, target, previous, initial_slope):
    if previous is None:
        used_slope = initial_slope
    else:
        last_offsets, last_rates = previous
        delta = offsets - last_offsets
        secant = np.divide(current - last_rates, delta, where=abs(delta) >= 1.,
                           out=np.full((2, 2), np.nan))
        used_slope = np.where(np.isfinite(secant) & (secant >= .025), secant, initial_slope)
    return np.clip(offsets + (target - current) / used_slope, -120., 120.), used_slope


def previous_sources(fit):
    """Choose old cached anchors on their actual physical source paths."""
    for raw_path in fit['inner_archive_paths']:
        path = Path(str(raw_path))
        j = read_json(journal_path(path))
        if j['result']['setting']['name'] == 'inherited_control':
            inner_fallback = path
            break
    else:
        raise AssertionError('Former fit has no inherited INNER raw archive')
    if bool(fit['promotion_pass']):
        previous = json.loads(str(fit['matching_trajectories_json']))
        active = next(p for p in previous if p['mode'] == 'active')
        inner_effective = Path(active['selected']['archive_path'])
    else:
        inner_effective = inner_fallback
    prior_arms = json.loads(str(fit['matching_trajectories_json']))
    return (
        dict(inner=[inner_effective, *[Path(p['selected']['archive_path']) for p in prior_arms]],
             train=[Path(str(fit['train_archive_paths'][i])) for i in (3, 1, 2)],
             outer=[Path(str(fit['archive_paths'][i])) for i in (3, 1, 2)]),
        inner_fallback,
    )


def audit_trajectory(probes, history, target_pooled, target_subtype, initial_offsets, initial_slope):
    assert 1 <= len(probes) == len(history) <= 3
    offsets = initial_offsets
    initial = np.broadcast_to(initial_slope[:, None], (2, 2))
    previous = None
    keys = []
    for index, (probe, row) in enumerate(zip(probes, history)):
        setting = probe['setting']
        assert setting['probe_index'] == row['probe_index'] == index
        pooled, rates = rate_stats(probe['reports'])
        pooled = pooled.mean(0) - target_pooled
        rates = rates.mean(0)
        residual = rates - target_subtype
        proposal, slope = independent_correction(offsets, rates, target_subtype, previous, initial)
        error = worst_normalized_error(pooled, residual)
        keys.append((error, np.linalg.norm(offsets), index))
        matched = error <= 1. + 1e-10
        close(setting['subtype_dc_offsets_pa'], offsets, 'the next physical rate probe')
        close(row['subtype_dc_offsets_pa'], offsets, 'frozen rate-only trajectory')
        close(row['mean_subtype_pre_rates_hz'], rates, 'trajectory raw subtype PRE rates')
        close(row['residual_hz'], residual, 'trajectory subtype residual')
        close(row['pooled_residual_hz'], pooled, 'trajectory pooled residual')
        close(row['slope_hz_per_pa'], slope, 'trajectory slope')
        close(row['proposed_subtype_dc_offsets_pa'], proposal, 'subtype bounded offset correction')
        assert bool(row['matched']) == matched
        complete = matched or index == 2 or np.array_equal(proposal, offsets)
        assert complete == (index == len(probes) - 1)
        previous = (offsets, rates)
        offsets = proposal
    return min(keys)[2]


def check_gate_rows(rows, comparator, candidate, band_reference, isi_reference):
    source_rows = [*comparator, candidate]
    control_pooled, control_types = rate_stats(comparator[0])
    flags = []
    for row, draws in zip(rows, source_rows):
        pooled, types = rate_stats(draws)
        dp, dt = (pooled - control_pooled).mean(0), (types - control_types).mean(0)
        close(row['e_pre_rate_residual_hz'], dp, 'gate E residual')
        close(row['subtype_pre_rate_residual_hz'], dt, 'gate subtype residual')
        close(row['pre_band25_mae'], np.mean(abs(np.array([r['band25'] for r in draws]) - band_reference)),
              'gate PRE 2–5 ms metric')
        close(row['pre_isi10_mae'], np.mean(abs(np.array([r['short10'] for r in draws]) - isi_reference)),
              'gate PRE <10 ms metric')
        flag = gate(rows[0], row, dp, dt)
        assert flag == bool(row['eligible'])
        flags.append(flag)
    return flags[-1]


def audit_case(path, digest, raw_inventory, parent_inventory, sampled_physics):
    assert sha(path) == digest
    j = read_json(journal_path(path))
    assert j['output_sha256'] == digest
    with np.load(path, allow_pickle=False) as f:
        parent = Path(str(f['parent_dendritic_fit_path']))
        assert sha(parent) == parent_inventory[parent.name] == str(f['parent_dendritic_fit_sha256'])
        p = Parameters(**json.loads(str(f['parameters_json'])))
        with np.load(parent, allow_pickle=False) as old:
            former_paths, inner_fallback = previous_sources(old)
            prior_inner_digests = dict(zip(map(str, old['inner_archive_paths']), map(str, old['inner_archive_sha256'])))
            prior_digests = dict(inner=[prior_inner_digests[str(path)] for path in former_paths['inner']],
                                 train=[str(old['train_archive_sha256'][i]) for i in (3, 1, 2)],
                                 outer=[str(old['archive_sha256'][i]) for i in (3, 1, 2)])
            initial_offsets = old['arm_dc_offsets_pa'].T
            initial_slope = old['matching_control_slope_hz_per_pa']
            assert bool(f['parent_promotion_pass']) == bool(old['promotion_pass'])
            for key in ('train_rows', 'test_rows', 'inner_fit_rows', 'inner_val_rows', 'area',
                        'sim_conditions', 'sim_train_conditions', 'train_graph_seeds', 'test_graph_seeds',
                        'inner_simulation_seeds', 'real_outer_fastburst_json', 'real_training_fastburst_json'):
                exact(f[key], old[key], f'frozen parent {key}')
        exact(f['variant_names'], MODES, 'variant labels')
        exact(f['subtype_axis_types'], ('passive', 'active'), 'subtype axes')
        assert int(f['mask_seed_offset']) == SEED_OFFSET
        exact(f['matching_initial_subtype_dc_offsets_pa'], initial_offsets, 'prior passive/active offset initialization')
        exact(f['matching_initial_control_slope_hz_per_pa'], initial_slope, 'prior rate slope initialization')
        exact(f['inner_comparator_archive_paths'], list(map(str, former_paths['inner'])), 'cached INNER comparator sources')
        exact(f['inner_comparator_archive_sha256'], prior_digests['inner'], 'cached INNER comparator hashes')
        for stage in former_paths:
            for raw, expected in zip(former_paths[stage], prior_digests[stage]):
                assert sha(raw) == expected
        raw_paths = [str(x) for x in f['inner_archive_paths']]
        probes = [audit_raw(raw, raw_inventory[raw], p, inner_fallback, False) for raw in raw_paths]
        cached = {stage: [control_draws(raw, stage, p, stage_weights(f, stage)) for raw in paths]
                  for stage, paths in former_paths.items()}
        pooled, subtype = rate_stats(cached['inner'][0])
        close(f['matching_control_target_e_pre_rates_hz'], pooled.mean(0), 'actual cached baseline E PRE target')
        close(f['matching_control_target_subtype_pre_rates_hz'], subtype.mean(0), 'actual cached baseline subtype PRE target')
        trajectory = json.loads(str(f['matching_trajectory_json']))
        chosen = audit_trajectory(probes, trajectory['history'], pooled.mean(0), subtype.mean(0),
                                  initial_offsets, initial_slope)
        assert chosen == trajectory['selected_probe_index']
        assert probes[chosen]['raw_path'] == trajectory['selected']['archive_path']
        selected_offsets = probes[chosen]['setting']['subtype_dc_offsets_pa']
        exact(f['subtype_dc_offsets_pa'], selected_offsets, 'INNER-selected subtype DC')
        for stage, key, hash_key, scope in (('train', 'train_archive_paths', 'train_archive_sha256', 'training'),
                                             ('outer', 'archive_paths', 'archive_sha256', 'outer')):
            paths = list(map(str, f[key]))
            exact(paths[:3], list(map(str, former_paths[stage])), 'frozen physical comparator sources')
            exact(f[hash_key][:3], prior_digests[stage], 'frozen physical comparator hashes')
            assert str(f[hash_key][3]) == raw_inventory[paths[3]]
            raw = audit_raw(paths[3], raw_inventory[paths[3]], p, paths[1], sampled_physics and stage == 'outer')
            exact(raw['setting']['subtype_dc_offsets_pa'], selected_offsets, 'INNER lock held for TRAIN/OUTER')
            raw_paths.append(paths[3])
            current = [*cached[stage], raw['reports']]
            report_rates = [rate_stats(draws) for draws in current]
            close(f[f'all_{scope}_subtype_pre_rates_hz'][:4], [r[1] for r in report_rates], 'public subtype PRE rates')
            close(f[f'all_{scope}_observed_e_pre_rates_hz'][:4], [r[0] for r in report_rates], 'public E PRE rates')
            close(f[f'all_{scope}_band_probability'][:4, :, 0, :, 1],
                  [[r['band25'] for r in draws] for draws in current], 'public PRE 2–5 ms probability')
            close(f[f'all_{scope}_band_density'][:4, :, 0, :, 1],
                  [[r['density25'] for r in draws] for draws in current], 'public PRE 2–5 ms density')
            close(f[f'all_{scope}_isi_probability'][:4, :, 0, :, 3],
                  [[r['short10'] for r in draws] for draws in current], 'public PRE <10 ms probability')
            use = 3 if bool(f['promotion_pass']) else 0
            assert paths[4] == paths[use] == str(f[f'effective_{stage}_archive_path'])
            assert sha(paths[use]) == str(f[f'effective_{stage}_archive_sha256'])
            for key in ('subtype_pre_rates_hz', 'observed_e_pre_rates_hz', 'band_probability', 'isi_probability'):
                x = f[f'all_{scope}_{key}']
                exact(x[4], x[use], 'effective source array')
            with np.load(paths[3], allow_pickle=False) as z:
                masks = [z[f'{PREFIXES[stage]}{g}_mixed_subtype_labels'][:len(f['area'])] == 1 for g in (0, 1)]
                exact(f[f'{scope}_mixed_active_mask'], masks, 'public masks reference individual graphs')
            if stage == 'train':
                reference = json.loads(str(f['real_training_fastburst_json']))
                train_ok = check_gate_rows(json.loads(str(f['final_training_statistics_json'])), cached[stage], raw['reports'],
                                           np.array(reference['band_probability'])[0, :, 1],
                                           np.array(reference['isi_probability'])[0, :, 3])
        with np.load(probes[chosen]['raw_path'], allow_pickle=False) as z:
            reference = json.loads(str(z['direct_reference_json']))
        inner_ok = check_gate_rows(json.loads(str(f['inner_statistics_json'])), cached['inner'], probes[chosen]['reports'],
                                   np.array(reference['band_probability'])[0, :, 1],
                                   np.array(reference['isi_probability'])[0, :, 3])
        assert bool(f['inner_mixed_eligible']) == inner_ok and bool(f['train_mixed_eligible']) == train_ok
        assert bool(f['promotion_pass']) == (inner_ok and train_ok)
        case = dict(pair=str(f['pair']), fold=int(f['fold']), promotion=bool(f['promotion_pass']),
                    inner_eligible=inner_ok, train_eligible=train_ok, number_of_probes=len(probes))
    assert set(j['archive_sha256']) == set(raw_paths)
    for raw, digest in j['archive_sha256'].items():
        assert digest == raw_inventory[raw]
    return case, raw_paths, j['result']


def stage_weights(fit, stage):
    stem = {'inner': 'inner_sim_', 'train': 'sim_train_', 'outer': 'sim_'}[stage]
    return burst.first.weights(*(fit[stem + key] for key in ('conditions', 'groups', 'weights')))


def main():
    import mechanistic_dendritic_experiment as previous
    import mechanistic_mixed_dendritic_experiment as experiment

    folder = experiment.OUT
    manifest_path = folder / 'manifest.json'
    manifest = read_json(manifest_path)
    provenance_path = folder / 'execution_provenance.json'
    assert manifest['status'] == 'complete'
    assert manifest['script_sha256'] == sha(experiment.__file__)
    assert read_json(provenance_path) == {
        'script_sha256': manifest['script_sha256'], 'input_sha256': manifest['input_sha256'],
    }
    engine_src = str(Path(experiment.engine.__file__))
    assert sha(engine_src) == manifest['input_sha256'][engine_src]
    old = read_json(previous.OUT / 'manifest.json')
    inventory = {str(folder / name): digest
                 for key in ('inner_output_sha256', 'train_output_sha256', 'raw_output_sha256')
                 for name, digest in manifest[key].items()}
    tables = {'inner_candidates': [], 'matching_probes': [], 'final_training': [],
              'outer_metrics': [], 'selection': []}
    cases = []
    used = set()
    fit_files = manifest['output_fit_sha256']
    for pair in experiment.fit.coarse.PAIRS:
        for fold in range(4):
            name = f'{"_".join(pair)}_fold{fold}_fit.npz'
            case, inputs, result = audit_case(folder / name, fit_files[name], inventory, old['output_fit_sha256'],
                                              sampled_physics=fold == 0)
            cases.append(case)
            used.update(inputs)
            tables['selection'].append(result['choice'])
            for target, source in (('inner_candidates', 'inner_candidates'), ('matching_probes', 'matching_probes'),
                                   ('final_training', 'final_training'), ('outer_metrics', 'outer')):
                tables[target].extend(result[source])
            print(json.dumps(dict(status='mixed_dendritic_case_pass', **case)), flush=True)
    assert len(cases) == len(fit_files) == 16 and set(inventory) == used
    assert manifest['actual_network_runs'] == 2 * len(inventory)
    for name, rows in tables.items():
        csv_check(folder / f'{name}.csv', rows)

    inputs = dict(inventory)
    for name in fit_files:
        inputs[str(folder / name)] = fit_files[name]
    for path in (manifest_path, provenance_path, *[folder / f'{name}.csv' for name in tables]):
        inputs[str(path)] = sha(path)
    for path in (*inventory, *(str(folder / name) for name in fit_files)):
        journal = journal_path(Path(path))
        inputs[str(journal)] = sha(journal)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = dict(all_checks_passed=True, fits=len(cases), raw_archives=len(inventory),
                   physical_runs=2 * len(inventory), representative_physics_runs=8,
                   promotion_count=sum(c['promotion'] for c in cases),
                   inner_eligible=sum(c['inner_eligible'] for c in cases),
                   train_eligible=sum(c['train_eligible'] for c in cases),
                   cases=cases, csv_rows={k: len(v) for k, v in tables.items()},
                   source_sha256={str(Path(__file__)): sha(__file__), engine_src: sha(engine_src),
                                  experiment.__file__: sha(experiment.__file__)},
                   input_sha256=inputs,
                   scope='Independent raw PRE band fractions/densities and weighted area/subtype rates, graph-seeded masks, graph and current bounds, rate-only INNER trajectories, guard routing and exact public source attribution. Representative outer state/current checks examine two graphs for fold zero in each pair. Collateral gate values use persisted audited metrics.')
    (OUT / 'final_audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('cases', 'input_sha256')}), flush=True)


if __name__ == '__main__':
    main()
