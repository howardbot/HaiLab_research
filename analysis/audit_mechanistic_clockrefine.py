"""Independently audit the frozen 2×2 clock and refractory-time comparison."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from audit_mechanistic_coupledplateau import burst
from mechanistic_lif import Parameters
from paired_area_followup import load


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/simulation_network/mechanistic_clockrefine'
PARENT = ROOT / 'results/simulation_network/mechanistic_marginalburst'
OUTPUT = ROOT / 'results/mechanistic_clockrefine_audit/final_audit.json'
MODES = ('coarse_long', 'coarse_short', 'fine_long', 'fine_short')
FACTORS = ((.0002, .002), (.0002, .0018), (.0001, .002), (.0001, .0018))
PHASES = ((-.25, 0.), (0., .25), (.25, .5))
BANDS_S = ((.0018, .002), (.002, .0022), (.0022, .0024), (.0024, .003),
           (.003, .004), (.002, .004), (.005, .010))
FEATURES = ('sub_2', '2_to_2_2', '2_2_to_2_4', '2_4_to_3', '3_to_4', '2_to_4',
            '5_to_10', 'fast_then_slow', 'shuffled_fast_then_slow', 'rate')
FROZEN_HEADERS = ('area', 'readout_indices', 'sim_conditions', 'sim_groups', 'sim_weights',
                  'simulation_seeds', 'arrival_s', 'rise_tau_s', 'pulses_by_area_json', 'mechanism_json',
                  'dc_offsets_pa', 'inherited_dc_offsets_pa', 'feedback_jump_pa')
MATCHED_INPUTS = ('final_observed_private', 'final_hidden_private', 'final_state_global',
                  'final_state_regional', 'final_noise')


@lru_cache(maxsize=None)
def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def verify_path(path, digest):
    path = Path(path).resolve()
    if sha(path) != digest:
        raise ValueError(f'Unexpected archive or source digest: {path}')
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def edges(dt_s, intervals):
    return np.ceil(np.asarray(intervals) / dt_s - 1e-10).astype(np.int64)


def phase_counts(step, trial, unit, ntrials, nunits, weights, dt_s, origin):
    """Count adjacency on native clocks with condition-balanced trial weights."""
    serial = trial * nunits + unit
    order = np.lexsort((step, serial))
    step, serial = step[order], serial[order]
    ntotal = ntrials * nunits
    bounds = edges(dt_s, BANDS_S)
    rows = []
    for left, right in PHASES:
        lo, hi = edges(dt_s, (left - origin, right - origin))
        take = (lo <= step) & (step < hi)
        clocks = step[take]
        id_trial_unit = serial[take]
        same = id_trial_unit[1:] == id_trial_unit[:-1]
        delta = np.diff(clocks)
        later = id_trial_unit[1:]
        band_masks = [(lo_gap <= delta) & (delta < hi_gap) & same for lo_gap, hi_gap in bounds]
        gap_count = np.bincount(later[same], minlength=ntotal)
        bands = [np.bincount(later[mask], minlength=ntotal) for mask in band_masks]
        fast, slow = band_masks[-2:]
        order_count = np.bincount(later[:-1][fast[:-1] & slow[1:]], minlength=ntotal)
        shuffle = np.divide(bands[-2] * bands[-1], gap_count, out=np.zeros(ntotal), where=gap_count > 0)
        totals = np.bincount(id_trial_unit, minlength=ntotal)
        values = np.stack([*bands, order_count, shuffle, totals]).reshape(len(FEATURES), ntrials, nunits)
        rows.append(np.einsum('t,ftu->uf', weights, values) / (right - left))
    return np.stack(rows)


@lru_cache(maxsize=8)
def recording(name, digest):
    data = load(name)
    assert data['sha256'] == digest
    return data


def real_phase_density(fit):
    weights = burst.first.weights(*(fit['real_' + key] for key in ('conditions', 'groups', 'weights')))
    hashes = json.loads(str(fit['mat_sources_json']))
    results = []
    for name in str(fit['pair']).split('/'):
        source = recording(name, hashes[name])
        steps, trials, units = [], [], []
        for trial, row in enumerate(fit['test_rows']):
            onset = source['ev'][118][row]
            for unit, spikes in enumerate(source['spikes'][row]):
                clock = (spikes - onset) * 30_000.
                tick = np.rint(clock).astype(np.int64)
                np.testing.assert_allclose(clock, tick, rtol=0., atol=1e-4)
                keep = (tick >= -7500) & (tick < 15000)
                steps.extend(tick[keep])
                trials.extend([trial] * int(keep.sum()))
                units.extend([unit] * int(keep.sum()))
        values = [np.asarray(x, dtype=np.int64) for x in (steps, trials, units)]
        counted = phase_counts(*values, len(weights), len(source['labels']), weights, 1./30000., 0.)
        results.append(counted.mean(axis=1))
    return np.stack(results, axis=1)


def assert_parameter_contract(archive, baseline, variant):
    params = Parameters(**json.loads(str(archive['parameters_json'])))
    expected = dict(vars(baseline))
    index = MODES.index(variant['name'])
    dt_s, refractory_s = FACTORS[index]
    assert (variant['dt_s'], variant['refractory_s']) == (dt_s, refractory_s)
    expected.update(dt_s=dt_s, refractory_s=refractory_s,
                    record_every_n=round(baseline.record_every_n * baseline.dt_s / dt_s))
    assert vars(params) == expected, f'Treatment changed another parameter: {variant["name"]}'
    assert params.start_s <= PHASES[0][0] and params.end_s >= PHASES[-1][1]
    return params


def assert_equal_arrays(a, b, keys):
    for key in keys:
        np.testing.assert_array_equal(a[key], b[key], err_msg=f'Fixed input changed: {key}')


def check_network(raw, inherited, prefix, p):
    fields = {k for k in raw.files if k.startswith(prefix + 'network_')}
    assert fields and fields == {k for k in inherited.files if k.startswith(prefix + 'network_')}
    assert_equal_arrays(raw, inherited, fields)
    delays = raw[prefix + 'network_channel_delays_s']
    if np.any(delays < p.dt_s):
        raise ValueError('Physical delay was shorter than a solver step')
    np.testing.assert_allclose(delays, np.rint(delays / p.dt_s) * p.dt_s, rtol=0., atol=1e-12)
    observed = raw[prefix + 'network_readout_indices']
    area = raw[prefix + 'network_area'][observed]
    cross = area[:, None] != area[None, :]
    for key in ('active_weights_exc_ns', 'active_weights_inh_ns'):
        observed_weights = raw[prefix + 'network_' + key][:, observed][:, :, observed]
        assert not np.any(observed_weights[:, cross]), 'Observed-to-observed cross-area connection'
    constants = ('condition_gains', 'state_fraction', 'state_cross_fraction', 'state_tau_s',
                 'simulation_seed', 'n_trials', 'marginalburst_peak_pa', 'marginalburst_units',
                 'phasicinterneuron_units', 'additional_dc_by_unit_pa', 'feedback_jump_pa',
                 'feedback_slow_jump_pa', 'marginalburst_outward_jump_ratio',
                 'phasicinterneuron_outward_jump_ratio')
    assert_equal_arrays(raw, inherited, [prefix + key for key in constants if prefix + key in inherited.files])
    terminal = []
    for key in MATCHED_INPUTS:
        values = raw[prefix + key]
        original = inherited[prefix + key]
        np.testing.assert_allclose(values, original, rtol=0., atol=2e-12,
                                   err_msg=f'Coupled OU state differed: {key}')
        terminal.append(float(np.max(abs(values - original))))
    return np.asarray(terminal)


def check_spikes(raw, prefix, p, weights):
    def get(name):
        return raw[prefix + name]

    ticks, trials, units = (get('spike_' + name).astype(np.int64) for name in ('step', 'trial', 'unit'))
    assert np.all(np.diff(ticks) >= 0) and len(weights) == int(get('n_trials'))
    assert np.all((ticks > 0) & (ticks <= round((p.end_s - p.start_s) / p.dt_s)))
    nunits = len(get('network_area'))
    assert np.all((units >= 0) & (units < nunits)) and np.all((trials >= 0) & (trials < len(weights)))
    crossing = get('spike_pre_reset_mv')
    assert np.isfinite(crossing).all() and np.all(crossing >= p.threshold_mv)
    serial = trials * nunits + units
    order = np.lexsort((ticks, serial))
    matching = serial[order][1:] == serial[order][:-1]
    gaps = np.diff(ticks[order])[matching]
    hold_steps = int(edges(p.dt_s, p.refractory_s))
    assert np.all(gaps >= hold_steps + 1), 'Refractory hold interval violated'
    clock = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    expected = np.r_[np.arange(0, round((p.end_s-p.start_s)/p.dt_s), p.record_every_n),
                     round((p.end_s - p.start_s) / p.dt_s)]
    np.testing.assert_array_equal(clock, expected)
    # START V is clamped on every sampled point from firing END through recovery.
    first_end = ticks[trials == 0]
    first_units = units[trials == 0]
    held = np.zeros((clock[-1] + 1, nunits), dtype=bool)
    for lag in range(hold_steps + 1):
        valid = first_end + lag <= clock[-1]
        held[first_end[valid] + lag, first_units[valid]] = True
    voltage = get('voltage_trace_mv')
    assert np.isfinite(voltage).all()
    np.testing.assert_allclose(voltage[held[clock]], p.reset_mv, rtol=0., atol=1e-7)
    lookup = np.full(nunits, -1, dtype=np.int64)
    observed = get('network_readout_indices')
    lookup[observed] = np.arange(len(observed))
    valid = lookup[units] >= 0
    field = phase_counts(ticks[valid], trials[valid], lookup[units[valid]], len(weights), len(observed),
                         weights, p.dt_s, p.start_s)
    area = get('network_area')[observed]
    types = get('network_inhibitory')[observed]
    regional = np.stack([field[:, area == a].mean(axis=1) for a in range(2)], axis=1)
    subtype_rates = np.array([[field[0, (area == a) & (types == inh), -1].mean() for inh in (False, True)]
                              for a in range(2)])
    return dict(regional_density=regional, pre_type_rates=subtype_rates, spikes=len(ticks),
                theoretical_floor_ms=(hold_steps + 1) * p.dt_s * 1000.,
                shortest_observed_isi_ms=float(gaps.min() * p.dt_s * 1000.) if len(gaps) else None,
                sampled_held_voltages=int(held[clock].sum()))


def check_current(raw, prefix, p):
    def get(name):
        return raw[prefix + name]

    state = get('marginalburst_state_trace')
    targets = get('marginalburst_units')
    readout = get('network_readout_indices')
    np.testing.assert_array_equal(targets, readout[~get('network_inhibitory')[readout]])
    # All treatments use the archived physical pulse coefficients.
    tau = np.array([.0018, .0038, .020])
    area = np.exp(-.002 / tau) / -np.expm1(-.0002 / tau)
    ratio = (area[1] - area[0]) / (area[2] - area[0])
    np.testing.assert_allclose(get('marginalburst_outward_jump_ratio'), ratio, atol=2e-14, rtol=0.)
    applied = (get('network_baseline_current_pa') + get('visual_current_trace_pa').astype(float)
               + p.noise_sd_pa * get('noise_trace') - get('adaptation_trace_pa').astype(float))
    applied += get('feedback_fast_trace_pa') - get('feedback_slow_trace_pa')
    applied[:, targets] += get('dendritic_axial_to_soma_trace_pa')
    for sign, branch in ((1., 'in'), (-1., 'out')):
        applied[:, get('phasicinterneuron_units')] += sign * get('phasicinterneuron_' + branch + '_trace_pa')
    applied[:, targets] += state[:, 1] - state[:, 0] - ratio * (state[:, 2] - state[:, 0])
    # The legacy terminal row repeats the previous input sample, so omit it here.
    np.testing.assert_allclose(get('current_trace_pa')[:-1], applied[:-1], atol=4e-4, rtol=0.)
    return len(state) - 1


def check_noise_endpoints(raw, inherited, prefix, p):
    """Compare the same completed OU time; old traces were labeled at step START."""
    old_clock = inherited[prefix + 'trace_times_s']
    old_steps = np.rint((old_clock - p.start_s) / FACTORS[0][0]).astype(int)
    old_steps[:-1] += 1
    new_steps = raw[prefix + 'clockrefine_noise_end_step']
    np.testing.assert_allclose(new_steps * p.dt_s, old_steps * FACTORS[0][0], atol=1e-13, rtol=0.)
    departures = []
    for end_field, old_field in (('private', 'private_noise_trace'), ('global', 'state_global_trace'),
                                 ('regional', 'state_regional_trace')):
        x, y = raw[prefix + 'clockrefine_noise_end_' + end_field], inherited[prefix + old_field]
        np.testing.assert_allclose(x, y, rtol=0., atol=2e-12, err_msg='OU bridge disagreed at common time')
        departures.append(float(np.max(abs(x - y))))
    return len(new_steps), max(departures)


def check_stimulus(raw, archived, params):
    stride = round(.0002 / params.dt_s)
    fields = ('times_s', 'stimulus', 'rise')
    for name in fields:
        key = 'input_profile_' + name
        np.testing.assert_allclose(raw[key][::stride], archived[key], rtol=0., atol=2e-12)
    departure = {}
    for name in ('q_exc', 'q_inh', 'recruitment', 'exc_drive', 'inh_drive'):
        key = 'input_profile_' + name
        diff = raw[key][::stride] - archived[key]
        if stride == 1:
            np.testing.assert_array_equal(diff, np.zeros_like(diff))
        else:
            assert float(np.max(abs(diff))) < 5e-5, 'Refined visual input profile was not aligned'
        departure[name] = float(np.max(abs(diff)))
    return departure


def literal_bridge_check(raw, prefix, params):
    """Replay physical OU states, using the conditional midpoint form for the bridge."""
    def get(name):
        return raw[prefix + name]

    n_trials = int(get('n_trials'))
    n_obs = len(get('network_readout_indices'))
    n_total = len(get('network_area'))
    split = round(.0002 / params.dt_s)
    ticks = round((params.end_s - params.start_s) / params.dt_s)
    group = ((n_trials, n_obs), (n_trials, 1), (n_trials, n_total-n_obs), (n_trials, 1), (n_trials, 3))
    seed = int(get('simulation_seed'))
    own_rng = np.random.default_rng(seed)
    state_rng = np.random.default_rng(seed + 84000001)
    legacy_rng = (own_rng, own_rng, np.random.default_rng(seed + 82000001), state_rng, state_rng)
    bridge_rng = np.random.default_rng(seed + 86000001)
    state = [rng.standard_normal(shape) for rng, shape in zip(legacy_rng, group, strict=True)]
    taus = (params.noise_tau_s,) * 3 + (float(get('state_tau_s')),) * 2
    rho = np.exp(-params.dt_s / np.asarray(taus))
    white = np.sqrt(1 - rho * rho)
    stable_coarse = np.exp(-.0002 / np.asarray(taus))
    coarse_noise = np.sqrt(1 - stable_coarse**2)
    conditional_gain = rho / (1 + rho**2)
    conditional_sd = white / np.sqrt(1 + rho**2)
    sampled = dict(zip(np.rint((get('trace_times_s')-params.start_s)/params.dt_s).astype(int) + 1,
                       zip(get('private_noise_trace'), get('state_global_trace'), get('state_regional_trace'), strict=True),
                       strict=True))
    del sampled[ticks+1]
    event_steps, event_trials, event_units = (get('spike_' + name) for name in ('step', 'trial', 'unit'))
    own = np.isin(event_units, get('marginalburst_units'))
    event_steps, event_trials, event_units = (x[own] for x in (event_steps, event_trials, event_units))
    actual = np.column_stack([get('marginalburst_' + name) for name in ('step', 'trial', 'unit', 'gap_steps', 'drive')])
    isolation_steps = int(edges(params.dt_s, .012))
    since = np.full((n_trials, n_obs), -isolation_steps, dtype=int)
    event_ptr = np.searchsorted(event_steps, np.arange(1, ticks+2))
    expected, max_diff = [], 0.
    for coarse_step in range(ticks // split):
        z = [rng.standard_normal(shape) for rng, shape in zip(legacy_rng, group, strict=True)]
        end = [a*x + b*y for a, b, x, y in zip(stable_coarse, coarse_noise, state, z, strict=True)]
        path = [end]
        if split == 2:
            w = [bridge_rng.standard_normal(shape) for shape in group]
            # Conditional Gaussian midpoint from both states, independent of the engine's innovation transform.
            middle = [g*(x+y) + sd*eps for g, sd, x, y, eps in zip(conditional_gain, conditional_sd, state, end, w, strict=True)]
            path = [middle, end]
        for k, value in enumerate(path, start=coarse_step*split+1):
            if k in sampled:
                recorded = sampled[k]
                computed = (np.concatenate((value[0][0], value[2][0])), value[3][0], value[4][0])
                for x, y in zip(computed, recorded, strict=True):
                    delta = float(np.max(abs(x-y)))
                    assert delta <= 2e-12, 'Independent conditional midpoint did not reproduce archived input'
                    max_diff = max(max_diff, delta)
            start, stop = event_ptr[k-1:k+1]
            if start == stop:
                continue
            t, u = event_trials[start:stop], event_units[start:stop]
            gap, drive = k - since[t, u], value[0][t, u]
            take = (gap >= isolation_steps) & (drive >= .9)
            expected.extend(zip(np.full(take.sum(), k), t[take], u[take], gap[take], drive[take], strict=True))
            since[t, u] = k
        state = end
    expected = np.asarray(expected, dtype=float).reshape(-1, actual.shape[1])
    np.testing.assert_array_equal(actual[:, :4], expected[:, :4], err_msg='Wrong causal aftercurrent gate')
    np.testing.assert_allclose(actual[:, 4], expected[:, 4], rtol=0., atol=2e-12,
                               err_msg='Own-spike gate used a different private drive')
    return dict(marginal_gates=len(expected), max_private_or_shared_ou_error=max_diff,
                saved_noise_samples_replayed=len(sampled))


def audit_case(case, source_fits, source_raw, driver_sha, engine_sha):
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    assert fit_path.parent == PARENT and case['parent_fit_sha256'] == source_fits[fit_path.name]
    coarse_long = case['variants'][0]
    old_path = verify_path(coarse_long['raw_path'], coarse_long['raw_sha256'])
    assert old_path == Path(case['source_path']) and old_path.parent == PARENT / 'raw'
    assert coarse_long['raw_sha256'] == case['source_sha256'] == source_raw[str(old_path.relative_to(PARENT))]
    assert coarse_long['reused'] and int(coarse_long['network_runs']) == 0
    assert case['provenance'] == dict(driver_sha256=driver_sha, engine_sha256=engine_sha,
                                     parent_fit_sha256=case['parent_fit_sha256'], parent_raw_sha256=case['source_sha256'])
    assert tuple(v['name'] for v in case['variants']) == MODES
    case_pair, case_fold = case['pair'], int(case['fold'])
    models = []
    with np.load(fit_path, allow_pickle=False) as fit, np.load(old_path, allow_pickle=False) as archived:
        assert case_pair == str(fit['pair']) == str(archived['pair'])
        assert case_fold == int(fit['fold']) == int(archived['fold'])
        branch = np.flatnonzero(fit['variant_names'] == 'marginalburst_candidate').item()
        assert Path(str(fit['archive_paths'][branch])) == old_path
        assert str(fit['archive_sha256'][branch]) == coarse_long['raw_sha256']
        weights = burst.first.weights(*(fit['sim_' + key] for key in ('conditions', 'groups', 'weights')))
        observed = real_phase_density(fit)
        np.testing.assert_allclose(observed[0, :, 5:7], fit['real_outer_pre_sequence_area_band_density'],
                                   rtol=0., atol=1e-10)
        old_params = Parameters(**json.loads(str(archived['parameters_json'])))
        for i, mode in enumerate(case['variants']):
            path = verify_path(mode['raw_path'], mode['raw_sha256'])
            with np.load(path, allow_pickle=False) as raw:
                assert str(raw['pair']) == case_pair and int(raw['fold']) == case_fold and str(raw['stage']) == 'outer'
                assert json.loads(str(raw['parameters_json'])) == json.loads(mode['treatment_parameters_json'])
                p = assert_parameter_contract(raw, old_params, mode)
                assert_equal_arrays(raw, archived, FROZEN_HEADERS)
                if i:
                    assert not mode['reused'] and mode['network_runs'] == 2 and path.parent == RUN / 'raw'
                    assert str(raw['variant_name']) == mode['name']
                    assert str(raw['source_sha256']) == driver_sha and str(raw['engine_sha256']) == engine_sha
                    assert Path(str(raw['parent_fit_path'])) == fit_path
                    assert str(raw['parent_fit_sha256']) == case['parent_fit_sha256']
                    assert Path(str(raw['parent_raw_archive_path'])) == old_path
                    assert str(raw['parent_raw_archive_sha256']) == coarse_long['raw_sha256']
                    stimulus_deviation = check_stimulus(raw, archived, p)
                else:
                    stimulus_deviation = {}
                graphs = []
                for graph in range(2):
                    prefix = f'outer_graph{graph}_'
                    assert int(raw[prefix + 'simulation_seed']) == int(fit['test_seeds'][graph])
                    assert int(raw[prefix + 'network_graph_seed']) == int(fit['test_graph_seeds'][graph])
                    item = check_spikes(raw, prefix, p, weights)
                    item['terminal_ou_max_diff'] = check_network(raw, archived, prefix, p)
                    item['current_samples'] = check_current(raw, prefix, p)
                    if i:
                        len_sample, error = check_noise_endpoints(raw, archived, prefix, p)
                        item.update(noise_endpoint_samples=len_sample, noise_endpoint_max_diff=error)
                    else:
                        np.testing.assert_allclose(item['regional_density'][0, :, 5:7],
                                                   fit['all_outer_pre_sequence_area_band_density'][branch, graph],
                                                   rtol=0., atol=1e-10)
                        np.testing.assert_allclose(item['pre_type_rates'],
                                                   fit['all_outer_observed_pre_rates_hz_by_type'][branch, graph],
                                                   rtol=0., atol=1e-10)
                    if mode['name'] == 'fine_short' and case_fold == 0 and graph == 0:
                        item['literal_bridge_check'] = literal_bridge_check(raw, prefix, p)
                    graphs.append(item)
                models.append(dict(name=mode['name'], visual_resource_drive_max_diff=stimulus_deviation, graphs=graphs))
    return dict(pair=case_pair, fold=case_fold, models=models, real_regional_density=observed)


def finalize_values(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def summary(cases):
    real = np.stack([c['real_regional_density'] for c in cases])
    modeled = np.array([[[g['regional_density'] for g in arm['graphs']] for arm in c['models']] for c in cases])
    rate = np.array([[[g['pre_type_rates'] for g in arm['graphs']] for arm in c['models']] for c in cases])
    differences = abs(rate - rate[:, :1])
    mean_error = abs(modeled - real[:, None, None]).mean(axis=(0, 2, 4))
    rate_matched = (differences <= 1. + 1e-10).all((3, 4))
    all_matched = rate_matched.all(1)
    order_real = real[..., 7] - real[..., 8]
    order_modeled = modeled[..., 7] - modeled[..., 8]
    error_order = abs(order_modeled - order_real[:, None, None]).mean(axis=(0, 2, 4))
    return dict(real_mean=real.mean(0), model_mean=dict(zip(MODES, modeled.mean((0, 2)), strict=True)),
                mae=dict(zip(MODES, mean_error, strict=True)),
                order_excess_mae=dict(zip(MODES, error_order, strict=True)),
                rate_matching={mode: dict(graphs=int(rate_matched[:, i].sum()),
                                         maximum_abs_hz=float(differences[:, i].max())) for i, mode in enumerate(MODES)},
                common_rate_match_graphs=int(all_matched.sum()),
                mae_factorial_step_effect=mean_error[[2, 3]].mean(0) - mean_error[[0, 1]].mean(0),
                mae_factorial_refractory_effect=mean_error[[1, 3]].mean(0) - mean_error[[0, 2]].mean(0),
                mae_factorial_interaction=mean_error[3] - mean_error[2] - mean_error[1] + mean_error[0])


def main():
    driver = ROOT / 'analysis/mechanistic_clockrefine_experiment.py'
    engine = ROOT / 'analysis/mechanistic_clockrefine_model.py'
    manifest_path = RUN / 'manifest.json'
    preflight_path = RUN / 'execution_provenance.json'
    manifest = read_json(manifest_path)
    parent_manifest = read_json(PARENT / 'manifest.json')
    assert manifest['status'] == parent_manifest['status'] == 'complete'
    assert tuple(manifest['variant_names']) == MODES
    preflight = read_json(preflight_path)
    assert preflight == {k: manifest[k] for k in ('script_sha256', 'engine_sha256', 'input_sha256', 'variant_names')}
    driver_sha, engine_sha = sha(driver), sha(engine)
    assert driver_sha == manifest['script_sha256'] and engine_sha == manifest['engine_sha256']
    for name, digest in manifest['input_sha256'].items():
        verify_path(name, digest)
    case_files = manifest['case_files_sha256']
    inventory, cases, raw_inventory, replays = {str(manifest_path): sha(manifest_path), str(preflight_path): sha(preflight_path)}, [], {}, []
    for name, digest in sorted(case_files.items()):
        case_path = verify_path(RUN / name, digest)
        inventory[str(case_path)] = digest
        case = read_json(case_path)
        if case['coarse_long_replay']:
            replays.append(case['coarse_long_replay'])
        for mode in case['variants']:
            path = Path(mode['raw_path'])
            digest = mode['raw_sha256']
            inventory[str(path)] = digest
            if not mode['reused']:
                raw_inventory[str(path.relative_to(RUN))] = digest
        cases.append(audit_case(case, parent_manifest['output_fit_sha256'], parent_manifest['raw_output_sha256'],
                                driver_sha, engine_sha))
        print(json.dumps(dict(status='clockrefine_case_pass', pair=case['pair'], fold=case['fold'])), flush=True)
    assert raw_inventory == manifest['raw_output_sha256'] and len(raw_inventory) == 48
    assert len(cases) == 16 and len({(c['pair'], c['fold']) for c in cases}) == len(cases)
    assert manifest['network_runs'] == 96 and manifest['reused_network_runs'] == 32
    assert replays == [manifest['exact_coarse_long_replay']]
    assert manifest['verification_runs'] == 1 and replays[0]['identical_fields'] >= 90
    graphs = [g for c in cases for a in c['models'] for g in a['graphs']]
    bridges = [g['literal_bridge_check'] for g in graphs if 'literal_bridge_check' in g]
    assert len(bridges) == 4
    result = dict(all_checks_passed=True, fits=16, case_files=16, new_archives=48, physical_runs=96,
                  verification_runs=1, reuse_runs=32, cases=cases, phases_s=PHASES, feature_names=FEATURES,
                  source_sha256={str(path): sha(path) for path in (Path(__file__), driver, engine)},
                  input_sha256={**manifest['input_sha256'], **inventory}, summary=summary(cases),
                  max_terminal_ou_abs_error=float(max(g['terminal_ou_max_diff'].max() for g in graphs)),
                  max_sampled_matched_ou_abs_error=max(g.get('noise_endpoint_max_diff', 0.) for g in graphs),
                  sampled_voltage_clamps=sum(g['sampled_held_voltages'] for g in graphs),
                  count_bridge_replay_graphs=len(bridges),
                  bridge_gates_replayed=sum(g['marginal_gates'] for g in bridges),
                  scope=('Independent raw native-clock interval and triplet recount for three fully covered phases, '
                         'threshold/reset samples and refractory timing, frozen graph/dose/pulse pairing, sampled OU anchors '
                         'and all-trial terminal drives. Conditional OU midpoint and endogenous gates replayed independently '
                         'on one fine_short graph from each recording group. Previously explored held-out folds only.'))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False, default=finalize_values) + '\n')
    tmp.replace(OUTPUT)
    print(json.dumps({k: result[k] for k in ('all_checks_passed', 'fits', 'physical_runs',
                                            'max_terminal_ou_abs_error', 'max_sampled_matched_ou_abs_error',
                                            'sampled_voltage_clamps', 'count_bridge_replay_graphs', 'bridge_gates_replayed')}))


if __name__ == '__main__':
    main()
