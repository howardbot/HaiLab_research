"""Recount raw voltage-recovery timing using the archived physical windows."""

import json
from pathlib import Path

import numpy as np

import mechanistic_clockrefine_visual as clock
from mechanistic_clockrefine_experiment import save_json


OUT = clock.OUT.with_name('mechanistic_recoveryvoltage')
DIAG = clock.DIAG.with_name('mechanistic_recoveryvoltage_diagnostics')
VARIANTS = ('fine_short', 'recovery_observed_e', 'recovery_observed_ei')
SCOPES = ('off', 'e', 'ei')
ARMS = ('recording', *VARIANTS)
LABELS = ('Recording', 'Full clamp', 'Recovery in E', 'Recovery in E and I')
COLORS = ('#253843', '#9ba5ad', '#51846d', '#2f69a5')
TYPE_BANDS = ((1.8, 2.), (2., 2.2), (2.2, 2.4), (2., 4.), (5., 10.))
RATE_TOLERANCE_HZ = 1.
RELEASE_FEATURES = ('event_count', 'voltage_sum_mv', 'within_2mv_or_above_count', 'at_or_above_threshold_count')


def typed_intervals(steps, trials, units, weights, area, inhibitory, dt, origin):
    """Give density and raw count by region and synthetic E/I class."""
    go = units >= 0
    key = trials[go].astype(np.int64) * len(area) + units[go]
    order = np.lexsort((steps[go], key))
    keys = key[order]
    same_train = np.diff(keys) == 0
    a, b = steps[go][order][:-1], steps[go][order][1:]
    gaps = b - a
    receiving_units = keys[1:] % len(area)
    trial_weights = weights[keys[1:] // len(area)]
    group = area[receiving_units] * 2 + inhibitory[receiving_units]
    group_size = np.bincount(area * 2 + inhibitory, minlength=4)
    if not np.all(group_size > 0):
        raise ValueError('Typed timing requires E and I observations in both regions')
    bounds = clock.integer_edges(np.asarray(clock.WINDOWS_S) - origin, dt)
    band_edges = clock.integer_edges(np.asarray(TYPE_BANDS) * .001, dt)
    counts, densities = [], []
    for lower, upper in bounds:
        in_window = same_train & (a >= lower) & (b < upper)
        density, count = [], []
        for lo, hi in band_edges:
            include = in_window & (gaps >= lo) & (gaps < hi)
            count.append(np.bincount(group[include], minlength=4))
            weighted = np.bincount(group[include], weights=trial_weights[include], minlength=4)
            density.append(weighted / (group_size * (upper - lower) * dt))
        counts.append(np.asarray(count).T.reshape(2, 2, -1))
        densities.append(np.asarray(density).T.reshape(2, 2, -1))
    return np.asarray(counts), np.asarray(densities), group_size.reshape(2, 2)


def arm_profile(raw, graph, area, readout, weights, parameters):
    stem = f'outer_graph{graph}_'
    network_area = raw[stem + 'network_area']
    np.testing.assert_array_equal(raw[stem + 'network_readout_indices'], readout)
    np.testing.assert_array_equal(network_area[readout], area)
    lookup = np.full(len(network_area), -1, dtype=np.int64)
    lookup[readout] = np.arange(len(area))
    spikes, trials, units = (raw[stem + 'spike_' + key] for key in ('step', 'trial', 'unit'))
    units = lookup[units]
    inhibitory = raw[stem + 'network_inhibitory'][readout]
    dt = parameters['dt_s']
    start = parameters['start_s']
    profile = clock.profiles(spikes, trials, units, weights, area, dt, start, inhibitory)
    min_isi = (clock.integer_edges(parameters['refractory_s'], dt) + 1) * dt * 1000
    if any(gap is not None and gap < min_isi - 1e-10
           for window in profile['phases'] for gap in window['minimum_isi_ms']):
        raise AssertionError('Spike intervals violate the common absolute refractory guard')
    counts, densities, sizes = typed_intervals(spikes, trials, units, weights, area, inhibitory, dt, start)
    aggregate = np.asarray([p['regional'] for p in profile['phases']])
    band_metric_indices = [0, 1, 2, clock.FAST, clock.METRICS.index('slow')]
    np.testing.assert_allclose((densities * sizes[None, :, :, None]).sum(axis=2) /
                               sizes.sum(axis=1)[None, :, None], aggregate[..., band_metric_indices],
                               atol=1e-10, rtol=0.)
    profile['typed_interval_counts'] = counts.tolist()
    profile['typed_interval_density'] = densities.tolist()
    if stem + 'recovery_voltage_release_mv' in raw.files:
        prefix = stem + 'recovery_voltage_release_'
        release_step = raw[prefix + 'step']
        release_unit = lookup[raw[prefix + 'unit']]
        release_voltage = raw[prefix + 'mv']
        if (release_unit < 0).any() or not np.isfinite(release_voltage).all():
            raise ValueError('Recovery release telemetry must come from valid observed neurons')
        groups = area[release_unit] * 2 + inhibitory[release_unit]
        thresholds = parameters['threshold_mv']
        stats = []
        for low, high in clock.integer_edges(np.asarray(clock.WINDOWS_S) - start, dt):
            valid = (release_step >= low) & (release_step < high)
            features = (np.bincount(groups[valid], minlength=4),
                        np.bincount(groups[valid], weights=release_voltage[valid], minlength=4),
                        np.bincount(groups[valid & (release_voltage >= thresholds - 2.)], minlength=4),
                        np.bincount(groups[valid & (release_voltage >= thresholds)], minlength=4))
            stats.append(np.asarray(features).T.reshape(2, 2, -1))
        profile['release_features'] = np.asarray(stats).tolist()
    return profile


def score_case(case, inputs, baseline):
    """Read actual MATLAB and native-clock archives for one recorded fold."""
    verified = clock.verified
    parent_path = verified(case['parent_clock_case_path'], case['parent_clock_case_sha256'], inputs)
    old_case = json.loads(parent_path.read_text())
    old_arm = next(arm for arm in old_case['variants'] if arm['name'] == 'fine_short')
    arms = case['variants']
    assert tuple(arm['name'] for arm in arms) == VARIANTS
    assert tuple(arm['recovery_scope'] for arm in arms) == SCOPES
    assert [arm['reused'] for arm in arms] == [True, False, False]
    for key in ('raw_path', 'raw_sha256'):
        assert arms[0][key] == old_arm[key]
    assert case['source_path'] == old_arm['raw_path'] and case['source_sha256'] == old_arm['raw_sha256']
    fit_path = verified(case['parent_fit_path'], case['parent_fit_sha256'], inputs)
    with np.load(fit_path, allow_pickle=False) as fit:
        assert str(fit['pair']) == case['pair'] and int(fit['fold']) == case['fold']
        area, readout = fit['area'], fit['readout_indices']
        for name, digest in json.loads(str(fit['mat_sources_json'])).items():
            verified(clock.ROOT / 'data' / f'{name}.mat', digest, inputs)
        weights = [clock.balanced_weights(*(fit[prefix + key] for key in ('conditions', 'groups', 'weights')))
                   for prefix in ('real_', 'sim_')]
        reference = clock.recorded(fit, weights[0], area)
        rows = [dict(recording=reference) for _ in range(2)]
        original_parameters = json.loads(old_arm['treatment_parameters_json'])
        assert original_parameters['dt_s'] == .0001 and original_parameters['refractory_s'] == .0018
        assert original_parameters['start_s'] <= -.25 and original_parameters['end_s'] >= .5
        for arm in arms:
            path = verified(arm['raw_path'], arm['raw_sha256'], inputs)
            with np.load(path, allow_pickle=False) as raw:
                parameters = json.loads(str(raw['parameters_json']))
                assert parameters == original_parameters
                for key in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + key], fit['sim_' + key], err_msg=key)
                for graph in range(2):
                    np.testing.assert_array_equal(raw[f'outer_graph{graph}_network_graph_seed'], fit['test_graph_seeds'][graph])
                    assert int(raw[f'outer_graph{graph}_simulation_seed']) == int(fit['test_seeds'][graph])
                    rows[graph][arm['name']] = arm_profile(raw, graph, area, readout, weights[1], parameters)
    result = []
    for graph, row in enumerate(rows):
        previous = baseline[(case['pair'], case['fold'], graph)]
        old_profiles = previous['profiles']
        for name in ('recording', 'fine_short'):
            for key, old in old_profiles[name].items():
                np.testing.assert_equal(row[name][key], old, err_msg=f'Inherited raw score {name}/{key}')
        reference_rates = np.asarray([p['typed_rate_hz'] for p in row['fine_short']['phases']])
        delta = {name: np.asarray([p['typed_rate_hz'] for p in row[name]['phases']]) - reference_rates
                 for name in VARIANTS}
        matches = {name: (np.max(np.abs(value), axis=(1, 2)) <= RATE_TOLERANCE_HZ + 1e-10).tolist()
                   for name, value in delta.items()}
        result.append(dict(pair=case['pair'], fold=case['fold'], graph=graph, profiles=row,
                           rate_delta_hz={k: value.tolist() for k, value in delta.items()}, rate_match=matches))
    return result


def condition_profiles(graphs):
    if not graphs:
        return dict(graph_count=0)
    density = np.asarray([[[p['regional'] for p in graph['profiles'][arm]['phases']]
                           for arm in ARMS] for graph in graphs])
    coverage = np.asarray([[[p['both_gap_bands_coverage'] for p in graph['profiles'][arm]['phases']]
                            for arm in ARMS] for graph in graphs])
    cdf = np.asarray([[graph['profiles'][arm]['first_spike_cdf'] for arm in ARMS] for graph in graphs])
    following = np.asarray([[[p['conditional_follow'] for p in graph['profiles'][arm]['phases']]
                             for arm in ARMS] for graph in graphs], dtype=float)
    minima = np.asarray([[[p['minimum_isi_ms'] for p in graph['profiles'][arm]['phases']]
                           for arm in ARMS] for graph in graphs], dtype=float)
    rates = np.asarray([[[p['typed_rate_hz'] for p in graph['profiles'][arm]['phases']]
                          for arm in VARIANTS] for graph in graphs])
    typed_count = np.asarray([[graph['profiles'][arm]['typed_interval_counts'] for arm in VARIANTS]
                              for graph in graphs])
    typed_density = np.asarray([[graph['profiles'][arm]['typed_interval_density'] for arm in VARIANTS]
                                for graph in graphs])
    errors = np.abs(density[:, 1:] - density[:, :1])
    rate_shift = rates - rates[:, :1]
    improvement = errors[:, 1:].mean(axis=3) < (errors[:, :1].mean(axis=3) - 1e-10)
    release = {}
    for arm in VARIANTS[1:]:
        samples = [g['profiles'][arm]['release_features'] for g in graphs if 'release_features' in g['profiles'][arm]]
        if not samples:
            continue
        summed = np.asarray(samples).sum(axis=0)
        n = summed[..., :1]
        estimates = np.divide(summed[..., 1:], n, out=np.zeros_like(summed[..., 1:]), where=n > 0)
        release[arm] = dict(event_count=n[..., 0].astype(int).tolist(),
                            mean_mv=np.where(n > 0, estimates, None)[..., 0].tolist(),
                            fraction_within_2mv_or_above=np.where(n > 0, estimates, None)[..., 1].tolist(),
                            fraction_at_or_above_threshold=np.where(n > 0, estimates, None)[..., 2].tolist())
    return dict(graph_count=len(graphs), regional_density=density.mean(axis=0).tolist(),
                density_mae=errors.mean(axis=(0, 3)).tolist(),
                coverage_mae=np.abs(coverage[:, 1:] - coverage[:, :1]).mean(axis=(0, 3)).tolist(),
                first_spike_cdf_mae=np.abs(cdf[:, 1:] - cdf[:, :1]).mean(axis=(0, 2, 3)).tolist(),
                conditional_follow=clock.mean_defined(following),
                minimum_observed_isi_ms=[[[min((float(x) for x in region if np.isfinite(x)), default=None)
                                           for region in phase] for phase in branch]
                                           for branch in minima.transpose(1, 2, 3, 0)],
                mean_e_i_rate_hz=rates.mean(axis=0).tolist(),
                max_abs_e_i_shift_hz=np.max(np.abs(rate_shift), axis=(0, 3, 4)).tolist(),
                phase_rate_matched_counts=(np.max(np.abs(rate_shift), axis=(3, 4)) <=
                                           RATE_TOLERANCE_HZ + 1e-10).sum(axis=0).tolist(),
                strictly_improved_graph_count=improvement.sum(axis=0).tolist(),
                typed_interval_counts=typed_count.sum(axis=0).tolist(),
                typed_interval_density=typed_density.mean(axis=0).tolist(), release_voltage=release)


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    stats = summary['all_graphs']
    densities = np.asarray(stats['regional_density']).mean(axis=2)
    ticks = np.arange(len(clock.PHASES))
    tags = ('Before onset', '0–250 ms', '250–500 ms')
    width = .19
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        x = (i - 1.5) * width
        axes[0, 0].bar(ticks + x, densities[i, :, clock.LOW], width, color=color, label=label)
        axes[0, 1].bar(ticks + x, densities[i, 0, :3], width, color=color, label=label)
    axes[0, 0].set(title='2.0–2.2 ms intervals across phases', ylabel='Intervals per unit/s',
                   xticks=ticks, xticklabels=tags, ylim=(0, None))
    axes[0, 1].set(title='Intervals near the refractory limit before onset', ylabel='Intervals per unit/s',
                   xticks=ticks, xticklabels=('1.8–2.0 ms', '2.0–2.2 ms', '2.2–2.4 ms'), ylim=(0, None))
    errors = np.asarray(stats['density_mae'])
    for i, (label, color) in enumerate(zip(LABELS[1:], COLORS[1:], strict=True)):
        axes[1, 0].plot(ticks, errors[i, :, clock.FAST], 'o-', color=color, lw=1.8, label=label)
        axes[1, 1].plot(ticks, errors[i, :, clock.ORDER], 'o-', color=color, lw=1.8, label=label)
    axes[1, 0].set(title='2–4 ms interval-density error', ylabel='Mean absolute error per unit/s')
    axes[1, 1].set(title='Fast-then-slow ordering error', ylabel='Mean absolute error per unit/s')
    for ax in axes[1]:
        ax.set(xticks=ticks, xticklabels=tags, ylim=(0, None))
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.24)
    fig.suptitle(f'Voltage recovery during refractoriness in {stats["graph_count"]} paired networks',
                 fontsize=15, weight='semibold')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=4, frameon=False)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    inputs = {}
    manifest = json.loads(clock.verified(OUT / 'manifest.json', None, inputs).read_text())
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == VARIANTS
    assert len(manifest['case_files_sha256']) == 16
    previous_delivery = json.loads(clock.verified(clock.OUT / 'delivery_manifest.json', None, inputs).read_text())
    prior_summary_path = clock.DIAG / 'summary.json'
    digest = previous_delivery['artifact_sha256'][str(prior_summary_path.relative_to(clock.ROOT))]
    prior_summary = json.loads(clock.verified(prior_summary_path, digest, inputs).read_text())
    baseline = {(graph['pair'], graph['fold'], graph['graph']): graph for graph in prior_summary['graphs']}
    graphs = []
    for name, digest in sorted(manifest['case_files_sha256'].items()):
        case = json.loads(clock.verified(OUT / name, digest, inputs).read_text())
        graphs.extend(score_case(case, inputs, baseline))
        print(f'Recounted all arms for {case["pair"]}, fold {case["fold"] + 1}', flush=True)
    pairs = {(g['pair'], g['fold'], g['graph']) for g in graphs}
    assert pairs == set(baseline) and len(pairs) == len(graphs) == 32
    all_graphs = condition_profiles(graphs)
    subsets = {name: condition_profiles([g for g in graphs if g['rate_match'][name][0]])
               for name in VARIANTS[1:]}
    common = condition_profiles([g for g in graphs if all(g['rate_match'][name][0] for name in VARIANTS[1:])])
    summary = dict(status='complete', areas=clock.AREAS, arms=ARMS, metrics=clock.METRICS,
                   windows_s=clock.WINDOWS_S, typed_interval_bands_ms=TYPE_BANDS,
                   release_voltage_graph_feature_order=RELEASE_FEATURES,
                   first_spike_cdf_thresholds_s=clock.LATENCY_EDGES_S.tolist(), rate_tolerance_hz=RATE_TOLERANCE_HZ,
                   all_graphs=all_graphs, pre_rate_matched_by_arm=subsets, all_pre_rate_matched=common,
                   by_pair={pair: condition_profiles([g for g in graphs if g['pair'] == pair])
                            for pair in sorted({g['pair'] for g in graphs})},
                   scope=('Fixed-dose descriptive comparison on previously explored outer folds. Raw native-clock '
                          'intervals must have both endpoints in each common window. E/I splits apply to modeled '
                          'units only. Each typed rate comparison uses all four area-class means.'), graphs=graphs)
    DIAG.mkdir(parents=True, exist_ok=True)
    image, output = DIAG / 'recoveryvoltage_timing.png', DIAG / 'summary.json'
    render(summary, image)
    save_json(output, summary)
    source = Path(__file__).resolve()
    dependencies = [source.with_name(name) for name in ('mechanistic_clockrefine_visual.py',
                                                        'mechanistic_clockrefine_experiment.py',
                                                        'mechanistic_factorial_timing_report.py',
                                                        'mechanistic_lif_fit.py', 'paired_area_followup.py')]
    save_json(DIAG / 'manifest.json', dict(status='complete', source_sha256={str(path): clock.sha(path)
                                                                           for path in (source, *dependencies)},
        input_sha256=inputs, artifact_sha256={path.name: clock.sha(path) for path in (image, output)},
        validation=dict(status='PASS', fits=16, paired_graphs=32, independently_recounted_simulated_profiles=96)))
    print(json.dumps(dict(rate_matches=all_graphs['phase_rate_matched_counts'],
                          primary_2_to_2_2_density=np.asarray(all_graphs['regional_density'])[..., clock.LOW].tolist(),
                          fast_density_mae=np.asarray(all_graphs['density_mae'])[..., clock.FAST].tolist()),
                     allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
