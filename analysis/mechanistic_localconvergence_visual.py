"""Score matched local-arrival routing on native recorded and generated spike clocks."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import mechanistic_clockrefine_visual as clock
import mechanistic_earlygap_localization as localization
import mechanistic_relayablation_population as population
import mechanistic_resourcerecovery_visual as resource
import mechanistic_terminaldepression_visual as previous
from mechanistic_clockrefine_experiment import digest, save_json
from simulation_statistics import collapse_group_condition_cells, condition_group_residuals


SOURCE = previous.OUT.with_name('mechanistic_localconvergence')
DIAGNOSTICS = previous.DIAG.with_name('mechanistic_localconvergence_diagnostics')
BASE = previous.BASE
SPREAD = 'local_arrival_spread'
ALIGNED = 'local_arrival_aligned'
RECORDING = previous.REAL
ARMS = (BASE, SPREAD, ALIGNED)
NAMES = (RECORDING, *ARMS)
TARGET_BIN = 1
FOCUS = ('CIP_2/V3A_2', 'CIP_3/V3A_1')
LABELS = {RECORDING: 'Recording', BASE: 'Intact', SPREAD: 'Spread delays', ALIGNED: 'Equal delays'}
COLORS = {RECORDING: '#27323e', BASE: '#6a8191', SPREAD: '#9f5368', ALIGNED: '#007a72'}
TIMING_LABELS = ('2.0–2.2 ms', '2–4 ms', 'Fast-then-slow excess')
TIMING_METRICS = (clock.LOW, clock.FAST, clock.ORDER)


def regional(values, area):
    return np.stack([values[..., area == region].mean(axis=-1) for region in range(2)], axis=-1)


def area_correlation(counts, fit, prefix):
    """Within-area 10 ms pair correlations after removing condition and group means."""
    condition, groups, weights = (fit[prefix + key] for key in ('conditions', 'groups', 'weights'))
    flattened = counts.reshape(len(counts), -1)
    cells, condition, groups, weights = collapse_group_condition_cells(flattened, condition, groups, weights)
    residual = condition_group_residuals(cells, condition, groups, weights).reshape(-1, *counts.shape[1:])
    residual = residual[:, 5:10].reshape(-1, counts.shape[-1])
    result = []
    for region in range(2):
        data = residual[:, fit['area'] == region]
        assert np.all(data.std(axis=0) > 0.)
        corr = np.corrcoef(data, rowvar=False)
        result.append(float(corr[np.triu_indices(len(corr), k=1)].mean()))
    return result


def pack_profile(profile, early, counts, fit, prefix):
    area = fit['area']
    early_density = early['density']
    for region in range(2):
        np.testing.assert_allclose(
            early_density[:, area == region].sum() * localization.BIN_S,
            profile['preceding_context'][1][region][0], rtol=0., atol=1e-10,
        )
    return dict(
        primary_bins=regional(early_density, area).tolist(),
        per_unit_primary_bin=early_density[TARGET_BIN].tolist(),
        primary_raw_counts=np.stack([early['counts'][:, area == region].sum(axis=1)
                                     for region in range(2)], axis=-1).tolist(),
        primary_unit_concentration=[localization.concentration(early_density[TARGET_BIN:TARGET_BIN + 1,
                                                                             area == region])
                                    for region in range(2)],
        phase_metrics=[np.asarray(phase['regional'])[:, [*TIMING_METRICS, clock.METRICS.index('rate_hz')]].tolist()
                       for phase in profile['phases']],
        phase_rates_by_type=[phase['typed_rate_hz'] for phase in profile['phases']],
        phase_context_density=(np.asarray(profile['preceding_context'])[..., 0]
                               / (np.bincount(area) * .25)).tolist(),
        first_spike_cdf=profile['first_spike_cdf'],
        population_lag_r=population.lag_profile(counts, fit, prefix).tolist(),
        within_area_50_100_ms_pair_r=area_correlation(counts, fit, prefix),
    )


def model_profile(raw, graph, fit, weights, raw_parameters):
    area, readout = fit['area'], fit['readout_indices']
    stem = f'outer_graph{graph}_'
    step, trial, unit = [raw[stem + 'spike_' + key] for key in ('step', 'trial', 'unit')]
    lookup = np.full(len(raw[stem + 'network_area']), -1, dtype=np.int64)
    lookup[readout] = np.arange(len(readout))
    unit = lookup[unit]
    keep = unit >= 0
    dt, origin = raw_parameters['dt_s'], raw_parameters['start_s']
    early = localization.scaled_events(step[keep], trial[keep], unit[keep], weights, len(area), dt, origin)
    profile = resource.model_profile(raw, graph, weights, area, readout, raw_parameters)
    counts = population.simulated_counts(raw, graph, fit, raw_parameters)
    result = pack_profile(profile, early, counts, fit, 'sim_')
    t0, t1 = clock.integer_edges(localization.EDGES_S[TARGET_BIN:TARGET_BIN + 2] - origin, dt)
    eligible = keep & (step >= t0) & (step < t1)
    firing_rate = (np.bincount(unit[eligible], weights=weights[trial[eligible]], minlength=len(readout))
                   / localization.BIN_S)
    inhibitory = raw[stem + 'network_inhibitory'][readout]
    result['primary_rates_by_type'] = [[float(firing_rate[(area == region) & (inhibitory == kind)].mean())
                                        for kind in (False, True)] for region in range(2)]
    local_targets = stem + 'local_convergence_targets'
    if local_targets in raw:
        targets = lookup[raw[local_targets]]
        assert np.all(targets >= 0) and not np.any(inhibitory[targets])
        result['target_observed_indices'] = targets.tolist()
    return result


def score_case(case, sources, ancestry, parent_graphs):
    fit_path = previous.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    ancestor_path = previous.verified(case['parent_terminal_case_path'], case['parent_terminal_case_sha256'], sources)
    assert ancestry[fit_path] == case['parent_fit_sha256']
    assert ancestry[ancestor_path] == case['parent_terminal_case_sha256']
    ancestor = previous.read(ancestor_path, case['parent_terminal_case_sha256'], sources)
    for name in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256'):
        assert case[name] == ancestor[name]
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    baseline = next(arm for arm in ancestor['variants'] if arm['name'] == BASE)
    for key in ('raw_path', 'raw_sha256'):
        assert case['variants'][0][key] == baseline[key]

    with np.load(fit_path, allow_pickle=False) as fit:
        area = fit['area']
        real_weight, sim_weight = [clock.balanced_weights(*(fit[prefix + k] for k in ('conditions', 'groups', 'weights')))
                                   for prefix in ('real_', 'sim_')]
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        real_early = localization.scaled_events(*localization.recorded_events(fit, sources), real_weight,
                                                len(area), 1 / 30_000., 0.)
        real_profile = resource.recording_profile(fit, real_weight, area)
        real_counts = population.recorded_counts(fit)
        reference = pack_profile(real_profile, real_early, real_counts, fit, 'real_')
        graphs = [{RECORDING: reference} for _ in range(2)]
        for arm in case['variants']:
            raw_path = previous.verified(arm['raw_path'], arm['raw_sha256'], sources)
            assert ancestry[raw_path] == arm['raw_sha256']
            with np.load(raw_path, allow_pickle=False) as raw:
                assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
                for key in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + key], fit['sim_' + key])
                parameters = json.loads(str(raw['parameters_json']))
                assert parameters['dt_s'] == .0001 and parameters['refractory_s'] == .0018
                for i, graph in enumerate(graphs):
                    graph[arm['name']] = model_profile(raw, i, fit, sim_weight, parameters)
    for i, graph in enumerate(graphs):
        key = (case['pair'], case['fold'], i)
        for name in (RECORDING, BASE):
            np.testing.assert_allclose(graph[name]['first_spike_cdf'],
                                       parent_graphs[key]['profiles'][name]['first_spike_cdf'],
                                       rtol=0., atol=1e-12)
            np.testing.assert_allclose(graph[name]['population_lag_r'], parent_graphs[key]['population_lag_r'][name],
                                       rtol=0., atol=1e-12)
        targets = graph[SPREAD]['target_observed_indices']
        assert targets == graph[ALIGNED]['target_observed_indices']
        graph['pair'], graph['fold'], graph['graph'] = key
        graph['local_target_effect'] = {}
        for earlier, later in comparisons():
            changes = np.asarray(graph[later]['per_unit_primary_bin']) - graph[earlier]['per_unit_primary_bin']
            touched = np.isin(np.arange(len(area)), targets)
            graph['local_target_effect'][comparison_key(earlier, later)] = [
                regional(changes[None, :], area)[0].tolist(),
                regional(changes[touched][None, :], area[touched])[0].tolist(),
                regional(changes[~touched][None, :], area[~touched])[0].tolist(),
            ]
        graph['observed_counts'] = [int(np.count_nonzero(area == region)) for region in range(2)]
    return graphs


def comparisons():
    return combinations(ARMS, 2)


def comparison_key(earlier, later):
    return f'{later}_vs_{earlier}'


def summarize(graphs):
    array = np.asarray([[graph[name]['primary_bins'] for name in NAMES] for graph in graphs])
    phases = np.asarray([[graph[name]['phase_metrics'] for name in NAMES] for graph in graphs])
    contexts = np.asarray([[graph[name]['phase_context_density'] for name in NAMES] for graph in graphs])
    cdf = np.asarray([[graph[name]['first_spike_cdf'] for name in NAMES] for graph in graphs])
    lag = np.asarray([[graph[name]['population_lag_r'] for name in NAMES] for graph in graphs])
    pair_r = np.asarray([[graph[name]['within_area_50_100_ms_pair_r'] for name in NAMES] for graph in graphs])
    target_error = abs(array[:, 1:, TARGET_BIN] - array[:, :1, TARGET_BIN])
    summary = dict(graph_count=len(graphs), arms={})
    for i, name in enumerate(NAMES):
        concentration = [[g[name]['primary_unit_concentration'][region]['top_share'] for g in graphs]
                         for region in range(2)]
        row = dict(bin_density=array[:, i].mean(0).tolist(),
                   phase_density=phases[:, i].mean(0).tolist(),
                   phase_context_density=contexts[:, i].mean(0).tolist(),
                   population_lag_r=lag[:, i].mean(0).tolist(),
                   within_area_50_100_ms_pair_r=pair_r[:, i].mean(0).tolist(),
                   primary_top_quarter_share=[finite_mean(values) for values in concentration],
                   target_raw_events=np.sum([g[name]['primary_raw_counts'][TARGET_BIN] for g in graphs],
                                            axis=0).tolist())
        if name != RECORDING:
            row.update(primary_by_area_mae=target_error[:, i-1].mean(0).tolist(),
                       primary_mae=float(target_error[:, i-1].mean()),
                       phase_mae=abs(phases[:, i] - phases[:, 0]).mean(axis=(0, 2)).tolist(),
                       phase_context_mae=abs(contexts[:, i] - contexts[:, 0]).mean(axis=(0, 2)).tolist(),
                       first_spike_cdf_mae=float(abs(cdf[:, i] - cdf[:, 0]).mean()),
                       population_zero_lag_mae=float(abs(lag[:, i, 5] - lag[:, 0, 5]).mean()),
                       population_lag_curve_rmse=float(np.sqrt(((lag[:, i] - lag[:, 0]) ** 2).mean(1)).mean()),
                       within_area_50_100_ms_pair_r_mae=float(abs(pair_r[:, i] - pair_r[:, 0]).mean()))
        else:
            # Real trials are duplicated across paired graph rows, so count each recording fold once.
            source_folds = {(g['pair'], g['fold']): g for g in graphs}
            row['target_raw_events'] = np.sum(
                [g[name]['primary_raw_counts'][TARGET_BIN] for g in source_folds.values()], axis=0).tolist()
        summary['arms'][name] = row
    summary['contrasts'] = summarize_contrasts(graphs, target_error)
    return summary


def finite_mean(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def summarize_contrasts(graphs, target_error):
    results = {}
    for earlier, later in comparisons():
        i, j = ARMS.index(earlier), ARMS.index(later)
        change = target_error[:, j] - target_error[:, i]
        rate = np.asarray([[g[n]['primary_rates_by_type'] for n in (earlier, later)] for g in graphs])
        masks = abs(rate[:, 1] - rate[:, 0]).max(axis=2) <= 1. + 1e-10
        graph_mask = masks.all(axis=1)
        phases = np.asarray([[g[n]['phase_rates_by_type'] for n in (earlier, later)] for g in graphs])
        phase_masks = (abs(phases[:, 1] - phases[:, 0]).max(axis=(2, 3)) <= 1. + 1e-10)
        key = comparison_key(earlier, later)
        results[key] = dict(
            primary_mae_change=float(change.mean()), primary_mae_change_by_area=change.mean(axis=0).tolist(),
            graphs_with_lower_two_area_primary_mae=int((change.mean(axis=1) < -1e-12).sum()),
            primary_rate_matched_graphs=int(graph_mask.sum()),
            primary_rate_matched_by_area_graphs=masks.sum(axis=0).tolist(),
            primary_rate_matched_mae_change=float(change[graph_mask].mean()) if graph_mask.any() else None,
            primary_rate_matched_mae_change_by_area=[float(change[mask, region].mean()) if mask.any() else None
                                                     for region, mask in enumerate(masks.T)],
            phase_rate_matched_graphs=phase_masks.sum(axis=0).tolist(),
            primary_rate_delta_hz=(rate[:, 1] - rate[:, 0]).mean(axis=0).tolist(),
            primary_density_delta_all_target_untarget=np.mean([g['local_target_effect'][key] for g in graphs],
                                                              axis=0).tolist(),
        )
    return results


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplot_mosaic([['CIP', 'V3A'], ['sessions', 'sessions']], figsize=(11, 7.1),
                                    layout='constrained', gridspec_kw={'height_ratios': [1, .97]})
    bins = np.asarray(summary['time_bin_edges_ms'])
    for region, area in enumerate(clock.AREAS):
        ax = axes[area]
        ax.axvspan(50, 100, color='#e4eceb', lw=0)
        for name in NAMES:
            rate = np.asarray(summary['all_graphs']['arms'][name]['bin_density'])[:, region]
            ax.stairs(rate, bins, lw=2.2, color=COLORS[name], ls='--' if name == SPREAD else '-')
        ax.set(title=area, xlabel='Time from visual onset (ms)', ylabel='Intervals per unit/s',
               ylim=(0, None), xticks=bins)
    ax = axes['sessions']
    pairs = list(summary['by_pair'])
    titles = [area.replace('_', ' ') for pair in pairs for area in pair.split('/')]
    groups_x = np.arange(len(titles))
    width = .19
    for i, name in enumerate(NAMES):
        rates = [value for pair in pairs for value in summary['by_pair'][pair]['arms'][name]['bin_density'][TARGET_BIN]]
        ax.bar(groups_x + (i - 1.5) * width, rates, color=COLORS[name], width=width * .92)
    ax.set(title='50–100 ms by recording and area', xticks=groups_x, xticklabels=titles,
           ylabel='Intervals per unit/s')
    for label in ax.get_xticklabels():
        if label.get_text() in {'CIP 2', 'V3A 1'}:
            label.set_fontweight('bold')
    for axis in axes.values():
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.2)
    fig.legend(handles=[Line2D([], [], label=LABELS[name], color=COLORS[name], lw=2,
                               ls='--' if name == SPREAD else '-') for name in NAMES],
                loc='outside lower center', frameon=False, ncol=4)
    fig.suptitle('Local input convergence and successive short intervals\n'
                 '2.0–2.2 ms gaps preceded by a gap under 12 ms', fontsize=13, weight='semibold')
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=SOURCE)
    parser.add_argument('--output-dir', type=Path, default=DIAGNOSTICS)
    options = parser.parse_args()
    run, output = options.run.resolve(), options.output_dir.resolve()
    sources = {}
    manifest = previous.read(run / 'manifest.json', None, sources)
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == ARMS
    delivered = previous.read(previous.OUT / 'delivery_manifest.json', None, sources)
    parent_score = previous.DIAG / 'summary.json'
    parent_rows = previous.read(parent_score, delivered['artifact_sha256'][str(parent_score.relative_to(clock.ROOT))],
                                sources)
    parent_graphs = {(g['pair'], g['fold'], g['graph']): g for g in parent_rows['graphs']}
    ancestry = {Path(p).resolve(): sha for p, sha in manifest['input_sha256'].items()}
    ancestry.update({(run / p).resolve(): sha for p, sha in manifest['raw_output_sha256'].items()})
    graphs, fresh = [], {}
    for case_name, checksum in sorted(manifest['case_files_sha256'].items()):
        case = previous.read(run / case_name, checksum, sources)
        for arm in case['variants']:
            if arm['name'] != BASE:
                fresh[str(Path(arm['raw_path']).resolve().relative_to(run))] = arm['raw_sha256']
        graphs.extend(score_case(case, sources, ancestry, parent_graphs))
        print(f'Recounted {case["pair"]} fold {case["fold"] + 1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    assert len(graphs) == 32 and {(g['pair'], g['fold'], g['graph']) for g in graphs} == set(parent_graphs)
    pairs = sorted({row['pair'] for row in graphs})
    prior = previous.read(localization.OUT, None, sources)
    assert prior['validation'] == 'PASS'
    all_graphs = summarize(graphs)
    for region, area in enumerate(clock.AREAS):
        for arm, field in ((RECORDING, 'recording_density_by_time'), (BASE, 'simulation_density_by_time')):
            np.testing.assert_allclose(np.asarray(all_graphs['arms'][arm]['bin_density'])[:, region],
                                       prior['by_area'][area][field], rtol=0., atol=1e-12)
    summary = dict(
        status='complete', areas=clock.AREAS, arms=NAMES, phases_s=clock.WINDOWS_S,
        lag_ms=(population.LAGS * population.BIN_S * 1_000).astype(int).tolist(),
        time_bin_edges_ms=(localization.EDGES_S * 1_000).astype(int).tolist(),
        phase_metrics=(*TIMING_LABELS, 'Rate (Hz)'),
        primary='Same-unit, same-trial [2.0,2.2) ms target gap with preceding gap <12 ms and first target spike '
                'in [50,100) ms. Both target spikes are within [0,250) ms; antecedent may precede onset.',
        scope='Descriptive paired exploratory comparisons using condition- and group-balanced native trials. '
              'Absolute errors average graph-level discrepancies. First-latency errors are CDF probability '
              'differences. Population lag uses 10 ms bins from 0–500 ms. Local target effect compares assigned '
              'and remaining simulated units; recorded units have no matched identities. Rate checks use '
              'simulated E/I classes and a 1 Hz threshold.',
        all_graphs=all_graphs, by_pair={pair: summarize([g for g in graphs if g['pair'] == pair]) for pair in pairs},
        largest_baseline_gap_cells=dict(CIP=FOCUS[0], V3A=FOCUS[1]), graphs=graphs,
    )
    output.mkdir(parents=True, exist_ok=True)
    figure, table = output / 'localconvergence_timing.png', output / 'summary.json'
    render(summary, figure)
    save_json(table, summary)
    scripts = [__file__, clock.__file__, localization.__file__, previous.__file__, resource.__file__, population.__file__]
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', fits=16, paired_graphs=32, simulated_profiles=96),
        input_sha256=sources, source_sha256={str(Path(p).resolve()): digest(p) for p in scripts},
        artifact_sha256={p.name: digest(p) for p in (figure, table)},
    ))


if __name__ == '__main__':
    main()
