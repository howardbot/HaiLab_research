"""Score matched aftercurrent heterogeneity on native recorded and simulated spikes."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import mechanistic_localconvergence_visual as prior
from mechanistic_clockrefine_experiment import digest, save_json


clock, localization, population = prior.clock, prior.localization, prior.population
resource, archive = prior.resource, prior.previous
SOURCE = prior.SOURCE.with_name('mechanistic_aftercurrentheterogeneity')
DIAGNOSTICS = prior.DIAGNOSTICS.with_name('mechanistic_aftercurrentheterogeneity_diagnostics')
BASE, RECORDING = prior.BASE, prior.RECORDING
SHUFFLED = 'aftercurrent_gain_shuffled'
VISUAL_RANK = 'aftercurrent_gain_visual_rank'
ARMS = (BASE, SHUFFLED, VISUAL_RANK)
LABELS = {RECORDING: 'Recording', BASE: 'Intact', SHUFFLED: 'Shuffled gains', VISUAL_RANK: 'Visual-response-ranked gains'}
TARGET_BIN = prior.TARGET_BIN
CUMULATIVE_FRACTIONS = np.linspace(0., 1., 21)
GAIN_KEY = 'aftercurrent_gain_by_unit'
ANCESTOR_STEM = 'parent_local_case'


def generated_subtwo_density(raw, graph, area, readout, weights, dt, origin):
    """Count [1.8,2.0) ms intervals with both spikes inside the same phase."""
    stem = f'outer_graph{graph}_'
    step, trial, unit = (raw[stem + 'spike_' + key] for key in ('step', 'trial', 'unit'))
    lookup = np.full(len(raw[stem + 'network_area']), -1, dtype=np.int64)
    lookup[readout] = np.arange(len(readout))
    unit = lookup[unit]
    keep = unit >= 0
    step, trial, unit = step[keep], trial[keep], unit[keep]
    train = trial.astype(np.int64) * len(readout) + unit
    order = np.lexsort((step, train))
    step, trial, unit, train = (values[order] for values in (step, trial, unit, train))
    gap = np.diff(step)
    lower, upper = clock.integer_edges([.0018, .002], dt)
    target = (np.diff(train) == 0) & (gap >= lower) & (gap < upper)
    bounds = clock.integer_edges(np.asarray(clock.WINDOWS_S) - origin, dt)
    result = []
    for lo, hi in bounds:
        hit = target & (step[:-1] >= lo) & (step[1:] < hi)
        count = np.bincount(unit[:-1][hit], weights=weights[trial[:-1][hit]], minlength=len(readout))
        result.append(prior.regional(count, area) / ((hi - lo) * dt))
    return np.asarray(result).tolist()


def pack_units(profile, area):
    """Use anonymous rank distributions within a region, avoiding real-model unit pairing."""
    densities = [np.sort(np.asarray(profile['per_unit_primary_bin'])[area == region]) for region in range(2)]
    shapes = []
    for values in densities:
        total = values.sum()
        shape = None
        if total > 0.:
            shape = np.interp(CUMULATIVE_FRACTIONS, np.linspace(0., 1., len(values) + 1),
                              np.r_[0., values.cumsum() / total]).tolist()
        shapes.append(shape)
    return dict(ranked_density=[values.tolist() for values in densities], lorenz=shapes,
                empty_unit_fraction=[float((values == 0.).mean()) for values in densities])


def gain_readout(raw, graph, readout, expected_high, intended_high_gain):
    stem = f'outer_graph{graph}_'
    gain, contrast, high_units = [raw[stem + key] for key in (GAIN_KEY,
                                  'aftercurrent_gain_visual_contrast_hz', 'aftercurrent_gain_high_units')]
    lookup = np.full(len(gain), -1, dtype=int)
    lookup[readout] = np.arange(len(readout))
    high = lookup[high_units]
    assert np.all(high >= 0)
    np.testing.assert_array_equal(high_units, expected_high)
    np.testing.assert_array_equal(gain[high_units], intended_high_gain)
    return dict(scale=gain[readout].tolist(), contrast_hz=contrast[readout].tolist(),
                high_readout_units=high.tolist(),
                excitatory=(~raw[stem + 'network_inhibitory'][readout]).tolist())


def score_case(case, sources, ancestry, parent_graphs, arms):
    fit_path = archive.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    ancestor_path = archive.verified(case[ANCESTOR_STEM + '_path'], case[ANCESTOR_STEM + '_sha256'], sources)
    assert ancestry[fit_path] == case['parent_fit_sha256']
    assert ancestry[ancestor_path] == case[ANCESTOR_STEM + '_sha256']
    parent_case = archive.read(ancestor_path, case[ANCESTOR_STEM + '_sha256'], sources)
    for name in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256'):
        assert case[name] == parent_case[name]
    assert tuple(arm['name'] for arm in case['variants']) == arms
    baseline = next(arm for arm in parent_case['variants'] if arm['name'] == BASE)
    for key in ('raw_path', 'raw_sha256'):
        assert case['variants'][0][key] == baseline[key]

    with np.load(fit_path, allow_pickle=False) as fit:
        area, readout = fit['area'], fit['readout_indices']
        real_weight, sim_weight = [clock.balanced_weights(*(fit[prefix + k] for k in ('conditions', 'groups', 'weights')))
                                   for prefix in ('real_', 'sim_')]
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        real_early = localization.scaled_events(*localization.recorded_events(fit, sources), real_weight,
                                               len(area), 1 / 30_000., 0.)
        real_profile = resource.recording_profile(fit, real_weight, area)
        reference = prior.pack_profile(real_profile, real_early, population.recorded_counts(fit), fit, 'real_')
        reference.update(pack_units(reference, area))
        reference['subtwo_phase_density'] = [np.asarray(phase['regional'])[:, 0].tolist()
                                            for phase in real_profile['phases']]
        graphs = [{RECORDING: reference} for _ in range(2)]
        for arm in case['variants']:
            raw_path = archive.verified(arm['raw_path'], arm['raw_sha256'], sources)
            assert ancestry[raw_path] == arm['raw_sha256']
            with np.load(raw_path, allow_pickle=False) as raw:
                assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
                for key in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + key], fit['sim_' + key])
                parameters = json.loads(str(raw['parameters_json']))
                assert parameters['dt_s'] == .0001 and parameters['refractory_s'] == .0018
                for index, graph in enumerate(graphs):
                    profile = prior.model_profile(raw, index, fit, sim_weight, parameters)
                    profile.update(pack_units(profile, area))
                    profile['subtwo_phase_density'] = generated_subtwo_density(
                        raw, index, area, readout, sim_weight, parameters['dt_s'], parameters['start_s'])
                    if arm['name'] != BASE:
                        profile['readout_gain'] = gain_readout(raw, index, readout, arm['high_gain_units_by_graph'][index],
                                                              arm['aftercurrent_high_gain'])
                    graph[arm['name']] = profile
    for index, graph in enumerate(graphs):
        identity = (case['pair'], case['fold'], index)
        for name in (RECORDING, BASE):
            for key in ('primary_bins', 'per_unit_primary_bin', 'first_spike_cdf', 'phase_metrics', 'population_lag_r'):
                np.testing.assert_allclose(graph[name][key], parent_graphs[identity][name][key], rtol=0., atol=1e-12)
        graph['pair'], graph['fold'], graph['graph'] = identity
        graph['area_by_unit'] = area.tolist()
    return graphs


def gain_subgroup_change(graph, name, region, high):
    gain = graph[name]['readout_gain']
    units = np.arange(len(gain['scale']))
    group = np.isin(units, gain['high_readout_units'])
    if not high:
        group = ~group & np.asarray(gain['excitatory'])
    take = group & (np.asarray(graph['area_by_unit']) == region)
    baseline, treatment = (np.asarray(graph[arm]['per_unit_primary_bin'])[take] for arm in (BASE, name))
    return (treatment - baseline).mean()


def summarize(graphs, arms):
    names = (RECORDING, *arms)
    bins = np.asarray([[graph[name]['primary_bins'] for name in names] for graph in graphs])
    phases = np.asarray([[graph[name]['phase_metrics'] for name in names] for graph in graphs])
    contexts = np.asarray([[graph[name]['phase_context_density'] for name in names] for graph in graphs])
    cdf = np.asarray([[graph[name]['first_spike_cdf'] for name in names] for graph in graphs])
    lag = np.asarray([[graph[name]['population_lag_r'] for name in names] for graph in graphs])
    subtwo = np.asarray([[graph[name]['subtwo_phase_density'] for name in names] for graph in graphs])
    errors = abs(bins[:, 1:, TARGET_BIN] - bins[:, :1, TARGET_BIN])
    shape_rows = [[g for g in graphs if all(g[name]['lorenz'][region] is not None for name in names)]
                  for region in range(2)]
    result = {}
    wasserstein = {name: [] for name in arms}
    for index, name in enumerate(names):
        profiles = [graph[name] for graph in graphs]
        curves, top_part, shape_error = [], [], []
        for region in range(2):
            pairs = [(graph[RECORDING]['lorenz'][region], graph[name]['lorenz'][region]) for graph in graphs]
            shapepairs = np.asarray([(real, model) for real, model in pairs if real is not None and model is not None])
            supported = shape_rows[region]
            curves.append(np.mean([g[name]['lorenz'][region] for g in supported], axis=0).tolist()
                          if supported else None)
            top_part.append(prior.finite_mean([p['primary_unit_concentration'][region]['top_share'] for p in profiles]))
            shape_error.append(dict(graph_count=len(shapepairs),
                                    mae=float(np.abs(shapepairs[:, 1] - shapepairs[:, 0]).mean())
                                    if len(shapepairs) else None))
        if name == RECORDING:
            count_profiles = list({(g['pair'], g['fold']): g[name] for g in graphs}.values())
        else:
            count_profiles = profiles
        row = dict(bin_density=bins[:, index].mean(0).tolist(),
                   phase_metrics=phases[:, index].mean(0).tolist(),
                   phase_context_density=contexts[:, index].mean(0).tolist(),
                   subtwo_phase_density=subtwo[:, index].mean(0).tolist(),
                   primary_raw_events=np.sum([p['primary_raw_counts'][TARGET_BIN] for p in count_profiles], axis=0).tolist(),
                   primary_anonymous_lorenz=curves, primary_lorenz_mae=shape_error, primary_top_quarter_share=top_part,
                   primary_empty_unit_fraction=np.mean([p['empty_unit_fraction'] for p in profiles], axis=0).tolist(),
                   population_lag_r=lag[:, index].mean(0).tolist())
        if name != RECORDING:
            wasserstein[name] = np.asarray([
                [float(abs(np.asarray(graph[RECORDING]['ranked_density'][region])
                           - graph[name]['ranked_density'][region]).mean()) for region in range(2)]
                for graph in graphs
            ])
            row.update(primary_mae=float(errors[:, index - 1].mean()),
                       primary_region_mae=errors[:, index - 1].mean(0).tolist(),
                       primary_anonymous_unit_w1=float(wasserstein[name].mean()),
                       primary_anonymous_unit_w1_by_area=wasserstein[name].mean(0).tolist(),
                       phase_mae=abs(phases[:, index] - phases[:, 0]).mean(axis=(0, 2)).tolist(),
                       subtwo_phase_mae=abs(subtwo[:, index] - subtwo[:, 0]).mean(axis=(0, 2)).tolist(),
                       phase_context_mae=abs(contexts[:, index] - contexts[:, 0]).mean(axis=(0, 2)).tolist(),
                       first_spike_cdf_mae=float(abs(cdf[:, index] - cdf[:, 0]).mean()),
                       population_zero_lag_mae=float(abs(lag[:, index, 5] - lag[:, 0, 5]).mean()),
                       population_lag_curve_rmse=float(np.sqrt(((lag[:, index] - lag[:, 0]) ** 2).mean(1)).mean()))
        if name in (SHUFFLED, VISUAL_RANK):
            row['primary_model_high_low_gain_density_change'] = [
                [float(np.mean([gain_subgroup_change(g, name, region, high) for g in graphs]))
                 for region in range(2)] for high in (True, False)]
        result[name] = row
    paired = {}
    for low, high in combinations(arms, 2):
        i, j = arms.index(low), arms.index(high)
        diff = errors[:, j] - errors[:, i]
        wd = wasserstein[high] - wasserstein[low]
        rates = np.asarray([[g[name]['primary_rates_by_type'] for name in (low, high)] for g in graphs])
        shift = rates[:, 1] - rates[:, 0]
        match = (abs(shift).max(axis=(1, 2)) <= 1. + 1e-10)
        phase_rates = np.asarray([[g[n]['phase_rates_by_type'] for n in (low, high)] for g in graphs])
        phase_match = (abs(phase_rates[:, 1] - phase_rates[:, 0]).max(axis=(2, 3)) <= 1. + 1e-10)
        paired[prior.comparison_key(low, high)] = dict(
            primary_mae_change=float(diff.mean()), primary_mae_change_by_area=diff.mean(0).tolist(),
            primary_w1_change=float(wd.mean()), primary_w1_change_by_area=wd.mean(0).tolist(),
            graphs_with_lower_primary_mae=int((diff.mean(1) < -1e-12).sum()),
            graphs_with_lower_primary_w1=int((wd.mean(1) < -1e-12).sum()),
            primary_rate_matched_graphs=int(match.sum()), primary_mean_rate_shift_hz=shift.mean(0).tolist(),
            primary_rate_matched_mae_change=float(diff[match].mean()) if match.any() else None,
            primary_rate_matched_w1_change=float(wd[match].mean()) if match.any() else None,
            phase_rate_matched_graphs=phase_match.sum(0).tolist())
    return dict(graph_count=len(graphs), arms=result, contrasts=paired,
                common_lorenz_graph_counts=[len(supported) for supported in shape_rows])


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = summary['arms']
    colors = dict(zip(names, ('#27323e', '#748694', '#ad5c72', '#007a72'), strict=True))
    line_style = {RECORDING: '-', BASE: ':', SHUFFLED: '--', VISUAL_RANK: '-'}
    labels = summary.get('labels', {})
    fig, axes = plt.subplots(2, 2, figsize=(10.9, 7.4), layout='constrained')
    bins = np.asarray(summary['time_bin_edges_ms'])
    for region, area in enumerate(clock.AREAS):
        ax, shape = axes[:, region]
        ax.axvspan(50, 100, color='#e4eceb', lw=0)
        for name in names:
            row = summary['all_graphs']['arms'][name]
            ax.stairs(np.asarray(row['bin_density'])[:, region], bins, lw=2, color=colors[name], ls=line_style[name])
            profile = row['primary_anonymous_lorenz'][region]
            if profile is not None:
                shape.plot(CUMULATIVE_FRACTIONS, profile, linewidth=2, color=colors[name], ls=line_style[name])
        ax.set(title=f'{area} timing', xlabel='Time from visual onset (ms)', ylabel='Intervals per unit/s',
               ylim=(0, None), xticks=bins)
        n = summary['all_graphs']['common_lorenz_graph_counts'][region]
        shape.set(title=f'{area} spread across units at 50–100 ms ({n} graphs)',
                  xlabel='Fraction of units, ranked from least to most active', ylabel='Cumulative event share',
                  xlim=(0, 1), ylim=(0, 1))
        shape.plot([0., 1.], [0., 1.], color='#b1bac0', linestyle=':')
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.19)
    fig.legend(handles=[Line2D([], [], label=labels.get(name, name.replace('_', ' ').capitalize()),
                               color=colors[name], lw=2, ls=line_style[name]) for name in names],
               loc='outside lower center', frameon=False, ncol=len(names))
    fig.suptitle('Variation in aftercurrent strength and successive short intervals\n'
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
    manifest = archive.read(run / 'manifest.json', None, sources)
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == ARMS
    delivered = archive.read(prior.SOURCE / 'delivery_manifest.json', None, sources)
    assert delivered['validation'] == 'PASS'
    parent_score = prior.DIAGNOSTICS / 'summary.json'
    parent_rows = archive.read(parent_score, delivered['artifact_sha256'][str(parent_score.relative_to(clock.ROOT))],
                               sources)
    parent_graphs = {(g['pair'], g['fold'], g['graph']): g for g in parent_rows['graphs']}
    ancestry = {Path(p).resolve(): sha for p, sha in manifest['input_sha256'].items()}
    ancestry.update({(run / p).resolve(): sha for p, sha in manifest['raw_output_sha256'].items()})
    graphs, fresh = [], {}
    for case_name, checksum in sorted(manifest['case_files_sha256'].items()):
        case = archive.read(run / case_name, checksum, sources)
        for arm in case['variants']:
            if arm['name'] != BASE:
                fresh[str(Path(arm['raw_path']).resolve().relative_to(run))] = arm['raw_sha256']
        graphs.extend(score_case(case, sources, ancestry, parent_graphs, ARMS))
        print(f'Recounted {case["pair"]} fold {case["fold"] + 1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    assert len(graphs) == 32 and {(g['pair'], g['fold'], g['graph']) for g in graphs} == set(parent_graphs)
    paired = summarize(graphs, ARMS)
    pairs = sorted({row['pair'] for row in graphs})
    summary = dict(
        status='complete', arms=(RECORDING, *ARMS), labels=LABELS, areas=clock.AREAS, phases_s=clock.WINDOWS_S,
        lag_ms=(population.LAGS * population.BIN_S * 1_000).astype(int).tolist(),
        time_bin_edges_ms=(localization.EDGES_S * 1_000).astype(int).tolist(),
        unit_rank_cumulative_fractions=CUMULATIVE_FRACTIONS.tolist(),
        phase_metrics=(*prior.TIMING_LABELS, 'Rate (Hz)'),
        primary=parent_rows['primary'],
        scope='Graph-paired comparisons of synthetic spike timing against previously explored recordings. '
              'Unit W1 compares anonymous sorted 50–100 ms event rates within a region. Lorenz normalization '
              'compares concentration only where both recording and simulation produce at least one event. '
              'Plotted curves average over graphs with data in all arms within an area. '
              'Gain groups compare synthetic units only. Rate-matched groups describe E/I mean rate changes '
              'within 1 Hz in both regions. First-spike CDF error is a probability difference.',
        all_graphs=paired, by_pair={pair: summarize([g for g in graphs if g['pair'] == pair], ARMS) for pair in pairs},
        graphs=graphs,
    )
    output.mkdir(parents=True, exist_ok=True)
    figure, table = output / 'aftercurrentheterogeneity_timing.png', output / 'summary.json'
    render(summary, figure)
    save_json(table, summary)
    scripts = [__file__, prior.__file__, clock.__file__, localization.__file__, archive.__file__,
               resource.__file__, population.__file__]
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', fits=16, paired_graphs=32, simulated_profiles=96),
        input_sha256=sources, source_sha256={str(Path(p).resolve()): digest(p) for p in scripts},
        artifact_sha256={p.name: digest(p) for p in (figure, table)},
    ))


if __name__ == '__main__':
    main()
