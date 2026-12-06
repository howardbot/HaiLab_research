"""Score aftercurrent waveform interventions on native recorded and modeled spike timing."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import mechanistic_aftercurrentheterogeneity_visual as previous
from mechanistic_clockrefine_experiment import digest, save_json


prior, archive = previous.prior, previous.archive
clock, localization, population, resource = (previous.clock, previous.localization, previous.population,
                                              previous.resource)
SOURCE = previous.SOURCE.with_name('mechanistic_aftercurrenttiming')
DIAGNOSTICS = previous.DIAGNOSTICS.with_name('mechanistic_aftercurrenttiming_diagnostics')
BASE, RECORDING = previous.BASE, previous.RECORDING
EARLIER, LATER = 'aftercurrent_earlier_charge_matched', 'aftercurrent_later_charge_matched'
ARMS = (BASE, EARLIER, LATER)
TARGET_BIN = prior.TARGET_BIN
LOW, BROAD = 1, slice(1, None)
GAP_EDGES_MS = (1.8, 2.0, 2.2, 2.4, 3.0, 4.0)
GAP_LABELS = ('1.8–2.0', '2.0–2.2', '2.2–2.4', '2.4–3.0', '3.0–4.0')
ANCESTOR_STEM = 'parent_heterogeneity_case'
LABELS = {RECORDING: 'Recording', BASE: 'Intact', EARLIER: 'Earlier current', LATER: 'Later current'}
COLORS = {RECORDING: '#27323e', BASE: '#7a92a0', EARLIER: '#b9516d', LATER: '#007a72'}


def contextual_counts(events, weights, units, dt, origin):
    """Count each short-gap band with the same first-spike and antecedent convention."""
    step, trial, unit = events
    train = trial.astype(np.int64) * units + unit
    order = np.lexsort((step, train))
    step, trial, unit, train = (values[order] for values in (step, trial, unit, train))
    gap = np.diff(step)
    begin = step[1:-1]
    same = np.diff(train) == 0
    limits = clock.integer_edges(np.asarray(GAP_EDGES_MS) / 1_000., dt)
    time = clock.integer_edges(localization.EDGES_S - origin, dt)
    antecedent = clock.integer_edges(.012, dt)
    band = np.searchsorted(limits, gap[1:], side='right') - 1
    keep = (same[:-1] & same[1:] & (gap[:-1] < antecedent) & (gap[1:] >= limits[0])
            & (gap[1:] < limits[-1]) & (begin >= time[0]) & (step[2:] < time[-1]))
    n_bands = len(limits) - 1
    which_time = np.searchsorted(time, begin[keep], side='right') - 1
    key = (which_time * units + unit[1:-1][keep]) * n_bands + band[keep]
    shape = len(time) - 1, units, n_bands
    raw = np.bincount(key, minlength=np.prod(shape)).reshape(shape)
    weighted = np.bincount(key, weights=weights[trial[1:-1][keep]], minlength=np.prod(shape)).reshape(shape)
    return raw, weighted / localization.BIN_S


def additional_scores(profile, events, weights, area, dt, origin):
    counts, density = contextual_counts(events, weights, len(area), dt, origin)
    by_area = np.stack([density[:, area == i].mean(axis=1) for i in range(2)], axis=1)
    # Independent five-bin implementation must reproduce the unmodified primary endpoint.
    np.testing.assert_allclose(by_area[..., LOW], profile['primary_bins'], rtol=0., atol=1e-12)
    return dict(contextual_gap_density=by_area.tolist(),
                contextual_gap_raw=np.stack([counts[:, area == i].sum(axis=1)
                                             for i in range(2)], axis=1).tolist(),
                anonymous_unit_w1_support=previous.pack_units(profile, area)['ranked_density'])


def simulated_events(raw, index, readout):
    prefix = f'outer_graph{index}_'
    step, trial, unit = (raw[prefix + 'spike_' + key] for key in ('step', 'trial', 'unit'))
    lookup = np.full(len(raw[prefix + 'network_area']), -1, dtype=np.int64)
    lookup[readout] = np.arange(len(readout))
    unit = lookup[unit]
    keep = unit >= 0
    return step[keep], trial[keep], unit[keep]


def score_case(case, sources, ancestry, earlier_graphs, arms):
    fit_path = archive.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    ancestor = archive.verified(case[ANCESTOR_STEM + '_path'], case[ANCESTOR_STEM + '_sha256'], sources)
    assert ancestry[fit_path] == case['parent_fit_sha256']
    assert ancestry[ancestor] == case[ANCESTOR_STEM + '_sha256']
    parent_case = archive.read(ancestor, case[ANCESTOR_STEM + '_sha256'], sources)
    for field in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256'):
        assert case[field] == parent_case[field]
    baseline = next(arm for arm in parent_case['variants'] if arm['name'] == BASE)
    assert tuple(arm['name'] for arm in case['variants']) == arms
    for field in ('raw_path', 'raw_sha256'):
        assert case['variants'][0][field] == baseline[field]
    with np.load(fit_path, allow_pickle=False) as fit:
        area, readout = fit['area'], fit['readout_indices']
        real_weight, sim_weight = [clock.balanced_weights(*(fit[prefix + k] for k in ('conditions', 'groups', 'weights')))
                                   for prefix in ('real_', 'sim_')]
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        events = localization.recorded_events(fit, sources)
        dt = 1 / 30_000.
        early = localization.scaled_events(*events, real_weight, len(area), dt, 0.)
        original = resource.recording_profile(fit, real_weight, area)
        recording = prior.pack_profile(original, early, population.recorded_counts(fit), fit, 'real_')
        recording.update(additional_scores(recording, events, real_weight, area, dt, 0.))
        recording['unconditional_subtwo_phase_density'] = [np.asarray(phase['regional'])[:, 0].tolist()
                                                          for phase in original['phases']]
        rows = [{RECORDING: recording} for _ in range(2)]
        for arm in case['variants']:
            raw_path = archive.verified(arm['raw_path'], arm['raw_sha256'], sources)
            assert ancestry[raw_path] == arm['raw_sha256']
            with np.load(raw_path, allow_pickle=False) as raw:
                assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
                for field in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + field], fit['sim_' + field])
                parameters = json.loads(str(raw['parameters_json']))
                dt, origin = parameters['dt_s'], parameters['start_s']
                assert dt == .0001 and parameters['refractory_s'] == .0018
                for graph, row in enumerate(rows):
                    modeled = prior.model_profile(raw, graph, fit, sim_weight, parameters)
                    modeled.update(additional_scores(modeled, simulated_events(raw, graph, readout),
                                                     sim_weight, area, dt, origin))
                    modeled['unconditional_subtwo_phase_density'] = previous.generated_subtwo_density(
                        raw, graph, area, readout, sim_weight, dt, origin)
                    row[arm['name']] = modeled
    for graph, row in enumerate(rows):
        identity = (case['pair'], case['fold'], graph)
        for name in (RECORDING, BASE):
            for field in ('primary_bins', 'per_unit_primary_bin', 'first_spike_cdf', 'phase_metrics', 'population_lag_r'):
                np.testing.assert_allclose(row[name][field], earlier_graphs[identity][name][field],
                                           rtol=0., atol=1e-12)
            np.testing.assert_allclose(row[name]['unconditional_subtwo_phase_density'],
                                       earlier_graphs[identity][name]['subtwo_phase_density'],
                                       rtol=0., atol=1e-12)
        row['pair'], row['fold'], row['graph'] = identity
    return rows


def summarize(graphs, arms):
    names = (RECORDING, *arms)
    def collect(field):
        return np.asarray([[graph[name][field] for name in names] for graph in graphs])

    context = collect('contextual_gap_density')
    phase = collect('phase_metrics')
    context_phase = collect('phase_context_density')
    unconditional_subtwo = collect('unconditional_subtwo_phase_density')
    latency = collect('first_spike_cdf')
    lag = collect('population_lag_r')
    regional_error = abs(context[:, 1:] - context[:, :1])
    early_contextual = context.mean(axis=2)
    broad = context[..., BROAD].sum(-1)
    broad_error = abs(broad[:, 1:] - broad[:, :1])
    broad_early = broad.mean(axis=2)
    primary_error = regional_error[:, :, TARGET_BIN, :, LOW]
    results = {}
    for index, name in enumerate(names):
        grouped = list({(g['pair'], g['fold']): g for g in graphs}.values()) if name == RECORDING else graphs
        metrics = dict(contextual_gap_density=context[:, index].mean(0).tolist(),
                       contextual_gap_events=np.sum([g[name]['contextual_gap_raw'] for g in grouped], axis=0).tolist(),
                       broad_contextual_density=broad[:, index].mean(0).tolist(),
                       phase_density=phase[:, index].mean(0).tolist(),
                       phase_contextual_narrow_density=context_phase[:, index].mean(0).tolist(),
                       phase_subtwo_density=unconditional_subtwo[:, index].mean(0).tolist(),
                       first_spike_cdf=latency[:, index].mean(0).tolist(),
                       population_lag_r=lag[:, index].mean(0).tolist())
        if index:
            metrics.update(
                primary_mae=float(primary_error[:, index-1].mean()),
                primary_region_mae=primary_error[:, index-1].mean(0).tolist(),
                primary_anonymous_unit_w1=float(np.mean([
                    abs(np.asarray(g[name]['anonymous_unit_w1_support'][region])
                        - g[RECORDING]['anonymous_unit_w1_support'][region]).mean()
                    for g in graphs for region in range(2)])),
                contextual_gap_mae_by_bin=regional_error[:, index-1].mean(axis=(0, 2)).tolist(),
                early_contextual_gap_mae=abs(early_contextual[:, index] - early_contextual[:, 0])
                .mean(axis=(0, 1)).tolist(),
                broad_contextual_mae_by_bin=broad_error[:, index-1].mean(axis=(0, 2)).tolist(),
                broad_contextual_early_mae=float(abs(broad_early[:, index] - broad_early[:, 0]).mean()),
                phase_mae=abs(phase[:, index] - phase[:, 0]).mean(axis=(0, 2)).tolist(),
                phase_contextual_narrow_mae=abs(context_phase[:, index] - context_phase[:, 0])
                .mean(axis=(0, 2)).tolist(),
                phase_subtwo_mae=abs(unconditional_subtwo[:, index] - unconditional_subtwo[:, 0])
                .mean(axis=(0, 2)).tolist(),
                first_spike_cdf_mae=float(abs(latency[:, index] - latency[:, 0]).mean()),
                population_zero_lag_mae=float(abs(lag[:, index, 5] - lag[:, 0, 5]).mean()),
                population_lag_curve_rmse=float(np.sqrt(((lag[:, index] - lag[:, 0]) ** 2).mean(1)).mean()),
            )
        results[name] = metrics
    contrasts = {}
    for lower, higher in combinations(arms, 2):
        i, j = arms.index(lower), arms.index(higher)
        change = primary_error[:, j] - primary_error[:, i]
        rates = np.asarray([[g[name]['primary_rates_by_type'] for name in (lower, higher)] for g in graphs])
        shift = rates[:, 1] - rates[:, 0]
        match = (abs(shift).max(axis=(1, 2)) <= 1. + 1e-10)
        phase_rates = np.asarray([[g[name]['phase_rates_by_type'] for name in (lower, higher)] for g in graphs])
        phase_match = (abs(phase_rates[:, 1] - phase_rates[:, 0]).max(axis=(2, 3)) <= 1. + 1e-10)
        contrasts[prior.comparison_key(lower, higher)] = dict(
            primary_mae_change=float(change.mean()), primary_mae_change_by_area=change.mean(0).tolist(),
            graphs_with_lower_primary_mae=int((change.mean(1) < -1e-12).sum()),
            primary_rate_matched_graphs=int(match.sum()),
            primary_rate_matched_mae_change=float(change[match].mean()) if match.any() else None,
            primary_mean_rate_shift_hz=shift.mean(0).tolist(),
            phase_rate_matched_graphs=phase_match.sum(0).tolist(),
            contextual_density_change_50_100_ms=(context[:, j+1, TARGET_BIN] - context[:, i+1, TARGET_BIN])
            .mean(0).tolist(),
            contextual_density_change_0_250_ms=(early_contextual[:, j+1] - early_contextual[:, i+1]).mean(0).tolist(),
        )
    return dict(graph_count=len(graphs), arms=results, contrasts=contrasts)


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    bins = np.asarray(summary['time_bin_edges_ms'])
    band_x = np.arange(len(GAP_LABELS))
    groups = summary['all_graphs']['arms']
    names = tuple(summary['arms'])
    styles = {RECORDING: '-', BASE: ':', EARLIER: '--', LATER: '-'}
    for region, area in enumerate(clock.AREAS):
        timing, migration = axes[:, region]
        timing.axvspan(50, 100, color='#e4eceb', lw=0)
        migration.axvspan(.5, 1.5, color='#e4eceb', lw=0)
        for index, name in enumerate(names):
            density = np.asarray(groups[name]['contextual_gap_density'])
            timing.stairs(density[:, region, LOW], bins, lw=2, color=COLORS[name], ls=styles[name])
            migration.bar(band_x + (index - 1.5) * .2, density[TARGET_BIN, region],
                          color=COLORS[name], width=.18)
        timing.set(title=f'{area} target intervals', xlabel='Time from visual onset (ms)',
                   ylabel='Intervals per unit/s', ylim=(0, None), xticks=bins)
        migration.set(title=f'{area} intervals at 50–100 ms', xlabel='Spike interval (ms)',
                      ylabel='Intervals per unit/s', xticks=band_x, xticklabels=GAP_LABELS)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.19)
    fig.legend(handles=[Line2D([], [], label=LABELS[name], color=COLORS[name], ls=styles[name], lw=2)
                        for name in names], loc='outside lower center', frameon=False, ncol=4)
    fig.suptitle('Aftercurrent timing and short spike intervals\n'
                 'Intervals following a previous gap under 12 ms', fontsize=13, weight='semibold')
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
    delivered = archive.read(previous.SOURCE / 'delivery_manifest.json', None, sources)
    assert delivered['validation'] == 'PASS'
    prior_score = previous.DIAGNOSTICS / 'summary.json'
    parent = archive.read(prior_score, delivered['artifact_sha256'][str(prior_score.relative_to(clock.ROOT))], sources)
    earlier_graphs = {(g['pair'], g['fold'], g['graph']): g for g in parent['graphs']}
    ancestry = {Path(p).resolve(): sha for p, sha in manifest['input_sha256'].items()}
    ancestry.update({(run / p).resolve(): sha for p, sha in manifest['raw_output_sha256'].items()})
    graphs, fresh = [], {}
    for case_name, checksum in sorted(manifest['case_files_sha256'].items()):
        case = archive.read(run / case_name, checksum, sources)
        for arm in case['variants']:
            if arm['name'] != BASE:
                fresh[str(Path(arm['raw_path']).resolve().relative_to(run))] = arm['raw_sha256']
        graphs.extend(score_case(case, sources, ancestry, earlier_graphs, ARMS))
        print(f'Recounted {case["pair"]} fold {case["fold"] + 1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    assert len(graphs) == 32 and {(g['pair'], g['fold'], g['graph']) for g in graphs} == set(earlier_graphs)
    paired = summarize(graphs, ARMS)
    np.testing.assert_allclose(paired['arms'][BASE]['primary_mae'],
                               parent['all_graphs']['arms'][BASE]['primary_mae'], rtol=0., atol=1e-12)
    pairs = sorted({row['pair'] for row in graphs})
    summary = dict(
        status='complete', arms=(RECORDING, *ARMS), labels=LABELS, areas=clock.AREAS, phases_s=clock.WINDOWS_S,
        lag_ms=(population.LAGS * population.BIN_S * 1_000).astype(int).tolist(),
        time_bin_edges_ms=(localization.EDGES_S * 1_000).astype(int).tolist(), gap_bin_edges_ms=GAP_EDGES_MS,
        phase_metrics=(*prior.TIMING_LABELS, 'Rate (Hz)'),
        primary=parent['primary'], all_graphs=paired,
        by_pair={pair: summarize([g for g in graphs if g['pair'] == pair], ARMS) for pair in pairs},
        scope='Descriptive paired comparisons on previously explored single-visual-stimulus records. '
              'Contextual interval densities include both target spikes inside [0,250) ms and a preceding gap '
              'under 12 ms. Adjacent bands are compared with the same eligibility rule. Broad contextual density '
              'uses [2.0,4.0) ms. Rate-matching uses the four simulated E/I group means within 1 Hz. '
              'First-spike CDF errors are probability differences. Gap redistribution describes distributions, '
              'without pairing particular events across arms.',
        graphs=graphs,
    )
    output.mkdir(parents=True, exist_ok=True)
    figure, table = output / 'aftercurrenttiming_timing.png', output / 'summary.json'
    render(summary, figure)
    save_json(table, summary)
    scripts = [__file__, previous.__file__, prior.__file__, clock.__file__, localization.__file__,
               archive.__file__, resource.__file__, population.__file__]
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', fits=16, paired_graphs=32, simulated_profiles=96),
        input_sha256=sources, source_sha256={str(Path(p).resolve()): digest(p) for p in scripts},
        artifact_sha256={p.name: digest(p) for p in (figure, table)},
    ))


if __name__ == '__main__':
    main()
