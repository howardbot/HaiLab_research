"""Score per-cell refractory phenotypes against native single-stimulus recordings."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import mechanistic_aftercurrentmatchedgate_visual as previous
from mechanistic_clockrefine_experiment import digest, save_json


timing, archive = previous.timing, previous.archive
BASE, RECORDING = previous.VISUAL, previous.RECORDING
SPARSE = 'refractory_sparse_fast_e'
DISTRIBUTED = 'refractory_distributed_fast_e'
ARMS = (BASE, SPARSE, DISTRIBUTED)
SOURCE = previous.SOURCE.with_name('mechanistic_refractoryphenotype')
DIAGNOSTICS = previous.DIAGNOSTICS.with_name('mechanistic_refractoryphenotype_diagnostics')
GAP_EDGES_MS = (0., 1., 1.4, 1.6, 1.8, 2., 2.2, 2.4, 3., 4.)
N_BANDS = len(GAP_EDGES_MS) - 1
ANCESTOR = 'parent_matched_gate_case'
REFRACTORY_FIELD = 'phenotype_refractory_steps_by_unit'
RESET_FIELD = 'phenotype_reset_steps_by_unit'


def same_train_gaps(events, n_units):
    step, trial, unit = events
    train = trial.astype(np.int64) * n_units + unit
    order = np.lexsort((step, train))
    step, trial, unit, train = (field[order] for field in (step, trial, unit, train))
    use = np.diff(train) == 0
    return step[:-1][use], step[1:][use], trial[1:][use], unit[1:][use]


def interval_profile(events, area, weights, dt, origin):
    """Count native adjacent gaps with both endpoints inside a phase."""
    begin, end, trial, unit = same_train_gaps(events, len(area))
    edges = timing.clock.integer_edges(np.asarray(GAP_EDGES_MS) / 1000., dt)
    bounds = timing.clock.integer_edges(np.asarray(timing.clock.WINDOWS_S) - origin, dt)
    band = np.searchsorted(edges, end - begin, side='right') - 1
    n = len(area) * N_BANDS
    counts, density = [], []
    for (phase_start, phase_stop), (start, stop) in zip(timing.clock.WINDOWS_S, bounds, strict=True):
        eligible = (begin >= start) & (end < stop) & (band >= 0) & (band < N_BANDS)
        key = unit[eligible] * N_BANDS + band[eligible]
        raw = np.bincount(key, minlength=n).reshape(len(area), N_BANDS)
        weighted = np.bincount(key, weights=weights[trial[eligible]], minlength=n).reshape(raw.shape)
        counts.append(raw)
        density.append(weighted / (phase_stop - phase_start))
    return np.asarray(counts), np.asarray(density)


def add_interval_profile(profile, events, area, weights, dt, origin):
    counts, density = interval_profile(events, area, weights, dt, origin)
    raw_by_area = np.stack([counts[:, area == region].sum(1) for region in range(2)], axis=1)
    by_area = np.stack([density[:, area == region].mean(1) for region in range(2)], axis=1)
    np.testing.assert_allclose(by_area[..., 4], profile['unconditional_subtwo_phase_density'], rtol=0., atol=1e-10)
    fast_index = timing.prior.TIMING_METRICS.index(timing.clock.FAST)
    np.testing.assert_allclose(by_area[..., 5:].sum(-1), np.asarray(profile['phase_metrics'])[..., fast_index],
                               rtol=0., atol=1e-10)
    return dict(profile, unconditional_gap_counts=raw_by_area.tolist(),
                unconditional_gap_density=by_area.tolist()), density


def refractory_profile(raw, graph, area, readout, parameters, intervention):
    """Verify the reported absolute guard for every emitted cell on its native clock."""
    prefix = f'outer_graph{graph}_'
    events = tuple(raw[prefix + 'spike_' + field] for field in ('step', 'trial', 'unit'))
    network_area = raw[prefix + 'network_area']
    inhibitory = raw[prefix + 'network_inhibitory']
    dt = parameters['dt_s']
    standard = int(timing.clock.integer_edges(parameters['refractory_s'], dt))
    observed_e = np.isin(np.arange(len(network_area)), readout) & ~inhibitory
    if intervention:
        by_unit = raw[prefix + REFRACTORY_FIELD]
        reset = raw[prefix + RESET_FIELD]
        np.testing.assert_array_equal(reset, by_unit - 4 * observed_e)
    else:
        by_unit = np.full(len(network_area), standard, dtype=np.int64)
        reset = by_unit - 4 * observed_e
    assert by_unit.shape == network_area.shape and np.issubdtype(by_unit.dtype, np.integer)
    assert np.all((by_unit > 0) & (by_unit <= standard))
    np.testing.assert_array_equal(network_area[readout], area)
    changed = by_unit < standard
    assert not np.any(changed & ~observed_e)
    begin, end, _, unit = same_train_gaps(events, len(network_area))
    assert np.all(end - begin >= by_unit[unit] + 1)
    sentinel = np.iinfo(np.int64).max
    minimum = np.full(len(network_area), sentinel, np.int64)
    np.minimum.at(minimum, unit, end - begin)
    return dict(ref_steps_observed=by_unit[readout].tolist(), reset_steps_observed=reset[readout].tolist(),
                short_observed=changed[readout].tolist(),
                inhibitory_observed=inhibitory[readout].tolist(),
                minimum_isi_ticks_observed=[int(step) if step != sentinel else None for step in minimum[readout]])


def score_candidate(raw, graph, fit, weights, parameters, intervention, inherited):
    dt, origin = parameters['dt_s'], parameters['start_s']
    area, readout = fit['area'], fit['readout_indices']
    assert dt == .0001 and parameters['refractory_s'] == .0018
    phenotype = refractory_profile(raw, graph, area, readout, parameters, intervention)
    events = timing.simulated_events(raw, graph, readout)
    if intervention:
        # The legacy scoring adapter has one global floor. The per-cell guards
        # were checked above, so use their minimum for this redundant check.
        score_parameters = dict(parameters, refractory_s=min(phenotype['ref_steps_observed']) * dt)
        profile = timing.prior.model_profile(raw, graph, fit, weights, score_parameters)
        profile.update(timing.additional_scores(profile, events, weights, area, dt, origin))
        profile['unconditional_subtwo_phase_density'] = timing.previous.generated_subtwo_density(
            raw, graph, area, readout, weights, dt, origin)
    else:
        profile = inherited
    profile, per_unit_density = add_interval_profile(profile, events, area, weights, dt, origin)
    profile['refractory_phenotype'] = phenotype
    profile['per_unit_gap_density_early'] = per_unit_density[1].tolist()
    return profile


def score_case(case, sources, ancestry, parent_graphs, arms):
    fit_path = archive.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    ancestor = archive.verified(case[ANCESTOR + '_path'], case[ANCESTOR + '_sha256'], sources)
    assert ancestry[fit_path] == case['parent_fit_sha256']
    assert ancestry[ancestor] == case[ANCESTOR + '_sha256']
    original = archive.read(ancestor, case[ANCESTOR + '_sha256'], sources)
    for field in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256'):
        assert original[field] == case[field]
    old = {arm['name']: arm for arm in original['variants']}
    assert tuple(arm['name'] for arm in case['variants']) == arms
    graphs = [dict(pair=case['pair'], fold=case['fold'], graph=i) for i in range(2)]
    parents = [parent_graphs[row['pair'], row['fold'], row['graph']] for row in graphs]
    with np.load(fit_path, allow_pickle=False) as fit:
        area = fit['area']
        weights = [timing.clock.balanced_weights(*(fit[prefix + field] for field in ('conditions', 'groups', 'weights')))
                   for prefix in ('real_', 'sim_')]
        events = timing.localization.recorded_events(fit, sources)
        recorded, per_unit = add_interval_profile(parents[0][RECORDING], events, area, weights[0], 1 / 30000., 0.)
        recorded['per_unit_gap_density_early'] = per_unit[1].tolist()
        for row in graphs:
            row[RECORDING] = recorded
            row['area_by_observed_unit'] = area.tolist()
        for arm in case['variants']:
            name = arm['name']
            intervention = name != BASE
            raw_path = archive.verified(arm['raw_path'], arm['raw_sha256'], sources)
            assert ancestry[raw_path] == arm['raw_sha256']
            if not intervention:
                for field in ('raw_path', 'raw_sha256', 'treatment_parameters_json'):
                    assert arm[field] == old[name][field]
            with np.load(raw_path, allow_pickle=False) as raw:
                assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
                for field in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + field], fit['sim_' + field])
                parameters = json.loads(str(raw['parameters_json']))
                for i, row in enumerate(graphs):
                    row[name] = score_candidate(raw, i, fit, weights[1], parameters, intervention, parents[i].get(name))
    return graphs


def interval_summary(graphs, arms):
    names = (RECORDING, *arms)
    sizes = np.asarray([[g[name]['unconditional_gap_density'] for name in names] for g in graphs])
    errors = np.abs(sizes[:, 1:] - sizes[:, :1])
    results = {}
    for i, name in enumerate(names):
        unique = list({(g['pair'], g['fold']): g for g in graphs}.values()) if name == RECORDING else graphs
        result = dict(density=sizes[:, i].mean(axis=0).tolist(),
                      counts=np.sum([g[name]['unconditional_gap_counts'] for g in unique], axis=0).tolist())
        if i:
            result['mae'] = errors[:, i - 1].mean(axis=(0, 2)).tolist()
            result['short_cell_count_by_area'] = np.asarray([
                np.bincount(g['area_by_observed_unit'], weights=g[name]['refractory_phenotype']['short_observed'], minlength=2)
                for g in graphs]).astype(int).tolist()
        results[name] = result
    return results


def phenotype_summary(graphs):
    result = []
    for row in graphs:
        area = np.asarray(row['area_by_observed_unit'])
        sparse, distributed = (row[name]['refractory_phenotype'] for name in (SPARSE, DISTRIBUTED))
        np.testing.assert_array_equal(sparse['inhibitory_observed'], distributed['inhibitory_observed'])
        excitatory = ~np.asarray(sparse['inhibitory_observed'])
        sparse_ref, distributed_ref = (np.asarray(x['ref_steps_observed']) for x in (sparse, distributed))
        assert np.all(np.isin(sparse_ref, (15, 18)))
        savings = []
        for region in range(2):
            eligible = (area == region) & excitatory
            assert np.ptp(distributed_ref[eligible]) <= 1
            total = (18 - sparse_ref[eligible]).sum()
            assert total == (18 - distributed_ref[eligible]).sum()
            savings.append(int(total))
        result.append(dict(pair=row['pair'], fold=row['fold'], graph=row['graph'],
                           ticks_reduced_per_area=savings))
    return result


def rate_summary(graphs, arms):
    names = (RECORDING, *arms)
    rates = np.asarray([[np.asarray(g[name]['phase_metrics'])[..., -1] for name in names] for g in graphs])
    return {name: dict(mean_rate_hz=rates[:, i].mean(0).tolist(),
                       mae_hz=abs(rates[:, i] - rates[:, 0]).mean((0, 2)).tolist(),
                       mae_hz_by_area=abs(rates[:, i] - rates[:, 0]).mean(0).tolist())
            for i, name in enumerate(names)}


def late_comparisons(graphs, arms):
    fast = timing.prior.TIMING_METRICS.index(timing.clock.FAST)
    result = {}
    for low, high in combinations(arms, 2):
        real, before, after = np.moveaxis(np.asarray([[row[name]['phase_metrics'][2] for name in
                                                       (RECORDING, low, high)] for row in graphs]), 1, 0)
        change = np.abs(after[:, :, fast] - real[:, :, fast]) - np.abs(before[:, :, fast] - real[:, :, fast])
        rates = np.asarray([[row[name]['phase_rates_by_type'][2] for name in (low, high)] for row in graphs])
        match = np.max(abs(rates[:, 1] - rates[:, 0]), axis=(1, 2)) <= 1. + 1e-10
        result[timing.prior.comparison_key(low, high)] = dict(
            mae_change=float(change.mean()), rate_matched_graph_count=int(match.sum()),
            rate_matched_mae_change=float(change[match].mean()) if np.any(match) else None)
    return result


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = tuple(summary['arms'])
    labels = {RECORDING: 'Recording', BASE: 'Visual-state gate'}
    labels.update(summary['variant_labels'])
    colors = dict(zip(names, ('#27323e', '#007a72', '#a74771', '#6355a3'), strict=True))
    lines = dict(zip(names, ('-', '--', '-', '-.'), strict=True))
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout='constrained')
    for region, area in enumerate(summary['areas']):
        focal, intervals = axes[:, region]
        focal.axvspan(50., 100., color='#e4eceb', lw=0)
        intervals.axvspan(1.8, 2.2, color='#e4eceb', lw=0)
        for name in names:
            bands = np.asarray(summary['all_graphs']['arms'][name]['contextual_gap_density'])[:, region, timing.LOW]
            unconditional = np.asarray(summary['native_isi']['all_graphs'][name]['density'])[1][region]
            style = dict(color=colors[name], ls=lines[name], linewidth=2.)
            focal.stairs(bands, summary['time_bin_edges_ms'], **style)
            intervals.stairs(unconditional / np.diff(GAP_EDGES_MS), GAP_EDGES_MS, **style)
        focal.set(title=f'{area} successive 2.0–2.2 ms intervals', xlabel='Time from visual onset (ms)',
                  ylabel='Intervals per unit/s', ylim=(0, None), xticks=summary['time_bin_edges_ms'])
        intervals.set(title=f'{area} all 0–250 ms intervals', xlabel='Interspike interval (ms)',
                      ylabel='Intervals per unit/s/ms', ylim=(0, None), xlim=(1., 4.),
                      xticks=(1., 1.4, 1.8, 2.2, 2.6, 3., 3.5, 4.))
    for axis in axes.flat:
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.18)
    handles = [Line2D([], [], color=colors[name], ls=lines[name], lw=2., label=labels[name]) for name in names]
    figure.legend(handles=handles, loc='outside lower center', frameon=False, ncol=3)
    figure.suptitle('Absolute refractory phenotype and native spike timing', fontsize=13, weight='semibold')
    figure.savefig(path, dpi=175)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=SOURCE)
    parser.add_argument('--output-dir', type=Path, default=DIAGNOSTICS)
    options = parser.parse_args()
    run, output = options.run.resolve(), options.output_dir.resolve()
    sources = {}
    manifest = archive.read(run / 'manifest.json', None, sources)
    arms = tuple(manifest['variant_names'])
    assert manifest['status'] == 'complete' and arms == ARMS
    delivered = archive.read(previous.SOURCE / 'delivery_manifest.json', None, sources)
    assert delivered['validation'] == 'PASS'
    score_path = previous.DIAGNOSTICS / 'summary.json'
    score_key = str(score_path.relative_to(timing.clock.ROOT))
    prior = archive.read(score_path, delivered['artifact_sha256'][score_key], sources)
    parent_graphs = {(g['pair'], g['fold'], g['graph']): g for g in prior['graphs']}
    ancestry = {Path(p).resolve(): sha for p, sha in manifest['input_sha256'].items()}
    ancestry.update({(run / p).resolve(): sha for p, sha in manifest['raw_output_sha256'].items()})
    graphs, fresh = [], {}
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        case = archive.read(run / name, checksum, sources)
        for active in case['variants'][1:]:
            fresh[str(Path(active['raw_path']).resolve().relative_to(run))] = active['raw_sha256']
        graphs.extend(score_case(case, sources, ancestry, parent_graphs, arms))
        print(f'Scored {case["pair"]} fold {case["fold"] + 1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    assert len(graphs) == 32 and {(g['pair'], g['fold'], g['graph']) for g in graphs} == set(parent_graphs)
    paired = timing.summarize(graphs, arms)
    for name in (RECORDING, BASE):
        np.testing.assert_equal(paired['arms'][name], prior['all_graphs']['arms'][name])
    groups = {pair: [g for g in graphs if g['pair'] == pair] for pair in sorted({g['pair'] for g in graphs})}
    summary = dict(
        status='complete', arms=(RECORDING, *arms), areas=timing.clock.AREAS,
        variant_labels={SPARSE: 'Sparse fast E', DISTRIBUTED: 'Distributed fast E'},
        phases_s=timing.clock.WINDOWS_S, time_bin_edges_ms=prior['time_bin_edges_ms'],
        gap_bin_edges_ms=prior['gap_bin_edges_ms'], lag_ms=prior['lag_ms'], primary=prior['primary'],
        phase_metrics=prior['phase_metrics'], all_graphs=paired, late_2_4ms_contrasts=late_comparisons(graphs, arms),
        by_pair={pair: timing.summarize(rows, arms) for pair, rows in groups.items()},
        phase_rates=rate_summary(graphs, arms),
        phase_rates_by_pair={pair: rate_summary(rows, arms) for pair, rows in groups.items()},
        phenotype_plan=phenotype_summary(graphs),
        native_isi=dict(edges_ms=GAP_EDGES_MS, all_graphs=interval_summary(graphs, arms),
                        by_pair={pair: interval_summary(rows, arms) for pair, rows in groups.items()}),
        scope='Recordings and simulated spike arrays are scored at their native clocks. Focal contextual intervals '
              'may use a preceding spike outside 0–250 ms, but both target endpoints must be inside that phase. '
              'Unconditional phase intervals require both spikes inside the same phase. Per-unit simulation '
              'statistics use anonymous ranks when compared with recordings. Density weighs trials by '
              'condition and group, then weights observed units equally within each area.',
        graphs=graphs,
    )
    output.mkdir(parents=True, exist_ok=True)
    figure, table = output / 'refractoryphenotype_timing.png', output / 'summary.json'
    render(summary, figure)
    save_json(table, summary)
    scripts = [__file__, previous.__file__, timing.__file__, timing.previous.__file__, timing.prior.__file__,
               timing.clock.__file__, timing.localization.__file__, archive.__file__, timing.population.__file__]
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', fits=16, paired_graphs=32, simulated_profiles=96,
                                           new_profiles=64, inherited_profiles=32),
        input_sha256=sources, source_sha256={str(Path(p).resolve()): digest(p) for p in scripts},
        artifact_sha256={p.name: digest(p) for p in (figure, table)},
    ))


if __name__ == '__main__':
    main()
