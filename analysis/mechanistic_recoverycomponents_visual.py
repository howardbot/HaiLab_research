"""Score a paired 2×2 intervention on the post-spike reset and refractory clocks."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_refractorywindow_visual as window
from mechanistic_clockrefine_experiment import digest, save_json


phenotype, timing, archive = window.phenotype, window.timing, window.archive
SOURCE = window.SOURCE.with_name('mechanistic_recoverycomponents')
DIAGNOSTICS = window.DIAGNOSTICS.with_name('mechanistic_recoverycomponents_diagnostics')
BASE, COMBINED, RECORDING = window.BASE, window.WINDOW, window.RECORDING
CLAMP = 'recovery_visual_window_clamp_only_e'
RELEASE = 'recovery_visual_window_release_only_e'
ARMS = (BASE, COMBINED, CLAMP, RELEASE)
COMPONENTS = {CLAMP: (True, False), RELEASE: (False, True)}
ANCESTOR = 'parent_refractory_window_case'
LABELS = {
    RECORDING: 'Recording', BASE: 'Visual-state gate', COMBINED: 'Both clocks earlier',
    CLAMP: 'Reset clamp ends earlier', RELEASE: 'Absolute refractory ends earlier',
}


def validate_clocks(raw, graph, fit, parameters, changes):
    """Use each launch's START drive and emitted spike clocks to check native gaps."""
    prefix = f'outer_graph{graph}_'
    step, trial, unit = (raw[prefix + 'spike_' + key] for key in ('step', 'trial', 'unit'))
    ref = raw[prefix + 'spike_refractory_steps']
    clamp = raw[prefix + 'spike_reset_clamp_steps']
    area, readout = raw[prefix + 'network_area'], fit['readout_indices']
    inhibitory = raw[prefix + 'network_inhibitory']
    observed_e = np.isin(np.arange(len(area)), readout) & ~inhibitory
    ref_plan = raw[prefix + phenotype.REFRACTORY_FIELD]
    clamp_plan = raw[prefix + phenotype.RESET_FIELD]
    profile = raw[prefix + 'aftercurrent_state_exc_drive']
    threshold = float(raw[prefix + 'phenotype_window_threshold'])
    shorten_clamp, shorten_ref = changes
    assert threshold == .5
    for name, expected in zip(('phenotype_shorten_clamp', 'phenotype_shorten_refractory'), changes, strict=True):
        assert bool(raw[prefix + name]) == expected
    assert ref.shape == clamp.shape == step.shape == trial.shape == unit.shape
    assert np.issubdtype(ref.dtype, np.integer) and np.issubdtype(clamp.dtype, np.integer)
    assert np.all((step >= 1) & (step <= len(profile)))
    np.testing.assert_array_equal(area[readout], fit['area'])
    dt, origin = parameters['dt_s'], parameters['start_s']
    standard = int(timing.clock.integer_edges(parameters['refractory_s'], dt))
    clamp_base = standard - 4 * observed_e
    assert standard == 18
    np.testing.assert_array_equal(clamp_plan, ref_plan - 4 * observed_e)
    assert np.all(ref_plan <= standard) and not np.any((ref_plan < standard) & ~observed_e)
    capable = ref_plan[unit] < standard
    can_shift, = np.nonzero(capable)
    permitted = can_shift[profile[step[can_shift] - 1, area[unit[can_shift]]] >= threshold]
    expected_ref = np.full(step.shape, standard)
    expected_clamp = clamp_base[unit]
    if shorten_ref:
        expected_ref[permitted] = ref_plan[unit[permitted]]
    if shorten_clamp:
        expected_clamp[permitted] = clamp_plan[unit[permitted]]
    np.testing.assert_array_equal(ref, expected_ref)
    np.testing.assert_array_equal(clamp, expected_clamp)
    assert np.all((clamp >= 1) & (clamp <= ref))
    assert np.all(clamp[observed_e[unit]] < ref[observed_e[unit]])

    order = np.lexsort((step, trial.astype(np.int64) * len(area) + unit))
    s, t, u = step[order], trial[order], unit[order]
    same = (np.diff(t) == 0) & (np.diff(u) == 0)
    gaps = np.diff(s)
    assert np.all(gaps[same] >= ref[order][:-1][same] + 1)
    minimum = np.full(len(area), np.iinfo(np.int64).max)
    np.minimum.at(minimum, u[1:][same], gaps[same])

    observed_spike = observed_e[unit]
    edges = timing.clock.integer_edges(np.asarray(window.SUPPORT_WINDOWS_S) - origin, dt)
    occupancy = np.zeros((len(edges), 2, 4), dtype=np.int64)
    for index, (start, end) in enumerate(edges):
        phase = (step - 1 >= start) & (step - 1 < end)
        for region in range(2):
            eligible = phase & observed_spike & (area[unit] == region)
            occupancy[index, region] = (eligible.sum(), (eligible & capable).sum(),
                                        (eligible & (clamp < clamp_base[unit])).sum(),
                                        (eligible & (ref < standard)).sum())
    settings = dict(
        ref_steps_observed=(ref_plan if shorten_ref else np.full(len(area), standard))[readout].tolist(),
        reset_steps_observed=(clamp_plan if shorten_clamp else clamp_base)[readout].tolist(),
        short_observed=((ref_plan[readout] < standard) & shorten_ref).tolist(),
        shortened_clamp_observed=((clamp_plan[readout] < clamp_base[readout]) & shorten_clamp).tolist(),
        inhibitory_observed=inhibitory[readout].tolist(),
        minimum_isi_ticks_observed=[int(value) if value != np.iinfo(np.int64).max else None for value in minimum[readout]],
    )
    exposure = dict(counts=occupancy.tolist(), checked_spikes=len(step), checked_gaps=int(np.count_nonzero(same)))
    return settings, exposure


def score_candidate(raw, graph, fit, weights, parameters, changes):
    area, readout = fit['area'], fit['readout_indices']
    dt, origin = parameters['dt_s'], parameters['start_s']
    assert dt == .0001 and parameters['refractory_s'] == .0018
    settings, exposure = validate_clocks(raw, graph, fit, parameters, changes)
    # The inherited adapter verifies a uniform floor after the actual event clocks were checked above.
    scoring_parameters = dict(parameters, refractory_s=min(settings['ref_steps_observed']) * dt)
    events = timing.simulated_events(raw, graph, readout)
    profile = timing.prior.model_profile(raw, graph, fit, weights, scoring_parameters)
    profile.update(timing.additional_scores(profile, events, weights, area, dt, origin))
    profile['unconditional_subtwo_phase_density'] = timing.previous.generated_subtwo_density(raw, graph, area, readout,
                                                                                             weights, dt, origin)
    profile, unit_density = phenotype.add_interval_profile(profile, events, area, weights, dt, origin)
    profile['per_unit_gap_density_early'] = unit_density[1].tolist()
    profile['refractory_phenotype'] = settings
    profile['component_clocks'] = exposure
    return profile


def score_case(case, sources, ancestry, parents):
    fit_path = archive.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    parent_path = archive.verified(case[ANCESTOR + '_path'], case[ANCESTOR + '_sha256'], sources)
    assert ancestry[fit_path] == case['parent_fit_sha256']
    assert ancestry[parent_path] == case[ANCESTOR + '_sha256']
    parent_case = archive.read(parent_path, case[ANCESTOR + '_sha256'], sources)
    for field in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256'):
        assert case[field] == parent_case[field]
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    inherited = {arm['name']: arm for arm in parent_case['variants']}
    paths = {}
    for arm in case['variants']:
        name = arm['name']
        path = archive.verified(arm['raw_path'], arm['raw_sha256'], sources)
        assert ancestry[path] == arm['raw_sha256']
        if name not in COMPONENTS:
            for field in ('raw_path', 'raw_sha256', 'treatment_parameters_json'):
                assert arm[field] == inherited[name][field]
        paths[name] = path

    rows = []
    for graph in range(2):
        prior = parents[case['pair'], case['fold'], graph]
        rows.append({name: prior[name] for name in ('pair', 'fold', 'graph', 'area_by_observed_unit', RECORDING, BASE, COMBINED)})
    with (np.load(fit_path, allow_pickle=False) as fit, np.load(paths[COMBINED], allow_pickle=False) as frozen):
        weights = timing.clock.balanced_weights(*(fit['sim_' + key] for key in ('conditions', 'groups', 'weights')))
        for name, changes in COMPONENTS.items():
            with np.load(paths[name], allow_pickle=False) as raw:
                assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
                for field in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + field], fit['sim_' + field], err_msg=field)
                np.testing.assert_array_equal(raw['parameters_json'], frozen['parameters_json'])
                parameters = json.loads(str(raw['parameters_json']))
                for graph, row in enumerate(rows):
                    prefix = f'outer_graph{graph}_'
                    for field in (phenotype.REFRACTORY_FIELD, phenotype.RESET_FIELD, 'network_inhibitory',
                                  'network_area', 'network_readout_indices', 'aftercurrent_state_exc_drive'):
                        np.testing.assert_array_equal(raw[prefix + field], frozen[prefix + field], err_msg=field)
                    row[name] = score_candidate(raw, graph, fit, weights, parameters, changes)
    return rows


def interaction_summary(rows):
    """Calculate density-scale additive contrasts with each graph as its own control."""
    fields = ('contextual_gap_density', 'unconditional_gap_density', 'phase_context_density')
    result = {}
    for field in fields:
        base, both, clamp, release = (np.asarray([row[arm][field] for row in rows]) for arm in ARMS)
        interaction = both - clamp - release + base
        result[field] = dict(clamp_only_minus_base=(clamp - base).mean(axis=0).tolist(),
                             release_only_minus_base=(release - base).mean(axis=0).tolist(),
                             both_minus_base=(both - base).mean(axis=0).tolist(),
                             interaction=interaction.mean(axis=0).tolist())
        if field == 'contextual_gap_density':
            focal = interaction[:, timing.TARGET_BIN, :, timing.LOW]
            result['focal_graph_area_interaction'] = focal.tolist()
            result['focal_mean_interaction_by_area'] = focal.mean(axis=0).tolist()
    return result


def occupancy_summary(rows):
    result = {}
    for name in COMPONENTS:
        values = [row[name]['component_clocks'] for row in rows]
        counts = np.sum([value['counts'] for value in values], axis=0)
        observed, capable, reset, ref = np.moveaxis(counts, -1, 0)
        assert np.all(capable <= observed) and np.all(reset <= capable) and np.all(ref <= capable)
        assert not np.any(counts[[0, -1], :, 2:])
        assert not np.any(ref if name == CLAMP else reset)
        result[name] = dict(
            counts=counts.tolist(),
            reset_shortened_fraction_of_e=np.divide(reset, observed, out=np.zeros(observed.shape, float),
                                                    where=observed > 0).tolist(),
            refractory_shortened_fraction_of_e=np.divide(ref, observed, out=np.zeros(observed.shape, float),
                                                         where=observed > 0).tolist(),
            checked_spikes=sum(value['checked_spikes'] for value in values),
            checked_gaps=sum(value['checked_gaps'] for value in values))
    return dict(window_s=window.SUPPORT_WINDOWS_S,
                counts_order=('observed_e', 'eligible_cell', 'shorter_clamp', 'shorter_refractory'), arms=result)


def render(summary, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = summary['arms']
    palette = dict(zip(names, ('#27323e', '#008571', '#7752a3', '#ba542d', '#28719e'), strict=True))
    styles = dict(zip(names, ('-', '--', '-.', '-', ':'), strict=True))
    figure, axes = plt.subplots(2, 2, figsize=(11.4, 7.4), layout='constrained')
    for region, area in enumerate(summary['areas']):
        focal, intervals = axes[:, region]
        focal.axvspan(50, 100, color='#e4eceb', lw=0)
        intervals.axvspan(1.8, 2.2, color='#e4eceb', lw=0)
        for name in names:
            style = dict(color=palette[name], ls=styles[name], linewidth=2)
            values = np.asarray(summary['all_graphs']['arms'][name]['contextual_gap_density'])
            all_gaps = np.asarray(summary['native_isi']['all_graphs'][name]['density'])[1, region]
            focal.stairs(values[:, region, timing.LOW], summary['time_bin_edges_ms'], **style)
            intervals.stairs(all_gaps / np.diff(phenotype.GAP_EDGES_MS), phenotype.GAP_EDGES_MS, **style)
        focal.set(title=f'{area} successive 2.0–2.2 ms gaps', xlabel='Time from visual onset (ms)',
                  ylabel='Intervals per unit/s', ylim=(0, None), xticks=summary['time_bin_edges_ms'])
        intervals.set(title=f'{area} all gaps in 0–250 ms', xlabel='Interspike interval (ms)',
                      ylabel='Intervals per unit/s/ms', ylim=(0, None), xlim=(1, 4),
                      xticks=(1, 1.4, 1.8, 2.2, 2.6, 3, 3.5, 4))
    for panel in axes.flat:
        panel.spines[['top', 'right']].set_visible(False)
        panel.grid(axis='y', alpha=.18)
        panel.set_axisbelow(True)
    legend = [Line2D([], [], color=palette[name], ls=styles[name], lw=2., label=LABELS[name]) for name in names]
    figure.legend(handles=legend, loc='outside lower center', frameon=False, ncol=3)
    figure.suptitle('Reset clamp and absolute refractory timing controls', fontsize=13, weight='semibold')
    figure.savefig(target, dpi=175)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=SOURCE)
    parser.add_argument('--output-dir', type=Path, default=DIAGNOSTICS)
    options = parser.parse_args()
    run, output = options.run.resolve(), options.output_dir.resolve()
    sources = {}
    manifest = archive.read(run / 'manifest.json', None, sources)
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == ARMS
    assert (manifest['network_runs'], manifest['reused_network_runs']) == (64, 64)
    ancestry = {Path(path).resolve(): sha for path, sha in manifest['input_sha256'].items()}
    delivery = window.SOURCE / 'delivery_manifest.json'
    delivered = archive.read(delivery, ancestry[delivery], sources)
    assert delivered['validation'] == 'PASS'
    parent_score = window.DIAGNOSTICS / 'summary.json'
    prior = archive.read(parent_score, delivered['artifact_sha256'][str(parent_score.relative_to(timing.clock.ROOT))], sources)
    parents = {(row['pair'], row['fold'], row['graph']): row for row in prior['graphs']}
    ancestry.update({(run / path).resolve(): sha for path, sha in manifest['raw_output_sha256'].items()})
    rows, fresh = [], {}
    for filename, checksum in sorted(manifest['case_files_sha256'].items()):
        case = archive.read(run / filename, checksum, sources)
        for arm in case['variants']:
            if arm['name'] in COMPONENTS:
                fresh[str(Path(arm['raw_path']).resolve().relative_to(run))] = arm['raw_sha256']
        rows.extend(score_case(case, sources, ancestry, parents))
        print(f'Scored {case["pair"]} fold {case["fold"] + 1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    assert len(rows) == 32 and {(r['pair'], r['fold'], r['graph']) for r in rows} == set(parents)
    scores = timing.summarize(rows, ARMS)
    for name in (RECORDING, BASE, COMBINED):
        np.testing.assert_equal(scores['arms'][name], prior['all_graphs']['arms'][name])
    by_pair = {pair: [row for row in rows if row['pair'] == pair] for pair in sorted({row['pair'] for row in rows})}
    summary = dict(status='complete', arms=(RECORDING, *ARMS), labels=LABELS, areas=timing.clock.AREAS,
                   phases_s=timing.clock.WINDOWS_S, time_bin_edges_ms=prior['time_bin_edges_ms'],
                   gap_bin_edges_ms=prior['gap_bin_edges_ms'], lag_ms=prior['lag_ms'], primary=prior['primary'],
                   phase_metrics=prior['phase_metrics'], all_graphs=scores,
                   by_pair={key: timing.summarize(values, ARMS) for key, values in by_pair.items()},
                   phase_rates=phenotype.rate_summary(rows, ARMS),
                   late_2_4ms_contrasts=phenotype.late_comparisons(rows, ARMS),
                   native_isi=dict(edges_ms=phenotype.GAP_EDGES_MS, all_graphs=phenotype.interval_summary(rows, ARMS),
                                   by_pair={key: phenotype.interval_summary(values, ARMS) for key, values in by_pair.items()}),
                   factorial_density=interaction_summary(rows),
                   factorial_density_by_pair={key: interaction_summary(values) for key, values in by_pair.items()},
                   clock_occupancy=occupancy_summary(rows),
                   scope='Focal timing and phase intervals are counted on native spike clocks. Factorial terms '
                         'use paired density differences on each graph before averaging, in intervals per '
                         'unit per second. Both clocks are latched from START drive at each emitted spike. '
                         'Clock occupancy counts the selected durations; the synaptic recovery gate can '
                         'continue to hold membrane voltage after the shorter reset clock expires.',
                   graphs=rows)
    output.mkdir(parents=True, exist_ok=True)
    image, table = output / 'recoverycomponents_timing.png', output / 'summary.json'
    render(summary, image)
    save_json(table, summary)
    modules = (__file__, window.__file__, phenotype.__file__, timing.__file__, timing.previous.__file__,
               timing.prior.__file__, timing.clock.__file__, timing.localization.__file__, archive.__file__,
               timing.population.__file__)
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', fits=16, paired_graphs=32, simulated_profiles=128,
                                           new_profiles=64, inherited_profiles=64),
        input_sha256=sources, source_sha256={str(Path(p).resolve()): digest(p) for p in modules},
        artifact_sha256={p.name: digest(p) for p in (image, table)},
    ))


if __name__ == '__main__':
    main()
