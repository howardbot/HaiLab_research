"""Compare raw spike timing after introducing history-dependent terminal synapses."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_clockrefine_visual as clock
import mechanistic_relayablation_population as population
import mechanistic_relayablation_visual as ablation
import mechanistic_resourcerecovery_visual as resource
from mechanistic_clockrefine_experiment import digest, save_json


OUT = ablation.OUT.with_name('mechanistic_terminaldepression')
DIAG = ablation.DIAG.with_name('mechanistic_terminaldepression_diagnostics')
BASE = ablation.BASE
BOTH = ablation.BOTH
STATIC = 'terminal_static_matched'
DYNAMIC = 'terminal_depression'
ARMS = (BASE, STATIC, DYNAMIC, BOTH)
REAL = 'recording'
RATE_TOLERANCE_HZ = 1.
LABELS = {BASE: 'Intact', STATIC: 'Static matched', DYNAMIC: 'Short-term depression', BOTH: 'Both directions cut'}


def verified(path, expected, sources):
    path = Path(path).resolve()
    key = str(path)
    if key not in sources:
        sources[key] = digest(path)
    if expected is not None and sources[key] != expected:
        raise ValueError(f'Fingerprint changed for {path}')
    return path


def read(path, expected, sources):
    return json.loads(verified(path, expected, sources).read_text())


def phase_terminal_jumps(raw, graph, fit, parameters):
    """Sum native-time conductance jumps per simulated trial and observed target."""
    stem = f'outer_graph{graph}_'
    network = stem + 'network_'
    names = raw[network + 'channel_names'].tolist()
    conductance = raw[network + 'active_weights_exc_ns'] + raw[network + 'active_weights_inh_ns']
    n_trials = int(raw[stem + 'n_trials'])
    if stem + 'terminal_phase_jump_ns' in raw:
        jumps = raw[stem + 'terminal_phase_jump_ns']
        assert jumps.shape == (len(clock.WINDOWS_S), *conductance.shape[:2])
    else:
        # Intact and cut terminal channels transmit their static weight at every arrival.
        delay_steps = np.rint(raw[network + 'channel_delays_s'] / parameters['dt_s']).astype(int)
        boundaries = clock.integer_edges(np.asarray(clock.WINDOWS_S) - parameters['start_s'], parameters['dt_s'])
        step, unit = raw[stem + 'spike_step'], raw[stem + 'spike_unit']
        jumps = np.zeros((len(boundaries), *conductance.shape[:2]))
        for name in (*ablation.CHANNEL_GROUPS[0], *ablation.CHANNEL_GROUPS[1]):
            channel = names.index(name)
            arrival_step = step + delay_steps[channel]
            for phase, (start, end) in enumerate(boundaries):
                within = (arrival_step >= start) & (arrival_step < end)
                emissions = np.bincount(unit[within], minlength=conductance.shape[-1])
                jumps[phase, channel] = conductance[channel] @ emissions
    by_direction = []
    for target, group in enumerate(ablation.CHANNEL_GROUPS):
        observed = fit['readout_indices'][fit['area'] == target]
        selected = jumps[:, [names.index(name) for name in group]][:, :, observed]
        by_direction.append((selected.sum(axis=1).mean(axis=1) / n_trials).tolist())
    return np.asarray(by_direction).T.tolist()


def component_profiles(raw, graph, fit, sim_weights, parameters):
    area, readout = fit['area'], fit['readout_indices']
    counts = population.simulated_counts(raw, graph, fit, parameters)
    return (
        resource.model_profile(raw, graph, sim_weights, area, readout, parameters),
        population.lag_profile(counts, fit, 'sim_').tolist(),
        ablation.topology(raw, graph, readout),
        population.terminal_diagnostics(raw, graph, fit),
        phase_terminal_jumps(raw, graph, fit, parameters),
    )


def score_case(case, sources, ancestry, previous, arm_names):
    fit_path = verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    assert ancestry[fit_path] == case['parent_fit_sha256']
    relay_path = verified(case['parent_relay_case_path'], case['parent_relay_case_sha256'], sources)
    assert ancestry[relay_path] == case['parent_relay_case_sha256']
    original = json.loads(relay_path.read_text())
    for key in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256'):
        assert original[key] == case[key]
    arms = case['variants']
    assert tuple(arm['name'] for arm in arms) == arm_names
    for name in (BASE, BOTH):
        old = next(arm for arm in original['variants'] if arm['name'] == name)
        new = next(arm for arm in arms if arm['name'] == name)
        for key in ('raw_path', 'raw_sha256', 'treatment_parameters_json'):
            assert old[key] == new[key], key
    parameters = json.loads(arms[0]['treatment_parameters_json'])
    assert parameters['dt_s'] == .0001 and parameters['refractory_s'] == .0018
    assert parameters['start_s'] <= -.25 and parameters['end_s'] >= .5
    with np.load(fit_path, allow_pickle=False) as fit:
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        area = fit['area']
        for name, fingerprint in json.loads(str(fit['mat_sources_json'])).items():
            verified(clock.ROOT / 'data' / f'{name}.mat', fingerprint, sources)
        real_weights, sim_weights = [
            clock.balanced_weights(*(fit[prefix + key] for key in ('conditions', 'groups', 'weights')))
            for prefix in ('real_', 'sim_')
        ]
        record = resource.recording_profile(fit, real_weights, area)
        real_lag = population.lag_profile(population.recorded_counts(fit), fit, 'real_').tolist()
        count_by_area = np.bincount(area).tolist()
        graph_data = [
            dict(pair=case['pair'], fold=case['fold'], graph=graph, observed_counts=count_by_area,
                 profiles={REAL: record}, population_lag_r={REAL: real_lag}, terminals={}, topology={},
                 terminal_phase_jump_per_trial_target={})
            for graph in range(2)
        ]
        archives = {}
        for arm in arms:
            path = verified(arm['raw_path'], arm['raw_sha256'], sources)
            assert ancestry[path] == arm['raw_sha256']
            if path not in archives:
                with np.load(path, allow_pickle=False) as raw:
                    assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
                    assert json.loads(str(raw['parameters_json'])) == parameters
                    for key in ('conditions', 'weights', 'groups'):
                        np.testing.assert_array_equal(raw['sim_' + key], fit['sim_' + key])
                    archives[path] = [component_profiles(raw, graph, fit, sim_weights, parameters)
                                      for graph in range(2)]
            name = arm['name']
            for row, (profile, lag, topology, terminals, phase_jumps) in zip(graph_data, archives[path], strict=True):
                row['profiles'][name] = profile
                row['population_lag_r'][name] = lag
                row['topology'][name] = topology
                row['terminals'][name] = terminals
                row['terminal_phase_jump_per_trial_target'][name] = phase_jumps
    for row in graph_data:
        key = (row['pair'], row['fold'], row['graph'])
        for name in (REAL, BASE, BOTH):
            np.testing.assert_equal(row['profiles'][name], previous['timing'][key]['profiles'][name])
        for name in (BASE, BOTH):
            np.testing.assert_array_equal(row['population_lag_r'][name],
                                          previous['population'][key]['treatments'][name]['lag_r'])
        np.testing.assert_array_equal(real_lag, previous['population'][key]['recording_lag_r'])
        base = row['topology'][BASE]
        row['receives_crossarea'] = base['receives_crossarea']
        for name in arm_names[1:]:
            comparison = row['topology'][name]
            assert comparison['shared_contact_count'] == base['shared_contact_count']
            if name == BOTH:
                assert not any(comparison['receives_crossarea'])
            else:
                assert comparison == base, f'{name} changed the active contact map'
            if not any(row['receives_crossarea']):
                np.testing.assert_equal(row['profiles'][name], row['profiles'][BASE])
                np.testing.assert_array_equal(row['population_lag_r'][name], row['population_lag_r'][BASE])
        rates = {name: np.asarray([phase['typed_rate_hz'] for phase in row['profiles'][name]['phases']])
                 for name in arm_names}
        shifts = {name: rates[name] - rates[BASE] for name in arm_names[1:]}
        row['rate_shift_hz'] = {name: values.tolist() for name, values in shifts.items()}
        row['phase_rate_matches'] = {
            name: (np.abs(values).max(axis=(1, 2)) <= RATE_TOLERANCE_HZ + 1e-10).tolist()
            for name, values in shifts.items()
        }
    return graph_data


def summarize(graphs, arm_names):
    if not graphs:
        return dict(graph_count=0)
    names = (REAL, *arm_names)
    features = np.asarray([
        [[phase['regional'] for phase in row['profiles'][name]['phases']] for name in names]
        for row in graphs
    ])
    counts = np.asarray([row['observed_counts'] for row in graphs])[:, None, None, :, None]
    durations = np.diff(clock.WINDOWS_S).reshape(1, 1, -1, 1, 1)
    context = np.asarray([[row['profiles'][name]['preceding_context'] for name in names] for row in graphs])
    context_density = context / (counts * durations)
    np.testing.assert_allclose(context_density.sum(-1), features[..., clock.LOW], rtol=0., atol=1e-10)
    lag = np.asarray([[row['population_lag_r'][name] for name in names] for row in graphs])
    cdf = np.asarray([[row['profiles'][name]['first_spike_cdf'] for name in names] for row in graphs])
    errors = abs(features[:, 1:] - features[:, :1])
    context_errors = abs(context_density[:, 1:] - context_density[:, :1])
    lag_delta = lag[:, 1:] - lag[:, :1]
    lag_zero = np.flatnonzero(population.LAGS == 0).item()
    i_static, i_dynamic = [arm_names.index(name) for name in (STATIC, DYNAMIC)]
    contrasts = {}
    context_total = context.sum(0)
    context_denom = context_total.sum(axis=-1, keepdims=True)
    fractions = np.divide(context_total, context_denom, out=np.full_like(context_total, np.nan),
                          where=context_denom > 0)
    for i, name in enumerate(arm_names):
        contrast = dict(
            density_mae=errors[:, i].mean(axis=(0, 2)).tolist(),
            regional_density_mae=errors[:, i].mean(axis=0).tolist(),
            density_mae_change=(errors[:, i] - errors[:, 0]).mean(axis=(0, 2)).tolist(),
            context_density_mae=context_errors[:, i].mean(axis=(0, 2)).tolist(),
            context_density_mae_change=(context_errors[:, i] - context_errors[:, 0]).mean(axis=(0, 2)).tolist(),
            first_spike_cdf_mae=float(abs(cdf[:, i+1] - cdf[:, 0]).mean()),
            population_zero_lag_mae=float(abs(lag_delta[:, i, lag_zero]).mean()),
            population_lag_curve_rmse=float(np.sqrt((lag_delta[:, i] ** 2).mean(axis=1)).mean()),
            terminal_phase_jump_ns_per_trial_target=np.asarray([
                row['terminal_phase_jump_per_trial_target'][name] for row in graphs
            ]).mean(0).tolist(),
        )
        if name != BASE:
            rates = np.asarray([row['rate_shift_hz'][name] for row in graphs])
            contrast['phase_rate_matches'] = np.asarray(
                [row['phase_rate_matches'][name] for row in graphs]).sum(0).tolist()
            contrast['max_abs_rate_shift_hz'] = abs(rates).max(axis=(0, 2, 3)).tolist()
            contrast['mean_rate_shift_hz'] = rates.mean(0).tolist()
        contrasts[name] = contrast
    dynamic_vs_static = errors[:, i_dynamic] - errors[:, i_static]
    return dict(graph_count=len(graphs), contrasts=contrasts,
                depression_vs_static=dict(
                    density_mae_change=dynamic_vs_static.mean(axis=(0, 2)).tolist(),
                    regional_density_mae_change=dynamic_vs_static.mean(0).tolist(),
                    context_density_mae_change=(context_errors[:, i_dynamic] - context_errors[:, i_static])
                    .mean(axis=(0, 2)).tolist(),
                    graph_counts_lower_two_area_error=(dynamic_vs_static.mean(2) < -1e-12).sum(0).tolist(),
                ),
                region_density=dict(zip(names, features.mean(0).tolist(), strict=True)),
                context_density=dict(zip(names, context_density.mean(0).tolist(), strict=True)),
                prior_gap_fractions=dict(zip(names, np.where(np.isfinite(fractions), fractions, None).tolist(),
                                             strict=True)),
                mean_population_lag_r=dict(zip(names, lag.mean(0).tolist(), strict=True)))


def parent_scores(sources):
    delivery = read(ablation.OUT / 'delivery_manifest.json', None, sources)
    assert delivery['status'] == 'complete' and delivery['validation'] == 'PASS'
    data = {}
    for key, path in (('timing', ablation.DIAG / 'summary.json'), ('population', population.OUT)):
        data[key] = read(path, delivery['artifact_sha256'][str(path.relative_to(clock.ROOT))], sources)
        assert data[key]['status'] == 'complete'
    return {name: {(row['pair'], row['fold'], row['graph']): row for row in table['graphs']}
            for name, table in data.items()}


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    active = summary['active_graphs']
    contrasts = active['contrasts']
    phase_x = np.arange(len(clock.PHASES))
    graph_count = active['graph_count']
    fig, panels = plt.subplots(2, 2, figsize=(11.8, 7.6), layout='constrained')
    timing_colors = ('#617481', '#bf6b3f', '#16747a', '#81568b', '#396aa3', '#a06a2e')
    color = {name: timing_colors[i % len(timing_colors)] for i, name in enumerate(contrasts)}
    color[REAL] = '#242a35'
    label = {name: LABELS.get(name, name.replace('_', ' ').capitalize()) for name in contrasts}
    label[REAL] = 'Recording'
    styles = {REAL: '-', BASE: '-', STATIC: '--', DYNAMIC: '-', BOTH: ':'}
    markers = {BASE: 'o', STATIC: 's', DYNAMIC: 'D', BOTH: '^'}
    for axis, metric in zip(panels[0], (clock.LOW, clock.FAST), strict=True):
        for name, row in contrasts.items():
            error = np.asarray(row['density_mae'])[:, metric]
            axis.plot(phase_x, error, ls=styles[name], marker=markers[name], markersize=5,
                      lw=2, color=color[name])
        axis.set(xticks=phase_x, xticklabels=('Before onset', '0–250 ms', '250–500 ms'),
                 ylabel='Absolute error per unit/s')
    panels[0, 0].set_title('2.0–2.2 ms interval density')
    panels[0, 1].set_title('2–4 ms interval density')
    context_x = np.arange(len(clock.AREAS))
    all_names = (REAL, *contrasts)
    width = .83 / len(all_names)
    for i, name in enumerate(all_names):
        values = np.asarray(active['context_density'][name])[0, :, 0]
        panels[1, 0].bar(context_x + (i - (len(all_names) - 1) / 2) * width, values,
                         color=color[name], width=width * .92)
        panels[1, 1].plot(summary['lag_ms'], active['mean_population_lag_r'][name],
                          ls=styles[name], linewidth=2, color=color[name])
    panels[1, 0].set(title='Target gaps preceded by <12 ms before onset',
                     ylabel='Intervals per unit/s', xticks=context_x, xticklabels=clock.AREAS)
    panels[1, 1].set(title='Population residual correlation',
                     xlabel='Lag in ms (negative means V3A leads)', ylabel='Pearson r')
    panels[1, 1].axhline(0, lw=.7, color='#a0a8ad')
    panels[1, 1].axvline(0, lw=.7, color='#a0a8ad')
    for ax in panels.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.22)
    fig.suptitle(f'Cross-area short-term depression on {graph_count} fixed CIP–V3A networks',
                 fontsize=14, weight='semibold')
    fig.legend(handles=[Line2D([], [], label=label[name], color=color[name], ls=styles[name],
                              marker=markers.get(name), lw=2) for name in all_names],
               loc='outside lower center', frameon=False, ncol=len(all_names), fontsize=9)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=OUT)
    parser.add_argument('--output-dir', type=Path, default=DIAG)
    args = parser.parse_args()
    run = args.run.resolve()
    output = args.output_dir.resolve()
    sources = {}
    manifest = read(run / 'manifest.json', None, sources)
    arms = tuple(manifest['variant_names'])
    assert manifest['status'] == 'complete' and arms == ARMS
    assert len(manifest['case_files_sha256']) == 16
    ancestry = {Path(path).resolve(): sha for path, sha in manifest['input_sha256'].items()}
    ancestry.update({(run / path).resolve(): sha for path, sha in manifest['raw_output_sha256'].items()})
    previous = parent_scores(sources)
    graphs = []
    distinct_paths = set()
    fresh = {}
    for case_name, sha in sorted(manifest['case_files_sha256'].items()):
        case = read(run / case_name, sha, sources)
        distinct_paths.update(arm['raw_path'] for arm in case['variants'])
        for arm in case['variants']:
            if not arm['reused']:
                fresh[str(Path(arm['raw_path']).resolve().relative_to(run))] = arm['raw_sha256']
        graphs.extend(score_case(case, sources, ancestry, previous, arms))
        print(f'Recounted {case["pair"]} fold {case["fold"]+1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    ids = {(g['pair'], g['fold'], g['graph']) for g in graphs}
    assert len(graphs) == len(ids) == 32 and ids == set(previous['timing']) == set(previous['population'])
    active = [g for g in graphs if any(g['receives_crossarea'])]
    assert len(active) == 26
    phase_matches = {
        name: [summarize([g for g in active if g['phase_rate_matches'][name][i]], arms)
               for i in range(len(clock.WINDOWS_S))]
        for name in arms[1:]
    }
    # For the history-versus-static contrast, match the two candidate arms
    # directly. Each can be within 1 Hz of intact while differing from the other.
    matched_candidates = [[], [], []]
    for graph in active:
        left, right = [np.asarray(graph['rate_shift_hz'][name]) for name in (DYNAMIC, STATIC)]
        matches = abs(left - right).max(axis=(1, 2)) <= RATE_TOLERANCE_HZ + 1e-10
        for subset, eligible in zip(matched_candidates, matches, strict=True):
            if eligible:
                subset.append(graph)
    stratify = dict(v3a_to_cip=lambda row: row['receives_crossarea'][0],
                    cip_to_v3a=lambda row: row['receives_crossarea'][1],
                    both_directions=lambda row: all(row['receives_crossarea']),
                    no_terminals=lambda row: not any(row['receives_crossarea']))
    summary = dict(
        status='complete', arms=(REAL, *arms), areas=clock.AREAS, windows_s=clock.WINDOWS_S,
        metrics=clock.METRICS, preceding_context_names=resource.CONTEXTS,
        terminal_jump_directions=ablation.DIRECTIONS,
        first_spike_cdf_thresholds_s=clock.LATENCY_EDGES_S.tolist(),
        lag_ms=(population.LAGS * population.BIN_S * 1000).astype(int).tolist(),
        rate_tolerance_hz=RATE_TOLERANCE_HZ, all_graphs=summarize(graphs, arms),
        active_graphs=summarize(active, arms), phase_rate_matched_active_graphs=phase_matches,
        phase_rate_matched_depression_vs_static=[summarize(group, arms) for group in matched_candidates],
        topology_strata={name: summarize([g for g in graphs if select(g)], arms)
                         for name, select in stratify.items()},
        active_by_pair={pair: summarize([g for g in active if g['pair'] == pair], arms)
                        for pair in sorted({g['pair'] for g in active})},
        graphs=graphs,
        scope='Previously explored single-onset recordings. Metrics are graph-paired descriptive comparisons '
              'with no observed-to-observed cross-area links. Absolute errors are computed within graph before '
              'averaging. Rate checks use simulated cell types. Lag curves use half-open 10 ms bins from '
              '0 to 500 ms with stimulus-condition and export-group means removed. Terminal jump sums are '
              'grouped by arrival time, averaged per simulated trial and observed recipient; units are nS.',
    )
    output.mkdir(parents=True, exist_ok=True)
    image, table = output / 'terminaldepression_timing.png', output / 'summary.json'
    render(summary, image)
    save_json(table, summary)
    dependencies = Path(__file__), Path(clock.__file__), Path(population.__file__), Path(ablation.__file__), Path(resource.__file__)
    save_json(output / 'manifest.json', dict(
        status='complete', input_sha256=sources, source_sha256={str(p.resolve()): digest(p) for p in dependencies},
        artifact_sha256={p.name: digest(p) for p in (image, table)},
        validation=dict(status='PASS', fits=16, paired_graphs=32, active_graphs=26,
                        independently_recounted_simulated_profiles=2 * len(distinct_paths)),
    ))


if __name__ == '__main__':
    main()
