"""Recount held-out spike timing after removing cross-area proxy outputs."""

import json
from pathlib import Path

import numpy as np

import mechanistic_clockrefine_visual as clock
import mechanistic_resourcerecovery_visual as parent_score
from mechanistic_clockrefine_experiment import save_json


OUT = parent_score.OUT.with_name('mechanistic_relayablation')
DIAG = parent_score.DIAG.with_name('mechanistic_relayablation_diagnostics')
BASE = 'resource_recovery_e'
FORWARD = 'without_v3a_to_cip'
BACKWARD = 'without_cip_to_v3a'
BOTH = 'without_crossarea'
VARIANTS = (BASE, FORWARD, BACKWARD, BOTH)
ARMS = ('recording', *VARIANTS)
DIRECTIONS = ('V3A to CIP', 'CIP to V3A')
CHANNEL_GROUPS = (('direct_ff', 'ff_from_relay'), ('direct_fb', 'fb_from_relay'))
RATE_TOLERANCE_HZ = 1.


def topology(raw, graph, readout):
    """Count end-to-end channels by direction, independent of their labels in plots."""
    stem = f'outer_graph{graph}_network_'
    labels = list(map(str, raw[stem + 'channel_names']))
    area = raw[stem + 'area']
    weights = raw[stem + 'active_weights_exc_ns'] + raw[stem + 'active_weights_inh_ns']
    masks = weights > 0
    counts = []
    for region, group in enumerate(CHANNEL_GROUPS):
        directions = masks[[labels.index(channel) for channel in group]]
        effective_targets = readout[area[readout] == region]
        assert not np.any(directions[:, np.setdiff1d(np.arange(len(area)), effective_targets)])
        assert not np.any(directions[:, :, readout])
        counts.append(np.sum(directions, axis=(1, 2)).tolist())
    shared = masks[[labels.index(channel) for channel in ('common_to_cip', 'common_to_v3a')]]
    return dict(direction_channel_counts=counts, shared_contact_count=int(shared.sum()),
                receives_crossarea=np.any(np.asarray(counts) > 0, axis=1).tolist())


def score_case(case, sources, previous):
    """Read spikes at each arm's native clock and verify the reference against its parent."""
    parent_path = clock.verified(case['parent_resource_case_path'], case['parent_resource_case_sha256'], sources)
    original = json.loads(parent_path.read_text())
    for key in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256', 'source_path', 'source_sha256'):
        assert original[key] == case[key], key
    arms = case['variants']
    assert tuple(arm['name'] for arm in arms) == VARIANTS
    parameters = json.loads(arms[0]['treatment_parameters_json'])
    assert parameters['dt_s'] == .0001 and parameters['refractory_s'] == .0018
    assert parameters['start_s'] <= -.25 and parameters['end_s'] >= .5
    parent = next(arm for arm in original['variants'] if arm['name'] == BASE)
    for key in ('raw_path', 'raw_sha256', 'treatment_parameters_json'):
        assert arms[0][key] == parent[key], key
    assert (parent['raw_path'], parent['raw_sha256']) == (case['resource_path'], case['resource_sha256'])
    fit_path = clock.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    with np.load(fit_path, allow_pickle=False) as fit:
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        area, readout = fit['area'], fit['readout_indices']
        for name, fingerprint in json.loads(str(fit['mat_sources_json'])).items():
            clock.verified(clock.ROOT / 'data' / f'{name}.mat', fingerprint, sources)
        real_weights, weights = [clock.balanced_weights(*(fit[stem + key] for key in
            ('conditions', 'groups', 'weights'))) for stem in ('real_', 'sim_')]
        reference = parent_score.recording_profile(fit, real_weights, area)
        profiles = [{'recording': reference} for _ in range(2)]
        wiring = [{} for _ in range(2)]
        archives = {}
        for arm in arms:
            archive_path = clock.verified(arm['raw_path'], arm['raw_sha256'], sources)
            if archive_path not in archives:
                with np.load(archive_path, allow_pickle=False) as raw:
                    assert json.loads(str(raw['parameters_json'])) == parameters
                    for key in ('conditions', 'groups', 'weights'):
                        np.testing.assert_array_equal(raw['sim_' + key], fit['sim_' + key], err_msg=key)
                    for graph in range(2):
                        stem = f'outer_graph{graph}_'
                        assert int(raw[stem + 'network_graph_seed']) == int(fit['test_graph_seeds'][graph])
                        assert int(raw[stem + 'simulation_seed']) == int(fit['test_seeds'][graph])
                    archives[archive_path] = [(parent_score.model_profile(raw, graph, weights, area, readout, parameters),
                                               topology(raw, graph, readout)) for graph in range(2)]
            for graph, (measure, circuit) in enumerate(archives[archive_path]):
                profiles[graph][arm['name']] = measure
                wiring[graph][arm['name']] = circuit
    observations = []
    for graph, (row, circuit) in enumerate(zip(profiles, wiring, strict=True)):
        parent_profiles = previous[case['pair'], case['fold'], graph]['profiles']
        for name in ('recording', BASE):
            np.testing.assert_equal(row[name], parent_profiles[name], err_msg=name)
        full = circuit[BASE]
        active = full['receives_crossarea']
        components = ((False, False), (True, False), (False, True), (True, True))
        cuts = {}
        for name, mask in zip(VARIANTS, components, strict=True):
            expected = [[0, 0] if disabled else count for disabled, count in
                        zip(mask, full['direction_channel_counts'], strict=True)]
            assert circuit[name]['direction_channel_counts'] == expected, name
            assert circuit[name]['shared_contact_count'] == full['shared_contact_count'], name
            cuts[name] = any(disabled and routed for disabled, routed in zip(mask, active, strict=True))
            if not cuts[name]:
                np.testing.assert_equal(row[name], row[BASE], err_msg=f'Inactive cut changed {name}')
        rates = {name: np.asarray([p['typed_rate_hz'] for p in row[name]['phases']]) for name in VARIANTS}
        changes = {name: rates[name] - rates[BASE] for name in VARIANTS[1:]}
        observations.append(dict(pair=case['pair'], fold=case['fold'], graph=graph, profiles=row, topology=full,
                                 receives_crossarea=active, active_cut=cuts, observed_counts=np.bincount(area).tolist(),
                                 rate_shift_hz={name: change.tolist() for name, change in changes.items()},
                                 phase_rate_matches={name: (abs(change).max(axis=(1, 2)) <= RATE_TOLERANCE_HZ + 1e-10).tolist()
                                                     for name, change in changes.items()}))
    return observations


def summarize(graphs):
    """Form graph-paired density and error changes, preserving all regional values."""
    if not graphs:
        return dict(graph_count=0)
    profiles = np.asarray([[[phase['regional'] for phase in g['profiles'][name]['phases']]
                            for name in ARMS] for g in graphs])
    density_error = abs(profiles[:, 1:] - profiles[:, :1])
    context = np.asarray([[g['profiles'][name]['preceding_context'] for name in ARMS] for g in graphs])
    counts = np.asarray([g['observed_counts'] for g in graphs])[:, None, None, :, None]
    durations = np.diff(clock.WINDOWS_S).reshape(1, 1, -1, 1, 1)
    context_density = context / (counts * durations)
    np.testing.assert_allclose(context_density.sum(-1), profiles[..., clock.LOW], rtol=0., atol=1e-10)
    weight = context.sum(0)
    n = weight.sum(axis=-1, keepdims=True)
    prior_gap_fractions = np.divide(weight, n, out=np.full_like(weight, np.nan), where=n > 0)
    rate_match = np.asarray([[g['phase_rate_matches'][name] for name in VARIANTS[1:]] for g in graphs])
    rate_shift = np.asarray([[g['rate_shift_hz'][name] for name in VARIANTS[1:]] for g in graphs])
    rates = np.asarray([[[phase['typed_rate_hz'] for phase in g['profiles'][name]['phases']]
                         for name in VARIANTS] for g in graphs])
    typed_intervals = np.asarray([[g['profiles'][name]['typed_interval_density'] for name in VARIANTS] for g in graphs])
    cdf = np.asarray([[g['profiles'][name]['first_spike_cdf'] for name in ARMS] for g in graphs])
    both_off_shape = profiles[:, -1] - profiles[:, 2] - profiles[:, 3] + profiles[:, 1]
    change = profiles[:, 2:] - profiles[:, 1:2]
    error_change = density_error[:, 1:] - density_error[:, :1]
    replay_active = np.asarray([g['receives_crossarea'] for g in graphs])
    return dict(graph_count=len(graphs), region_density=profiles.mean(0).tolist(),
                density_mae=density_error.mean(axis=(0, 3)).tolist(),
                region_mae=density_error.mean(0).tolist(), density_change=change.mean(0).tolist(),
                density_absolute_change=abs(change).mean(0).tolist(),
                density_change_sign_counts=dict(increased=(change > 1e-12).sum(0).tolist(),
                                                decreased=(change < -1e-12).sum(0).tolist()),
                density_error_change=error_change.mean(axis=(0, 3)).tolist(),
                context_density=context_density.mean(0).tolist(),
                context_density_mae=abs(context_density[:, 1:] - context_density[:, :1]).mean(axis=(0, 3)).tolist(),
                prior_gap_fractions=np.where(np.isfinite(prior_gap_fractions), prior_gap_fractions, None).tolist(),
                phase_matches=rate_match.sum(0).tolist(), rate_shift_hz=rate_shift.mean(0).tolist(),
                mean_e_i_rate_hz=rates.mean(0).tolist(), mean_e_i_interval_density=typed_intervals.mean(0).tolist(),
                max_abs_rate_shift_hz=abs(rate_shift).max(axis=(0, 3, 4)).tolist(),
                first_spike_cdf_mae=abs(cdf[:, 1:] - cdf[:, :1]).mean(axis=(0, 2, 3)).tolist(),
                regional_first_spike_cdf_mae=abs(cdf[:, 1:] - cdf[:, :1]).mean(axis=(0, 3)).tolist(),
                active_direction_counts=replay_active.sum(0).tolist(), both_active_count=int(replay_active.all(1).sum()),
                interaction_density=both_off_shape.mean(0).tolist(),
                interaction_absolute_density=abs(both_off_shape).mean(0).tolist())


def render(summary, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = ('#a96248', '#488178', '#745493')
    treatments = ('Cut V3A → CIP', 'Cut CIP → V3A', 'Cut both directions')
    phases = ('Before onset', '0–250 ms', '250–500 ms')
    phases_x = np.arange(len(phases))
    regions_x = np.arange(2)
    fig, grid = plt.subplots(2, 2, figsize=(12, 7.8), layout='constrained')
    for ax in grid.flat:
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
    for i, (name, color, label) in enumerate(zip(VARIANTS[1:], colors, treatments, strict=True)):
        outcome = summary['active_cut'][name]
        density = np.asarray(outcome['density_change'])[i, 0, :, clock.LOW]
        grid[0, 0].bar(regions_x + (i - 1) * .25, density, .25, color=color,
                       label=f'{label} ({outcome["graph_count"]} networks)')
        error = np.asarray(outcome['density_error_change'])[i]
        for axis, metric in zip(grid[1], (clock.FAST, clock.ORDER), strict=True):
            axis.plot(phases_x, error[:, metric], 'o-', lw=1.9, color=color)
    context = np.asarray(summary['active_cut'][BOTH]['context_density'])[[0, 1, 4], 0, :, 0]
    for j, (color, label) in enumerate(zip(('#293842', '#9facb4', colors[-1]),
                                           ('Recording', 'Cross-area intact', 'Cut both directions'), strict=True)):
        grid[0, 1].bar(regions_x + (j - 1) * .25, context[j], .25, color=color, label=label)
    grid[0, 0].set(title='2.0–2.2 ms interval density before onset', ylabel='Change in intervals per unit/s')
    grid[0, 1].set(title='Target preceded by an interval under 12 ms', ylabel='Intervals per unit/s before onset')
    grid[1, 0].set(title='2–4 ms interval density error', ylabel='Change in absolute error per unit/s')
    grid[1, 1].set(title='Fast-then-slow ordering error', ylabel='Change in absolute error per unit/s')
    for ax in (grid[0, 0], *grid[1]):
        ax.axhline(0, color='#9da6ad', lw=.8)
    for ax in grid[0]:
        ax.set(xticks=regions_x, xticklabels=clock.AREAS)
    for ax in grid[1]:
        ax.set(xticks=phases_x, xticklabels=phases)
    grid[0, 0].legend(frameon=False, fontsize=8)
    grid[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle('CIP–V3A timing after cutting simulated cross-area projections', fontsize=15, weight='semibold')
    fig.savefig(target, dpi=175)
    plt.close(fig)


def main():
    sources = {}
    manifest = json.loads(clock.verified(OUT / 'manifest.json', None, sources).read_text())
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == VARIANTS
    assert len(manifest['case_files_sha256']) == 16
    parent_manifest = json.loads(clock.verified(parent_score.OUT / 'delivery_manifest.json', None, sources).read_text())
    previous_path = parent_score.DIAG / 'summary.json'
    previous_hash = parent_manifest['artifact_sha256'][str(previous_path.relative_to(clock.ROOT))]
    archived = json.loads(clock.verified(previous_path, previous_hash, sources).read_text())
    previous = {(g['pair'], g['fold'], g['graph']): g for g in archived['graphs']}
    graphs = []
    fresh = {}
    distinct_archives = set()
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        case = json.loads(clock.verified(OUT / name, checksum, sources).read_text())
        for arm in case['variants']:
            archive = Path(arm['raw_path'])
            distinct_archives.add(archive)
            if not arm['reused']:
                fresh[str(archive.relative_to(OUT))] = arm['raw_sha256']
        graphs.extend(score_case(case, sources, previous))
        print(f'Recounted {case["pair"]} fold {case["fold"] + 1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    ids = {(g['pair'], g['fold'], g['graph']) for g in graphs}
    assert ids == set(previous) and len(ids) == len(graphs) == 32
    active = {name: [g for g in graphs if g['active_cut'][name]] for name in VARIANTS[1:]}
    phase_matches = {name: [summarize([g for g in active[name] if g['phase_rate_matches'][name][i]])
                            for i in range(len(clock.WINDOWS_S))] for name in VARIANTS[1:]}
    masks = dict(both_active=lambda g: all(g['receives_crossarea']),
                 v3a_to_cip_only=lambda g: g['receives_crossarea'] == [True, False],
                 cip_to_v3a_only=lambda g: g['receives_crossarea'] == [False, True],
                 neither_active=lambda g: not any(g['receives_crossarea']),
                 indirect_terminal_present=lambda g: any(direction[1] for direction in g['topology']['direction_channel_counts']),
                 shared_input_without_crossarea=lambda g: not any(g['receives_crossarea']) and g['topology']['shared_contact_count'] > 0)
    pairs = sorted({g['pair'] for g in graphs})
    summary = dict(status='complete', areas=clock.AREAS, arms=ARMS, metrics=clock.METRICS,
        windows_s=clock.WINDOWS_S, directions=DIRECTIONS, removed_channel_groups=CHANNEL_GROUPS,
        preceding_context_names=parent_score.CONTEXTS, rate_tolerance_hz=RATE_TOLERANCE_HZ,
        typed_interval_bands_ms=parent_score.recovery.TYPE_BANDS,
        first_spike_cdf_thresholds_s=clock.LATENCY_EDGES_S.tolist(),
        all_graphs=summarize(graphs), active_cut={name: summarize(rows) for name, rows in active.items()},
        phase_rate_matched_active_cut=phase_matches,
        topology_strata={name: summarize([g for g in graphs if mask(g)]) for name, mask in masks.items()},
        by_pair={pair: summarize([g for g in graphs if g['pair'] == pair]) for pair in pairs},
        active_cut_by_pair={name: {pair: summarize([g for g in rows if g['pair'] == pair]) for pair in pairs}
                            for name, rows in active.items()},
        graphs=graphs,
        scope='Exact archived resource branch versus paired interventions on simulated terminal cross-area routes. '
              'Active-cut contrasts include only graphs with at least one affected route; phase rate matching is '
              'descriptive. Timing and observation weights are recomputed from native recordings and generated events. '
              'E/I rate checks use simulated cell types. First-spike CDF errors compare latency distributions on a 10 ms grid.')
    DIAG.mkdir(parents=True, exist_ok=True)
    plot, output = DIAG / 'relayablation_timing.png', DIAG / 'summary.json'
    render(summary, plot)
    save_json(output, summary)
    scored_sources = (Path(__file__).resolve(), Path(clock.__file__).resolve(), Path(parent_score.__file__).resolve())
    save_json(DIAG / 'manifest.json', dict(status='complete', input_sha256=sources,
        source_sha256={str(path): clock.sha(path) for path in scored_sources},
        artifact_sha256={path.name: clock.sha(path) for path in (plot, output)},
        validation=dict(status='PASS', fits=16, paired_graphs=32, factorial_profile_slots=128,
                        independently_recounted_simulated_profiles=2 * len(distinct_archives))))
    print(json.dumps(dict(active_graphs={name: len(rows) for name, rows in active.items()},
                          phase_rate_matched={name: [part['graph_count'] for part in groups]
                                              for name, groups in phase_matches.items()})), flush=True)


if __name__ == '__main__':
    main()
