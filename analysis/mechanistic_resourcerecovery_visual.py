"""Recount native-clock spike timing after replacing the aftercurrent isolation gate."""

import json
from pathlib import Path

import numpy as np

import mechanistic_clockrefine_visual as clock
import mechanistic_historyrecovery_visual as history
import mechanistic_inputrecovery_visual as previous_input
import mechanistic_recoveryvoltage_visual as recovery
from mechanistic_clockrefine_experiment import save_json


OUT = history.OUT.with_name('mechanistic_resourcerecovery')
DIAG = history.DIAG.with_name('mechanistic_resourcerecovery_diagnostics')
VARIANTS = (*previous_input.VARIANTS, 'resource_recovery_e')
ARMS = ('recording', *VARIANTS)
LABELS = (*previous_input.LABELS, 'Resource recovery')
COLORS = (*previous_input.COLORS, '#8b517d')
CONTEXTS = ('preceding_gap_lt_12_ms', 'preceding_gap_12_to_23_2_ms', 'preceding_gap_gt_23_2_and_lt_50_ms',
            'preceding_gap_ge_50_ms', 'no_preceding_spike_observed')
RATE_TOLERANCE_HZ = 1.


def preceding_context(steps, trials, units, weights, area, dt, origin, releases=None):
    """Tabulate what precedes each target interval, including spikes outside its window."""
    valid = units >= 0
    steps, trials, units = (x[valid] for x in (steps, trials, units))
    train = trials.astype(np.int64) * len(area) + units
    order = np.lexsort((steps, train))
    steps, trials, units, train = (x[order] for x in (steps, trials, units, train))
    gaps = np.diff(steps)
    same = np.diff(train) == 0
    fast, right, isolation, mid_end = clock.integer_edges([.002, .0022, .012, .05], dt)
    short_end = int(np.floor(.0232 / dt + 1e-8))
    target = same & (gaps >= fast) & (gaps < right)
    gaps_before = np.r_[-1, np.where(same[:-1], gaps[:-1], -1)][:len(gaps)]
    cls = ((gaps_before >= 0) & (gaps_before < isolation),
           (gaps_before >= isolation) & (gaps_before <= short_end),
           (gaps_before > short_end) & (gaps_before < mid_end),
           gaps_before >= mid_end, gaps_before < 0)
    bounds = clock.integer_edges(np.asarray(clock.WINDOWS_S) - origin, dt)
    if releases is not None:
        rs, rt, ru = releases
        stride = max(steps.max(initial=0), rs.max(initial=0)) + 1
        triggers = stride * (rt.astype(np.int64) * len(area) + ru) + rs
        recruited = np.isin(stride * train[:-1] + steps[:-1], triggers)
    else:
        recruited = np.zeros(len(gaps), dtype=bool)
    result = []
    recruited_result = []
    for low, high in bounds:
        inside = target & (steps[:-1] >= low) & (steps[1:] < high)
        region_counts = []
        recruitment_counts = []
        for region in range(2):
            include = inside & (area[units[:-1]] == region)
            counts = [float(weights[trials[:-1][include & flagged]].sum()) for flagged in cls]
            np.testing.assert_allclose(sum(counts), weights[trials[:-1][include]].sum(), rtol=0., atol=1e-9)
            region_counts.append(counts)
            recruitment_counts.append([float(weights[trials[:-1][include & recruited & flagged]].sum()) for flagged in cls])
        result.append(region_counts)
        recruited_result.append(recruitment_counts)
    return result, recruited_result


def recording_profile(fit, weights, area):
    parts = ([], [], [])
    source_hashes = json.loads(str(fit['mat_sources_json']))
    for region, name in enumerate(str(fit['pair']).split('/')):
        recording = clock.load_recording(name, source_hashes[name])
        observed = np.flatnonzero(area == region)
        for trial, row in enumerate(fit['test_rows']):
            for unit, times in zip(observed, recording['spikes'][row], strict=True):
                tick = (times - recording['ev'][118][row]) * 30_000
                steps = np.rint(tick).astype(np.int64)
                np.testing.assert_allclose(tick, steps, atol=1e-4, rtol=0.)
                parts[0].append(steps)
                parts[1].append(np.full(len(steps), trial, dtype=np.int64))
                parts[2].append(np.full(len(steps), unit, dtype=np.int64))
    arrays = tuple(np.concatenate(part) for part in parts)
    dt = 1 / 30_000.
    result = clock.profiles(*arrays, weights, area, dt, 0.)
    result['concentration'] = history.timing_concentration(*arrays, weights, area, dt, 0.)
    result['preceding_context'], _ = preceding_context(*arrays, weights, area, dt, 0.)
    return result


def model_profile(raw, graph, weights, area, readout, parameters):
    result = recovery.arm_profile(raw, graph, area, readout, weights, parameters)
    stem = f'outer_graph{graph}_'
    lookup = np.full(len(raw[stem + 'network_area']), -1, dtype=np.int64)
    lookup[readout] = np.arange(len(readout))
    steps, trials, units = [raw[stem + 'spike_' + key] for key in ('step', 'trial', 'unit')]
    arrays = (steps, trials, lookup[units])
    args = (weights, area, parameters['dt_s'], parameters['start_s'])
    result['concentration'] = history.timing_concentration(*arrays, *args)
    rs, rt, ru = [raw[stem + 'marginalburst_' + key] for key in ('step', 'trial', 'unit')]
    release_units = lookup[ru]
    keep = release_units >= 0
    releases = (rs[keep], rt[keep], release_units[keep])
    result['preceding_context'], result['preceding_context_recruited'] = preceding_context(*arrays, *args, releases=releases)
    return result


def score_case(case, sources, previous):
    path = clock.verified(case['parent_input_case_path'], case['parent_input_case_sha256'], sources)
    original = json.loads(path.read_text())
    for key in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256', 'source_path', 'source_sha256'):
        assert case[key] == original[key], key
    variants = case['variants']
    assert tuple(arm['name'] for arm in variants) == VARIANTS
    assert tuple(arm['reused'] for arm in variants) == (True, True, True, True, False)
    assert tuple(arm['recovery_scope'] for arm in variants) == ('off', 'e', 'e', 'e', 'e')
    assert tuple(arm['recovery_history'] for arm in variants) == (False, False, True, False, False)
    assert tuple(arm['recovery_input'] for arm in variants) == (False, False, False, True, True)
    assert tuple(arm.get('resource_aftercurrent', False) for arm in variants) == (False, False, False, False, True)
    for arm, old in zip(variants[:-1], original['variants'], strict=True):
        for key in ('name', 'raw_path', 'raw_sha256', 'dt_s', 'refractory_s'):
            assert arm[key] == old[key], key
    parameters = json.loads(variants[0]['treatment_parameters_json'])
    assert parameters['dt_s'] == .0001 and parameters['refractory_s'] == .0018
    assert parameters['start_s'] <= -.25 and parameters['end_s'] >= .5
    path = clock.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    with np.load(path, allow_pickle=False) as fit:
        assert str(fit['pair']) == case['pair'] and int(fit['fold']) == case['fold']
        area, readout = fit['area'], fit['readout_indices']
        for name, fingerprint in json.loads(str(fit['mat_sources_json'])).items():
            clock.verified(clock.ROOT / 'data' / f'{name}.mat', fingerprint, sources)
        recorded_weights, weights = [clock.balanced_weights(*(fit[stem + key] for key in
            ('conditions', 'groups', 'weights'))) for stem in ('real_', 'sim_')]
        reference = recording_profile(fit, recorded_weights, area)
        rows = [dict(recording=reference) for _ in range(2)]
        for arm in variants:
            path = clock.verified(arm['raw_path'], arm['raw_sha256'], sources)
            with np.load(path, allow_pickle=False) as raw:
                assert json.loads(str(raw['parameters_json'])) == parameters
                for key in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + key], fit['sim_' + key], err_msg=key)
                for graph in range(2):
                    stem = f'outer_graph{graph}_'
                    np.testing.assert_array_equal(raw[stem + 'network_graph_seed'], fit['test_graph_seeds'][graph])
                    assert int(raw[stem + 'simulation_seed']) == int(fit['test_seeds'][graph])
                    rows[graph][arm['name']] = model_profile(raw, graph, weights, area, readout, parameters)
    scored = []
    for graph, row in enumerate(rows):
        old_row = previous[case['pair'], case['fold'], graph]['profiles']
        for name in ARMS[:-1]:
            for key, value in old_row[name].items():
                if key == 'preceding_context':
                    split = np.asarray(row[name][key])
                    restored = np.concatenate((split[..., :2].sum(axis=-1, keepdims=True), split[..., 2:]), axis=-1)
                    np.testing.assert_allclose(restored, value, atol=1e-11, rtol=0, err_msg=f'{name}/{key}')
                else:
                    np.testing.assert_equal(row[name][key], value, err_msg=f'{name}/{key}')
        rates = {name: np.asarray([phase['typed_rate_hz'] for phase in row[name]['phases']])
                 for name in VARIANTS}
        residual = {name: rates[VARIANTS[-1]] - rates[name] for name in VARIANTS[:-1]}
        matched = {name: (np.max(np.abs(change), axis=(1, 2)) <= RATE_TOLERANCE_HZ + 1e-10).tolist()
                   for name, change in residual.items()}
        observed_counts = np.bincount(area, minlength=2).tolist()
        scored.append(dict(pair=case['pair'], fold=case['fold'], graph=graph, profiles=row, observed_counts=observed_counts,
                           candidate_rate_matches=matched,
                           candidate_rate_shift_hz={name: change.tolist() for name, change in residual.items()}))
    return scored


def summarize(graphs):
    """Average graph-level native densities and retain weighted timing-context fractions."""
    if not graphs:
        return dict(graph_count=0)
    def gather(key):
        return np.asarray([[row['profiles'][name][key] for name in ARMS] for row in graphs], dtype=float)

    def phase_values(key):
        return np.asarray([[[phase[key] for phase in row['profiles'][name]['phases']]
                            for name in ARMS] for row in graphs])

    density = phase_values('regional')
    error = np.abs(density[:, 1:] - density[:, :1])
    coverage = phase_values('both_gap_bands_coverage')
    cdf = gather('first_spike_cdf')
    contexts_by_graph = gather('preceding_context')
    context = contexts_by_graph.sum(axis=0)
    counts = np.asarray([row['observed_counts'] for row in graphs])[:, None, None, :, None]
    durations = np.diff(clock.WINDOWS_S).reshape(1, 1, -1, 1, 1)
    context_density = contexts_by_graph / (counts * durations)
    np.testing.assert_allclose(context_density.sum(axis=-1), density[..., clock.LOW], rtol=0, atol=1e-10)
    totals = context.sum(axis=-1, keepdims=True)
    fractions = np.divide(context, totals, out=np.full_like(context, np.nan), where=totals > 0)
    recruited = np.asarray([[row['profiles'][name]['preceding_context_recruited'] for name in VARIANTS]
                            for row in graphs]).sum(axis=0)
    recruited_fraction = np.divide(recruited.sum(axis=-1), totals[1:, ..., 0],
                                  out=np.full_like(recruited.sum(axis=-1), np.nan), where=totals[1:, ..., 0] > 0)
    shifts = np.asarray([[row['candidate_rate_shift_hz'][name] for name in VARIANTS[:-1]] for row in graphs])
    concentration = gather('concentration')
    typed_counts = np.asarray([[row['profiles'][name]['typed_interval_counts'] for name in VARIANTS]
                               for row in graphs])
    rates = np.asarray([[[phase['typed_rate_hz'] for phase in row['profiles'][name]['phases']]
                         for name in VARIANTS] for row in graphs], dtype=float)
    minima = phase_values('minimum_isi_ms').astype(float).transpose(1, 2, 3, 0)
    return dict(graph_count=len(graphs), regional_density=density.mean(axis=0).tolist(),
                regional_mae=error.mean(axis=0).tolist(), density_mae=error.mean(axis=(0, 3)).tolist(),
                coverage_mae=abs(coverage[:, 1:] - coverage[:, :1]).mean(axis=(0, 3)).tolist(),
                first_spike_cdf_mae=abs(cdf[:, 1:] - cdf[:, :1]).mean(axis=(0, 2, 3)).tolist(),
                mean_e_i_rate_hz=rates.mean(0).tolist(),
                typed_interval_counts=typed_counts.sum(axis=0).tolist(),
                candidate_max_abs_rate_shift_hz=np.max(abs(shifts), axis=(0, 3, 4)).tolist(),
                candidate_rate_matched_counts=(np.max(abs(shifts), axis=(3, 4)) <=
                                               RATE_TOLERANCE_HZ + 1e-10).sum(axis=0).tolist(),
                target_preceding_context_weight=context.tolist(),
                target_preceding_context_fractions=np.where(np.isfinite(fractions), fractions, None).tolist(),
                target_preceding_context_density=context_density.mean(0).tolist(),
                target_preceding_context_density_mae=np.abs(context_density[:, 1:] - context_density[:, :1]).mean((0, 3)).tolist(),
                target_preceding_context_aftercurrent_weight=recruited.tolist(),
                target_anchor_aftercurrent_fraction=np.where(np.isfinite(recruited_fraction), recruited_fraction, None).tolist(),
                minimum_observed_isi_ms=[[[min((float(x) for x in draws if np.isfinite(x)), default=None)
                                           for draws in phase] for phase in arm] for arm in minima],
                concentration=clock.mean_defined(concentration))


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(2, 2, figsize=(12, 7.4), layout='constrained')
    phases = ('Before onset', '0–250 ms', '250–500 ms')
    t = np.arange(len(phases))
    pooled = summary['all_graphs']
    density = np.asarray(pooled['regional_density'])
    errors = np.asarray(pooled['density_mae'])
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        grid[0, 0].bar(t + (i - 2.5) * .13, density[i, :, :, clock.LOW].mean(axis=1),
                       .13, color=color, label=label)
    contexts = np.asarray(pooled['target_preceding_context_density'], dtype=float)
    for j, i in enumerate((0, 4, 5)):
        grid[0, 1].bar(np.arange(2) + (j - 1) * .24, contexts[i, 0, :, 0], .24, color=COLORS[i])
    for i, color in enumerate(COLORS[1:]):
        grid[1, 0].plot(t, errors[i, :, clock.FAST], 'o-', color=color, lw=1.9)
        grid[1, 1].plot(t, errors[i, :, clock.ORDER], 'o-', color=color, lw=1.9)
    grid[0, 0].set(title='2.0–2.2 ms intervals across time', ylabel='Intervals per unit/s')
    grid[0, 1].set(title='Target interval preceded by a gap <12 ms', ylabel='Intervals per unit/s before onset',
                   xticks=(0, 1), xticklabels=clock.AREAS, ylim=(0, None))
    grid[1, 0].set(title='2–4 ms interval-density error', ylabel='Mean absolute error per unit/s')
    grid[1, 1].set(title='Fast-then-slow ordering error', ylabel='Mean absolute error per unit/s')
    for axis in (grid[0, 0], *grid[1]):
        axis.set(xticks=t, xticklabels=phases, ylim=(0, None))
    for axis in grid.flat:
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.23)
    fig.suptitle(f'Aftercurrent resource in {pooled["graph_count"]} paired networks',
                 fontsize=16, weight='semibold')
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=6, frameon=False)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    sources = {}
    manifest = json.loads(clock.verified(OUT / 'manifest.json', None, sources).read_text())
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == VARIANTS
    assert len(manifest['case_files_sha256']) == len(manifest['raw_output_sha256']) == 16
    parent_manifest = json.loads(clock.verified(previous_input.OUT / 'delivery_manifest.json', None, sources).read_text())
    previous_path = previous_input.DIAG / 'summary.json'
    previous_hash = parent_manifest['artifact_sha256'][str(previous_path.relative_to(clock.ROOT))]
    archived = json.loads(clock.verified(previous_path, previous_hash, sources).read_text())
    previous = {(g['pair'], g['fold'], g['graph']): g for g in archived['graphs']}
    graphs = []
    for name, digest in sorted(manifest['case_files_sha256'].items()):
        case = json.loads(clock.verified(OUT / name, digest, sources).read_text())
        arm = case['variants'][-1]
        relative = str(Path(arm['raw_path']).relative_to(OUT))
        assert manifest['raw_output_sha256'][relative] == arm['raw_sha256']
        graphs.extend(score_case(case, sources, previous))
        print(f'Recounted {case["pair"]} fold {case["fold"] + 1}', flush=True)
    keys = {(g['pair'], g['fold'], g['graph']) for g in graphs}
    assert keys == set(previous) and len(keys) == len(graphs) == 32
    matched = {name: [summarize([g for g in graphs if all(g['candidate_rate_matches'][base][p]
                for base in comparators)]) for p in range(len(clock.WINDOWS_S))]
               for name, comparators in [('all_comparators', VARIANTS[:-1]),
                                         *((base, (base,)) for base in VARIANTS[:-1])]}
    summary = dict(status='complete', areas=clock.AREAS, arms=ARMS, metrics=clock.METRICS,
        windows_s=clock.WINDOWS_S, typed_interval_bands_ms=recovery.TYPE_BANDS,
        concentration_metrics=history.CONCENTRATION_METRICS, rate_tolerance_hz=RATE_TOLERANCE_HZ,
        target_preceding_context_names=CONTEXTS,
        target_preceding_context_scope='Timing of the same unit/trial spike before the first spike of a 2.0–2.2 ms '
            'interval. The earlier spike can fall before the scoring window. Fractions pool balanced event weight '
            'across graphs. An absent earlier spike is counted separately.',
        all_graphs=summarize(graphs), phase_rate_matched=matched,
        by_pair={pair: summarize([g for g in graphs if g['pair'] == pair])
                 for pair in sorted({g['pair'] for g in graphs})}, graphs=graphs,
        scope='Fixed-dose paired intervention on previously explored hold-out folds. Each rate-matched subset '
              'selects draws by the four simulated area × class rates in the indicated window.')
    DIAG.mkdir(parents=True, exist_ok=True)
    plot, output = DIAG / 'resourcerecovery_timing.png', DIAG / 'summary.json'
    render(summary, plot)
    save_json(output, summary)
    paths = (Path(__file__).resolve(), Path(clock.__file__), Path(history.__file__), Path(recovery.__file__),
             Path(previous_input.__file__))
    save_json(DIAG / 'manifest.json', dict(status='complete', input_sha256=sources,
        source_sha256={str(path): clock.sha(path) for path in paths},
        artifact_sha256={path.name: clock.sha(path) for path in (plot, output)},
        validation=dict(status='PASS', fits=16, paired_graphs=32, independently_recounted_simulated_profiles=160)))
    print(json.dumps(dict(fast_density_mae=np.asarray(summary['all_graphs']['density_mae'])[:, :, clock.FAST].tolist(),
                          rate_matches=summary['all_graphs']['candidate_rate_matched_counts'])), flush=True)


if __name__ == '__main__':
    main()
