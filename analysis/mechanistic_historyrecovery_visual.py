"""Recount raw spike intervals and render the paired history-recovery comparison."""

import json
from pathlib import Path

import numpy as np

import mechanistic_clockrefine_visual as clock
import mechanistic_recoveryvoltage_visual as recovery
from mechanistic_clockrefine_experiment import save_json


OUT = clock.OUT.with_name('mechanistic_historyrecovery')
DIAG = clock.DIAG.with_name('mechanistic_historyrecovery_diagnostics')
VARIANTS = ('fine_short', 'recovery_observed_e', 'history_recovery_e')
ARMS = ('recording', *VARIANTS)
LABELS = ('Recording', 'Full voltage clamp', 'Always recover', 'History-gated recovery')
COLORS = ('#253843', '#9ba5ad', '#a9684d', '#2f69a5')
TOLERANCE_HZ = 1.
CONCENTRATION_METRICS = ('unit_fraction_with_target', 'target_density_q50', 'target_density_q90',
                         'fast_interval_share_in_top_quarter')
HISTORY_EXPOSURE_METRICS = ('anchor_weight', 'eligible_anchor_weight', 'target_anchor_weight',
                            'eligible_target_anchor_weight')
HISTORY_TAU_S = .050
HISTORY_RETENTION = .65
HISTORY_THRESHOLD = .78


def timing_concentration(steps, trials, units, weights, area, dt, origin):
    """Count short intervals per observed unit; compare distributions within each area."""
    valid = units >= 0
    steps, trials, units = (x[valid] for x in (steps, trials, units))
    train = trials.astype(np.int64) * len(area) + units
    order = np.lexsort((steps, train))
    steps, trials, units, train = (x[order] for x in (steps, trials, units, train))
    gap = np.diff(steps)
    same_train = train[1:] == train[:-1]
    short, target_edge, broad_edge = clock.integer_edges([.002, .0022, .004], dt)
    result = []
    for low, high in clock.integer_edges(np.asarray(clock.WINDOWS_S) - origin, dt):
        valid = same_train & (steps[:-1] >= low) & (steps[1:] < high) & (gap >= short)
        short_density = []
        for edge in (target_edge, broad_edge):
            hit = valid & (gap < edge)
            short_density.append(np.bincount(units[1:][hit], weights=weights[trials[1:][hit]],
                                             minlength=len(area)) / ((high - low) * dt))
        areas = []
        for region in range(2):
            target, broad = (x[area == region] for x in short_density)
            top_count = int(np.ceil(len(broad) / 4))
            total = broad.sum()
            top_quarter = np.sort(broad)[-top_count:].sum() / total if total > 0 else None
            areas.append((float((target > 0).mean()), *np.quantile(target, [.5, .9]).tolist(),
                          float(top_quarter) if top_quarter is not None else None))
        result.append(areas)
    return result


def recording_features(fit, weights, area):
    """Read observed-unit distributions and evaluate model-gate eligibility on raw trains."""
    values = ([], [], [])
    exposure = np.zeros((len(clock.WINDOWS_S), 2, 4))
    recording_dt = 1/30_000.
    bounds = clock.integer_edges(clock.WINDOWS_S, recording_dt)
    target_low, target_high = clock.integer_edges([.002, .0022], recording_dt)
    fingerprints = json.loads(str(fit['mat_sources_json']))
    for region, name in enumerate(str(fit['pair']).split('/')):
        recording = clock.load_recording(name, fingerprints[name])
        observed = np.flatnonzero(area == region)
        for trial, row in enumerate(fit['test_rows']):
            for unit, times in zip(observed, recording['spikes'][row], strict=True):
                times = (times - recording['ev'][118][row]) * 30_000
                clock_steps = np.rint(times).astype(np.int64)
                np.testing.assert_allclose(times, clock_steps, atol=1e-4, rtol=0.)
                values[0].append(clock_steps)
                values[1].append(np.full(len(times), trial, dtype=np.int64))
                values[2].append(np.full(len(times), unit, dtype=np.int64))
                if not len(clock_steps):
                    continue
                gaps = np.diff(clock_steps)
                decay = np.exp(-gaps * recording_dt / HISTORY_TAU_S)
                availability = np.ones(len(clock_steps))
                for i, factor in enumerate(decay, 1):
                    availability[i] = 1. - (1. - HISTORY_RETENTION * availability[i - 1]) * factor
                eligible = availability >= HISTORY_THRESHOLD
                target = np.r_[(gaps >= target_low) & (gaps < target_high), False]
                for phase, (low, high) in enumerate(bounds):
                    visible = (clock_steps >= low) & (clock_steps + target_high <= high)
                    counts = [np.count_nonzero(visible & mask) for mask in (True, eligible, target, eligible & target)]
                    exposure[phase, region] += weights[trial] * np.asarray(counts)
    concentration = timing_concentration(*(np.concatenate(x) for x in values), weights, area, recording_dt, 0.)
    return concentration, exposure.tolist()


def concentration_model(raw, graph, readout, weights, area, parameters):
    prefix = f'outer_graph{graph}_'
    lookup = np.full(len(raw[prefix + 'network_area']), -1, dtype=int)
    lookup[readout] = np.arange(len(readout))
    steps, trials, units = (raw[prefix + 'spike_' + field] for field in ('step', 'trial', 'unit'))
    return timing_concentration(steps, trials, lookup[units], weights, area,
                                parameters['dt_s'], parameters['start_s'])


def score_case(case, inputs, previous_profiles):
    old_path = clock.verified(case['parent_recovery_case_path'], case['parent_recovery_case_sha256'], inputs)
    old = json.loads(old_path.read_text())
    for key in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256', 'source_path', 'source_sha256'):
        assert case[key] == old[key], key
    variants = case['variants']
    assert tuple(arm['name'] for arm in variants) == VARIANTS
    assert tuple(arm['reused'] for arm in variants) == (True, True, False)
    assert tuple(arm['recovery_scope'] for arm in variants) == ('off', 'e', 'e')
    assert tuple(arm['recovery_history'] for arm in variants) == (False, False, True)
    for arm, previous in zip(variants[:2], old['variants'][:2], strict=True):
        for key in ('name', 'raw_path', 'raw_sha256', 'dt_s', 'refractory_s'):
            assert arm[key] == previous[key], key
    parameters = json.loads(variants[0]['treatment_parameters_json'])
    assert parameters['dt_s'] == .0001 and parameters['refractory_s'] == .0018
    assert parameters['start_s'] <= -.25 and parameters['end_s'] >= .5
    path = clock.verified(case['parent_fit_path'], case['parent_fit_sha256'], inputs)
    with np.load(path, allow_pickle=False) as fit:
        assert str(fit['pair']) == case['pair'] and int(fit['fold']) == case['fold']
        area, readout = fit['area'], fit['readout_indices']
        for name, fingerprint in json.loads(str(fit['mat_sources_json'])).items():
            clock.verified(clock.ROOT / 'data' / f'{name}.mat', fingerprint, inputs)
        recording_weights, model_weights = [clock.balanced_weights(*(fit[prefix + key] for key in
            ('conditions', 'groups', 'weights'))) for prefix in ('real_', 'sim_')]
        reference = clock.recorded(fit, recording_weights, area)
        reference['concentration'], reference['history_exposure'] = recording_features(fit, recording_weights, area)
        rows = [dict(recording=reference) for _ in range(2)]
        for arm in variants:
            name = arm['name']
            raw_path = clock.verified(arm['raw_path'], arm['raw_sha256'], inputs)
            with np.load(raw_path, allow_pickle=False) as raw:
                assert json.loads(str(raw['parameters_json'])) == parameters
                for key in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + key], fit['sim_' + key], err_msg=key)
                for graph in range(2):
                    np.testing.assert_array_equal(raw[f'outer_graph{graph}_network_graph_seed'],
                                                  fit['test_graph_seeds'][graph])
                    assert int(raw[f'outer_graph{graph}_simulation_seed']) == int(fit['test_seeds'][graph])
                    profile = recovery.arm_profile(raw, graph, area, readout, model_weights, parameters)
                    profile['concentration'] = concentration_model(raw, graph, readout, model_weights, area, parameters)
                    rows[graph][name] = profile
    result = []
    for graph, row in enumerate(rows):
        old_profiles = previous_profiles[case['pair'], case['fold'], graph]['profiles']
        for name in ARMS[:3]:
            for key, old in old_profiles[name].items():
                np.testing.assert_equal(row[name][key], old, err_msg=f'Prior raw recount {name}/{key}')
        rates = {name: np.asarray([p['typed_rate_hz'] for p in row[name]['phases']]) for name in VARIANTS}
        shifts = {name: rates[VARIANTS[-1]] - rates[name] for name in VARIANTS[:2]}
        matches = {name: (np.max(np.abs(change), axis=(1, 2)) <= TOLERANCE_HZ + 1e-10).tolist()
                   for name, change in shifts.items()}
        result.append(dict(pair=case['pair'], fold=case['fold'], graph=graph, profiles=row,
                           candidate_rate_shift_hz={name: x.tolist() for name, x in shifts.items()},
                           candidate_rate_matches=matches))
    return result


def summarize(graphs):
    """Aggregate graphs equally and evaluate errors against matched recordings."""
    if not graphs:
        return dict(graph_count=0)
    a = np.asarray([[[p['regional'] for p in row['profiles'][name]['phases']]
                     for name in ARMS] for row in graphs])
    cdf = np.asarray([[row['profiles'][name]['first_spike_cdf'] for name in ARMS] for row in graphs])
    coverage = np.asarray([[[p['both_gap_bands_coverage'] for p in row['profiles'][name]['phases']]
                            for name in ARMS] for row in graphs])
    concentration = np.asarray([[row['profiles'][name]['concentration'] for name in ARMS]
                                for row in graphs], dtype=float)
    rates = np.asarray([[[p['typed_rate_hz'] for p in row['profiles'][name]['phases']]
                         for name in VARIANTS] for row in graphs])
    typed_counts = np.asarray([[row['profiles'][name]['typed_interval_counts'] for name in VARIANTS]
                               for row in graphs])
    minima = np.asarray([[[p['minimum_isi_ms'] for p in row['profiles'][name]['phases']]
                          for name in ARMS] for row in graphs], dtype=float)
    history_exposure = np.asarray([row['profiles']['recording']['history_exposure'] for row in graphs])
    denominator = history_exposure[..., [0, 2]]
    exposure_fractions = np.divide(history_exposure[..., [1, 3]], denominator,
        out=np.full_like(denominator, np.nan), where=denominator > 0)
    error = abs(a[:, 1:] - a[:, :1])
    shifts = np.asarray([[row['candidate_rate_shift_hz'][name] for name in VARIANTS[:2]] for row in graphs])
    return dict(graph_count=len(graphs), regional_density=a.mean(axis=0).tolist(),
                regional_mae=error.mean(axis=0).tolist(), density_mae=error.mean(axis=(0, 3)).tolist(),
                coverage_mae=abs(coverage[:, 1:] - coverage[:, :1]).mean(axis=(0, 3)).tolist(),
                first_spike_cdf_mae=abs(cdf[:, 1:] - cdf[:, :1]).mean(axis=(0, 2, 3)).tolist(),
                typed_interval_counts=typed_counts.sum(axis=0).tolist(),
                mean_e_i_rate_hz=rates.mean(0).tolist(),
                candidate_max_abs_rate_shift_hz=np.max(abs(shifts), axis=(0, 3, 4)).tolist(),
                candidate_rate_matched_counts=(np.max(abs(shifts), axis=(3, 4)) <=
                                               TOLERANCE_HZ + 1e-10).sum(0).tolist(),
                concentration=clock.mean_defined(concentration),
                recording_history_exposure_weight=history_exposure.mean(axis=0).tolist(),
                recording_history_eligible_fraction=clock.mean_defined(exposure_fractions),
                minimum_observed_isi_ms=[[[min((float(x) for x in draws if np.isfinite(x)), default=None)
                                           for draws in phase] for phase in arm]
                                           for arm in minima.transpose(1, 2, 3, 0)],
                candidate_improved_graphs=(error[:, -1:].mean(axis=3) < error[:, :2].mean(axis=3) - 1e-10)
                .sum(axis=0).tolist())


def render(summary, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout='constrained')
    phases = ('Before onset', '0–250 ms', '250–500 ms')
    t = np.arange(len(phases))
    pooled = summary['all_graphs']
    density = np.asarray(pooled['regional_density'])
    errors = np.asarray(pooled['density_mae'])
    by_pair = summary['by_pair']
    groups = np.arange(len(by_pair))
    group_labels = [label.replace('_', '') for label in by_pair]
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        axes[0, 0].bar(t + (i - 1.5) * .19, density[i, :, :, clock.LOW].mean(axis=1),
                       .19, color=color, label=label)
        targets = [np.asarray(item['regional_density'])[i, 0, :, clock.LOW].mean()
                   for item in by_pair.values()]
        axes[0, 1].bar(groups + (i - 1.5) * .19, targets, .19, color=color)
    for i, color in enumerate(COLORS[1:]):
        axes[1, 0].plot(t, errors[i, :, clock.FAST], 'o-', color=color, lw=1.9)
        axes[1, 1].plot(t, errors[i, :, clock.ORDER], 'o-', color=color, lw=1.9)
    axes[0, 0].set(title='2.0–2.2 ms intervals across time', ylabel='Intervals per unit/s')
    axes[0, 1].set(title='2.0–2.2 ms intervals before onset by group', ylabel='Intervals per unit/s',
                   xticks=groups, xticklabels=group_labels)
    axes[1, 0].set(title='2–4 ms interval-density error', ylabel='Mean absolute error per unit/s')
    axes[1, 1].set(title='Fast-then-slow ordering error', ylabel='Mean absolute error per unit/s')
    for ax in (axes[0, 0], *axes[1]):
        ax.set(xticks=t, xticklabels=phases)
    for ax in axes.flat:
        ax.set(ylim=(0, None))
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.23)
    fig.suptitle(f'Spike-history gating in {pooled["graph_count"]} paired networks', fontsize=16, weight='semibold')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=4, frameon=False)
    fig.savefig(target, dpi=175)
    plt.close(fig)


def main():
    inputs = {}
    run = json.loads(clock.verified(OUT / 'manifest.json', None, inputs).read_text())
    assert run['status'] == 'complete' and tuple(run['variant_names']) == VARIANTS
    assert len(run['case_files_sha256']) == len(run['raw_output_sha256']) == 16
    parent_delivery = json.loads(clock.verified(recovery.OUT / 'delivery_manifest.json', None, inputs).read_text())
    previous_path = recovery.DIAG / 'summary.json'
    expected = parent_delivery['artifact_sha256'][str(previous_path.relative_to(clock.ROOT))]
    previous = json.loads(clock.verified(previous_path, expected, inputs).read_text())
    prior = {(row['pair'], row['fold'], row['graph']): row for row in previous['graphs']}
    graphs = []
    for name, expected in sorted(run['case_files_sha256'].items()):
        case = json.loads(clock.verified(OUT / name, expected, inputs).read_text())
        arm = case['variants'][-1]
        relative = str(Path(arm['raw_path']).relative_to(OUT))
        assert run['raw_output_sha256'][relative] == arm['raw_sha256']
        graphs.extend(score_case(case, inputs, prior))
        print(f'Recounted {case["pair"]} fold {case["fold"] + 1}', flush=True)
    keys = {(row['pair'], row['fold'], row['graph']) for row in graphs}
    assert keys == set(prior) and len(keys) == len(graphs) == 32
    matched = {comparison: [summarize([row for row in graphs if all(row['candidate_rate_matches'][name][phase]
                for name in comparators)]) for phase in range(len(clock.WINDOWS_S))]
               for comparison, comparators in [('both', VARIANTS[:2]), *((name, (name,)) for name in VARIANTS[:2])]}
    result = dict(status='complete', areas=clock.AREAS, arms=ARMS, metrics=clock.METRICS,
                  windows_s=clock.WINDOWS_S, typed_interval_bands_ms=recovery.TYPE_BANDS,
                  concentration_metrics=CONCENTRATION_METRICS, rate_tolerance_hz=TOLERANCE_HZ,
                  recording_history_exposure=dict(weights_order=HISTORY_EXPOSURE_METRICS,
                    fractions_order=('among_all_anchors', 'among_target_anchors'),
                    retention=HISTORY_RETENTION, tau_s=HISTORY_TAU_S, threshold=HISTORY_THRESHOLD,
                    scope='Replay the spike-history availability rule on recorded spike times only, starting fully '
                          'available. Use anchors with a full 2.2 ms of follow-up in the same window. '
                          'This measures eligibility under a model rule, not physiological voltage recovery.'),
                  all_graphs=summarize(graphs), phase_rate_matched=matched,
                  by_pair={pair: summarize([row for row in graphs if row['pair'] == pair])
                           for pair in sorted({row['pair'] for row in graphs})}, graphs=graphs,
                  scope='Fixed-dose paired intervention on previously explored hold-out folds. '
                        'Matched subsets select existing graph draws by all four simulated area×class rates '
                        'in the indicated window. They are descriptive and can differ by comparator and phase.')
    DIAG.mkdir(parents=True, exist_ok=True)
    plot, summary = DIAG / 'historyrecovery_timing.png', DIAG / 'summary.json'
    render(result, plot)
    save_json(summary, result)
    source_paths = (Path(__file__).resolve(), Path(clock.__file__), Path(recovery.__file__))
    save_json(DIAG / 'manifest.json', dict(status='complete',
        input_sha256=inputs, source_sha256={str(path): clock.sha(path) for path in source_paths},
        artifact_sha256={item.name: clock.sha(item) for item in (plot, summary)},
        validation=dict(status='PASS', fits=16, paired_graphs=32, independently_recounted_simulated_profiles=96)))
    print(json.dumps(dict(fast_density_mae=np.asarray(result['all_graphs']['density_mae'])[:, :, clock.FAST].tolist(),
                          rate_matches=result['all_graphs']['candidate_rate_matched_counts'])), flush=True)


if __name__ == '__main__':
    main()
