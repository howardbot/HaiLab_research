"""Recount native-clock spike intervals in the paired time-step/refraction experiment."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_lif_fit import sha
from paired_area_followup import ROOT, load


OUT = ROOT / 'results/simulation_network/mechanistic_clockrefine'
PREVIOUS = ROOT / 'results/simulation_network/mechanistic_marginalburst'
DIAG = ROOT / 'results/mechanistic_clockrefine_diagnostics'
VARIANTS = ('coarse_long', 'coarse_short', 'fine_long', 'fine_short')
ARMS = ('recording', *VARIANTS)
LABELS = ('Recording', '0.2 ms / 2.0 ms', '0.2 ms / 1.8 ms', '0.1 ms / 2.0 ms', '0.1 ms / 1.8 ms')
COLORS = ('#263c4c', '#a1a7b0', '#a9684d', '#588782', '#2d6eac')
AREAS = ('CIP', 'V3A')
WINDOWS_S = ((-.25, 0.), (0., .25), (.25, .50))
PHASES = ('−250 to 0 ms', '0 to 250 ms', '250 to 500 ms')
ISI_EDGES_MS = (1.8, 2., 2.2, 2.4, 3., 4., 5., 10.)
FAST_DETAIL = ('isi_1_8_to_2', 'isi_2_to_2_2', 'isi_2_2_to_2_4', 'isi_2_4_to_3', 'isi_3_to_4')
METRICS = (*FAST_DETAIL, 'fast', 'slow', 'fast_then_slow', 'shuffle_expected', 'order_excess',
           'fast_common_ge_2_2', 'rate_hz')
FAST = METRICS.index('fast')
LOW = METRICS.index('isi_2_to_2_2')
ORDER = METRICS.index('order_excess')
LATENCY_EDGES_S = np.arange(.01, .251, .01)


def integer_edges(times, dt):
    """Convert lower-inclusive floating boundaries to first native clock ticks."""
    return np.ceil(np.asarray(times) / dt - 1e-8).astype(np.int64)


def count_window(steps, trials, units, weights, area, dt, lower, upper, inhibitory=None):
    """Count adjacent same-unit intervals, never bridging trial or phase boundaries."""
    order = np.lexsort((steps, units, trials))
    s, t, u = steps[order], trials[order], units[order]
    n_units, n_trials = len(area), len(weights)
    train_id = (t * n_units + u).astype(np.int64)
    same = np.diff(train_id) == 0
    gaps = np.diff(s)
    edges = integer_edges(.001 * np.asarray(ISI_EDGES_MS), dt)
    short = same & (gaps >= edges[1]) & (gaps < edges[5])
    slow = same & (gaps >= edges[6]) & (gaps < edges[7])
    sequences = short[:-1] & slow[1:]

    def unit_counts(mask):
        ends = np.flatnonzero(mask) + 1
        return np.bincount(u[ends], weights=weights[t[ends]], minlength=n_units)

    shorts = [same & (gaps >= left) & (gaps < right) for left, right in zip(edges[:5], edges[1:6])]
    serial = [np.bincount(train_id[1:][mask], minlength=n_units * n_trials) for mask in (same, short, slow)]
    shuffled = np.divide(serial[1] * serial[2], serial[0],
                         out=np.zeros(n_units * n_trials), where=serial[0] > 0)
    shuffle_unit = weights @ shuffled.reshape(n_trials, n_units)
    sequence_unit = unit_counts(sequences)
    duration_s = (upper - lower) * dt
    profile = np.column_stack([
        *(unit_counts(mask) for mask in shorts), unit_counts(short), unit_counts(slow),
        sequence_unit, shuffle_unit, sequence_unit - shuffle_unit, unit_counts(short & (gaps >= edges[2])),
        np.bincount(u, weights=weights[t], minlength=n_units),
    ]) / duration_s
    np.testing.assert_allclose(profile[:, FAST], profile[:, 1:5].sum(axis=1), rtol=0., atol=1e-10)

    # Only intervals with a full following 10 ms observable in the same phase
    # can contribute to the conditional fast-followed-by-slow probability.
    visible = s[1:] + edges[7] <= upper
    conditional = []
    min_gaps_ms = []
    for i in range(2):
        at_area = area[u[1:]] == i
        available = at_area & short & visible
        numerator = weights[t[1:-1][available[:-1] & sequences]].sum()
        denominator = weights[t[1:][available]].sum()
        conditional.append(float(numerator / denominator) if denominator else None)
        observed = gaps[same & at_area]
        min_gaps_ms.append(float(observed.min() * dt * 1000) if observed.size else None)

    both = (profile[:, [FAST, METRICS.index('slow')]] > 0).all(axis=1)
    both_frequent = (profile[:, [FAST, METRICS.index('slow')]] >= .5 - 1e-12).all(axis=1)
    coverage = [[float(x[area == i].mean()) for x in (both, both_frequent)] for i in range(2)]
    regional = [profile[area == i].mean(axis=0).tolist() for i in range(2)]
    typed = None
    if inhibitory is not None:
        typed = []
        for i in range(2):
            subtypes = [profile[(area == i) & (inhibitory == is_i), -1] for is_i in (False, True)]
            typed.append([float(values.mean()) if len(values) else None for values in subtypes])

    return dict(regional=regional, typed_rate_hz=typed, minimum_isi_ms=min_gaps_ms,
                conditional_follow=conditional, both_gap_bands_coverage=coverage)


def profiles(steps, trials, units, weights, area, dt, origin, inhibitory=None):
    bounds = integer_edges(np.asarray(WINDOWS_S) - origin, dt)
    assert np.max(np.abs(bounds * dt + origin - WINDOWS_S)) < 1e-10
    result = []
    for low, high in bounds:
        keep = (units >= 0) & (steps >= low) & (steps < high)
        result.append(count_window(steps[keep], trials[keep], units[keep], weights, area, dt, low, high, inhibitory))
    first = np.full((len(weights), len(area)), np.inf)
    onset = bounds[1, 0]
    post = (units >= 0) & (steps >= onset)
    np.minimum.at(first, (trials[post], units[post]), (steps[post] - onset) * dt)
    per_unit_cdf = np.einsum('t,tul->ul', weights, first[..., None] <= LATENCY_EDGES_S + 1e-12)
    return dict(phases=result, first_spike_cdf=np.stack([per_unit_cdf[area == i].mean(axis=0)
                 for i in range(2)]).tolist())


@lru_cache(maxsize=8)
def load_recording(name, digest):
    session = load(name)
    if session['sha256'] != digest:
        raise ValueError(f'Recording fingerprint changed for {name}')
    return session


def recorded(fit, weights, area):
    steps, trials, units = [], [], []
    file_hashes = json.loads(str(fit['mat_sources_json']))
    for region, name in enumerate(str(fit['pair']).split('/')):
        session = load_recording(name, file_hashes[name])
        region_units = np.flatnonzero(area == region)
        for trial, row in enumerate(fit['test_rows']):
            for unit, times in zip(region_units, session['spikes'][row], strict=True):
                raw_clock = (times - session['ev'][118][row]) * 30_000
                clock = np.rint(raw_clock).astype(np.int64)
                np.testing.assert_allclose(raw_clock, clock, rtol=0., atol=1e-4)
                steps.append(clock)
                trials.append(np.full(len(clock), trial, dtype=np.int64))
                units.append(np.full(len(clock), unit, dtype=np.int64))
    return profiles(*(np.concatenate(values) for values in (steps, trials, units)), weights, area, 1/30_000., 0.)


def simulated(raw, graph, readout, area, weights, dt, origin, refractory_s):
    stem = f'outer_graph{graph}_'
    network_area = raw[stem + 'network_area']
    if stem + 'network_readout_indices' in raw:
        np.testing.assert_array_equal(raw[stem + 'network_readout_indices'], readout)
    np.testing.assert_array_equal(network_area[readout], area)
    lookup = np.full(len(network_area), -1, dtype=np.int64)
    lookup[readout] = np.arange(len(area))
    step, trial, unit = [raw[stem + 'spike_' + key] for key in ('step', 'trial', 'unit')]
    inhibitory = raw[stem + 'network_inhibitory'][readout]
    if len(np.unique(area * 2 + inhibitory)) != 4:
        raise ValueError('Both areas must contain observed E and I units for rate matching')
    floor = float((integer_edges(refractory_s, dt) + 1) * dt * 1000)
    scored = profiles(step, trial, lookup[unit], weights, area, dt, origin, inhibitory)
    for phase in scored['phases']:
        if any(x is not None and x < floor - 1e-10 for x in phase['minimum_isi_ms']):
            raise AssertionError('A generated interval falls below the declared refractory support')
    return scored


def verified(path, expected, sources):
    path = Path(path).resolve()
    key = str(path)
    if key not in sources:
        sources[key] = sha(path)
    if expected is not None and sources[key] != expected:
        raise ValueError(f'Fingerprint changed for {path}')
    return path


def score_case(case, sources):
    fit_path = verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    assert fit_path.parent == PREVIOUS
    if tuple(arm['name'] for arm in case['variants']) != VARIANTS:
        raise ValueError('Unexpected factorial arm order')
    with np.load(fit_path, allow_pickle=False) as fit:
        assert str(fit['pair']) == case['pair'] and int(fit['fold']) == case['fold']
        area, readout = fit['area'], fit['readout_indices']
        for name, digest in json.loads(str(fit['mat_sources_json'])).items():
            verified(ROOT / 'data' / f'{name}.mat', digest, sources)
        weights = [balanced_weights(*(fit[prefix + key] for key in ('conditions', 'groups', 'weights')))
                   for prefix in ('real_', 'sim_')]
        parameters = json.loads(str(fit['parameters_json']))
        origin = parameters['start_s']
        assert origin <= WINDOWS_S[0][0] and parameters['end_s'] >= WINDOWS_S[-1][-1]
        recording = recorded(fit, weights[0], area)
        rows = [dict(recording=recording) for _ in range(2)]
        for arm in case['variants']:
            source = verified(arm['raw_path'], arm['raw_sha256'], sources)
            with np.load(source, allow_pickle=False) as raw:
                treatment = json.loads(str(raw['parameters_json']))
                assert treatment['dt_s'] == arm['dt_s'] and treatment['refractory_s'] == arm['refractory_s']
                assert treatment['start_s'] == origin and treatment['end_s'] >= WINDOWS_S[-1][-1]
                for key in ('conditions', 'groups', 'weights'):
                    np.testing.assert_array_equal(raw['sim_' + key], fit['sim_' + key], err_msg=key)
                for graph in range(2):
                    np.testing.assert_array_equal(raw[f'outer_graph{graph}_network_graph_seed'], fit['test_graph_seeds'][graph])
                    rows[graph][arm['name']] = simulated(raw, graph, readout, area, weights[1],
                                                        arm['dt_s'], origin, arm['refractory_s'])
        np.testing.assert_allclose(np.array(recording['phases'][0]['regional'])[:, [FAST, FAST + 1]],
                                   fit['real_outer_pre_sequence_area_band_density'], atol=1e-10, rtol=0.)
        for i, row in enumerate(rows):
            baseline = row['coarse_long']['phases'][0]
            np.testing.assert_allclose(np.array(baseline['regional'])[:, [FAST, FAST + 1]],
                                       fit['all_outer_pre_sequence_area_band_density'][3, i], atol=1e-10, rtol=0.)
            np.testing.assert_allclose(baseline['typed_rate_hz'], fit['all_outer_observed_pre_rates_hz_by_type'][3, i],
                                       atol=1e-10, rtol=0.)
    graphs = []
    for graph, row in enumerate(rows):
        baseline_rates = np.asarray(row['coarse_long']['phases'][0]['typed_rate_hz'])
        deltas = {name: np.asarray(row[name]['phases'][0]['typed_rate_hz']) - baseline_rates for name in VARIANTS}
        matches = {name: bool(np.max(np.abs(delta)) <= 1. + 1e-10) for name, delta in deltas.items()}
        graphs.append(dict(pair=case['pair'], fold=case['fold'], graph=graph, profiles=row,
                           rate_delta={name: delta.tolist() for name, delta in deltas.items()}, rate_match=matches))
    return graphs


def condition_profiles(graphs):
    """Summarize paired graph×area values. Graphs are equally weighted within a fold."""
    if not graphs:
        return dict(graph_count=0)
    densities = np.asarray([[[p['regional'] for p in g['profiles'][arm]['phases']] for arm in ARMS] for g in graphs])
    cdfs = np.asarray([[g['profiles'][arm]['first_spike_cdf'] for arm in ARMS] for g in graphs])
    coverage = np.asarray([[[p['both_gap_bands_coverage'] for p in g['profiles'][arm]['phases']]
                           for arm in ARMS] for g in graphs])
    rates = np.asarray([[[p['typed_rate_hz'] for p in g['profiles'][arm]['phases']]
                        for arm in VARIANTS] for g in graphs])
    minima = np.asarray([[[p['minimum_isi_ms'] for p in g['profiles'][arm]['phases']] for arm in ARMS]
                         for g in graphs], dtype=float)
    following = np.asarray([[[p['conditional_follow'] for p in g['profiles'][arm]['phases']] for arm in ARMS]
                            for g in graphs], dtype=float)
    errors = abs(densities[:, 1:] - densities[:, :1])
    effects = {
        'refine_clock_at_2_ms': np.array([-1, 0, 1, 0]),
        'shorten_refractory_at_0_2_ms': np.array([-1, 1, 0, 0]),
        'both_vs_baseline': np.array([-1, 0, 0, 1]),
        'clock_by_refractory_interaction': np.array([1, -1, -1, 1]),
    }
    improvement = (errors[:, 1:] < errors[:, :1] - 1e-10).sum(axis=(0, 3))
    typed_shifts = rates - rates[:, :1]
    return dict(
        graph_count=len(graphs), regional_density=densities.mean(axis=0).tolist(),
        density_mae=errors.mean(axis=(0, 3)).tolist(),
        coverage_mae=abs(coverage[:, 1:] - coverage[:, :1]).mean(axis=(0, 3)).tolist(),
        pre_e_i_hz=rates[:, :, 0].mean(axis=0).tolist(),
        phase_e_i_hz=rates.mean(axis=0).tolist(),
        phase_rate_matched_counts=(np.max(np.abs(typed_shifts), axis=(3, 4)) <= 1. + 1e-10).sum(0).tolist(),
        minimum_observed_isi_ms=[[[min((float(x) for x in region if np.isfinite(x)), default=None)
                                  for region in phase] for phase in branch]
                                 for branch in minima.transpose(1, 2, 3, 0)],
        conditional_follow=mean_defined(following),
        first_spike_cdf_mae=abs(cdfs[:, 1:] - cdfs[:, :1]).mean(axis=(0, 2, 3)).tolist(),
        strictly_improved_graph_area_count=improvement.tolist(),
        strictly_improved_graph_count=(errors[:, 1:].mean(3) < errors[:, :1].mean(3) - 1e-10).sum(0).tolist(),
        factorial={name: dict(
            regional_density_change=np.einsum('a,aprm->prm', contrast, densities[:, 1:].mean(axis=0)).tolist(),
            density_mae_change=np.einsum('a,apm->pm', contrast, errors.mean(axis=(0, 3))).tolist())
            for name, contrast in effects.items()},
    )


def mean_defined(values):
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    average = np.divide(np.where(valid, values, 0.).sum(axis=0), count,
                        out=np.zeros(values.shape[1:]), where=count > 0)
    return np.where(count > 0, average, None).tolist()


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.7), layout='constrained')
    stats = summary['all_graphs']
    data = np.asarray(stats['regional_density'])
    width = .15
    phase_ticks = np.arange(len(PHASES))
    floor_bands = data[..., [LOW, LOW + 1]].mean(axis=2)
    for i, (ax, band) in enumerate(zip(axes[0], ('2.0–2.2 ms', '2.2–2.4 ms'), strict=True)):
        for j, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
            ax.bar(phase_ticks + (j - 2) * width, floor_bands[j, :, i], width, color=color, label=label)
        ax.set(title=f'{band} intervals, both areas', xticks=phase_ticks, xticklabels=PHASES,
               ylabel='Intervals per unit per second', ylim=(0, float(floor_bands.max() * 1.1)))
    err = np.asarray(stats['density_mae'])
    for j, (label, color) in enumerate(zip(LABELS[1:], COLORS[1:], strict=True)):
        axes[1, 0].plot(phase_ticks, err[j, :, FAST], marker='o', lw=1.8, color=color, label=label)
        axes[1, 1].plot(phase_ticks, err[j, :, ORDER], marker='o', lw=1.8, color=color, label=label)
    axes[1, 0].set(title='2–4 ms interval-density error', ylabel='Mean absolute error per unit/s')
    axes[1, 1].set(title='Fast-then-slow ordering error', ylabel='Mean absolute error per unit/s')
    for ax in axes[1]:
        ax.set(xticks=phase_ticks, xticklabels=PHASES, ylim=(0, None))
    for ax in axes.flat:
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y', alpha=.26)
        ax.set_axisbelow(True)
    fig.suptitle(f'CIP–V3A short-interval support across {stats["graph_count"]} paired network draws',
                 fontsize=15, weight='semibold')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), title='Time step / absolute refractory period',
               loc='outside lower center', ncol=5, frameon=False)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    inputs = {}
    manifest_path = verified(OUT / 'manifest.json', None, inputs)
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == VARIANTS
    assert len(manifest['case_files_sha256']) == 16
    graphs = []
    for filename, digest in sorted(manifest['case_files_sha256'].items()):
        case = json.loads(verified(OUT / filename, digest, inputs).read_text())
        graphs.extend(score_case(case, inputs))
        print(f'Recounted original spikes for {case["pair"]}, fold {case["fold"] + 1}', flush=True)
    assert len({(g['pair'], g['fold'], g['graph']) for g in graphs}) == len(graphs) == 32
    summary = dict(status='complete', areas=AREAS, arms=ARMS, metrics=METRICS, windows_s=WINDOWS_S,
                   first_spike_cdf_thresholds_s=LATENCY_EDGES_S.tolist(),
                   all_graphs=condition_profiles(graphs),
                   all_rate_matched=condition_profiles([g for g in graphs if all(g['rate_match'].values())]),
                   rate_matched_counts={arm: sum(g['rate_match'][arm] for g in graphs) for arm in VARIANTS},
                   maximum_absolute_pre_rate_shift_hz={arm: float(np.max(abs(np.asarray([g['rate_delta'][arm]
                       for g in graphs])))) for arm in VARIANTS},
                   by_pair={pair: condition_profiles([g for g in graphs if g['pair'] == pair])
                            for pair in sorted({g['pair'] for g in graphs})}, graphs=graphs,
                   scope='Fixed-dose factorial on the previous complete candidate. Same-unit, same-trial ISIs with both '
                         'endpoints in the phase, weighted by balanced trial exposure. Early post latency CDF includes '
                         'no-spike trials; simulated typed-rate matching versus the archived baseline is descriptive.')
    DIAG.mkdir(parents=True, exist_ok=True)
    image = DIAG / 'clockrefine_timing.png'
    output = DIAG / 'summary.json'
    render(summary, image)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    source = Path(__file__).resolve()
    dependencies = [source.with_name(name) for name in ('mechanistic_factorial_timing_report.py',
                                                       'mechanistic_lif_fit.py', 'paired_area_followup.py')]
    source_hashes = {str(path): sha(path) for path in (source, *dependencies)}
    (DIAG / 'manifest.json').write_text(json.dumps(dict(status='complete', source_sha256=source_hashes,
        input_sha256=inputs, artifact_sha256={p.name: sha(p) for p in (image, output)},
        validation=dict(status='PASS', fits=16, paired_graphs=32, independently_recounted_simulated_profiles=128)),
        indent=2) + '\n')
    print(json.dumps(dict(rate_matches=summary['rate_matched_counts'], first_spike_cdf_mae=summary['all_graphs'][
        'first_spike_cdf_mae'], fast_density_mae=np.asarray(summary['all_graphs']['density_mae'])[:, :, FAST].tolist()),
        allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
