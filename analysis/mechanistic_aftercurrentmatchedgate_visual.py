"""Score local and uniform waveform selection with a matched phase budget."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import mechanistic_aftercurrentlocalgate_visual as previous
from mechanistic_clockrefine_experiment import digest, save_json


timing, archive = previous.timing, previous.archive
SOURCE = previous.SOURCE.with_name('mechanistic_aftercurrentmatchedgate')
DIAGNOSTICS = previous.DIAGNOSTICS.with_name('mechanistic_aftercurrentmatchedgate_diagnostics')
BASE, VISUAL, RECORDING = previous.BASE, previous.VISUAL, previous.RECORDING
LOCAL, UNIFORM = 'aftercurrent_phase_matched_local', 'aftercurrent_phase_matched_uniform'
ARMS = (BASE, VISUAL, LOCAL, UNIFORM)
NAMES = (RECORDING, *ARMS)
LABELS = {RECORDING: 'Recording', BASE: 'Intact', VISUAL: 'Visual-state gate',
          LOCAL: 'Local selector', UNIFORM: 'Uniform selector'}
COLORS = {name: previous.COLORS[name] for name in (RECORDING, BASE, VISUAL)} | {LOCAL: '#ac4e70', UNIFORM: '#8063a5'}
STYLES = {RECORDING: '-', BASE: ':', VISUAL: '--', LOCAL: '-', UNIFORM: '-.'}
ANCESTOR = 'parent_local_gate_case'
START_BINS_S = np.arange(5) * .025
PLAN_FIELDS = ('share_by_bin_area', 'phase_edges_s', 'eligible_counts', 'target_counts',
               'threshold_pa_by_bin_area', 'tie_hash_upper_by_bin_area', 'tie_enabled_by_bin_area',
               'uniform_hash_upper_by_bin_area', 'strictly_above_counts', 'hash_seed')


def launch_counts(raw, graph, area, readout, dt, origin, matched=False):
    prefix = f'outer_graph{graph}_'
    starts = raw[prefix + 'marginalburst_step'] - 1
    units = raw[prefix + 'marginalburst_unit']
    selected = raw[prefix + 'aftercurrent_state_uses_earlier']
    assert starts.shape == units.shape == selected.shape
    bounds = timing.clock.integer_edges(START_BINS_S - origin, dt)
    bins = np.searchsorted(bounds, starts, side='right') - 1
    network_area = raw[prefix + 'network_area']
    active_input = raw['input_profile_exc_drive'][starts, network_area[units]] > 0.
    eligible = (bins >= 0) & (bins < 4) & active_input
    if matched:
        np.testing.assert_array_equal(raw[prefix + 'aftercurrent_matched_phase_bin'], np.where(eligible, bins, -1))
    result = np.zeros((2, 4, 2), np.int64)
    for region in range(2):
        keep = eligible & np.isin(units, readout[area == region])
        result[region, :, 0] = np.bincount(bins[keep], minlength=4)
        result[region, :, 1] = np.bincount(bins[keep & selected], minlength=4)
    return result, int(np.count_nonzero(selected & ~eligible))


def score_candidate(case, fit, raw, graph, weights):
    assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
    for field in ('conditions', 'groups', 'weights'):
        np.testing.assert_array_equal(raw['sim_' + field], fit['sim_' + field])
    parameters = json.loads(str(raw['parameters_json']))
    assert parameters['dt_s'] == .0001 and parameters['refractory_s'] == .0018
    area, readout = fit['area'], fit['readout_indices']
    dt, origin = parameters['dt_s'], parameters['start_s']
    profile = timing.prior.model_profile(raw, graph, fit, weights, parameters)
    profile.update(timing.additional_scores(profile, timing.simulated_events(raw, graph, readout),
                                            weights, area, dt, origin))
    profile['unconditional_subtwo_phase_density'] = timing.previous.generated_subtwo_density(
        raw, graph, area, readout, weights, dt, origin)
    counts, outside = launch_counts(raw, graph, area, readout, dt, origin, matched=True)
    assert outside == 0
    profile['launch_counts'] = counts.tolist()
    prefix = f'outer_graph{graph}_matched_gate_plan_'
    plan = {field: raw[prefix + field] for field in PLAN_FIELDS}
    np.testing.assert_allclose(plan['phase_edges_s'], START_BINS_S, rtol=0., atol=1e-12)
    expected = fraction(np.stack([plan['eligible_counts'], plan['target_counts']], axis=-1))
    np.testing.assert_allclose(plan['share_by_bin_area'], np.where(np.isfinite(expected), expected, 0.),
                               rtol=0., atol=1e-12)
    return profile, plan


def score_case(case, sources, ancestry, parent_graphs):
    fit_path = archive.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    ancestor = archive.verified(case[ANCESTOR + '_path'], case[ANCESTOR + '_sha256'], sources)
    assert ancestry[fit_path] == case['parent_fit_sha256']
    assert ancestry[ancestor] == case[ANCESTOR + '_sha256']
    original = archive.read(ancestor, case[ANCESTOR + '_sha256'], sources)
    for field in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256'):
        assert case[field] == original[field]
    controls = {arm['name']: arm for arm in original['variants']}
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    rows = []
    for graph in range(2):
        identity = (case['pair'], case['fold'], graph)
        parent = parent_graphs[identity]
        row = {name: dict(parent[name]) for name in (RECORDING, BASE, VISUAL)}
        row.update(dict(pair=identity[0], fold=identity[1], graph=identity[2]))
        rows.append(row)
    with np.load(fit_path, allow_pickle=False) as fit:
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        for name, fingerprint in json.loads(str(fit['mat_sources_json'])).items():
            archive.verified(timing.clock.ROOT / 'data' / f'{name}.mat', fingerprint, sources)
        area, readout = fit['area'], fit['readout_indices']
        weights = timing.clock.balanced_weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        for arm in case['variants']:
            name = arm['name']
            raw_path = archive.verified(arm['raw_path'], arm['raw_sha256'], sources)
            assert ancestry[raw_path] == arm['raw_sha256']
            if name in (BASE, VISUAL):
                for field in ('raw_path', 'raw_sha256', 'treatment_parameters_json'):
                    assert arm[field] == controls[name][field]
            if name == BASE:
                continue
            with np.load(raw_path, allow_pickle=False) as raw:
                if name == VISUAL:
                    settings = json.loads(str(raw['parameters_json']))
                    for graph, row in enumerate(rows):
                        counts, outside = launch_counts(raw, graph, area, readout, settings['dt_s'], settings['start_s'])
                        row[name]['launch_counts'] = counts.tolist()
                        row[name]['launches_outside_support'] = outside
                else:
                    for graph, row in enumerate(rows):
                        row[name], plan = score_candidate(case, fit, raw, graph, weights)
                        if name == LOCAL:
                            row['selection_plan'] = plan
                        else:
                            for field in PLAN_FIELDS:
                                np.testing.assert_array_equal(plan[field], row['selection_plan'][field])
        for row in rows:
            row['selection_plan'] = {field: nullable(values) for field, values in row['selection_plan'].items()}
    return rows


def late_comparisons(graphs):
    broad = timing.prior.TIMING_METRICS.index(timing.clock.FAST)
    phase = np.asarray([[g[name]['phase_metrics'][2] for name in NAMES] for g in graphs])[:, :, :, broad]
    err = abs(phase[:, 1:] - phase[:, :1])
    result = {}
    for low, high in combinations(ARMS, 2):
        change = err[:, ARMS.index(high)] - err[:, ARMS.index(low)]
        rates = np.asarray([[g[name]['phase_rates_by_type'][2] for name in (low, high)] for g in graphs])
        match = (abs(rates[:, 1] - rates[:, 0]).max(axis=(1, 2)) <= 1. + 1e-10)
        result[timing.prior.comparison_key(low, high)] = dict(
            mae_change=float(change.mean()), mae_change_by_region=change.mean(axis=0).tolist(),
            graphs_with_lower_late_mae=int((change.mean(1) < -1e-12).sum()), rate_matched_graph_count=int(match.sum()),
            rate_matched_mae_change=float(change[match].mean()) if match.any() else None)
    return result


def fraction(counts):
    eligible, fast = np.moveaxis(counts, -1, 0)
    return np.divide(fast, eligible, out=np.full(eligible.shape, np.nan), where=eligible > 0)


def nullable(values):
    return np.where(np.isfinite(values), values, None).tolist()


def exposure_summary(graphs):
    plan_share = np.asarray([g['selection_plan']['share_by_bin_area'] for g in graphs]).transpose(0, 2, 1)
    plan_eligible = np.asarray([g['selection_plan']['eligible_counts'] for g in graphs]).transpose(0, 2, 1)
    plan_targets = np.asarray([g['selection_plan']['target_counts'] for g in graphs]).transpose(0, 2, 1)
    by_arm = {}
    fractions = {}
    for name in ARMS[1:]:
        events = np.asarray([g[name]['launch_counts'] for g in graphs])
        counts = events.sum(axis=0)
        fractions[name] = fraction(events)
        by_arm[name] = dict(
            eligible=counts[..., 0].tolist(), fast=counts[..., 1].tolist(),
            realized_pooled_fraction=nullable(fraction(counts)),
            active_graphs_by_region_and_bin=np.count_nonzero(events[..., 0], axis=0).tolist(),
        )
        if name != VISUAL:
            delta = np.where(plan_eligible > 0, fractions[name] - plan_share, np.nan)
            by_arm[name]['plan_accuracy'] = dict(
                support_graph_area_bins=int(np.isfinite(delta).sum()),
                mean_difference_pp=float(100. * np.nanmean(delta)),
                mean_absolute_difference_pp=float(100. * np.nanmean(abs(delta))),
            )
    direct = fractions[UNIFORM] - fractions[LOCAL]
    common = np.isfinite(direct)
    by_arm['uniform_minus_local'] = dict(
        support_graph_area_bins=int(common.sum()),
        mean_difference_pp=float(100. * np.nanmean(direct)),
        mean_absolute_difference_pp=float(100. * np.nanmean(abs(direct))),
        max_absolute_difference_pp=float(100. * np.nanmax(abs(direct))),
    )
    by_arm['plan'] = dict(
        eligible=plan_eligible.sum(0).tolist(), target=plan_targets.sum(0).tolist(),
        pooled_fraction=nullable(fraction(np.stack([plan_eligible.sum(0), plan_targets.sum(0)], axis=-1))),
    )
    return by_arm


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.1), layout='constrained')
    bins = np.asarray(summary['time_bin_edges_ms'])
    all_arms = summary['all_graphs']['arms']
    for region, area in enumerate(timing.clock.AREAS):
        timing_ax, recruit_ax = axes[:, region]
        timing_ax.axvspan(50, 100, color='#e4eceb', lw=0)
        for name in NAMES:
            values = np.asarray(all_arms[name]['contextual_gap_density'])[:, region, timing.LOW]
            timing_ax.stairs(values, bins, lw=2.2, color=COLORS[name], ls=STYLES[name])
        timing_ax.set(title=f'{area} successive short intervals', xticks=bins, ylim=(0, None),
                      xlabel='Time from visual onset (ms)', ylabel='Intervals per unit/s')
        edges = START_BINS_S * 1_000
        x = (edges[:-1] + edges[1:]) / 2
        exposure = summary['recruitment']
        pooled_plan = np.asarray(exposure['plan']['pooled_fraction'][region], dtype=float)
        recruit_ax.plot(x, 100. * pooled_plan, color='#454e55', marker='x', linestyle=':')
        for name in ARMS[1:]:
            pooled = np.asarray(exposure[name]['realized_pooled_fraction'][region], dtype=float)
            recruit_ax.plot(x, 100. * pooled, color=COLORS[name], ls=STYLES[name], marker='o', ms=4)
        recruit_ax.set(title=f'{area} early-waveform selection', xticks=edges,
                       xlabel='Time from visual onset (ms)', ylabel='Eligible launches selected (%)', ylim=(-2, 102))
    for axis in axes.flat:
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.18)
    handles = [Line2D([], [], label=LABELS[name], color=COLORS[name], ls=STYLES[name], lw=2.2) for name in NAMES]
    handles.append(Line2D([], [], label='Planned share', color='#454e55', marker='x', linestyle=':'))
    fig.legend(handles=handles, loc='outside lower center', frameon=False, ncol=3)
    fig.suptitle('Local and uniform selection of the earlier aftercurrent\n'
                 'Target is a 2.0–2.2 ms interval after a gap under 12 ms', fontsize=13, weight='semibold')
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
    score_path = previous.DIAGNOSTICS / 'summary.json'
    score_key = str(score_path.relative_to(timing.clock.ROOT))
    prior = archive.read(score_path, delivered['artifact_sha256'][score_key], sources)
    parent_graphs = {(g['pair'], g['fold'], g['graph']): g for g in prior['graphs']}
    ancestry = {Path(p).resolve(): sha for p, sha in manifest['input_sha256'].items()}
    ancestry.update({(run / p).resolve(): sha for p, sha in manifest['raw_output_sha256'].items()})
    graphs, fresh = [], {}
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        case = archive.read(run / name, checksum, sources)
        for active in case['variants'][2:]:
            fresh[str(Path(active['raw_path']).resolve().relative_to(run))] = active['raw_sha256']
        graphs.extend(score_case(case, sources, ancestry, parent_graphs))
        print(f'Scored {case["pair"]} fold {case["fold"] + 1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    assert len(graphs) == 32 and {(g['pair'], g['fold'], g['graph']) for g in graphs} == set(parent_graphs)
    paired = timing.summarize(graphs, ARMS)
    for name in (RECORDING, BASE, VISUAL):
        np.testing.assert_equal(paired['arms'][name], prior['all_graphs']['arms'][name])
    groups = {pair: [g for g in graphs if g['pair'] == pair] for pair in sorted({g['pair'] for g in graphs})}
    summary = dict(
        status='complete', arms=NAMES, labels=LABELS, areas=timing.clock.AREAS,
        phases_s=timing.clock.WINDOWS_S, time_bin_edges_ms=prior['time_bin_edges_ms'],
        gap_bin_edges_ms=prior['gap_bin_edges_ms'], lag_ms=prior['lag_ms'], primary=prior['primary'],
        phase_metrics=prior['phase_metrics'], all_graphs=paired, late_2_4ms_contrasts=late_comparisons(graphs),
        by_pair={pair: timing.summarize(rows, ARMS) for pair, rows in groups.items()},
        late_2_4ms_by_pair={pair: late_comparisons(rows) for pair, rows in groups.items()},
        recruitment=exposure_summary(graphs), recruitment_start_bin_edges_s=START_BINS_S.tolist(),
        recruitment_by_pair={pair: exposure_summary(rows) for pair, rows in groups.items()},
        scope='Both active models were scored on native simulation spike times. Original recordings and archived '
              'controls are reused exactly. Recruitment uses unweighted eligible launches at integration START '
              'while spike event scores use their END labels. Eligibility is a valid 25 ms timing bin with positive '
              'causal visual drive. Pooled proportions weight graph-area bins by their launch counts. Rate-matched '
              'subsets are descriptive and require each synthetic region/E/I rate within 1 Hz.',
        graphs=graphs,
    )
    output.mkdir(parents=True, exist_ok=True)
    figure, table = output / 'aftercurrentmatchedgate_timing.png', output / 'summary.json'
    render(summary, figure)
    save_json(table, summary)
    scripts = [__file__, previous.__file__, timing.__file__, timing.previous.__file__, timing.prior.__file__,
               timing.clock.__file__, timing.localization.__file__, archive.__file__, timing.population.__file__]
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', fits=16, paired_graphs=32, simulated_profiles=128,
                                           new_profiles=64, inherited_profiles=64),
        input_sha256=sources, source_sha256={str(Path(p).resolve()): digest(p) for p in scripts},
        artifact_sha256={p.name: digest(p) for p in (figure, table)},
    ))


if __name__ == '__main__':
    main()
