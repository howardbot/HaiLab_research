"""Score locally gated aftercurrent against frozen intact and visual-state controls."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_aftercurrentstategate_visual as visual
from mechanistic_clockrefine_experiment import digest, save_json


timing = visual.timing
archive = timing.archive
SOURCE = visual.SOURCE.with_name('mechanistic_aftercurrentlocalgate')
DIAGNOSTICS = visual.DIAGNOSTICS.with_name('mechanistic_aftercurrentlocalgate_diagnostics')
BASE, RECORDING, VISUAL = visual.BASE, visual.RECORDING, visual.GATED
LOCAL = 'aftercurrent_local_synaptic_gated'
ARMS = (BASE, VISUAL, LOCAL)
NAMES = (RECORDING, *ARMS)
LABELS = {RECORDING: 'Recording', BASE: 'Intact', VISUAL: 'Visual-state gate', LOCAL: 'Local-input gate'}
COLORS = {name: visual.COLORS[name] for name in (RECORDING, BASE, VISUAL)} | {LOCAL: '#aa4f6f'}
STYLES = {RECORDING: '-', BASE: ':', VISUAL: '--', LOCAL: '-'}
ANCESTOR = 'parent_visual_case'
EXPOSURE_WINDOWS_S = (*timing.clock.WINDOWS_S, (.05, .10))


def selected_launches(raw, graph, weights, area_by_unit, readout, parameters, check_local=False):
    prefix = f'outer_graph{graph}_'
    step, trial, unit = [raw[prefix + 'marginalburst_' + key] for key in ('step', 'trial', 'unit')]
    fast = raw[prefix + 'aftercurrent_state_uses_earlier']
    assert fast.shape == step.shape
    if check_local:
        drive = raw[prefix + 'aftercurrent_local_trigger_drive_pa']
        threshold = float(raw[prefix + 'aftercurrent_local_threshold_pa'])
        assert drive.shape == step.shape
        assert threshold == 30.
        np.testing.assert_array_equal(fast, drive >= threshold)
    dt, origin = parameters['dt_s'], parameters['start_s']
    endpoints = timing.clock.integer_edges(np.asarray(EXPOSURE_WINDOWS_S) - origin, dt)
    exposed = np.zeros((len(endpoints), 2, 2))
    for region in range(2):
        regional = np.isin(unit, readout[area_by_unit == region])
        for index, (start, stop) in enumerate(endpoints):
            allowed = regional & (step >= start) & (step < stop)
            exposed[index, region] = [weights[trial[allowed]].sum(), weights[trial[allowed & fast]].sum()]
    return exposed.tolist()


def candidate_profiles(case, fit, raw, control_raw, controls):
    assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
    for field in ('conditions', 'groups', 'weights'):
        np.testing.assert_array_equal(raw['sim_' + field], fit['sim_' + field])
    parameters = json.loads(str(raw['parameters_json']))
    assert parameters['dt_s'] == .0001 and parameters['refractory_s'] == .0018
    area, readout = fit['area'], fit['readout_indices']
    weights = timing.clock.balanced_weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
    dt, origin = parameters['dt_s'], parameters['start_s']
    rows = []
    for graph, control in enumerate(controls):
        profile = timing.prior.model_profile(raw, graph, fit, weights, parameters)
        profile.update(timing.additional_scores(profile, timing.simulated_events(raw, graph, readout),
                                                weights, area, dt, origin))
        profile['unconditional_subtwo_phase_density'] = timing.previous.generated_subtwo_density(
            raw, graph, area, readout, weights, dt, origin)
        row = {name: control[name] for name in NAMES[:-1]}
        row.update(pair=control['pair'], fold=control['fold'], graph=control['graph'])
        row[LOCAL] = profile
        row['synthetic_gate_exposure'] = {
            VISUAL: selected_launches(control_raw, graph, weights, area, readout, parameters),
            LOCAL: selected_launches(raw, graph, weights, area, readout, parameters, check_local=True),
        }
        rows.append(row)
    return rows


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
    for arm in case['variants'][:2]:
        for field in ('raw_path', 'raw_sha256', 'treatment_parameters_json'):
            assert arm[field] == controls[arm['name']][field]
        raw_path = archive.verified(arm['raw_path'], arm['raw_sha256'], sources)
        assert ancestry[raw_path] == arm['raw_sha256']
        if arm['name'] == VISUAL:
            visual_path = raw_path
    candidate = case['variants'][-1]
    raw_path = archive.verified(candidate['raw_path'], candidate['raw_sha256'], sources)
    assert ancestry[raw_path] == candidate['raw_sha256']
    with (np.load(fit_path, allow_pickle=False) as fit, np.load(raw_path, allow_pickle=False) as raw,
          np.load(visual_path, allow_pickle=False) as control_raw):
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        for name, fingerprint in json.loads(str(fit['mat_sources_json'])).items():
            archive.verified(timing.clock.ROOT / 'data' / f'{name}.mat', fingerprint, sources)
        return candidate_profiles(case, fit, raw, control_raw,
                                  [parent_graphs[case['pair'], case['fold'], index] for index in range(2)])


def late_comparison(graphs):
    """Compute late 2–4 ms changes on identical graph/area sets, with a 1-Hz E/I guard."""
    broad_metric = timing.prior.TIMING_METRICS.index(timing.clock.FAST)
    recorded = np.asarray([g[RECORDING]['phase_metrics'][2] for g in graphs])[:, :, broad_metric]
    candidate = np.asarray([g[LOCAL]['phase_metrics'][2] for g in graphs])[:, :, broad_metric]
    candidate_rate = np.asarray([g[LOCAL]['phase_rates_by_type'][2] for g in graphs])
    results = {}
    for name in (BASE, VISUAL):
        comparator = np.asarray([g[name]['phase_metrics'][2] for g in graphs])[:, :, broad_metric]
        change = abs(candidate - recorded) - abs(comparator - recorded)
        rate_delta = candidate_rate - np.asarray([g[name]['phase_rates_by_type'][2] for g in graphs])
        match = (abs(rate_delta).max(axis=(1, 2)) <= 1. + 1e-10)
        results[name] = dict(mae_change=float(change.mean()), mae_change_by_region=change.mean(axis=0).tolist(),
                             graphs_with_lower_late_mae=int((change.mean(1) < -1e-12).sum()),
                             rate_matched_graph_count=int(match.sum()),
                             rate_matched_mae_change=float(change[match].mean()) if match.any() else None)
    return results


def gate_exposure(graphs):
    results = {}
    for name in (VISUAL, LOCAL):
        totals = np.asarray([g['synthetic_gate_exposure'][name] for g in graphs]).sum(axis=0)
        denominator, numerator = totals[..., 0], totals[..., 1]
        assert np.all(numerator <= denominator + 1e-12)
        fractions = np.divide(numerator, denominator, out=np.full_like(denominator, np.nan),
                              where=denominator > 0.)
        results[name] = dict(eligible=denominator.tolist(), earlier_selected=numerator.tolist(),
                             selected_fraction=np.where(np.isfinite(fractions), fractions, None).tolist())
    return results


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplot_mosaic([['CIP', 'V3A'], ['errors', 'errors']], figsize=(11, 7.1),
                                    layout='constrained')
    bins = np.asarray(summary['time_bin_edges_ms'])
    all_arms = summary['all_graphs']['arms']
    for region, area in enumerate(timing.clock.AREAS):
        ax = axes[area]
        ax.axvspan(50, 100, color='#e4eceb', lw=0)
        for name in NAMES:
            values = np.asarray(all_arms[name]['contextual_gap_density'])[:, region, timing.LOW]
            ax.stairs(values, bins, lw=2.2, color=COLORS[name], ls=STYLES[name])
        ax.set(title=f'{area} successive short intervals', xticks=bins, ylim=(0, None),
               xlabel='Time from visual onset (ms)', ylabel='Intervals per unit/s')
    ax = axes['errors']
    categories = ('50–100 ms target', '250–500 ms all 2–4 ms')
    width = .22
    for index, name in enumerate(ARMS):
        row = all_arms[name]
        values = (row['primary_mae'], row['phase_mae'][2][1])
        bars = ax.bar(np.arange(len(categories)) + (index - 1) * width, values,
                      color=COLORS[name], width=width * .88)
        ax.bar_label(bars, labels=[f'{value:.3f}' for value in values], padding=3, fontsize=9)
    ax.set(title='Absolute density error against recording', xticks=np.arange(len(categories)),
           xticklabels=categories, ylabel='Intervals per unit/s')
    ax.margins(y=.15)
    for axis in axes.values():
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.18)
    fig.legend(handles=[Line2D([], [], label=LABELS[name], color=COLORS[name], ls=STYLES[name], lw=2.2)
                        for name in NAMES], loc='outside lower center', frameon=False, ncol=4)
    fig.suptitle('Local-input gating of the aftercurrent\n'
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
    delivered = archive.read(visual.SOURCE / 'delivery_manifest.json', None, sources)
    assert delivered['validation'] == 'PASS'
    score_path = visual.DIAGNOSTICS / 'summary.json'
    path_key = str(score_path.relative_to(timing.clock.ROOT))
    previous = archive.read(score_path, delivered['artifact_sha256'][path_key], sources)
    parent_graphs = {(g['pair'], g['fold'], g['graph']): g for g in previous['graphs']}
    ancestry = {Path(p).resolve(): sha for p, sha in manifest['input_sha256'].items()}
    ancestry.update({(run / p).resolve(): sha for p, sha in manifest['raw_output_sha256'].items()})
    graphs, fresh = [], {}
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        case = archive.read(run / name, checksum, sources)
        active = case['variants'][-1]
        fresh[str(Path(active['raw_path']).resolve().relative_to(run))] = active['raw_sha256']
        graphs.extend(score_case(case, sources, ancestry, parent_graphs))
        print(f'Scored {case["pair"]} fold {case["fold"] + 1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    assert len(graphs) == 32 and {(g['pair'], g['fold'], g['graph']) for g in graphs} == set(parent_graphs)
    paired = timing.summarize(graphs, ARMS)
    for name in (RECORDING, BASE, VISUAL):
        np.testing.assert_equal(paired['arms'][name], previous['all_graphs']['arms'][name])
    groups = {pair: [g for g in graphs if g['pair'] == pair]
              for pair in sorted({g['pair'] for g in graphs})}
    summary = dict(
        status='complete', arms=NAMES, labels=LABELS, areas=timing.clock.AREAS,
        phases_s=timing.clock.WINDOWS_S, time_bin_edges_ms=previous['time_bin_edges_ms'],
        gap_bin_edges_ms=previous['gap_bin_edges_ms'], lag_ms=previous['lag_ms'], primary=previous['primary'],
        phase_metrics=previous['phase_metrics'], all_graphs=paired, late_2_4ms_contrasts=late_comparison(graphs),
        by_pair={pair: timing.summarize(rows, ARMS) for pair, rows in groups.items()},
        late_2_4ms_by_pair={pair: late_comparison(rows) for pair, rows in groups.items()},
        gate_exposure_windows_s=EXPOSURE_WINDOWS_S, gate_exposure=gate_exposure(graphs),
        gate_exposure_by_pair={pair: gate_exposure(rows) for pair, rows in groups.items()},
        gate_exposure_definition='Condition-balanced launches on observed units, by launch spike timestamp. '
                                 'Denominator sums eligible launches after private-drive and resource recruitment.',
        scope='The candidate was scored on native simulation spike times. Exact archived controls and original '
              'single-pulse records supply the reference. Graph range and rate-matched subsets are descriptive. '
              'A rate match requires all four region/E/I synthetic means within 1 Hz. First-spike CDF MAE is a '
              'probability difference. Evaluated folds have already been explored.',
        graphs=graphs,
    )
    output.mkdir(parents=True, exist_ok=True)
    figure, table = output / 'aftercurrentlocalgate_timing.png', output / 'summary.json'
    render(summary, figure)
    save_json(table, summary)
    scripts = [__file__, visual.__file__, timing.__file__, timing.previous.__file__, timing.prior.__file__,
               timing.clock.__file__, timing.localization.__file__, archive.__file__, timing.population.__file__]
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', fits=16, paired_graphs=32, simulated_profiles=96,
                                           new_profiles=32, inherited_profiles=64),
        input_sha256=sources, source_sha256={str(Path(p).resolve()): digest(p) for p in scripts},
        artifact_sha256={p.name: digest(p) for p in (figure, table)},
    ))


if __name__ == '__main__':
    main()
