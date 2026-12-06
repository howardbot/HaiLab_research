"""Compare visual-state-gated aftercurrent to the two frozen waveform controls."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_aftercurrenttiming_visual as timing
from mechanistic_clockrefine_experiment import digest, save_json


SOURCE = timing.SOURCE.with_name('mechanistic_aftercurrentstategate')
DIAGNOSTICS = timing.DIAGNOSTICS.with_name('mechanistic_aftercurrentstategate_diagnostics')
BASE, EARLIER, RECORDING = timing.BASE, timing.EARLIER, timing.RECORDING
GATED = 'aftercurrent_visual_state_gated'
ARMS = (BASE, EARLIER, GATED)
NAMES = (RECORDING, *ARMS)
LABELS = {RECORDING: 'Recording', BASE: 'Intact', EARLIER: 'Always-earlier current', GATED: 'State-gated earlier current'}
COLORS = {name: timing.COLORS[name] for name in (RECORDING, BASE, EARLIER)} | {GATED: '#007a72'}
STYLES = {RECORDING: '-', BASE: ':', EARLIER: '--', GATED: '-'}


def candidate_profiles(case, fit, raw, weights, controls):
    assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
    for field in ('conditions', 'groups', 'weights'):
        np.testing.assert_array_equal(raw['sim_' + field], fit['sim_' + field])
    parameters = json.loads(str(raw['parameters_json']))
    assert parameters['dt_s'] == .0001 and parameters['refractory_s'] == .0018
    area, readout = fit['area'], fit['readout_indices']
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
        row[GATED] = profile
        rows.append(row)
    return rows


def score_case(case, sources, ancestry, parent_graphs):
    archive = timing.archive
    fit_path = archive.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    ancestor = archive.verified(case['parent_timing_case_path'], case['parent_timing_case_sha256'], sources)
    assert ancestry[fit_path] == case['parent_fit_sha256']
    assert ancestry[ancestor] == case['parent_timing_case_sha256']
    original = archive.read(ancestor, case['parent_timing_case_sha256'], sources)
    for field in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256'):
        assert case[field] == original[field]
    controls = {arm['name']: arm for arm in original['variants']}
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    for arm in case['variants'][:2]:
        for field in ('raw_path', 'raw_sha256', 'treatment_parameters_json'):
            assert arm[field] == controls[arm['name']][field]
        raw_path = archive.verified(arm['raw_path'], arm['raw_sha256'], sources)
        assert ancestry[raw_path] == arm['raw_sha256']
    candidate = case['variants'][-1]
    raw_path = archive.verified(candidate['raw_path'], candidate['raw_sha256'], sources)
    assert ancestry[raw_path] == candidate['raw_sha256']
    with np.load(fit_path, allow_pickle=False) as fit, np.load(raw_path, allow_pickle=False) as raw:
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        for name, fingerprint in json.loads(str(fit['mat_sources_json'])).items():
            archive.verified(timing.clock.ROOT / 'data' / f'{name}.mat', fingerprint, sources)
        weights = timing.clock.balanced_weights(*(fit['sim_' + field]
                                                  for field in ('conditions', 'groups', 'weights')))
        return candidate_profiles(case, fit, raw, weights,
                                  [parent_graphs[case['pair'], case['fold'], index] for index in range(2)])


def late_comparison(graphs):
    """Compare late 2–4 ms MAE on all graphs and on the same four-rate-matched graphs."""
    real = np.asarray([g[RECORDING]['phase_metrics'][2] for g in graphs])[:, :, 1]
    results = {}
    for comparator in (BASE, EARLIER):
        controls = np.asarray([g[comparator]['phase_metrics'][2] for g in graphs])[:, :, 1]
        candidate = np.asarray([g[GATED]['phase_metrics'][2] for g in graphs])[:, :, 1]
        change = abs(candidate - real) - abs(controls - real)
        rate_delta = np.asarray([g[GATED]['phase_rates_by_type'][2] for g in graphs]) - np.asarray(
            [g[comparator]['phase_rates_by_type'][2] for g in graphs])
        match = (abs(rate_delta).max(axis=(1, 2)) <= 1. + 1e-10)
        results[comparator] = dict(
            mae_change=float(change.mean()), mae_change_by_region=change.mean(axis=0).tolist(),
            graphs_with_lower_late_mae=int((change.mean(1) < -1e-12).sum()),
            rate_matched_graph_count=int(match.sum()),
            rate_matched_mae_change=float(change[match].mean()) if match.any() else None,
        )
    return results


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplot_mosaic([['CIP', 'V3A'], ['errors', 'errors']], figsize=(11, 7.2), layout='constrained')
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
    metrics = ('50–100 ms target', '250–500 ms all 2–4 ms')
    width = .22
    for index, name in enumerate(ARMS):
        row = all_arms[name]
        values = (row['primary_mae'], row['phase_mae'][2][1])
        x = np.arange(len(metrics)) + (index - 1) * width
        bars = ax.bar(x, values, color=COLORS[name], width=width * .88)
        ax.bar_label(bars, labels=[f'{value:.3f}' for value in values], padding=3, fontsize=9)
    ax.set(title='Absolute density error against recording', xticks=np.arange(len(metrics)), xticklabels=metrics,
           ylabel='Intervals per unit/s')
    ax.margins(y=.15)
    for axis in axes.values():
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.18)
    fig.legend(handles=[Line2D([], [], label=LABELS[name], color=COLORS[name], ls=STYLES[name], lw=2.2)
                        for name in NAMES], loc='outside lower center', frameon=False, ncol=4)
    fig.suptitle('Visual-state gating of the aftercurrent\n'
                 'Target is a 2.0–2.2 ms interval after a gap under 12 ms', fontsize=13, weight='semibold')
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=SOURCE)
    parser.add_argument('--output-dir', type=Path, default=DIAGNOSTICS)
    options = parser.parse_args()
    run, output = options.run.resolve(), options.output_dir.resolve()
    archive = timing.archive
    sources = {}
    manifest = archive.read(run / 'manifest.json', None, sources)
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == ARMS
    delivered = archive.read(timing.SOURCE / 'delivery_manifest.json', None, sources)
    assert delivered['validation'] == 'PASS'
    prior_score = timing.DIAGNOSTICS / 'summary.json'
    path_key = str(prior_score.relative_to(timing.clock.ROOT))
    parent = archive.read(prior_score, delivered['artifact_sha256'][path_key], sources)
    parent_graphs = {(g['pair'], g['fold'], g['graph']): g for g in parent['graphs']}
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
    for name in (RECORDING, BASE, EARLIER):
        np.testing.assert_equal(paired['arms'][name], parent['all_graphs']['arms'][name])
    pairs = sorted({row['pair'] for row in graphs})
    summary = dict(
        status='complete', arms=NAMES, labels=LABELS, areas=timing.clock.AREAS,
        phases_s=timing.clock.WINDOWS_S, time_bin_edges_ms=parent['time_bin_edges_ms'],
        gap_bin_edges_ms=parent['gap_bin_edges_ms'], lag_ms=parent['lag_ms'], primary=parent['primary'],
        phase_metrics=parent['phase_metrics'], all_graphs=paired, late_2_4ms_contrasts=late_comparison(graphs),
        by_pair={pair: timing.summarize([g for g in graphs if g['pair'] == pair], ARMS) for pair in pairs},
        scope='Raw candidate events scored on the native simulation clock. Frozen controls and recording profiles '
              'come from the verified waveform run. Data are previously explored single-pulse visual trials. '
              'All paired mean absolute errors weight graphs and areas equally. Rate-matched subsets compare the '
              'four synthetic E/I-by-area mean firing rates within 1 Hz. First-spike CDF MAE is a probability.',
        graphs=graphs,
    )
    output.mkdir(parents=True, exist_ok=True)
    figure, table = output / 'aftercurrentstategate_timing.png', output / 'summary.json'
    render(summary, figure)
    save_json(table, summary)
    scripts = [__file__, timing.__file__, timing.previous.__file__, timing.prior.__file__, timing.clock.__file__,
               timing.localization.__file__, archive.__file__, timing.resource.__file__, timing.population.__file__]
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', fits=16, paired_graphs=32, simulated_profiles=96,
                                           new_profiles=32, inherited_profiles=64),
        input_sha256=sources, source_sha256={str(Path(p).resolve()): digest(p) for p in scripts},
        artifact_sha256={p.name: digest(p) for p in (figure, table)},
    ))


if __name__ == '__main__':
    main()
