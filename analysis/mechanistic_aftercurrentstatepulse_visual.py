"""Compare predicted responses to added visual pulses with aftercurrent gating."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_aftercurrentstategate_visual as gate
import mechanistic_terminalpulse_visual as pulse
from mechanistic_clockrefine_experiment import digest, save_json


OUT = pulse.OUT.with_name('mechanistic_aftercurrentstatepulse')
DIAG = pulse.DIAG.with_name('mechanistic_aftercurrentstatepulse_diagnostics')
ARMS = (gate.BASE, gate.EARLIER, gate.GATED)
LABELS = {gate.BASE: 'Intact', gate.EARLIER: 'Always-earlier current', gate.GATED: 'State-gated earlier current'}
COLORS = {name: gate.COLORS[name] for name in ARMS}
FOCUS_WINDOW_S = (.05, .10)
OMISSIONS = ('blank', *(f'{interval}_{amount}_prior' for interval in pulse.GAPS_S for amount in ('one', 'two')))


def anchored_counts(raw, area, start_s, dt_s):
    """Count 50–100 ms anchor events with target endpoints inside the full scoring window."""
    windows = np.asarray([FOCUS_WINDOW_S, pulse.WINDOWS_S[0]])
    ticks = np.rint((pulse.FINAL_S + windows - start_s) / dt_s).astype(int)
    n_units = len(area)
    step, trial, unit = (raw['spike_' + field] for field in ('step', 'trial', 'unit'))
    keep = unit < n_units
    step, trial, unit = step[keep], trial[keep], unit[keep]
    train = trial.astype(np.int64) * n_units + unit
    order = np.lexsort((step, train))
    step, unit, train = (values[order] for values in (step, unit, train))
    gap, same = np.diff(step), np.diff(train) == 0
    antecedent = np.r_[-1, np.where(same[:-1], gap[:-1], -1)][:len(gap)]
    edge_2, edge_22, edge_4, edge_12 = np.rint(np.array([.002, .0022, .004, .012]) / dt_s).astype(int)
    in_focus = (step >= ticks[0, 0]) & (step < ticks[0, 1])
    qualified = same & in_focus[:-1] & (step[1:] < ticks[1, 1])
    broad = qualified & (gap >= edge_2) & (gap < edge_4)
    narrow = broad & (gap < edge_22)
    contextual = narrow & (antecedent >= 0) & (antecedent < edge_12)
    result = np.zeros((2, len(pulse.METRICS)))
    for region in range(2):
        regional = area[unit] == region
        norm = int(np.count_nonzero(area == region)) * int(raw['n_trials'])
        result[region] = [np.count_nonzero(regional & in_focus),
                          *(np.count_nonzero(regional[:-1] & metric) for metric in (broad, narrow, contextual))]
        result[region] /= norm
    return result


def summarize(rows):
    arms = {}
    for branch in ARMS:
        cases = [row for row in rows if row['case']['arm'] == branch]
        assert {(row['case']['pair'], row['case']['graph']) for row in cases} == {
            (row['case']['pair'], row['case']['graph']) for row in rows
        }
        raw = {name: {metric: np.mean([row['values'][name][metric] for row in cases], axis=0).tolist()
                      for metric in fields} for name, fields in cases[0]['values'].items()}
        added = {name: {metric: capture_spread([row['effects'][name][metric] for row in cases])
                        for metric in fields} for name, fields in cases[0]['effects'].items()}
        history = {}
        for name in OMISSIONS[1:]:
            history[name] = {
                metric: capture_spread([row['effects'][name][metric] - row['effects']['blank'][metric]
                                        for row in cases])
                for metric in ('counts_per_trial_unit', 'focus_counts_per_trial_unit')
            }
        whole = {name: (np.asarray(values['counts_per_trial_unit'][-1]) - raw['blank']['counts_per_trial_unit'][-1])
                 .tolist() for name, values in raw.items()}
        arms[branch] = dict(graph_count=len(cases), raw_schedule=raw, added_final_pulse=added,
                            added_pulse_change_vs_isolated=history, whole_sequence_above_blank=whole)
    return arms


def capture_spread(values):
    array = np.asarray(values)
    return dict(mean=array.mean(axis=0).tolist(), minimum=array.min(axis=0).tolist(), maximum=array.max(axis=0).tolist(),
                positive_graphs=np.count_nonzero(array > 1e-12, axis=0).tolist(),
                negative_graphs=np.count_nonzero(array < -1e-12, axis=0).tolist())


def mechanism_contrasts(rows):
    results = {}
    by_identity = {(r['case']['pair'], r['case']['graph'], r['case']['arm']): r for r in rows}
    identities = sorted({key[:2] for key in by_identity})
    for control in (gate.BASE, gate.EARLIER):
        pairs = [(by_identity[*key, gate.GATED], by_identity[*key, control]) for key in identities]
        changes = {}
        for name in OMISSIONS:
            changes[name] = {
                metric: capture_spread([candidate['effects'][name][metric] - comparator['effects'][name][metric]
                                        for candidate, comparator in pairs])
                for metric in ('counts_per_trial_unit', 'focus_counts_per_trial_unit')
            }
        results[control] = changes
    return results


def render(summary, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    result = summary['aggregate']
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.25), layout='constrained')
    for region, area in enumerate(('CIP', 'V3A')):
        axes[0, region].set_title(f'{area} all spikes, 0–120 ms')
        axes[1, region].set_title(f'{area} successive short intervals, 50–100 ms')
        for branch in ARMS:
            for interval, line, marker in (('short', '-', 'o'), ('long', '--', 's')):
                names = ('blank', f'{interval}_one_prior', f'{interval}_two_prior')
                fields = result[branch]['added_final_pulse']
                spikes = [fields[case]['counts_per_trial_unit']['mean'][0][region][0] for case in names]
                context = [fields[case]['focus_counts_per_trial_unit']['mean'][region][3] * 1000 for case in names]
                for row, values in enumerate((spikes, context)):
                    axes[row, region].plot((1, 2, 3), values, line, color=COLORS[branch],
                                           marker=marker, lw=1.9, ms=4.5)
        for panel in axes[:, region]:
            panel.axhline(0, color='#84919a', linewidth=.75)
            panel.spines[['top', 'right']].set_visible(False)
            panel.set_xticks((1, 2, 3))
            panel.grid(axis='y', alpha=.18)
            panel.set_axisbelow(True)
        axes[1, region].set_xlabel('Total visual pulses in exposed trial')
    axes[0, 0].set_ylabel('Added spikes per unit-trial')
    axes[1, 0].set_ylabel('Added events per 1,000 unit-trials')
    legend = [Line2D([], [], color=COLORS[name], lw=2, label=LABELS[name]) for name in ARMS]
    legend += [Line2D([], [], color='#4c5359', lw=1.8, ls=line, marker=marker,
                      label=f'{round(pulse.GAPS_S[interval] * 1000)} ms spacing')
               for interval, line, marker in (('short', '-', 'o'), ('long', '--', 's'))]
    fig.legend(handles=legend, loc='outside lower center', ncol=3, fontsize=9, frameon=False)
    fig.suptitle('Predicted effect of a final visual pulse\n'
                 'Compared with the same preceding pulses and a final omission', fontsize=14, weight='semibold')
    fig.savefig(target, dpi=170)
    plt.close(fig)


def score_case(meta, archived_meta, manifest, old_profile, source_hashes, raw_hashes):
    for field in ('pair', 'fold', 'graph', 'n_trials', 'trial_rows', 'parent_resource_path',
                  'parent_resource_sha256', 'graph_seed', 'original_simulation_seed', 'arrivals_s',
                  'parameters_json', 'start_s', 'dt_s'):
        assert meta[field] == archived_meta[field], field
    assert meta['fold'] == 0
    assert meta['arm'] in ARMS
    archived_runs = {run['name']: run for run in archived_meta['runs']}
    assert len(meta['runs']) == 10 and set(archived_runs) == set(manifest['schedules_s'])
    original = pulse.verify(meta['parent_resource_path'], meta['parent_resource_sha256'], source_hashes)
    with np.load(original, allow_pickle=False) as raw:
        prefix = f"outer_graph{meta['graph']}_"
        area = raw[prefix + 'network_observed_area']
        planned_gains = raw[prefix + 'condition_gains'][meta['trial_rows']]
        readout = raw[prefix + 'network_readout_indices']
    np.testing.assert_array_equal(readout, np.arange(len(area)))
    values = {}
    for run in meta['runs']:
        name = run['name']
        assert name not in values
        for field in ('commands_s', 'pulses_by_area', 'expected_anchor_steps'):
            assert run[field] == archived_runs[name][field], field
        assert run['commands_s'] == manifest['schedules_s'][name]
        path = Path(run['raw_path']).resolve()
        assert raw_hashes[path] == run['raw_sha256']
        if meta['arm'] == gate.BASE:
            assert run['reused']
            for field in ('raw_path', 'raw_sha256'):
                assert run[field] == archived_runs[name][field]
        else:
            assert not run['reused']
        path = pulse.verify(path, run['raw_sha256'], source_hashes)
        with np.load(path, allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw['condition_gains'], planned_gains)
            assert int(raw['n_trials']) == meta['n_trials'] == manifest['paired_trials']
            assert int(raw['simulation_seed']) == meta['original_simulation_seed']
            entry = pulse.count(raw, area, meta['start_s'], meta['dt_s'])
            if meta['arm'] == gate.BASE:
                for key, value in entry.items():
                    np.testing.assert_array_equal(value, old_profile['values'][name][key])
            entry['focus_counts_per_trial_unit'] = anchored_counts(raw, area, meta['start_s'], meta['dt_s'])
            assert np.all(entry['focus_counts_per_trial_unit'] <= entry['counts_per_trial_unit'][0] + 1e-14)
            values[name] = entry
    return dict(case={key: meta[key] for key in ('pair', 'fold', 'graph', 'arm', 'n_trials')},
                values=values, effects=pulse.pair_contrasts(values))


def read(path, expected, source_hashes):
    return json.loads(pulse.verify(path, expected, source_hashes).read_text())


def serializable(row):
    values = {key: {name: value.tolist() for name, value in fields.items()}
              for key, fields in row['values'].items()}
    effects = {key: {name: value.tolist() for name, value in fields.items()}
               for key, fields in row['effects'].items()}
    return dict(case=row['case'], values=values, effects=effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=OUT)
    parser.add_argument('--output-dir', type=Path, default=DIAG)
    options = parser.parse_args()
    run, output = options.run.resolve(), options.output_dir.resolve()
    manifest_path = run / 'manifest.json'
    delivery_path = pulse.OUT / 'delivery_manifest.json'
    fingerprints = {str(path): digest(path) for path in (manifest_path, delivery_path)}
    manifest = json.loads(manifest_path.read_text())
    delivery = json.loads(delivery_path.read_text())
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == ARMS
    assert manifest['schedules_s'] == {name: list(values) for name, values in pulse.schedules().items()}
    assert (manifest['network_runs'], manifest['reused_network_runs'], manifest['exposed_profiles']) == (160, 80, 240)
    assert delivery['validation'] == 'PASS'
    prior_manifest_path = pulse.OUT / 'manifest.json'
    prior_score_path = pulse.DIAG / 'summary.json'
    prior_manifest, prior_score = [read(path, delivery['artifact_sha256'][str(path.relative_to(pulse.ROOT))],
                                      fingerprints) for path in (prior_manifest_path, prior_score_path)]
    archived_profiles = {(g['pair'], g['graph']): g for g in prior_score['graphs'] if g['arm'] == gate.BASE}
    assert len(archived_profiles) == 8
    inventory = {Path(path).resolve(): sha for path, sha in manifest['inherited_raw_sha256'].items()}
    inventory.update({(run / path).resolve(): sha for path, sha in manifest['raw_output_sha256'].items()})
    rows, observed = [], set()
    for name, sha in sorted(manifest['case_files_sha256'].items()):
        meta = read(run / name, sha, fingerprints)
        parent_path = Path(meta['parent_pulse_case_path']).resolve()
        assert parent_path.parent == pulse.OUT.resolve()
        assert meta['parent_pulse_case_sha256'] == prior_manifest['case_files_sha256'][parent_path.name]
        original = read(parent_path, meta['parent_pulse_case_sha256'], fingerprints)
        assert original['arm'] == gate.BASE
        rows.append(score_case(meta, original, manifest, archived_profiles[meta['pair'], meta['graph']],
                               fingerprints, inventory))
        paths = {Path(row['raw_path']).resolve() for row in meta['runs']}
        assert len(paths) == 10 and not (observed & paths)
        observed.update(paths)
        print(f'Scored {meta["pair"]} graph {meta["graph"] + 1} {meta["arm"]}', flush=True)
    assert observed == set(inventory) and len(rows) == 24 and len(observed) == 240
    assert len({(r['case']['pair'], r['case']['graph'], r['case']['arm']) for r in rows}) == 24
    pairs = sorted({r['case']['pair'] for r in rows})
    assert len(pairs) == 4 and {r['case']['graph'] for r in rows} == {0, 1}
    summary = dict(
        status='complete', arms=ARMS, labels=LABELS, areas=('CIP', 'V3A'), paired_graphs=8,
        paired_trials=manifest['paired_trials'], new_network_runs=manifest['network_runs'],
        reused_network_runs=manifest['reused_network_runs'], windows_relative_final_s=pulse.SCORING_WINDOWS_S,
        focus_anchor_window_relative_final_command_s=FOCUS_WINDOW_S, gap_metrics=pulse.METRICS,
        schedules_s=manifest['schedules_s'], aggregate=summarize(rows),
        mechanism_added_pulse_contrasts=mechanism_contrasts(rows),
        by_pair={pair: summarize([r for r in rows if r['case']['pair'] == pair]) for pair in pairs},
        graphs=[serializable(row) for row in rows],
        scope='Synthetic predictions from eight paired model graphs. Counts are per observed unit per synthetic '
              'trial. An added pulse is compared with identical history and a final omission. Focus events are '
              '2.0–2.2 ms intervals after a preceding interval under 12 ms. The first target spike anchors '
              'in the 50–100 ms window after the final command, with both target spikes in 0–120 ms. '
              'An antecedent can precede the scoring window. Model graph ranges are descriptive. '
              'No real data were acquired under these multipulse conditions.',
    )
    output.mkdir(parents=True, exist_ok=True)
    figure, table = output / 'aftercurrentstatepulse_timing.png', output / 'summary.json'
    render(summary, figure)
    save_json(table, summary)
    scripts = [__file__, pulse.__file__, gate.__file__]
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', recording_pairs=4, paired_graphs=8, effective_runs=240,
                                           fresh_runs=160, inherited_runs=80),
        input_sha256=fingerprints, source_sha256={str(Path(p).resolve()): digest(p) for p in scripts},
        artifact_sha256={p.name: digest(p) for p in (figure, table)},
    ))


if __name__ == '__main__':
    main()
