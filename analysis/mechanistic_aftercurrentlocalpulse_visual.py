"""Compare local aftercurrent gating across matched synthetic pulse omissions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import mechanistic_aftercurrentlocalgate_experiment as local
import mechanistic_aftercurrentstatepulse_experiment as previous
import mechanistic_aftercurrentstatepulse_visual as state_score
import mechanistic_terminalpulse_visual as pulse
from mechanistic_clockrefine_experiment import ROOT, digest, save_json
from mechanistic_relayablation_experiment import verified


OUT = previous.OUT.with_name('mechanistic_aftercurrentlocalpulse')
DIAG = state_score.DIAG.with_name('mechanistic_aftercurrentlocalpulse_diagnostics')
ARMS = local.ARMS
LABELS = dict(zip(ARMS, ('Intact', 'Visual-state gate', 'Local-input gate'), strict=True))
COLORS = dict(zip(ARMS, ('#647480', '#157878', '#ae486b'), strict=True))
OMISSIONS = state_score.OMISSIONS
MATCHES = {name: 'final' if name == 'blank' else name + '_final' for name in OMISSIONS}


def read(path, checksum, fingerprints):
    return json.loads(verified(path, checksum, fingerprints).read_text())


def launch_data(raw, arm):
    step, trial, unit = [raw['marginalburst_' + key] for key in ('step', 'trial', 'unit')]
    fast = raw['aftercurrent_state_uses_earlier']
    if arm == local.LOCAL:
        drive = raw['aftercurrent_local_trigger_drive_pa']
        assert float(raw['aftercurrent_local_threshold_pa']) == local.state.THRESHOLD_PA
        np.testing.assert_array_equal(fast, drive >= local.state.THRESHOLD_PA)
        return step, trial, unit, fast, drive
    return step, trial, unit, fast


def gate_counts(launch, area, arrivals, deadline):
    step, _, unit, fast = launch[:4]
    result = []
    for region, arrival in enumerate(arrivals):
        window = (area[unit] == region) & (step > arrival) & (step < deadline)
        result.append([int(window.sum()), int((window & fast).sum())])
    return np.asarray(result)


def score_case(case, stored, manifest, fingerprints, raw_hashes):
    arm = case['arm']
    for field in ('pair', 'fold', 'graph', 'n_trials', 'trial_rows', 'parent_resource_path',
                  'parent_resource_sha256', 'graph_seed', 'original_simulation_seed', 'arrivals_s',
                  'parameters_json', 'start_s', 'dt_s'):
        assert case[field] == stored[field], field
    source = verified(case['parent_resource_path'], case['parent_resource_sha256'], fingerprints)
    prefix = f"outer_graph{case['graph']}_"
    with np.load(source, allow_pickle=False) as network:
        area = network[prefix + 'network_observed_area']
        gains = network[prefix + 'condition_gains'][case['trial_rows']]
        np.testing.assert_array_equal(network[prefix + 'network_readout_indices'], np.arange(len(area)))
    scenarios = {r['name']: r for r in case['runs']}
    ancestors = {r['name']: r for r in stored['runs']}
    assert len(case['runs']) == 10 and set(scenarios) == set(ancestors) == set(manifest['schedules_s'])
    dt, origin = case['dt_s'], case['start_s']
    end = round((pulse.FINAL_S + pulse.WINDOWS_S[0][1] - origin) / dt)
    values, launches, paths, spikes = {}, {}, set(), {}
    for name, run in scenarios.items():
        old = ancestors[name]
        for field in ('commands_s', 'pulses_by_area', 'expected_anchor_steps'):
            assert run[field] == old[field], field
        assert run['commands_s'] == manifest['schedules_s'][name]
        if arm != local.LOCAL:
            assert run['reused'] and (run['raw_path'], run['raw_sha256']) == (old['raw_path'], old['raw_sha256'])
        else:
            assert not run['reused']
        path = Path(run['raw_path']).resolve()
        assert path not in paths and raw_hashes[path] == run['raw_sha256']
        paths.add(path)
        with np.load(verified(path, run['raw_sha256'], fingerprints), allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw['condition_gains'], gains)
            assert int(raw['simulation_seed']) == case['original_simulation_seed']
            assert int(raw['n_trials']) == case['n_trials'] == manifest['paired_trials']
            values[name] = pulse.count(raw, area, origin, dt)
            values[name]['focus_counts_per_trial_unit'] = state_score.anchored_counts(raw, area, origin, dt)
            if arm != local.BASE:
                launches[name] = launch_data(raw, arm)
            if arm == local.LOCAL:
                spikes[name] = tuple(raw['spike_' + field] for field in ('step', 'trial', 'unit', 'pre_reset_mv'))
    exposure = {}
    pre_arrival_checks = 0
    for omission, exposed in MATCHES.items():
        arrival = [steps[-1] for steps in scenarios[exposed]['expected_anchor_steps']]
        if arm != local.BASE:
            exposure[omission] = {
                'with_final': gate_counts(launches[exposed], area, arrival, end),
                'omitted_final': gate_counts(launches[omission], area, arrival, end),
            }
        if arm == local.LOCAL:
            # A START-step arrival can first change spikes labelled on the following END tick.
            for a, b in ((spikes[exposed], spikes[omission]), (launches[exposed], launches[omission])):
                select_a, select_b = a[0] <= min(arrival), b[0] <= min(arrival)
                for array_a, array_b in zip(a, b, strict=True):
                    np.testing.assert_array_equal(array_a[select_a], array_b[select_b])
                pre_arrival_checks += 1
    return dict(case={key: case[key] for key in ('pair', 'fold', 'graph', 'arm', 'n_trials')},
                values=values, effects=pulse.pair_contrasts(values), exposure=exposure,
                pre_arrival_checks=pre_arrival_checks), paths


def describe(rows):
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row['case']['arm']].append(row)
    result = {}
    for arm in ARMS:
        graphs = by_arm[arm]
        increments = {
            name: {metric: state_score.capture_spread([g['effects'][name][metric] for g in graphs])
                   for metric in ('counts_per_trial_unit', 'focus_counts_per_trial_unit')}
            for name in OMISSIONS
        }
        if arm == local.BASE:
            exposure = {}
        else:
            exposure = {name: {phase: np.sum([g['exposure'][name][phase] for g in graphs], axis=0).tolist()
                               for phase in ('with_final', 'omitted_final')} for name in OMISSIONS}
        result[arm] = dict(added_final_pulse=increments, gate_counts=exposure)
    return result


def render(result, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axs = plt.subplots(2, 2, figsize=(10, 6.6), layout='constrained', sharex=True)
    for region, area in enumerate(('CIP', 'V3A')):
        axs[0, region].set_title(area, weight='semibold')
        for arm in ARMS:
            for interval, style, marker in (('short', '-', 'o'), ('long', '--', 's')):
                names = ('blank', f'{interval}_one_prior', f'{interval}_two_prior')
                if arm != local.BASE:
                    counts = [result[arm]['gate_counts'][name]['with_final'][region] for name in names]
                    axs[0, region].plot((1, 2, 3), [100 * fast / total for total, fast in counts], style,
                                        marker=marker, color=COLORS[arm])
                focal = [result[arm]['added_final_pulse'][name]['focus_counts_per_trial_unit']['mean'][region][3]
                         for name in names]
                axs[1, region].plot((1, 2, 3), 1000 * np.asarray(focal), style, marker=marker, color=COLORS[arm])
        for panel in axs[:, region]:
            panel.axhline(0, color='#84919a', linewidth=.75)
            panel.grid(axis='y', alpha=.18)
            panel.spines[['top', 'right']].set_visible(False)
        axs[1, region].set_xticks((1, 2, 3))
        axs[1, region].set_xlabel('Visual pulses in the trial')
    axs[0, 0].set_ylabel('Fast aftercurrent launches (%)')
    axs[1, 0].set_ylabel('Added 2.0–2.2 ms gaps\nper 1,000 unit-trials')
    handles = [Line2D([], [], color=COLORS[arm], lw=2, label=LABELS[arm]) for arm in ARMS]
    handles += [Line2D([], [], color='#45505a', ls=style, marker=mark, label=f'{1000 * pulse.GAPS_S[gap]:.0f} ms spacing')
                for gap, style, mark in (('short', '-', 'o'), ('long', '--', 's'))]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('Simulated timing after repeated visual pulses\n'
                 'Added gaps are preceded by a gap under 12 ms and start at 50–100 ms', fontsize=13)
    fig.savefig(target, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=OUT)
    parser.add_argument('--output-dir', type=Path, default=DIAG)
    args = parser.parse_args()
    source, output = args.run.resolve(), args.output_dir.resolve()
    fingerprints = {}
    run = read(source / 'manifest.json', None, fingerprints)
    assert run['status'] == 'complete' and tuple(run['variant_names']) == ARMS
    assert run['local_threshold_pa'] == local.state.THRESHOLD_PA
    assert run['schedules_s'] == {name: list(times) for name, times in previous.pulse.schedules().items()}
    assert (run['network_runs'], run['reused_network_runs'], run['paired_graphs'], run['paired_trials']) == (80, 160, 8, 96)
    prior = previous.validated_experiment(previous.OUT, fingerprints)
    delivered = read(previous.OUT / 'delivery_manifest.json', None, fingerprints)
    previous_scores = state_score.DIAG / 'summary.json'
    previous_scores = read(previous_scores, delivered['artifact_sha256'][str(previous_scores.relative_to(ROOT))], fingerprints)
    reference_scores = {(row['case']['pair'], row['case']['graph'], row['case']['arm']): row
                        for row in previous_scores['graphs']}
    old_cases = {}
    for name, checksum in prior['case_files_sha256'].items():
        case = read(previous.OUT / name, checksum, fingerprints)
        old_cases[case['pair'], case['graph'], case['arm']] = case
    inventory = {Path(path).resolve(): sha for path, sha in run['inherited_raw_sha256'].items()}
    inventory.update({(source / path).resolve(): sha for path, sha in run['raw_output_sha256'].items()})
    rows, identities, seen = [], set(), set()
    for name, checksum in sorted(run['case_files_sha256'].items()):
        case = read(source / name, checksum, fingerprints)
        key = case['pair'], case['graph'], case['arm']
        old = old_cases[*key[:2], local.VISUAL if key[2] == local.LOCAL else key[2]]
        row, paths = score_case(case, old, run, fingerprints, inventory)
        if key[2] != local.LOCAL:
            assert state_score.serializable(row) == reference_scores[key], key
        assert key not in identities and not (seen & paths)
        rows.append(row)
        identities.add(key)
        seen.update(paths)
    assert len(rows) == 24 and len(seen) == 240 and seen == set(inventory)
    assert len({key[:2] for key in identities}) == 8 and len({key[0] for key in identities}) == 4
    prefix_checks = sum(row['pre_arrival_checks'] for row in rows)
    assert prefix_checks == 80
    result = describe(rows)
    output.mkdir(parents=True, exist_ok=True)
    plot_path = output / 'aftercurrentlocalpulse_timing.png'
    render(result, plot_path)
    json_path = output / 'summary.json'
    save_json(json_path, dict(status='complete', arms=ARMS, areas=('CIP', 'V3A'), paired_graphs=8,
              paired_trials=96, fresh_runs=80, inherited_runs=160, aggregate=result,
              schedules_s=run['schedules_s'], windows_relative_final_s=pulse.SCORING_WINDOWS_S,
              focus_anchor_window_relative_final_command_s=state_score.FOCUS_WINDOW_S, gap_metrics=pulse.METRICS,
              graph_profiles=[dict(state_score.serializable(row),
                                   gate_counts={name: {phase: x.tolist() for phase, x in fields.items()}
                                                for name, fields in row['exposure'].items()}) for row in rows],
              pre_arrival_checks=prefix_checks, gate_count_columns=('eligible_launches', 'fast_launches'),
              scope='Synthetic only. The last pulse was contrasted against the same history plus final omission. '
                    'Fast launches are counted from area-specific final arrival through 120 ms after the final command. '
                    'Focal gap starts are 50–100 ms after command, with 2.0–2.2 ms gap and antecedent below 12 ms.'))
    scripts = [__file__, state_score.__file__, pulse.__file__]
    save_json(output / 'manifest.json', dict(status='complete', validation='PASS', input_sha256=fingerprints,
              source_sha256={str(Path(path).resolve()): digest(Path(path)) for path in scripts},
              artifact_sha256={path.name: digest(path) for path in (json_path, plot_path)}))
    print(f'Scored {len(seen)} paired synthetic pulse runs.', flush=True)


if __name__ == '__main__':
    main()
