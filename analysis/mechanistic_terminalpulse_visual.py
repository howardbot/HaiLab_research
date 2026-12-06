"""Score fixed-time final visual pulses against each matched omission history."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_clockrefine_experiment import ROOT, digest, save_json
from mechanistic_terminalpulse_experiment import ARMS, FINAL_S, GAPS_S, OUT, WINDOWS_S, schedules


DIAG = ROOT / 'results/mechanistic_terminalpulse_diagnostics'
METRICS = ('spikes', 'gaps_2_to_4_ms', 'gaps_2_to_2_2_ms', 'gaps_2_to_2_2_ms_preceded_by_lt_12_ms')
LABELS = ('Intact', 'Static attenuation', 'Short-term depression')
COLORS = ('#3d6174', '#bc6838', '#157878')
BIN_S = .01
SEQUENCE_WINDOW_S = (-FINAL_S, WINDOWS_S[0][1])
SCORING_WINDOWS_S = (*WINDOWS_S, SEQUENCE_WINDOW_S)


def verify(path, expected, fingerprints):
    path = Path(path).resolve()
    if str(path) not in fingerprints:
        fingerprints[str(path)] = digest(path)
    if fingerprints[str(path)] != expected:
        raise ValueError(f'Fingerprint mismatch: {path}')
    return path


def count(raw, area, start_s, dt_s):
    """Keep count denominators in units × trials and use integer window boundaries."""
    nobs = len(area)
    ntrial = int(raw['n_trials'])
    endpoints = np.rint((FINAL_S + np.asarray(SCORING_WINDOWS_S) - start_s) / dt_s).astype(int)
    steps, trials, units = [raw['spike_' + field] for field in ('step', 'trial', 'unit')]
    observed = units < nobs
    steps, trials, units = steps[observed], trials[observed], units[observed]
    train = trials.astype(np.int64) * nobs + units
    order = np.lexsort((steps, train))
    steps, units, train = steps[order], units[order], train[order]
    gap, same = np.diff(steps), np.diff(train) == 0
    prior = np.r_[-1, np.where(same[:-1], gap[:-1], -1)][:len(gap)]
    edge_2, edge_22, edge_4, edge_12 = np.rint(np.array([.002, .0022, .004, .012]) / dt_s).astype(int)
    broad = same & (gap >= edge_2) & (gap < edge_4)
    narrow = broad & (gap < edge_22)
    preceding = narrow & (prior >= 0) & (prior < edge_12)
    bins = round(WINDOWS_S[0][1] / BIN_S)
    stride = round(BIN_S / dt_s)
    window_start, window_stop = endpoints[0]
    inside = (steps >= window_start) & (steps < window_stop)
    binned = (steps[inside] - window_start) // stride
    sample = np.zeros((len(endpoints), 2, len(METRICS)))
    psth = np.zeros((2, bins))
    first_cdf = np.zeros((2, bins))
    for region in range(2):
        regional = area[units] == region
        denom = int(np.count_nonzero(area == region)) * ntrial
        psth[region] = np.bincount(binned[regional[inside]], minlength=bins) / (denom * BIN_S)
        _, indices = np.unique(train[inside & regional], return_index=True)
        earlier = (steps[inside & regional][indices] - window_start) // stride
        first_cdf[region] = np.cumsum(np.bincount(earlier, minlength=bins)) / denom
        for j, (lo, hi) in enumerate(endpoints):
            events = regional & (steps >= lo) & (steps < hi)
            eligible = regional[:-1] & (steps[:-1] >= lo) & (steps[1:] < hi)
            sample[j, region] = [events.sum(), *((eligible & mask).sum() for mask in (broad, narrow, preceding))]
        sample[:, region] /= denom
    np.testing.assert_allclose(psth.sum(axis=-1) * BIN_S, sample[0, :, 0], rtol=0, atol=1e-14)
    return dict(counts_per_trial_unit=sample, psth_hz=psth, first_spike_cdf=first_cdf)


def pair_contrasts(values):
    names = ('blank', *(f'{interval}_{amount}_prior' for interval in GAPS_S for amount in ('one', 'two')))
    effects = {}
    for name in names:
        exposed = 'final' if name == 'blank' else name + '_final'
        effects[name] = {key: values[exposed][key] - values[name][key] for key in values[name]}
    return effects


def score_case(path, checksum, manifest, fingerprints):
    meta = json.loads(verify(path, checksum, fingerprints).read_text())
    parent_path = verify(meta['parent_resource_path'], meta['parent_resource_sha256'], fingerprints)
    with np.load(parent_path, allow_pickle=False) as source:
        area = source[f"outer_graph{meta['graph']}_network_observed_area"]
        expected_gain = source[f"outer_graph{meta['graph']}_condition_gains"][meta['trial_rows']]
    values = {}
    for run in meta['runs']:
        name = run['name']
        assert run['commands_s'] == manifest['schedules_s'][name]
        path = Path(run['raw_path'])
        assert run['raw_sha256'] == manifest['raw_output_sha256'][str(path.relative_to(OUT))]
        with np.load(verify(path, run['raw_sha256'], fingerprints), allow_pickle=False) as raw:
            np.testing.assert_array_equal(raw['condition_gains'], expected_gain)
            assert int(raw['n_trials']) == meta['n_trials'] == manifest['paired_trials']
            values[name] = count(raw, area, meta['start_s'], meta['dt_s'])
    return {key: meta[key] for key in ('pair', 'fold', 'graph', 'arm', 'n_trials')}, values, pair_contrasts(values)


def summarize(rows):
    output = {}
    for branch in ARMS:
        cases = [row for row in rows if row[0]['arm'] == branch]
        assert {(row[0]['pair'], row[0]['graph']) for row in cases} == {(row[0]['pair'], row[0]['graph']) for row in rows}
        values, effects = cases[0][1:]
        raw = {name: {metric: np.mean([row[1][name][metric] for row in cases], axis=0).tolist()
                      for metric in fields} for name, fields in values.items()}
        increments = {name: {metric: np.mean([row[2][name][metric] for row in cases], axis=0).tolist()
                             for metric in fields} for name, fields in effects.items()}
        effect_change = {name: {metric: (np.asarray(v) - increments['blank'][metric]).tolist()
                                for metric, v in fields.items()} for name, fields in increments.items() if name != 'blank'}
        sequence = {name: (np.asarray(fields['counts_per_trial_unit'][-1])
                           - raw['blank']['counts_per_trial_unit'][-1]).tolist() for name, fields in raw.items()}
        output[branch] = dict(raw_schedule=raw, added_final_pulse=increments, change_vs_isolated=effect_change,
                              whole_sequence_above_blank=sequence)
    return output


def render(summary, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    arms = summary['aggregate']
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.5), layout='constrained')
    for area, name in enumerate(('CIP', 'V3A')):
        axes[0, area].set_title(f'{name} · all spikes', weight='semibold')
        axes[1, area].set_title(f'{name} · 2.0–2.2 ms intervals after a <12 ms gap', weight='semibold')
        for row, metric, scale in ((0, 0, 1), (1, 3, 1000)):
            panel = axes[row, area]
            for branch, color, label in zip(ARMS, COLORS, LABELS, strict=True):
                effects = arms[branch]['added_final_pulse']
                for temporal, line, marker in (('short', '-', 'o'), ('long', '--', 's')):
                    names = ('blank', f'{temporal}_one_prior', f'{temporal}_two_prior')
                    y = [effects[case]['counts_per_trial_unit'][0][area][metric] * scale for case in names]
                    panel.plot((1, 2, 3), y, line, color=color, marker=marker, lw=1.6, ms=4,
                               label=f'{label}, {round(GAPS_S[temporal] * 1000)} ms')
            panel.axhline(0, color='#84919a', linewidth=.75)
            panel.spines[['top', 'right']].set_visible(False)
            panel.set_xticks((1, 2, 3))
            panel.grid(axis='y', alpha=.18)
            if row == 1:
                panel.set_xlabel('Total visual pulses in the trial')
    axes[0, 0].set_ylabel('Added spikes per unit per trial')
    axes[1, 0].set_ylabel('Added events per 1,000 unit-trials')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, fontsize=8, frameon=False)
    fig.suptitle('Response to a final visual pulse relative to a matched omission', fontsize=15, weight='semibold')
    fig.savefig(target, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DIAG)
    args = parser.parse_args()
    run_path = OUT / 'manifest.json'
    manifest = json.loads(run_path.read_text())
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == ARMS
    assert manifest['schedules_s'] == {name: list(values) for name, values in schedules().items()}
    fingerprints = {str(run_path): digest(run_path)}
    rows = [score_case(OUT / name, expected, manifest, fingerprints) for name, expected in sorted(manifest['case_files_sha256'].items())]
    pairs = sorted({row[0]['pair'] for row in rows})
    assert len(rows) == 24 and len(pairs) == 4 and len({(row[0]['pair'], row[0]['graph'], row[0]['arm']) for row in rows}) == 24
    result = dict(status='complete', paired_graphs=8, network_runs=manifest['network_runs'], areas=('CIP', 'V3A'),
                  metrics=METRICS, windows_relative_final_s=SCORING_WINDOWS_S, bin_s=BIN_S, aggregate=summarize(rows),
                  by_pair={pair: summarize([row for row in rows if row[0]['pair'] == pair]) for pair in pairs},
                  graphs=[dict(meta, values={name: {key: value.tolist() for key, value in fields.items()}
                                             for name, fields in values.items()}) for meta, values, _ in rows],
                  interpretation='Omission-subtracted descriptors count the added last-pulse effect on each statistic. '
                                 'They allow competition, saturation, and compensation by existing cortical states. '
                                 'No recording here used these multipulse conditions.')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    image, data = output / 'terminalpulse_timing.png', output / 'summary.json'
    render(result, image)
    save_json(data, result)
    save_json(output / 'manifest.json', dict(status='complete', input_sha256=fingerprints,
              source_sha256={str(Path(__file__).resolve()): digest(__file__)},
              artifact_sha256={path.name: digest(path) for path in (image, data)}, paired_graphs=8, network_runs=240))


if __name__ == '__main__':
    main()
