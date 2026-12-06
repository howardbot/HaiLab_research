"""Render the held-out CIP 4 / V3A 4 interval and population comparison."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_burst_control_experiment import ARMS, PAIR, WINDOWS_MS
from mechanistic_lif_validation import LAGS
from mechanistic_structure_pi_visual import INK, MUTED, prettify, sha
from mechanistic_transfer_timing_audit import ISI_MS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simulation_network/mechanistic_burst_control'
COLORS = ('#253b49', '#65869c', '#168277', '#9064a1')
AREAS = ('CIP', 'V3A')
NAMES = ('Recorded', 'Background model', 'Every-spike feedback', 'Close-pair feedback')
SHORT_NAMES = ('Recorded', 'Background', 'Every spike', 'Close pair')
ZERO, = np.flatnonzero(LAGS == 0)
GUARDS = (
    ('rate_mae_hz', None, 'Firing-rate MAE (Hz)', '.2f'),
    ('psth_rmse_hz', None, '5 ms PSTH RMSE (Hz)', '.2f'),
    ('zero_lag_abs_error', 0, 'Pre-onset zero-lag MAE', '.4f'),
    ('zero_lag_abs_error', 1, 'Post-onset zero-lag MAE', '.4f'),
    ('variance_log_error', None, 'Count variance log MAE', '.3f'),
)


def compare(value, target, name):
    np.testing.assert_allclose(value, target, atol=1e-12, rtol=0., err_msg=name)


def verify_native(archive, graph, window_sizes, row):
    arm = row['arm']
    stem = f'{arm}_graph{graph}_'
    compare(archive[stem + 'lag'][:, ZERO], row['zero_lag'], 'Simulated zero-lag correlation')
    clock = round(1. / float(archive['dt_s']))
    tick = archive[stem + 'spike_step'] + round(float(archive['start_s']) * clock)
    trial, unit = (archive[stem + 'spike_' + key] for key in ('trial', 'unit'))
    order = np.lexsort((tick, unit, trial))
    tick, trial, unit = tick[order], trial[order], unit[order]
    gap = np.diff(tick)
    adjacent = (trial[1:] == trial[:-1]) & (unit[1:] == unit[:-1])
    if np.any(gap[adjacent] <= 0):
        raise ValueError('Expected strictly ordered native spike intervals')
    region = archive['area'][unit[1:]]
    mass = archive['weights'][trial[1:]]
    for window, target in zip(window_sizes, row['windows'], strict=True):
        lo, hi = np.rint(np.asarray(window) * clock / 1_000).astype(int)
        keep = adjacent & (tick[:-1] >= lo) & (tick[1:] < hi)
        den = np.bincount(region[keep], weights=mass[keep], minlength=2)
        levels = np.rint(np.asarray(ISI_MS) * clock / 1_000).astype(int)
        numerators = [np.bincount(region[keep & (gap < level)], weights=mass[keep & (gap < level)], minlength=2)
                      for level in levels]
        cdf = np.asarray(numerators).T / den[:, None]
        compare(cdf[:, 2], target['short_fraction'], f'{arm} short intervals in {window}')
        if window == (0, 500):
            compare(cdf, [result['sim_isi_cdf'] for result in row['timing']], f'{arm} post-onset interval CDF')


def collect(path):
    summary = json.loads(path.read_text())
    windows = [tuple(item) for item in summary['windows_ms']]
    records = summary['records']
    if (summary['status'] != 'complete' or summary['pair'] != PAIR or tuple(summary['arms']) != ARMS
            or tuple(windows) != WINDOWS_MS or len(records) != summary['cases']
            or len(records) != 4 or {record['fold'] for record in records} != set(range(4))):
        raise ValueError('Expected complete pair-four results for all four held-out folds')
    for record in records:
        fold = record['fold']
        graphs = record['graphs']
        rows = {(item['arm'], item['graph']): item for item in record['outer']}
        if (record['pair'] != PAIR or len(graphs) != 2 or {item['graph'] for item in graphs} != {0, 1}
                or len(rows) != len(record['outer']) or set(rows) != {(arm, graph) for arm in ARMS for graph in range(2)}):
            raise ValueError(f'Expected two simulated graphs per arm in fold {fold}')
        for graph in graphs:
            index = graph['graph']
            archive_path = path.parent / graph['raw_path']
            if sha(archive_path) != graph['raw_sha256']:
                raise ValueError(f'Spike archive hash differs: {archive_path}')
            with np.load(archive_path, allow_pickle=False) as archive:
                if (str(archive['pair']), int(archive['fold']), int(archive['graph'])) != (PAIR, fold, index):
                    raise ValueError(f'Spike archive identity differs: {archive_path}')
                for arm in ARMS:
                    verify_native(archive, index, windows, rows[arm, index])

    overall = summary['overall']
    observed = np.asarray([item['real_isi_cdf'] for item in overall[ARMS[0]]['timing']])
    recorded_short = np.mean([[item['short_fraction'] for item in case['real_windows']] for case in records], axis=0)
    payload = [dict(isi_cdf=observed, epoch_short=recorded_short)]
    for arm in ARMS:
        raw = [item for case in records for item in case['outer'] if item['arm'] == arm]
        reported = overall[arm]
        for key, *_ in GUARDS:
            compare(np.mean([row[key] for row in raw], axis=0), reported[key], key)
        cdf = np.asarray([item['sim_isi_cdf'] for item in reported['timing']])
        short = np.asarray([item['short_fraction'] for item in reported['windows']])
        compare(observed, [item['real_isi_cdf'] for item in reported['timing']], f'{arm} recorded interval CDF')
        compare(cdf, np.mean([[area['sim_isi_cdf'] for area in row['timing']] for row in raw], axis=0), arm)
        compare(short, np.mean([[item['short_fraction'] for item in row['windows']] for row in raw], axis=0), arm)
        payload.append(dict(isi_cdf=cdf, epoch_short=short, guards=reported))
    markers = ('o', 's', 'D', 'v')
    for i, profile in enumerate(payload):
        profile.update(label=NAMES[i], short_label=SHORT_NAMES[i], color=COLORS[i], marker=markers[i],
                       linestyle=('-', '--', '-', '-.')[i])
    return payload, len(records)


def title(ax, value):
    ax.set_title(value, loc='left', fontsize=12, weight='semibold', color=INK, pad=10)


def cdf_panel(ax, profiles, area, thresholds):
    edges = np.asarray(thresholds, dtype=float)
    for profile in profiles:
        y = 100. * profile['isi_cdf'][area]
        ax.plot(edges, y, color=profile['color'], marker=profile['marker'], markersize=5,
                linewidth=1.8, label=profile['label'], zorder=4, linestyle=profile['linestyle'])
    ax.axvline(5, color='#a9b6bf', linewidth=.9, linestyle=':', zorder=2)
    ax.set(xlabel='ISI threshold (ms)', ylabel='Intervals below threshold (%)',
           xscale='log', xticks=edges, xticklabels=[f'{value:g}' for value in edges],
           xlim=(.88 * edges[0], 1.12 * edges[-1]), ylim=(0., 100.))
    ax.minorticks_off()
    prettify(ax)
    title(ax, f'{chr(65 + area)}  {AREAS[area]} intervals after onset')


def epoch_panel(ax, profiles, windows):
    epoch_labels = tuple(windows)
    # Two areas each have a compact cluster of epoch measurements.
    epoch_slots = np.arange(len(epoch_labels))
    positions = np.r_[epoch_slots, epoch_slots + len(epoch_labels) + .65]
    shifts = np.linspace(-.27, .27, len(profiles))
    width = min(.20, .78 / len(profiles))
    for profile, shift in zip(profiles, shifts, strict=True):
        values = 100. * profile['epoch_short'].T.ravel()
        ax.bar(positions + shift, values, width=width, color=profile['color'], zorder=3)
    ax.axvline(len(epoch_labels) - .15, color='#a9b6bf', linewidth=.8, zorder=2)
    ticks = [f'{area}\n{window}' for area in AREAS for window in epoch_labels]
    ax.set(xticks=positions, xticklabels=ticks, ylabel='Intervals <5 ms (%)', ylim=(0., None),
           xlabel='Time relative to visual onset (ms)')
    ax.tick_params(axis='x', labelsize=8)
    prettify(ax)
    title(ax, 'C  Short intervals by time window')


def guard_panel(ax, models):
    ax.set_axis_off()
    title(ax, 'D  Population fit on held-out trials')
    columns = np.linspace(.53, .91, len(models))
    for model, x in zip(models, columns, strict=True):
        ax.text(x, .85, model['short_label'], transform=ax.transAxes, color=model['color'],
                ha='center', va='center', weight='semibold', fontsize=8.8)
    ax.plot([.02, .98], [.78, .78], color='#d0dce3', linewidth=.9, transform=ax.transAxes)
    for i, (key, epoch, label, spec) in enumerate(GUARDS):
        y = .68 - .13 * i
        ax.text(.02, y, label, transform=ax.transAxes, color=INK, va='center', fontsize=9.2)
        for model, x in zip(models, columns, strict=True):
            score = model['guards'][key]
            value = score if epoch is None else score[epoch]
            ax.text(x, y, format(value, spec), transform=ax.transAxes,
                    color=INK, ha='center', va='center', fontsize=9.2)


def draw(profiles, thresholds, windows, n_folds, graph_count, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12.8, 7.5), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.105, 1., 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    cip = fig.add_subplot(grid[1, 0])
    v3a = fig.add_subplot(grid[1, 1], sharey=cip)
    cdf_panel(cip, profiles, 0, thresholds)
    cdf_panel(v3a, profiles, 1, thresholds)
    handles, labels = cip.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(profiles), fontsize=9.5)
    epoch_panel(fig.add_subplot(grid[2, 0]), profiles, windows)
    guard_panel(fig.add_subplot(grid[2, 1]), profiles[1:])
    fig.suptitle('Testing self-spike feedback in CIP 4 and V3A 4', fontsize=17, color=INK,
                 weight='semibold')
    fig.supxlabel(f'{n_folds} held-out recording folds and {graph_count} simulated graphs per fold. '
                  'Intervals come from successive spikes of the same unit within each trial and window.',
                  fontsize=9, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    profiles, n_folds = collect(args.summary)
    target = args.output or args.summary.with_name('burst_control_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(profiles, ISI_MS, ('−250–0', '0–500', '50–100', '250–500'), n_folds, 2, target)
    print(target)


if __name__ == '__main__':
    main()
