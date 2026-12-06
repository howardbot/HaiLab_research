"""Render native interval bands and held-out fit checks for the quiet-clock experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_burst_control_experiment import PAIR
from mechanistic_lif_validation import LAGS
from mechanistic_quiet_doublet_experiment import ARMS, BAND_EDGES_MS, OUT
from mechanistic_structure_pi_visual import INK, MUTED, prettify, sha


AREAS = ('CIP', 'V3A')
MODELS = {
    'recorded': ('Recorded', INK),
    'every_spike': ('Every-spike feedback', '#65869c'),
    'quiet_clock': ('Quiet-period clock', '#b46339'),
    'quiet_doublet': ('Quiet clock + relaxed feedback', '#168277'),
}
GUARDS = (
    ('rate_mae_hz', None, 'Firing-rate MAE (Hz)', '.2f'),
    ('psth_rmse_hz', None, '5 ms PSTH RMSE (Hz)', '.2f'),
    ('zero_lag_abs_error', 0, 'Pre-onset zero-lag MAE', '.4f'),
    ('zero_lag_abs_error', 1, 'Post-onset zero-lag MAE', '.4f'),
    ('variance_log_error', None, 'Count variance log MAE', '.3f'),
)
ZERO, = np.flatnonzero(LAGS == 0)
BAND_KEYS = ('fractions', 'events_per_unit_s')


def compare(computed, reported, field):
    np.testing.assert_allclose(computed, reported, rtol=0., atol=1e-12, err_msg=field)


def validate_spike_bands(archive, graph, row):
    prefix = f'{row["arm"]}_graph{graph}_'
    compare(archive[prefix + 'lag'][:, ZERO], row['zero_lag'], 'Zero-lag correlation')
    dt = float(archive['dt_s'])
    fps = round(1. / dt)
    compare(dt * fps, 1., 'Simulation sample clock')
    ticks = archive[prefix + 'spike_step'] + round(float(archive['start_s']) * fps)
    trial = archive[prefix + 'spike_trial']
    unit = archive[prefix + 'spike_unit']
    order = np.lexsort((ticks, unit, trial))
    ticks, trial, unit = ticks[order], trial[order], unit[order]
    valid = ((trial[1:] == trial[:-1]) & (unit[1:] == unit[:-1])
             & (ticks[:-1] >= 0) & (ticks[1:] < round(.5 * fps)))
    gaps = np.diff(ticks)[valid]
    if np.any(gaps <= 0):
        raise ValueError('Expected strictly ordered spike intervals')
    area = archive['area']
    weights = archive['weights']
    masses = weights[trial[1:][valid]]
    regions = area[unit[1:][valid]]
    edges = np.rint(np.asarray(BAND_EDGES_MS) * fps / 1_000).astype(int)
    counts = np.array([np.bincount(regions, weights=masses * ((gaps >= lo) & (gaps < hi)), minlength=2)
                       for lo, hi in zip(edges[:-1], edges[1:], strict=True)]).T
    compare(counts / np.bincount(regions, weights=masses, minlength=2)[:, None],
            row['bands']['fractions'], 'Interval-band fractions')
    compare(counts / (weights.sum() * np.bincount(area) * .5)[:, None],
            row['bands']['events_per_unit_s'], 'Interval-band rates')


def load_summary(path):
    report = json.loads(path.read_text())
    records = report['records']
    if (report['status'] != 'complete' or report['pair'] != PAIR or tuple(report['arms']) != ARMS
            or tuple(report['bands_ms']) != BAND_EDGES_MS or report['cases'] != len(records)
            or len(records) != 4 or {case['fold'] for case in records} != set(range(4))):
        raise ValueError('Expected all four quiet-clock held-out recording folds')
    for case in records:
        fold = case['fold']
        rows = {(row['arm'], row['graph']): row for row in case['outer']}
        graphs = case['graphs']
        if (len(graphs) != 2 or {graph['graph'] for graph in graphs} != {0, 1}
                or len(rows) != len(case['outer']) or set(rows) != {(arm, g) for arm in ARMS for g in range(2)}):
            raise ValueError(f'Invalid model-by-graph design in fold {fold}')
        for graph in graphs:
            index = graph['graph']
            filename = path.parent / graph['raw_path']
            if sha(filename) != graph['raw_sha256']:
                raise ValueError(f'Native archive hash differs: {filename}')
            with np.load(filename, allow_pickle=False) as archive:
                if (str(archive['pair']), int(archive['fold']), int(archive['graph'])) != (PAIR, fold, index):
                    raise ValueError(f'Archive identity differs: {filename}')
                for arm in ARMS:
                    validate_spike_bands(archive, index, rows[arm, index])
    for name in BAND_KEYS:
        compare(np.mean([case['real_bands'][name] for case in records], axis=0), report['real_bands'][name],
                f'Recorded {name}')
    for arm in ARMS:
        rows = [row for case in records for row in case['outer'] if row['arm'] == arm]
        for name in BAND_KEYS:
            compare(np.mean([row['bands'][name] for row in rows], axis=0), report['overall'][arm]['bands'][name],
                    f'{arm} {name}')
        for name, *_ in GUARDS:
            compare(np.mean([row[name] for row in rows], axis=0), report['overall'][arm][name], f'{arm} {name}')
    return report


def heading(ax, title):
    ax.set_title(title, loc='left', fontsize=12, weight='semibold', color=INK, pad=10)


def band_panel(ax, data, select, labels, ylabel, title):
    slots = np.arange(len(labels))
    for (model, (label, color)), offset in zip(MODELS.items(), np.linspace(-.27, .27, len(MODELS)), strict=True):
        ax.bar(slots + offset, select(np.asarray(data[model]['events_per_unit_s'])),
               width=.16, color=color, label=label, zorder=3)
    ax.set(xticks=slots, xticklabels=labels, ylabel=ylabel, ylim=(0., None))
    prettify(ax)
    heading(ax, title)


def safeguards(ax, models):
    ax.set_axis_off()
    heading(ax, 'D  Population fit on held-out trials')
    columns = (.49, .70, .91)
    names = ('Every spike', 'Quiet clock', 'Relaxed feedback')
    for arm, x, name in zip(ARMS, columns, names, strict=True):
        ax.text(x, .85, name, transform=ax.transAxes, color=MODELS[arm][1], ha='center',
                va='center', weight='semibold', fontsize=8.7)
    ax.plot([.02, .99], [.78, .78], color='#d0dce3', linewidth=.9, transform=ax.transAxes)
    for i, (field, epoch, label, spec) in enumerate(GUARDS):
        y = .68 - .13 * i
        ax.text(.02, y, label, transform=ax.transAxes, color=INK, va='center', fontsize=9.2)
        for arm, x in zip(ARMS, columns, strict=True):
            score = models[arm][field]
            value = score if epoch is None else score[epoch]
            ax.text(x, y, format(value, spec), transform=ax.transAxes,
                    color=INK, ha='center', va='center', fontsize=9.2)


def draw(report, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = {'recorded': report['real_bands'], **{arm: report['overall'][arm]['bands'] for arm in ARMS}}
    fig = plt.figure(figsize=(12.85, 7.6), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.115, 1., 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    total = fig.add_subplot(grid[1, 0])
    bands = fig.add_subplot(grid[1, 1])
    units = 'Intervals per unit per second'
    band_panel(total, data, lambda value: value[:, :3].sum(axis=1), AREAS, units, 'A  Total 1–2 ms intervals')
    handles, labels = total.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(MODELS), fontsize=9.5)
    band_labels = [f'{area}\n{start:g}–{end:g} ms' for area in AREAS
                   for start, end in zip(BAND_EDGES_MS[:3], BAND_EDGES_MS[1:4], strict=True)]
    band_panel(bands, data, lambda value: value[:, :3].ravel(), band_labels, units,
               'B  Interval bands below 2 ms')
    bands.axvline(2.5, color='#a9b6bf', linewidth=.8, zorder=2)
    band_panel(fig.add_subplot(grid[2, 0]), data, lambda value: value[:, 3], AREAS, units,
               'C  2–5 ms intervals')
    safeguards(fig.add_subplot(grid[2, 1]), report['overall'])
    fig.suptitle('Post-spike recovery after quiet periods in CIP 4 and V3A 4',
                 fontsize=17, color=INK, weight='semibold')
    fig.supxlabel('Four held-out recording folds and two simulated graphs per fold. Both spikes in an interval fall within 0–500 ms after onset.',
                  fontsize=9, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = load_summary(args.summary)
    target = args.output or args.summary.with_name('quiet_doublet_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, target)
    print(target)


if __name__ == '__main__':
    main()
