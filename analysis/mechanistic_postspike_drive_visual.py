"""Plot native spike intervals and population errors after reducing post-spike drive."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_burst_control_experiment import PAIR
from mechanistic_quiet_doublet_visual import AREAS, BAND_EDGES_MS, BAND_KEYS, GUARDS, compare, heading, validate_spike_bands
from mechanistic_structure_pi_visual import INK, MUTED, prettify, sha


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simulation_network/mechanistic_postspike_drive'
MODELS = {
    'recorded': ('Recorded', INK),
    'every_spike': ('Every-spike feedback', '#65869c'),
    'deferred_stronger': ('Prior deferred feedback', '#9064a1'),
    'uniform_reduction': ('Uniform drive reduction', '#b46339'),
    'protect_first': ('Preserve initial drive', '#168277'),
}
ARMS = tuple(MODELS)[1:]


def load_summary(path):
    report = json.loads(path.read_text())
    records = report['records']
    if (report['status'] != 'complete' or report['pair'] != PAIR or tuple(report['arms']) != ARMS
            or tuple(report['bands_ms']) != BAND_EDGES_MS or report['cases'] != len(records)
            or len(records) != 4 or {case['fold'] for case in records} != {0, 1, 2, 3}):
        raise ValueError('Expected all four post-spike-drive held-out folds')
    by_arm = {arm: [] for arm in ARMS}
    for case in records:
        fold, graphs = case['fold'], case['graphs']
        rows = {(row['arm'], row['graph']): row for row in case['outer']}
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
                    row = rows[arm, index]
                    validate_spike_bands(archive, index, row)
                    by_arm[arm].append(row)
    for field in BAND_KEYS:
        compare(np.mean([case['real_bands'][field] for case in records], axis=0), report['real_bands'][field],
                f'Recorded {field}')
    for arm, rows in by_arm.items():
        reference = report['overall'][arm]
        for field in BAND_KEYS:
            compare(np.mean([row['bands'][field] for row in rows], axis=0), reference['bands'][field], f'{arm} {field}')
        for field, *_ in GUARDS:
            compare(np.mean([row[field] for row in rows], axis=0), reference[field], f'{arm} {field}')
    return report


def band_panel(ax, data, select, labels, title):
    slots = np.arange(len(labels))
    for (model, (label, color)), offset in zip(MODELS.items(), np.linspace(-.32, .32, len(MODELS)), strict=True):
        values = select(np.asarray(data[model]['events_per_unit_s']))
        ax.bar(slots + offset, values, width=.14, color=color, label=label, zorder=3)
    ax.set(xticks=slots, xticklabels=labels, ylabel='Intervals per unit per second', ylim=(0., None))
    prettify(ax)
    heading(ax, title)


def safeguards(ax, models):
    ax.set_axis_off()
    heading(ax, 'D  Population fit on held-out trials')
    columns = (.46, .625, .79, .955)
    names = ('Every\nspike', 'Prior deferred\nfeedback', 'Uniform\nreduction', 'Preserve\ninitial drive')
    for arm, x, name in zip(ARMS, columns, names, strict=True):
        ax.text(x, .83, name, transform=ax.transAxes, color=MODELS[arm][1], ha='center',
                va='center', weight='semibold', fontsize=8.3)
    ax.plot([.02, .99], [.75, .75], color='#d0dce3', linewidth=.9, transform=ax.transAxes)
    for i, (field, epoch, label, spec) in enumerate(GUARDS):
        y = .66 - .13 * i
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
    fig = plt.figure(figsize=(13.4, 7.7), layout='constrained', facecolor='white')
    grid = fig.add_gridspec(3, 2, height_ratios=(.115, 1., 1.))
    legend = fig.add_subplot(grid[0, :])
    legend.set_axis_off()
    total = fig.add_subplot(grid[1, 0])
    bands = fig.add_subplot(grid[1, 1])
    band_panel(total, data, lambda value: value[:, :3].sum(axis=1), AREAS, 'A  Total 1–2 ms intervals')
    handles, labels = total.get_legend_handles_labels()
    legend.legend(handles, labels, frameon=False, loc='center', ncol=len(MODELS), fontsize=9.2)
    band_labels = [f'{area}\n{lo:g}–{hi:g} ms' for area in AREAS
                   for lo, hi in zip(BAND_EDGES_MS[:3], BAND_EDGES_MS[1:4], strict=True)]
    band_panel(bands, data, lambda value: value[:, :3].ravel(), band_labels, 'B  Interval bands below 2 ms')
    bands.axvline(2.5, color='#a9b6bf', linewidth=.8, zorder=2)
    band_panel(fig.add_subplot(grid[2, 0]), data, lambda value: value[:, 3], AREAS, 'C  2–5 ms intervals')
    safeguards(fig.add_subplot(grid[2, 1]), report['overall'])
    fig.suptitle('Reducing post-spike inward drive in CIP 4 and V3A 4', fontsize=17, color=INK, weight='semibold')
    fig.supxlabel('Four held-out recording folds and two simulated graphs per fold. Intervals have both spikes within 0–500 ms after onset.',
                  fontsize=9, color=MUTED)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = load_summary(args.summary)
    target = args.output or args.summary.with_name('postspike_drive_validation.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    draw(report, target)
    print(target)


if __name__ == '__main__':
    main()
