"""Assemble the PI-facing CIP–V3A recording and model-adequacy figure."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
OUT = RESULTS / 'mechanistic_structure_pi'
INPUTS = {
    'pairing': RESULTS / 'mechanistic_structure_pairing' / 'summary.json',
    'adequacy': RESULTS / 'mechanistic_structure_model_adequacy' / 'summary.json',
}
INK = '#253b49'
MUTED = '#596874'
PAIR_COLORS = ('#284c69', '#b46339', '#227a71', '#8162a1')
CHECKS = (
    ('observed', 'Observed', INK, 'o'),
    ('within_condition', 'Same-condition re-pair', '#718696', 's'),
    ('block_shift', 'Block shift', '#a285b2', 'v'),
    ('block_derangement', 'Block re-pair', '#665d84', '|'),
    ('delete_tetrode', 'Delete one tetrode', '#268474', '|'),
    ('baseline_adjusted', 'Baseline adjusted', '#bc7046', 'D'),
)
FAMILY_LABELS = {'local': 'Local only', 'shared': 'Shared input', 'direct_ff': 'Direct', 'relay_ff': 'Relay'}
GATES = ('rate', 'rate_then_psth', 'rate_then_psth_then_variance')
GATE_LABELS = ('Rate', 'Rate + time course', 'Rate + time course + variance')


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read_inputs():
    """Fingerprints identify the completed upstream outputs used in the figure."""
    payload, hashes = {}, {}
    for key, path in INPUTS.items():
        source = path.read_bytes()
        value = json.loads(source)
        if value.get('status', 'complete') != 'complete':
            raise ValueError(f'Expected completed evidence summary: {path}')
        payload[key] = value
        hashes[str(path)] = hashlib.sha256(source).hexdigest()
    return payload, hashes


def adequacy_panel(summary):
    total = summary['graph_observations']
    groups = summary['common_support']
    families = tuple(summary['main_families'])
    common = groups['main_four']
    counts = [int(common[gate]['count']) for gate in GATES]
    if not 0 <= counts[2] <= counts[1] <= counts[0] <= total:
        raise ValueError('Joint adequacy gates must be nested')
    r0 = common['rate']['zero_lag_by_family']
    if counts[0] == 0 or any(r0[f] is None for f in families):
        observed, simulated = None, []
    else:
        observed_values = [r0[f]['real_zero_lag'] for f in families]
        np.testing.assert_allclose(observed_values, observed_values[0], rtol=0., atol=1e-13)
        observed = observed_values[0]
        simulated = [r0[f]['simulated_zero_lag'] for f in families]
    individual = {family: data[GATES[-1]]['count'] for family, data in summary['gate_counts_by_family'].items()}
    return dict(total=total, counts=counts, all_eight_counts=[groups['all_eight'][gate]['count'] for gate in GATES],
                family_names=families, observed_r0=observed, simulated_r0=simulated,
                fully_adequate_by_family=individual)


def pair_label(key):
    return key.replace('_', ' ').replace('/', ' / ')


def prettify(ax, *, grid_axis='y'):
    ax.spines[['right', 'top']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#a4afb6')
    ax.tick_params(color='#a4afb6', labelcolor=INK, labelsize=9)
    ax.grid(axis=grid_axis, color='#a9b6bf', alpha=.25, linewidth=.75)
    ax.set_axisbelow(True)


def evidence(payload):
    pairing = payload['pairing']
    cases = pairing['by_pair']
    pairs = sorted(cases)
    if len(pairs) != 4:
        raise ValueError('Expected four recording pairs')
    lags = np.asarray(pairing['lag_ms'])
    zero, = np.flatnonzero(lags == 0)
    robustness, curve = {}, {}
    local_contrasts = []
    for pair in pairs:
        case = cases[pair]
        comparison = case['pairing']
        timing = case['timing_specificity']['post']
        curve[pair] = timing['raw']['lag_r']
        local_contrasts.append(timing['local_centered']['observed'])
        observed = comparison['observed_r0']
        np.testing.assert_allclose(case['post_lag_r'][zero], observed, rtol=0., atol=1e-12)
        np.testing.assert_allclose(case['post_baseline_adjusted_lag_r'][zero], case['baseline_adjusted_r0'],
                                   rtol=0., atol=1e-12)
        shifted = comparison['whole_block_circular_shift_r0']
        robustness[pair] = dict(
            observed=dict(value=observed, range=[min(case['fold_r0']), max(case['fold_r0'])]),
            within_condition=dict(value=comparison['condition_shuffle_mean'], range=comparison['condition_shuffle_95']),
            block_shift=dict(value=float(np.mean(shifted)), range=[min(shifted), max(shifted)]),
            block_derangement=dict(value=None, range=comparison['whole_block_derangement_range']),
            delete_tetrode=dict(value=None, range=case['omit_one_tetrode']['r0_range']),
            baseline_adjusted=dict(value=case['baseline_adjusted_r0'], range=None),
        )
    bands = pairing['timing_specificity']
    lag_note = ('Shading marks the near and offset windows. After local\n'
                f"{bands['local_centering_ms']} ms centering, near r is higher in "
                f'{sum(value > 0 for value in local_contrasts)} of {len(pairs)} pairs.')
    return dict(pairs=pairs, lag_ms=lags, lag_curve=curve, robustness=robustness, lag_note=lag_note,
                timing_bands=bands, models=adequacy_panel(payload['adequacy']))


def recording_panel(ax, outline):
    from matplotlib.lines import Line2D

    labels = [pair_label(pair) for pair in outline['pairs']]
    shifts = np.linspace(-.33, .33, len(CHECKS))
    traces = []
    for shift, (key, label, color, marker) in zip(shifts, CHECKS, strict=True):
        points = [outline['robustness'][pair][key] for pair in outline['pairs']]
        for i, item in enumerate(points):
            x = i + shift
            if item['range'] is not None:
                low, high = item['range']
                ax.vlines(x, low, high, color=color, lw=1.65)
                ax.hlines([low, high], x - .025, x + .025, color=color, lw=1.25)
            if item['value'] is not None:
                ax.scatter(x, item['value'], c=color, marker=marker, s=38, zorder=4)
        traces.append(Line2D([0], [0], marker=marker, markersize=6.5, color=color, linestyle='None', label=label))
    ax.axhline(0., color='#9ba7af', lw=.85)
    ax.set(xticks=np.arange(len(labels)), xticklabels=labels, xlim=(-.5, len(labels) - .5),
           ylabel='Zero-lag residual Pearson r', xlabel=(
               'Whiskers span folds or sensitivity ranges. Same-condition re-pairing shows its central 95%.'))
    ax.xaxis.label.set_color(MUTED)
    ax.xaxis.label.set_size(9)
    ax.set_title('A  Recording robustness at zero lag', loc='left', fontsize=13, weight='semibold', pad=12)
    ax.legend(handles=traces, loc='upper center', bbox_to_anchor=(.5, 1.015), frameon=False, ncol=6, fontsize=9)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + .15 * (high - low))


def lag_panel(ax, outline):
    bands = outline['timing_bands']
    ax.axvspan(min(bands['near_ms']), max(bands['near_ms']), color='#dce9ef', lw=0)
    for sign in (-1, 1):
        flank = [lag for lag in bands['flank_ms'] if lag * sign > 0]
        ax.axvspan(min(flank), max(flank), color='#f0f1f2', lw=0)
    for pair, color in zip(outline['pairs'], PAIR_COLORS, strict=True):
        ax.plot(outline['lag_ms'], outline['lag_curve'][pair], marker='o', ms=3, lw=1.9,
                color=color, label=pair_label(pair))
    ax.axvline(0., color='#9ba7af', lw=.85)
    ax.axhline(0., color='#9ba7af', lw=.85)
    ax.set(xlabel='Lag (ms)  ·  Negative values indicate earlier V3A bins', ylabel='Residual Pearson r')
    ax.set_title('B  Timing specificity within the same trials', loc='left', fontsize=13, weight='semibold', pad=12)
    ax.legend(loc='upper left', frameon=False, ncol=2, fontsize=9)
    ax.annotate(outline['lag_note'], xy=(.025, .025), xycoords='axes fraction', fontsize=8.7, color=MUTED, va='bottom',
                bbox=dict(facecolor='white', edgecolor='none', pad=.35))
    low, high = ax.get_ylim()
    ax.set_ylim(low - .17 * (high - low), high + .10 * (high - low))


def model_panel(funnel, model_r0, adequate):
    total, counts = adequate['total'], adequate['counts']
    rows = np.arange(3)
    funnel.barh(rows, counts, height=.52, color=('#306982', '#7896a4', '#c3cdd3'))
    for count, row in zip(counts, rows, strict=True):
        funnel.text(count + .45, row, f'{count} / {total}', va='center', color=INK, fontsize=9, weight='semibold')
    funnel.set(xlim=(0, total), yticks=rows, yticklabels=GATE_LABELS, xticks=())
    funnel.invert_yaxis()
    funnel.set_title('C  Fit across four main model families', loc='left', fontsize=12.5,
                     weight='semibold', pad=10)
    if not any(adequate['fully_adequate_by_family'].values()):
        funnel.set_xlabel('Zero full passes in every family, including all eight tested.',
                          color=MUTED, fontsize=8.4, loc='left')

    observed = adequate['observed_r0']
    if observed is not None:
        families = [FAMILY_LABELS[name] for name in adequate['family_names']]
        y = np.arange(1 + len(families))
        model_r0.axvline(0., color='#9ba7af', lw=.75)
        model_r0.axvline(observed, color=INK, alpha=.4, lw=1., ls='--')
        model_r0.scatter([observed, *adequate['simulated_r0']], y, s=36, color=[INK, *(['#658799'] * len(families))],
                         zorder=4)
        model_r0.set(yticks=y, yticklabels=['Recording', *families], xlabel='Zero-lag residual Pearson r')
        model_r0.invert_yaxis()
        model_r0.margins(x=.16, y=.12)
        model_r0.set_title(f'Zero lag in {counts[0]} rate-matched graph–fold cases', fontsize=10.5, loc='left')
    else:
        model_r0.text(.08, .5, 'No common rate-matched graph–fold cases', transform=model_r0.transAxes, color=MUTED)
        model_r0.set_axis_off()
    for ax in (funnel, model_r0):
        prettify(ax, grid_axis='x')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)


def draw(outline, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13.8, 9.15), layout='constrained', facecolor='white')
    layout = fig.add_gridspec(2, 2, height_ratios=(.93, 1.15), width_ratios=(1.08, 1.))
    robust = fig.add_subplot(layout[0, :])
    lag = fig.add_subplot(layout[1, 0])
    model = layout[1, 1].subgridspec(2, 1, height_ratios=(.76, 1.))
    recording_panel(robust, outline)
    lag_panel(lag, outline)
    model_panel(fig.add_subplot(model[0]), fig.add_subplot(model[1]), outline['models'])
    prettify(robust)
    prettify(lag)
    fig.suptitle('CIP–V3A residual population coupling in four recording pairs', fontsize=17,
                 color=INK, weight='semibold')
    fig.savefig(target, dpi=185)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    args = parser.parse_args()
    payload, hashes = read_inputs()
    outline = evidence(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image = args.output_dir / 'structure_robustness.png'
    draw(outline, image)
    source = Path(__file__).resolve()
    manifest = dict(status='complete', source_sha256={str(source): sha(source)}, input_sha256=hashes,
                    artifact_sha256={image.name: sha(image)}, recording_pairs=outline['pairs'],
                    models=outline['models'])
    (args.output_dir / 'figure_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(recording_pairs=len(outline['pairs']), model_gate_counts=outline['models']['counts'],
                          figure=str(image))), flush=True)


if __name__ == '__main__':
    main()
