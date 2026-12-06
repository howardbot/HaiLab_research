"""Recount paired V3A perturbation effects from autonomous spike archives."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/simulation_network/mechanistic_v3a_perturbation'
DIAG = ROOT / 'results/mechanistic_v3a_perturbation_diagnostics'
GROUPS = ('cip_observed', 'v3a_observed', 'v3a_observed_e', 'v3a_projector_e')
ROUTES = ('shared_only', 'direct_v3a_to_cip', 'relay_v3a_to_cip')
ROUTE_LABELS = ('Shared only', 'Direct V3A → CIP', 'Relay V3A → CIP')
ROUTE_CHANNELS = ((), ('direct_ff',), ('ff_to_relay', 'ff_from_relay'))
COLORS = ('#6f7c89', '#1e7287', '#bd6742')
BIN_WIDTH_MS = 5
BIN_EDGES_MS = np.arange(-20, 101, BIN_WIDTH_MS)
PULSE_DURATION_MS = 20
REPORT_WINDOWS_MS = ((-20, 0), (0, 50), (0, 20), (0, 10), (10, 25), (25, 50), (50, 100))
TOLERANCE = 1e-12


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify(path, expected, fingerprints):
    path = Path(path).resolve()
    key = str(path)
    if key not in fingerprints:
        fingerprints[key] = digest(path)
    if expected != fingerprints[key]:
        raise ValueError(f'Fingerprint mismatch: {path}')
    return path


def clock_edges(offset_ms, onset_s, dt_s, start_s):
    step = (onset_s + np.asarray(offset_ms) * .001 - start_s) / dt_s
    rounded = np.rint(step).astype(np.int64)
    np.testing.assert_allclose(step, rounded, rtol=0, atol=1e-8)
    return rounded


def binned_trial_counts(spikes, memberships, n_trials, edges):
    """Keep within-network trials paired and normalize only by population size."""
    steps, trials, units = spikes
    n_units = memberships.shape[1]
    if np.any((units < 0) | (units >= n_units)) or np.any((trials < 0) | (trials >= n_trials)):
        raise ValueError('Spike archive indexes an unrecorded trial or nonexistent unit')
    n_bins = len(edges) - 1
    bins = np.searchsorted(edges, steps, side='right') - 1
    visible = (bins >= 0) & (bins < n_bins)
    address = trials[visible] * n_bins + bins[visible]
    indicator = memberships[:, units[visible]]
    return np.stack([np.bincount(address[mask], minlength=n_trials * n_bins).reshape(n_trials, n_bins) / size
                     if size else np.zeros((n_trials, n_bins))
                     for mask, size in zip(indicator, memberships.sum(axis=1), strict=True)], axis=1)


def event_difference(sham, stimulated, onset_step, observed):
    """Require paired pre-intervention events and identify the first changed spike."""
    def structured(spikes):
        step, trial, unit = spikes
        values = np.empty(len(step), dtype=[('step', 'i8'), ('trial', 'i8'), ('unit', 'i8')])
        values['step'], values['trial'], values['unit'] = step, trial, unit
        return values

    sham, stimulated = map(structured, (sham, stimulated))
    np.testing.assert_array_equal(sham[sham['step'] <= onset_step], stimulated[stimulated['step'] <= onset_step],
                                  err_msg='Spike mismatch before the intervention could affect the soma')
    removed = np.setdiff1d(sham, stimulated)
    added = np.setdiff1d(stimulated, sham)
    affected = np.concatenate((removed, added))
    first = []
    for membership in observed:
        steps = affected['step'][membership[affected['unit']]]
        first.append(int(steps.min() - onset_step) if len(steps) else None)
    return first


def contrast(sham, stimulated, memberships, onset_s, dt_s, start_s, n_trials, weights):
    edges = clock_edges(BIN_EDGES_MS, onset_s, dt_s, start_s)
    reference = binned_trial_counts(sham, memberships, n_trials, edges)
    intervention = binned_trial_counts(stimulated, memberships, n_trials, edges)
    delta = intervention - reference
    n_groups = delta.shape[1]
    result = dict(average=np.einsum('t,tgb->gb', weights, delta), windows={},
                  earliest_delta_ms=[float(step * dt_s * 1000) if step is not None else None
                                     for step in event_difference(sham, stimulated, edges[BIN_EDGES_MS == 0].item(),
                                                                  memberships)])
    for lo, hi in REPORT_WINDOWS_MS:
        inside = (BIN_EDGES_MS[:-1] >= lo) & (BIN_EDGES_MS[1:] <= hi)
        before, after = (rates[:, :, inside].sum(axis=-1) for rates in (reference, intervention))
        per_trial = after - before
        mean = weights @ per_trial
        concentration = weights @ weights
        sem = (np.sqrt((weights * weights) @ np.square(per_trial - mean) / (1 - concentration))
               if concentration < 1. else [None] * n_groups)
        result['windows'][f'{lo}:{hi}'] = dict(sham=weights @ before, suppressed=weights @ after,
                                              delta=mean, paired_trial_sem=sem,
                                              affected_trial_fraction=weights @ (abs(per_trial) > TOLERANCE))
    return result


def hierarchical_means(records, n_resamples=8192):
    """Resample recording pairs, then their graphs, using paired route arrays."""
    groups = sorted({record['pair'] for record in records})
    pair_indices = [np.flatnonzero([record['pair'] == pair for record in records]) for pair in groups]
    generator = np.random.default_rng(290771)
    draws = generator.integers(len(groups), size=(n_resamples, len(groups)))
    # Each row is a set of weights over original graph records and is reused
    # for all regions, pulse intensities and network-route contrasts.
    resampled = np.zeros((n_resamples, len(records)))
    for j in range(draws.shape[1]):
        for pair_id, indices in enumerate(pair_indices):
            rows = np.flatnonzero(draws[:, j] == pair_id)
            resample = generator.choice(indices, size=(len(rows), len(indices)))
            np.add.at(resampled, (rows[:, None], resample), 1 / (len(groups) * len(indices)))
    np.testing.assert_allclose(resampled.sum(axis=1), 1., rtol=0, atol=1e-12)
    point = np.zeros(len(records))
    for indices in pair_indices:
        point[indices] = 1 / (len(groups) * len(indices))
    return dict(names=groups, indices=pair_indices, point=point, resampled=resampled)


def estimate(values, design):
    samples = np.einsum('rg,g...->r...', design['resampled'], values)
    endpoint = np.einsum('g,g...->...', design['point'], values)
    interval = np.quantile(samples, (.025, .975), axis=0)
    return dict(mean=endpoint, resample_interval=interval,
                by_pair={pair: values[indices].mean(axis=0) for pair, indices in zip(design['names'],
                                                                                     design['indices'], strict=True)},
                graph_range=np.stack((values.min(axis=0), values.max(axis=0))))


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot serialize {type(value)}')


def score_case(path):
    with np.load(path, allow_pickle=False) as raw:
        pair, fold, graph = str(raw['pair']), int(raw['fold']), int(raw['graph'])
        onset, duration = float(raw['onset_s']), float(raw['duration_s'])
        amplitude = float(raw['amplitude_pa'])
        dt, start, end = [float(raw[k + '_s']) for k in ('dt', 'start', 'end')]
        if not np.isclose(duration * 1000, PULSE_DURATION_MS, atol=TOLERANCE, rtol=0):
            raise ValueError('Archive pulse duration differs from the target-engagement window')
        if onset + .001 * BIN_EDGES_MS[0] < start or onset + .001 * BIN_EDGES_MS[-1] > end + TOLERANCE:
            raise ValueError('Scoring windows extend outside the simulated time range')
        n_trials = len(raw['sim_conditions'])
        if n_trials != int(raw['n_trials']) or tuple(map(str, raw['routes'])) != ROUTES:
            raise ValueError('Trial or route metadata differs from the archived experiment')
        w = balanced_weights(*(raw['sim_' + name] for name in ('conditions', 'groups', 'weights')))
        np.testing.assert_allclose(w.sum(), 1., rtol=0, atol=TOLERANCE)
        area, inhibitory = raw['area'], raw['inhibitory'].astype(bool)
        units = np.arange(len(area))
        observed = np.isin(units, raw['readout_indices'])
        projector = np.isin(units, raw['source_projector_units'])
        perturbed = np.isin(units, raw['perturbation_units'])
        populations = np.stack((observed & (area == 0), observed & (area == 1),
                                observed & (area == 1) & ~inhibitory, projector))
        if np.any(~populations.any(axis=1)) or np.any(projector & (inhibitory | observed | (area != 1))):
            raise ValueError('Missing observed or excitatory source population')
        np.testing.assert_array_equal(perturbed, populations[2] | populations[3],
                                      err_msg='Unexpected target of V3A suppression')
        channels = dict(zip(map(str, raw['channel_names']), raw['channel_delays_s'], strict=True))
        source_mask = populations[1] | populations[3]
        effects, source_events = {}, None
        for route, route_channels in zip(ROUTES, ROUTE_CHANNELS, strict=True):
            events = [tuple(raw[f'{route}_{arm}_spike_{key}'] for key in ('step', 'trial', 'unit'))
                      for arm in ('sham', 'suppress')]
            effects[route] = effect = contrast(*events, populations, onset, dt, start, n_trials, w)
            source = [np.stack(record)[:, source_mask[record[2]]] for record in events]
            if source_events is None:
                source_events = source
            else:
                np.testing.assert_array_equal(source[0], source_events[0], err_msg=f'Source sham for {route}')
                np.testing.assert_array_equal(source[1], source_events[1], err_msg=f'Suppressed source for {route}')
            if route_channels:
                earliest_source = effect['earliest_delta_ms'][3]
                route_delay = sum(channels[name] + dt for name in route_channels) * 1000
                earliest_possible = earliest_source + route_delay if earliest_source is not None else None
                observed_cip = effect['earliest_delta_ms'][0]
                if observed_cip is not None and (earliest_possible is None or observed_cip < earliest_possible - 1e-9):
                    raise ValueError(f'CIP activity changed before the first altered source event could arrive: {route}')
                effect['earliest_causal_cip_delta_ms'] = earliest_possible
        if effects['shared_only']['earliest_delta_ms'][0] is not None:
            raise ValueError('A V3A-only perturbation changed CIP in the shared-only graph')
    return dict(pair=pair, fold=fold, graph=graph, n_trials=n_trials, onset_s=onset, duration_s=duration,
                amplitude_pa=amplitude, group_sizes=populations.sum(axis=1), effects=effects)


def summarize(records):
    design = hierarchical_means(records)
    analysis = {}
    for route in ROUTES:
        effects = [graph['effects'][route] for graph in records]
        windows = {}
        for lo, hi in REPORT_WINDOWS_MS:
            name = f'{lo}:{hi}'
            selected = [effect['windows'][name] for effect in effects]
            estimates = {key: estimate(np.stack([value[key] for value in selected]), design)
                         for key in ('sham', 'suppressed', 'delta', 'affected_trial_fraction')}
            estimates['sham_rates_hz'] = estimates['sham']['mean'] / ((hi - lo) * .001)
            estimates['suppressed_rates_hz'] = estimates['suppressed']['mean'] / ((hi - lo) * .001)
            windows[name] = estimates
        analysis[route] = dict(timecourse_delta=estimate(np.stack([effect['average'] for effect in effects]), design),
                               windows=windows,
                               earliest_change_ms_within_graph=[effect['earliest_delta_ms'] for effect in effects])

    route_differences = {}
    for a, b in ((ROUTES[1], ROUTES[0]), (ROUTES[2], ROUTES[0]), (ROUTES[1], ROUTES[2])):
        effects = []
        for graph in records:
            left, right = (graph['effects'][route] for route in (a, b))
            effects.append({name: left['windows'][name]['delta'] - right['windows'][name]['delta']
                            for name in left['windows']})
        route_differences[f'{a}_minus_{b}'] = {name: estimate(np.stack([effect[name] for effect in effects]), design)
                                              for name in effects[0]}
        principal = route_differences[f'{a}_minus_{b}']['0:50']
        pair_estimates = principal['by_pair']
        principal['leave_pair_out_mean'] = {pair: np.mean([value for p, value in pair_estimates.items() if p != pair],
                                                           axis=0) for pair in pair_estimates}
    return dict(routes=analysis, paired_route_differences=route_differences)


def render(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    curves = summary['aggregate']['routes']
    pairs = summary['pairs']
    pulse_stop_ms = summary['duration_s'] * 1000
    times = BIN_EDGES_MS[:-1] + BIN_WIDTH_MS / 2
    fig, axes = plt.subplots(2, 2, figsize=(12.1, 7.6), layout='constrained')
    source, cip, by_pair, routes = axes.flat
    for i, (route, label, color) in enumerate(zip(ROUTES, ROUTE_LABELS, COLORS, strict=True)):
        estimates = curves[route]['windows']['0:20']['delta']
        point = estimates['mean'][2:]
        bounds = estimates['resample_interval'][:, 2:]
        x = np.arange(2) + .24 * (i - 1)
        source.vlines(x, *bounds, color=color, lw=1.4)
        source.scatter(x, point, color=color, s=31, label=label, zorder=4)
        effect = curves[route]['timecourse_delta']
        scale = 1000 / BIN_WIDTH_MS
        cip.plot(times, effect['mean'][0] * scale, color=color, lw=2)
        lower, upper = effect['resample_interval'][:, 0] * scale
        cip.fill_between(times, lower, upper, color=color, alpha=.15)

        estimates = curves[route]['windows']['0:50']['delta']
        for j, pair in enumerate(pairs):
            position = j + .25 * (i - 1)
            graph_estimates = [row['effects'][route]['windows']['0:50']['delta'][0]
                               for row in summary['graphs'] if row['pair'] == pair]
            by_pair.scatter(np.full(len(graph_estimates), position), graph_estimates, s=22, facecolor='white',
                            edgecolor=color, linewidth=.9)
            by_pair.scatter(position, estimates['by_pair'][pair][0], s=25, color=color, zorder=4)

        endpoints = ['0:10', '10:25', '25:50']
        x = np.arange(len(endpoints)) + .22 * (i - 1)
        point = [curves[route]['windows'][k]['delta']['mean'][0] for k in endpoints]
        lower, upper = np.stack([curves[route]['windows'][k]['delta']['resample_interval'][:, 0]
                                 for k in endpoints], axis=1)
        routes.vlines(x, lower, upper, color=color, lw=1.4)
        routes.scatter(x, point, color=color, s=31, zorder=4)

    source.set(title='V3A target engagement during suppression', ylabel='Δ spikes per unit per trial',
               xticks=(0, 1), xticklabels=('Observed excitatory', 'Projector excitatory'))
    cip.axvspan(0, pulse_stop_ms, color='#dce9ef', alpha=.48, zorder=0)
    cip.set(title='CIP population response', xlabel='Time from suppression onset (ms)', ylabel='Δ firing rate (Hz)')
    by_pair.set(title='CIP effect over 0–50 ms by recording pair', ylabel='Δ spikes per unit per trial',
                xticks=np.arange(len(pairs)), xticklabels=[p.replace('_', ' ') for p in pairs])
    routes.set(title='CIP effect over successive intervals', ylabel='Δ spikes per unit per trial',
               xticks=(0, 1, 2), xticklabels=('0–10 ms', '10–25 ms', '25–50 ms'))
    for ax in axes.flat:
        ax.axhline(0, color='#87919a', lw=.8, zorder=1)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.22)
        ax.set_axisbelow(True)
    fig.suptitle('CIP and V3A responses to a V3A-only simulated suppression', fontsize=15, weight='semibold')
    fig.legend(*source.get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=OUT)
    parser.add_argument('--output-dir', type=Path, default=DIAG)
    args = parser.parse_args()
    manifest_path = args.input_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['status'] != 'complete':
        raise ValueError('The V3A-only perturbation run is incomplete')
    fingerprints = {str(manifest_path.resolve()): digest(manifest_path)}
    records = [score_case(verify(args.input_dir / name, fingerprint, fingerprints))
               for name, fingerprint in sorted(manifest['raw_sha256'].items())]
    ids = {(r['pair'], r['fold'], r['graph']) for r in records}
    pairs = sorted({r['pair'] for r in records})
    if len(records) != 8 or len(pairs) != 4 or ids != {(pair, 0, g) for pair in pairs for g in (0, 1)}:
        raise ValueError('Expected two matched graphs for each of the four recording pairs')
    for key in ('onset_s', 'duration_s', 'amplitude_pa', 'n_trials'):
        if len({r[key] for r in records}) != 1:
            raise ValueError(f'Simulation exposure differs between graph archives: {key}')
    summary = dict(status='complete', groups=GROUPS, routes=ROUTES, pairs=pairs,
                   graph_count=len(records), bin_edges_ms=BIN_EDGES_MS, graphs=records,
                   onset_s=records[0]['onset_s'], duration_s=records[0]['duration_s'],
                   amplitude_pa=records[0]['amplitude_pa'], aggregate=summarize(records),
                   estimand=('Matched suppression minus sham trajectory. Counts are per observed or projector unit '
                             'and per trial, with equalized experimental trial weights. Each recording pair contributes '
                             'equally and its two graph draws contribute equally. Display intervals resample four '
                             'recording pairs and their graph draws jointly across routes. They describe model '
                             'variability in these records. The validation concerns simulation outputs only.'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image, out = args.output_dir / 'v3a_perturbation.png', args.output_dir / 'summary.json'
    render(summary, image)
    out.write_text(json.dumps(summary, indent=2, default=jsonable, allow_nan=False) + '\n')
    source = Path(__file__).resolve()
    sources = (source, source.with_name('mechanistic_factorial_timing_report.py'))
    report = dict(status='complete', source_sha256={str(path): digest(path) for path in sources},
                  input_sha256=fingerprints, artifact_sha256={p.name: digest(p) for p in (out, image)},
                  validation=dict(status='PASS', graphs=len(records), pair_count=len(pairs),
                                  raw_arm_recounts=len(records) * len(ROUTES) * 2))
    (args.output_dir / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    for route, values in summary['aggregate']['routes'].items():
        print(json.dumps(dict(route=route, source_engagement=values['windows']['0:20']['delta']['mean'][2:],
                              cip_delta_0_to_50=values['windows']['0:50']['delta']['mean'][0]), default=jsonable),
              flush=True)


if __name__ == '__main__':
    main()
