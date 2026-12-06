"""Evaluate sham comparability before scoring frozen V3A perturbation contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_v3a_perturbation_visual import (
    BIN_EDGES_MS, BIN_WIDTH_MS, COLORS as ALL_COLORS, GROUPS, ROOT, ROUTES as ALL_ROUTES,
    ROUTE_CHANNELS as ALL_ROUTE_CHANNELS, ROUTE_LABELS as ALL_ROUTE_LABELS,
    binned_trial_counts, clock_edges, contrast, digest, estimate, hierarchical_means, jsonable, verify,
)


OUT = ROOT / 'results/simulation_network/mechanistic_v3a_matched'
DIAG = ROOT / 'results/mechanistic_v3a_matched_diagnostics'
ROUTES = ALL_ROUTES[1:]
ROUTE_LABELS = ALL_ROUTE_LABELS[1:]
ROUTE_CHANNELS = ALL_ROUTE_CHANNELS[1:]
COLORS = ALL_COLORS[1:]
MAIN_WINDOW_MS = (10, 25)
SECONDARY_WINDOW_MS = (0, 50)
SOURCE_WINDOW_MS = (0, 20)
CIP = GROUPS.index('cip_observed')
NESTED_RESAMPLES = 8192
EARLY_EDGES_S = np.arange(16) * .01
PROFILE_WINDOWS_S = np.concatenate((np.array([[-.25, 0.], [.15, .50], [.070, .085]]),
                                    np.column_stack((EARLY_EDGES_S[:-1], EARLY_EDGES_S[1:]))))
PRIMARY_PROFILE_INDEX = 2
EARLY_PROFILE_SLICE = slice(3, None)


def window_key(window):
    return ':'.join(map(str, window))


def rate_per_hz(effect, window, field='delta'):
    return np.asarray(effect['windows'][window_key(window)][field]) / ((window[1] - window[0]) * .001)


def native_profiles(events, unit_groups, start, dt, end, onset, n_trials, trial_weights, route_channels, delays):
    """Recount identical trial windows and verify the first possible CIP delivery."""
    if start > onset + BIN_EDGES_MS[0] * .001 or end < onset + BIN_EDGES_MS[-1] * .001 - 1e-12:
        raise ValueError('Scoring interval exceeds the simulation support')
    summary = contrast(*events, unit_groups, onset, dt, start, n_trials, trial_weights)
    edges = clock_edges(BIN_EDGES_MS, onset, dt, start)
    sham = binned_trial_counts(events[0], unit_groups, n_trials, edges)
    summary['sham_rate_hz'] = np.einsum('t,tgb->gb', trial_weights, sham) / (BIN_WIDTH_MS * .001)
    earliest = summary['earliest_delta_ms'][CIP]
    source = summary['earliest_delta_ms'][GROUPS.index('v3a_projector_e')]
    if not route_channels and earliest is not None:
        raise ValueError('CIP event changed in a shared-only model')
    if route_channels:
        delay = sum(delays[channel] + dt for channel in route_channels) * 1000
        if earliest is not None and (source is None or earliest < source + delay - 1e-9):
            raise ValueError('CIP event preceded the first possible perturbed route transmission')
        summary['earliest_causal_cip_ms'] = source + delay if source is not None else None
    return summary


def graph_estimates(graphs, window):
    """Aggregate matched within-graph effects with equal weights across recording pairs."""
    if not graphs:
        return None
    design = hierarchical_means(graphs, n_resamples=NESTED_RESAMPLES)
    by_route = {}
    fixed_window = window_key(window)
    for route in ROUTES:
        raw = [graph['effects'][route] for graph in graphs]
        measures = {key: estimate(np.stack([rate_per_hz(effect, window, key) for effect in raw]), design)
                    for key in ('delta', 'sham', 'suppressed')}
        measures['fraction_trials_with_different_count'] = estimate(np.stack([
            effect['windows'][fixed_window]['affected_trial_fraction'] for effect in raw]), design)
        by_route[route] = measures
    direct, relay = ROUTES
    paired = np.stack([rate_per_hz(graph['effects'][direct], window)
                       - rate_per_hz(graph['effects'][relay], window) for graph in graphs])
    difference = estimate(paired, design)
    pairs = difference['by_pair']
    difference['leave_pair_out_mean'] = ({p: np.mean([value for q, value in pairs.items() if q != p], axis=0)
                                          for p in pairs} if len(pairs) > 1 else None)
    return dict(window_ms=window, graph_count=len(graphs), pairs=design['names'], by_route=by_route,
                paired_direct_minus_relay=difference,
                cip_direct_more_negative_graphs=int(np.count_nonzero(paired[:, CIP] < -1e-12)),
                cip_direct_less_negative_graphs=int(np.count_nonzero(paired[:, CIP] > 1e-12)),
                cip_tied_graphs=int(np.count_nonzero(abs(paired[:, CIP]) <= 1e-12)))


def timecourses(graphs):
    design = hierarchical_means(graphs, n_resamples=NESTED_RESAMPLES)
    curves = {}
    for route in ROUTES:
        raw = [graph['effects'][route] for graph in graphs]
        curves[route] = dict(
            sham=estimate(np.stack([effect['sham_rate_hz'] for effect in raw]), design),
            delta=estimate(np.stack([effect['average'] / (BIN_WIDTH_MS * .001) for effect in raw]), design))
    return curves


def sham_profile(events, unit_groups, start, dt, end, n_trials, trial_weights):
    if start > PROFILE_WINDOWS_S[0, 0] or end < np.max(PROFILE_WINDOWS_S[:, 1]) - 1e-12:
        raise ValueError('Sham profile windows exceed the simulation support')
    ticks = clock_edges(PROFILE_WINDOWS_S * 1000, 0., dt, start)
    observed = unit_groups[:2]
    rates = []
    for edges in ticks:
        counts = binned_trial_counts(events, observed, n_trials, edges)[:, :, 0]
        rates.append(trial_weights @ counts / ((edges[1] - edges[0]) * dt))
    return np.stack(rates)


def adequacy(sham, recorded, criteria):
    """Keep all adequacy quantities in Hz and all failures in the report."""
    def primary(a):
        return np.asarray(a)[PRIMARY_PROFILE_INDEX]

    def early(a):
        return np.asarray(a)[EARLY_PROFILE_SLICE]

    def rmse(a):
        return np.sqrt(np.mean(np.square(a), axis=0))

    # The route contrast concerns CIP. V3A is reported as a source-side check.
    difference = sham[ROUTES[0]] - sham[ROUTES[1]]
    between_primary = abs(primary(difference))
    between_early = rmse(early(difference))
    between_pass = (between_primary[CIP] <= criteria['between_routes_primary_hz'] + 1e-10
                    and between_early[CIP] <= criteria['between_routes_early_curve_rmse_hz'] + 1e-10)
    primary_limit = np.maximum(criteria['within_recording_primary_floor_hz'],
                               criteria['within_recording_primary_fraction'] * primary(recorded))
    early_limit = np.maximum(criteria['within_recording_early_curve_floor_hz'],
                             criteria['within_recording_early_curve_fraction'] * early(recorded).mean(axis=0))
    within = {}
    for route, modeled in sham.items():
        error = modeled - recorded
        primary_error = abs(primary(error))
        early_error = rmse(early(error))
        within[route] = dict(primary_absolute_error_hz=primary_error, early_curve_rmse_hz=early_error,
                             primary_pass_by_area=primary_error <= primary_limit + 1e-10,
                             early_pass_by_area=early_error <= early_limit + 1e-10)
    passes = [value['primary_pass_by_area'] & value['early_pass_by_area'] for value in within.values()]
    within_pass = np.all(passes, axis=0)
    return dict(comparable=bool(between_pass and within_pass[CIP]), between_routes_pass=bool(between_pass),
                between_routes_primary_difference_hz=between_primary, between_routes_early_curve_rmse_hz=between_early,
                within_recording_pass_by_area=within_pass, within_recording_primary_limit_hz=primary_limit,
                within_recording_early_curve_limit_hz=early_limit, within_recording=within)


def score_case(path, criteria):
    with np.load(path, allow_pickle=False) as raw:
        pair, fold, graph = str(raw['pair']), int(raw['fold']), int(raw['graph'])
        onset, duration = float(raw['onset_s']), float(raw['duration_s'])
        amplitude = float(raw['amplitude_pa'])
        dt, start, end = [float(raw[k + '_s']) for k in ('dt', 'start', 'end')]
        np.testing.assert_allclose(onset + np.asarray(MAIN_WINDOW_MS) * .001, PROFILE_WINDOWS_S[2], atol=1e-12, rtol=0.)
        np.testing.assert_allclose(duration, .020, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(raw['profile_windows_s'], PROFILE_WINDOWS_S, atol=1e-12, rtol=0.)
        n_trials = len(raw['sim_conditions'])
        if n_trials == 0:
            raise ValueError('No simulated trial conditions in the matched archive')
        weights = balanced_weights(*(raw['sim_' + name] for name in ('conditions', 'groups', 'weights')))
        area, inhibitory = raw['area'], raw['inhibitory'].astype(bool)
        units = np.arange(len(area))
        observed = np.isin(units, raw['readout_indices'])
        projector = np.isin(units, raw['source_projector_units'])
        perturbed = np.isin(units, raw['perturbation_units'])
        memberships = np.stack((observed & (area == 0), observed & (area == 1),
                                observed & (area == 1) & ~inhibitory, projector))
        if np.any(~memberships.any(axis=1)) or np.any(projector & (inhibitory | observed | (area != 1))):
            raise ValueError('An expected observed or projector population is missing')
        np.testing.assert_array_equal(perturbed, memberships[2] | memberships[3],
                                      err_msg='Unexpected V3A suppression units')
        delays = dict(zip(map(str, raw['channel_names']), raw['channel_delays_s'], strict=True))
        observed_source = memberships[1] | memberships[3]
        effects, sham, source_events, parameters = {}, {}, None, {}
        for route, channels in zip(ROUTES, ROUTE_CHANNELS, strict=True):
            events = [tuple(raw[f'{route}_{arm}_spike_{key}'] for key in ('step', 'trial', 'unit'))
                      for arm in ('sham', 'suppress')]
            source = [np.stack(record)[:, observed_source[record[2]]] for record in events]
            if source_events is None:
                source_events = source
            else:
                for actual, expected in zip(source, source_events, strict=True):
                    np.testing.assert_array_equal(actual, expected, err_msg=f'V3A source changed across routes: {route}')
            effects[route] = native_profiles(events, memberships, start, dt, end, onset, n_trials,
                                              weights, channels, delays)
            sham[route] = sham_profile(events[0], memberships, start, dt, end, n_trials, weights)
            np.testing.assert_allclose(sham[route], raw[f'{route}_sham_profile_hz'], rtol=0., atol=2e-8,
                                       err_msg=f'Archived sham profile differs from the raw spike recount: {route}')
            main_from_perturbation = rate_per_hz(effects[route], MAIN_WINDOW_MS, field='sham')[:2]
            np.testing.assert_allclose(sham[route][PRIMARY_PROFILE_INDEX], main_from_perturbation, rtol=0., atol=1e-10)
            parameters[route] = raw[f'{route}_fit_parameters'].copy()
        recorded = {split: raw[f'recording_{split}_profile_hz'].copy() for split in ('train', 'outer')}
        for split, rates in recorded.items():
            if rates.shape != (len(PROFILE_WINDOWS_S), 2) or not np.isfinite(rates).all() or np.any(rates < 0.):
                raise ValueError(f'Malformed recorded {split} sham profile')
        details = {key: int(raw[key]) for key in ('graph_seed', 'simulation_seed')}
        recording_rows = raw['outer_recording_rows'].copy()
        if recording_rows.ndim != 1 or len(np.unique(recording_rows)) != len(recording_rows):
            raise ValueError('Held-out recording row list has duplicated or invalid entries')
    return dict(pair=pair, fold=fold, graph=graph, n_trials=n_trials, onset_s=onset, duration_s=duration,
                amplitude_pa=amplitude, **details, effects=effects, sham_profile_hz=sham,
                recording_profile_hz=recorded, outer_recording_rows=recording_rows, fitted_parameters=parameters,
                adequacy=adequacy(sham, recorded['outer'], criteria))


def verify_frozen_calibration(run_dir, config, records, fingerprints):
    provenance = run_dir / 'execution_provenance.json'
    if json.loads(provenance.read_text()) != config:
        raise ValueError('The held-out manifest differs from its precommitted configuration')
    signature = digest(provenance)
    fingerprints[str(provenance.resolve())] = signature
    fit_weights = np.asarray(config['calibration']['weights_squared'])
    report = {}
    for pair in sorted({r['pair'] for r in records}):
        graphs = [row for row in records if row['pair'] == pair]
        rows, training_curves = {}, {}
        for route in ROUTES:
            path = run_dir / f'{pair.replace("/", "_")}_{route}_fit.json'
            fit = json.loads(path.read_text())
            fingerprints[str(path.resolve())] = digest(path)
            if (fit['signature'], fit['pair'], fit['route']) != (signature, pair, route):
                raise ValueError(f'Calibration provenance differs: {path}')
            reference = np.asarray(fit['recording_train_profile_hz'])
            candidates = fit['candidates']
            losses = [float(fit_weights @ np.square(np.asarray(c['profile_hz'])[:, CIP] - reference[:, CIP]))
                      for c in candidates]
            np.testing.assert_allclose(losses, [row['loss'] for row in candidates], atol=1e-8, rtol=0.)
            selected = fit['selected']
            if selected not in candidates or selected['loss'] > min(c['loss'] for c in candidates) + 1e-10:
                raise ValueError(f'Training did not select the minimum sham objective: {path}')
            for graph in graphs:
                if (graph['graph_seed'] == int(fit['calibration_graph_seed'])
                        or graph['simulation_seed'] == int(fit['calibration_noise_seed'])
                        or np.intersect1d(graph['outer_recording_rows'], fit['training_recording_rows']).size):
                    raise ValueError(f'Calibration and held-out draws or rows overlap: {path}')
                np.testing.assert_array_equal(graph['fitted_parameters'][route], fit['selected']['parameters'])
                np.testing.assert_array_equal(graph['recording_profile_hz']['train'], reference)
            training_curves[route] = np.asarray(fit['selected']['profile_hz'])
            rows[route] = dict(initial_train_loss=losses[0], selected_train_loss=min(losses), n_candidates=len(candidates),
                               selected_parameters=fit['selected']['parameters'])
        report[pair] = dict(route_fits=rows, sham_profile_hz=training_curves,
                            adequacy=adequacy(training_curves, reference, config['match_criteria']))
    return report


def render(summary, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.1, 7.6), layout='constrained')
    sham, cip, paired, source = axes.flat
    centers = BIN_EDGES_MS[:-1] + BIN_WIDTH_MS / 2
    early_centers = 500 * (EARLY_EDGES_S[1:] + EARLY_EDGES_S[:-1])
    sham.plot(early_centers, summary['sham_correspondence']['real_outer_mean_hz'][EARLY_PROFILE_SLICE, CIP],
              color='#263c4c', lw=1.8, ls='--', label='Recording')
    for route, label, color in zip(ROUTES, ROUTE_LABELS, COLORS, strict=True):
        sham_baseline = summary['sham_correspondence']['sham_mean_hz'][route][EARLY_PROFILE_SLICE, CIP]
        sham.plot(early_centers, sham_baseline, color=color, lw=2, label=label)
        branch = summary['timecourse_all'][route]
        descriptor = branch['delta']
        cip.plot(centers, descriptor['mean'][CIP], color=color, lw=2)
        cip.fill_between(centers, *descriptor['resample_interval'][:, CIP], color=color, alpha=.13)

    sham.axvspan(*(PROFILE_WINDOWS_S[PRIMARY_PROFILE_INDEX] * 1000), color='#9db8c6', alpha=.18)
    sham.set(title='CIP sham firing rate and recorded reference', xlabel='Time from visual onset (ms)', ylabel='Hz')
    cip.axvspan(*MAIN_WINDOW_MS, color='#9db8c6', alpha=.18)
    cip.set(title='CIP suppression response relative to sham', xlabel='Time from suppression onset (ms)', ylabel='Hz')

    graph_rows = summary['graphs']
    pairs = sorted({row['pair'] for row in graph_rows})
    for k, pair in enumerate(pairs):
        draws = [row for row in graph_rows if row['pair'] == pair]
        offsets = np.linspace(-.15, .15, len(draws)) if len(draws) > 1 else [0.]
        for graph, offset in zip(draws, offsets, strict=True):
            included = graph['adequacy']['comparable']
            left, right = [rate_per_hz(graph['effects'][route], MAIN_WINDOW_MS)[CIP] for route in ROUTES]
            paired.scatter(k + offset, left - right, s=43, linewidths=1.1, marker='o',
                           edgecolor='#1e7287' if included else '#9d4e42',
                           facecolor='#1e7287' if included else 'white', zorder=4)
    paired.set(title=f'Direct minus relay at 10–25 ms · {summary["comparable_graphs"]}/{len(graph_rows)} sham-comparable',
               ylabel='ΔCIP contrast (Hz)', xticks=np.arange(len(pairs)),
               xticklabels=[p.replace('_', ' ') for p in pairs])
    paired.text(.98, .91, 'Filled: passes sham check. Open: fails.', transform=paired.transAxes,
                color='#5b6771', fontsize=9, ha='right', va='top')

    for j, (route, color) in enumerate(zip(ROUTES, COLORS, strict=True)):
        estimate_ = summary['source_all']['by_route'][route]['delta']
        values = estimate_['mean'][2:]
        bounds = estimate_['resample_interval'][:, 2:]
        x = np.arange(2) + .22 * (j - 1)
        source.vlines(x, *bounds, color=color, lw=1.4)
        source.scatter(x, values, color=color, s=35)
    source.set(title='V3A engagement during the 0–20 ms pulse', ylabel='Δ firing rate (Hz)', xticks=(0, 1),
               xticklabels=('Observed excitatory', 'Projector excitatory'))

    for ax in axes.flat:
        if ax is not sham:
            ax.axhline(0, color='#87919a', lw=.8, zorder=1)
        ax.spines[['right', 'top']].set_visible(False)
        ax.grid(axis='y', alpha=.19)
        ax.set_axisbelow(True)
    fig.suptitle('V3A suppression on held-out network draws', fontsize=15, weight='semibold')
    fig.legend(*sham.get_legend_handles_labels(), loc='outside lower center', ncol=3, frameon=False)
    fig.savefig(target, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=OUT)
    parser.add_argument('--output-dir', type=Path, default=DIAG)
    args = parser.parse_args()
    inventory = args.input_dir / 'manifest.json'
    const = json.loads(inventory.read_text())
    if const['status'] != 'complete' or tuple(const['config']['routes']) != ROUTES:
        raise ValueError('The sham-matched simulation sweep or its route inventory is incomplete')
    criteria = const['config']['match_criteria']
    fingerprints = {str(inventory.resolve()): digest(inventory)}
    records = [score_case(verify(args.input_dir / name, checksum, fingerprints), criteria)
               for name, checksum in sorted(const['raw_sha256'].items())]
    identities = {(g['pair'], g['fold'], g['graph']) for g in records}
    pairs = sorted({g['pair'] for g in records})
    if len(records) != 8 or len(pairs) != 4 or identities != {(p, 0, g) for p in pairs for g in (0, 1)}:
        raise ValueError('The held-out experiment requires two draws for each of four recording pairs')
    for key in ('onset_s', 'duration_s', 'amplitude_pa', 'n_trials'):
        if len({r[key] for r in records}) != 1:
            raise ValueError(f'Exposure differs between graph archives: {key}')
    for seed_key in ('graph_seed', 'simulation_seed'):
        if len({r[seed_key] for r in records}) != len(records):
            raise ValueError(f'Seed reuse between held-out records: {seed_key}')
    calibration = verify_frozen_calibration(args.input_dir, const['config'], records, fingerprints)
    calibration_count = sum(route['n_candidates'] for pair in calibration.values() for route in pair['route_fits'].values())
    if calibration_count != const['calibration_runs']:
        raise ValueError('Calibration count differs from the checkpoint inventory')

    comparisons = {}
    for pair in pairs:
        rows = [record for record in records if record['pair'] == pair]
        np.testing.assert_array_equal(rows[0]['outer_recording_rows'], rows[1]['outer_recording_rows'],
                                      err_msg=f'Holdout recording rows differ for {pair}')
        for split in ('train', 'outer'):
            np.testing.assert_array_equal(rows[0]['recording_profile_hz'][split], rows[1]['recording_profile_hz'][split],
                                          err_msg=f'Recording profiles differ for {pair}')
        real = rows[0]['recording_profile_hz']['outer']
        sham = {route: np.mean([r['sham_profile_hz'][route] for r in rows], axis=0) for route in ROUTES}
        comparisons[pair] = adequacy(sham, real, criteria)
    included = [record for record in records if record['adequacy']['comparable']]
    between_only = [record for record in records if record['adequacy']['between_routes_pass']]
    primary = graph_estimates(included, MAIN_WINDOW_MS)
    if not included:
        distinction = 'classification_withheld_no_sham_comparable_graphs'
    elif len(included) < len(records):
        distinction = 'exploratory_on_sham_comparable_subset_only'
    elif primary['cip_direct_more_negative_graphs'] == len(included):
        distinction = 'direct_more_negative_on_all_sham_comparable_graphs'
    elif primary['cip_direct_less_negative_graphs'] == len(included):
        distinction = 'relay_more_negative_on_all_sham_comparable_graphs'
    else:
        distinction = 'inconsistent_direction_across_sham_comparable_graphs'
    design = hierarchical_means(records, n_resamples=NESTED_RESAMPLES)
    sham = dict(criteria=criteria, per_pair_averages=comparisons,
                real_outer_mean_hz=np.einsum('g,gwa->wa', design['point'], [r['recording_profile_hz']['outer'] for r in records]),
                sham_mean_hz={route: np.einsum('g,gwa->wa', design['point'], [r['sham_profile_hz'][route] for r in records])
                              for route in ROUTES},
                between_routes_passing_graphs=len(between_only),
                against_recording_passing_graphs_by_area=np.sum([r['adequacy']['within_recording_pass_by_area'] for r in records], axis=0),
                pair_average_pass_count=sum(row['comparable'] for row in comparisons.values()))
    summary = dict(status='complete', population_names=GROUPS, routes=ROUTES, graphs=records,
                   pairs=pairs, graph_count=len(records), comparable_graphs=len(included),
                   route_distinction=distinction, sham_correspondence=sham, calibration=calibration,
                   endpoint_main_all=graph_estimates(records, MAIN_WINDOW_MS),
                   endpoint_main_qualified=primary,
                   endpoint_main_between_routes_gate=graph_estimates(between_only, MAIN_WINDOW_MS),
                   endpoint_secondary_all=graph_estimates(records, SECONDARY_WINDOW_MS),
                   endpoint_secondary_qualified=graph_estimates(included, SECONDARY_WINDOW_MS),
                   timecourse_all=timecourses(records), source_all=graph_estimates(records, SOURCE_WINDOW_MS),
                   scope=('The recording reference is the matching unperturbed test block from the existing data. '
                          'The held-out seeds change the network and its simulation noise. The recording pair stays fixed. '
                          'V3A-only suppression and its sham share simulator conditions and noise; effects use paired counts. '
                          'The reported intervals resample existing recording pairs and their graph draws. '
                          'Perturbation effects have only been measured in simulation.'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    image, output = args.output_dir / 'v3a_matched.png', args.output_dir / 'summary.json'
    render(summary, image)
    output.write_text(json.dumps(summary, indent=2, default=jsonable, allow_nan=False) + '\n')
    sources = [Path(__file__).resolve(), Path(__file__).with_name('mechanistic_v3a_perturbation_visual.py').resolve(),
               Path(__file__).with_name('mechanistic_factorial_timing_report.py').resolve()]
    details = dict(status='complete', source_sha256={str(p): digest(p) for p in sources},
                   input_sha256=fingerprints, artifact_sha256={p.name: digest(p) for p in (image, output)},
                   validation=dict(status='PASS', graphs=len(records), pair_count=len(pairs),
                                   independently_recounted_simulated_arms=len(records) * len(ROUTES) * 2))
    (args.output_dir / 'manifest.json').write_text(json.dumps(details, indent=2) + '\n')
    print(json.dumps(dict(comparable_graphs=len(included), pair_average_pass_count=sham['pair_average_pass_count'],
                          route_distinction=distinction, all_direct_minus_relay_hz=summary['endpoint_main_all'][
                              'paired_direct_minus_relay']['mean'][CIP]), default=jsonable), flush=True)


if __name__ == '__main__':
    main()
