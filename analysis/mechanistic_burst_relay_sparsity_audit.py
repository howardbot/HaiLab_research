"""Recount timing and route exposure for the fixed-budget relay comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mechanistic_burst_initiation_stability import FITS, N_CONDITIONS, unpack_trains
from mechanistic_burst_relay_audit import route_audit
from mechanistic_doublet_native_structure import ROOT, TICK_HZ, load_recording
from mechanistic_recovery_latency_native import verify_archive, write
from mechanistic_slow_recovery_diagnostics import json_nonfinite
from mechanistic_transfer_background_experiment import TEST_SEED_OFFSET


PREVIOUS = ROOT / 'results' / 'simulation_network' / 'mechanistic_burst_relay'
OUT = PREVIOUS.with_name('mechanistic_burst_relay_sparsity')
NEW = ('sparse_strong', 'broad_weak', 'weak_forward', 'silent_forward')
ARMS = ('recorded', 'equal_charge_state', 'fast_packet', 'relay_packet', *NEW)
SEED = 20261204


def count_events(trials, layout, area, hz, lag):
    """Count complete same-unit outcomes and same-area spikes at the anchor lag."""
    condition, group, weights = layout
    two, five, eight, end = (round(hz * t) for t in (.002, .005, .008, .500))
    left, right = np.rint(np.asarray(lag) * hz / 1000.).astype(int)
    tables = np.zeros((N_CONDITIONS, 2, 10))
    n_units = np.bincount(area, minlength=2)
    indices = [np.flatnonzero(area == region) for region in range(2)]
    peers_by_area = [[np.sort(np.concatenate([row[u] for u in members])) for members in indices] for row in trials]
    for i, row in enumerate(trials):
        contrasts = np.zeros((2, 10))
        contrasts[:, 0] = n_units / 2.
        comparable = np.flatnonzero((condition == condition[i]) & (group != group[i]))
        other_groups = np.unique(group[comparable])
        donor_weights = np.zeros(len(comparable))
        for repeat in other_groups:
            same = group[comparable] == repeat
            mass = weights[comparable[same]]
            donor_weights[same] = mass / mass.sum() / len(other_groups)
        if not len(other_groups):
            raise ValueError('Expected another repeat in the same stimulus condition')
        for u, source in enumerate(row):
            region = area[u]
            gaps = np.diff(source)
            recorded = (source >= 0) & (source < end)
            short = (gaps >= two) & (gaps < five)
            contrasts[region, 1] += recorded.sum()
            contrasts[region, 2] += (short & recorded[:-1] & recorded[1:]).sum()
            leads = source[1:]
            complete = (leads >= 0) & (leads <= end - five)
            continuing = np.r_[short[1:], False][:len(gaps)]
            for index, mask in ((3, gaps >= eight), (5, short)):
                use = complete & mask
                contrasts[region, index:index + 2] += (use.sum(), (use & continuing).sum())
            anchors = leads[(gaps >= eight) & (leads >= 0) & (leads <= end - eight)]
            if not len(anchors):
                continue
            lo = anchors + left
            hi = anchors + right

            def peer_spikes(trial):
                population = peers_by_area[trial][region]
                source = trials[trial][u]
                return (np.searchsorted(population, hi) - np.searchsorted(population, lo)
                        - np.searchsorted(source, hi) + np.searchsorted(source, lo)).sum()

            observed = peer_spikes(i)
            control = sum(fraction * peer_spikes(donor) for donor, fraction in zip(comparable, donor_weights, strict=True))
            contrasts[region, 7:] += len(anchors) * (n_units[region] - 1), observed, control
        tables[condition[i]] += weights[i] * contrasts
    return tables


def audit_anchors(trials, hz, finish, excitatory):
    """Replay the 34 ms lockout and 8 ms history gate on the archived spike trains."""
    lockout, preceding = (round(hz * s) for s in (.034, .008))
    anchors = []
    for trial, row in enumerate(trials):
        for unit in np.flatnonzero(excitatory):
            train = row[unit]
            cooldown = -lockout
            for spike, prior in zip(train, np.r_[-np.inf, train[:-1]][:len(train)], strict=True):
                if 0 <= spike <= finish - lockout and spike - cooldown >= lockout and spike - prior >= preceding:
                    anchors.append((spike, trial, unit, prior))
                    cooldown = spike
    return anchors


def route_dose(raw, trajectories, ledger, anchors, scales, routes, charge_pc, hz, timing_config):
    """Integrate the emitted source packet up to the deadline or actual next spike."""
    weights, area = raw['weights'], raw['area']
    scales_by_unit = np.zeros((2, len(area)))
    scales_by_unit[:, routes[:, 0]] = scales
    budget = np.stack([np.bincount(area[routes[:, 0]], weights=value, minlength=2) for value in scales])
    rows = []
    for index, opportunities in enumerate((anchors, ledger)):
        trial, source = opportunities[:, 1:3].T
        dose = scales_by_unit[index, source]
        rows.extend(np.bincount(area[source], weights=weights[trial] * value, minlength=2)
                    for value in (np.ones_like(dose), dose > 0, charge_pc * dose))
    width = round(.004 * hz)
    samples = np.sin(np.pi * (np.arange(width) + .5) / width) ** 2
    integral = charge_pc * np.r_[0., np.cumsum(samples) / samples.sum()]
    delay, deadline = (round(hz * t) for t in (timing_config['return_delay_s'], .005))
    source_tick, sources_trial, sources_unit, _, peer_tick = ledger[scales_by_unit[1, ledger[:, 2]] > 0.].T
    source_weight = weights[sources_trial]
    command_weight = source_weight * scales_by_unit[1, sources_unit]
    exposure_area = area[sources_unit]
    arrival = peer_tick + delay
    remaining = source_tick + deadline - arrival
    horizon = remaining.copy()
    for i, (tick, trial, source) in enumerate(zip(source_tick, sources_trial, sources_unit, strict=True)):
        train = trajectories[trial][source]
        j = np.searchsorted(train, tick, side='right')
        if j < len(train):
            horizon[i] = min(horizon[i], train[j] - arrival[i])
    before_five, limited, possible, weighted_latency = (np.bincount(exposure_area, weights=value, minlength=2)
        for value in (command_weight * integral[np.clip(remaining, 0, width)], command_weight * integral[np.clip(horizon, 0, width)],
                      source_weight * (horizon > 0), command_weight * (arrival - source_tick) * 1000. / hz))
    return np.stack((*rows, before_five)), budget, np.stack((limited, possible, weighted_latency))


def inspect_graph(raw, item, prior, native, config, timing_config):
    layout = [raw[key] for key in ('conditions', 'groups', 'weights')]
    dt = raw['dt_s'].item()
    hz = round(1. / dt)
    onset, finish = (round(hz * t) for t in (-raw['start_s'].item(), raw['end_s'].item()))
    area, allowed, routes = raw['area'], ~raw['inhibitory'], raw['relay_routes']
    for key in ('area', 'inhibitory', 'seed', 'conditions', 'groups', 'weights'):
        np.testing.assert_array_equal(raw[key], prior[key])
    allowed_units = np.flatnonzero(allowed)
    np.testing.assert_array_equal(np.sort(routes[:, 0]), allowed_units)
    np.testing.assert_array_equal(np.sort(routes[:, 1]), allowed_units)
    if np.any((routes[:, 0] == routes[:, 1]) | (area[routes[:, 0]] != area[routes[:, 1]])):
        raise ValueError('Expected routes between distinct allowed units within the same area')
    np.testing.assert_array_equal(routes, prior['relay_routes'])
    np.testing.assert_allclose(raw['condition_counts_recorded'], native, rtol=1e-12, atol=1e-9)
    tables, doses, extras = {}, {}, {}
    for arm in NEW:
        trains = unpack_trains(raw, arm)
        anchors = raw[f'{arm}_anchors'].copy()
        anchors[:, 3] = np.maximum(anchors[:, 3], 0)
        anchors[:, (0, 3)] -= onset
        expected = [(t, tr, u, previous if np.isfinite(previous) else -onset)
                    for t, tr, u, previous in audit_anchors(trains, hz, finish, allowed)]
        np.testing.assert_array_equal(sorted(map(tuple, anchors)), sorted(expected))
        ledger = route_audit(trains, anchors, routes, hz, timing_config)
        observed = raw[f'{arm}_relay_spikes'].copy()
        observed[:, (0, 4)] -= onset
        np.testing.assert_array_equal(sorted(map(tuple, ledger)), sorted(map(tuple, observed)))
        scales = raw[f'{arm}_route_scales']
        if arm in ('weak_forward', 'silent_forward'):
            forward = config['weak_forward_fraction'] if arm == 'weak_forward' else 0.
            np.testing.assert_array_equal(scales, np.broadcast_to(np.array([[forward], [1.]]), scales.shape))
        elif arm == 'sparse_strong':
            np.testing.assert_array_equal(scales[0], scales[1])
            np.testing.assert_array_equal(np.unique(scales), [0., 1.])
        else:
            np.testing.assert_array_equal(scales[0], scales[1])
            for region in range(2):
                if len(np.unique(scales[:, area[routes[:, 0]] == region])) != 1:
                    raise ValueError('Expected the same scale for all weak routes within a given area')
        dose, budget, extra = route_dose(raw, trains, ledger, anchors, scales, routes, config['charge_pc'], hz, timing_config)
        if item is not None:
            np.testing.assert_allclose(dose, item['charge'][arm], atol=1e-8, rtol=1e-12)
            np.testing.assert_allclose(budget, item['budget'][arm], rtol=1e-12)
        tables[arm] = count_events(trains, layout, area, hz, config['lag_ms'])
        np.testing.assert_allclose(tables[arm], raw[f'condition_counts_{arm}'], atol=1e-9, rtol=1e-12)
        doses[arm], extras[arm] = dose, extra
    if item is not None:
        np.testing.assert_allclose(item['budget']['sparse_strong'], item['budget']['broad_weak'], rtol=1e-12)
    return tables, doses, extras


def index_case(source):
    return {(item['pair'], item['fold'], graph['graph']): graph for item in source['records'] for graph in item['graphs']}


def first_natural_return(raw, baseline, timing_config):
    """Compare an initially identical source before the first naturally gated return."""
    hz = round(1. / raw['dt_s'].item())
    delay = round(hz * timing_config['return_delay_s'])
    two, five = (round(hz * t) for t in (.002, .005))
    area, weights, conditions = (raw[key] for key in ('area', 'weights', 'conditions'))
    ledger = raw['silent_forward_relay_spikes']
    earliest = np.full(len(weights), np.iinfo(np.int32).max, dtype=int)
    np.minimum.at(earliest, ledger[:, 1], ledger[:, 4] + delay)
    sides = ((baseline, 'equal_charge_state'), (raw, 'silent_forward'))
    events = [tuple(data[f'{arm}_{key}'] for key in ('spike_step', 'spike_trial', 'spike_unit')) for data, arm in sides]
    prefix = []
    for event in events:
        step, trial, _ = event
        keep = step <= earliest[trial]
        prefix.append(tuple(column[keep] for column in event))
    for left, right in zip(*prefix, strict=True):
        np.testing.assert_array_equal(left, right)
    trains = [unpack_trains(data, arm) for data, arm in sides]
    onset = round(-raw['start_s'].item() * hz)
    result = np.zeros((N_CONDITIONS, 2, 2, 2))
    for source, trial, unit, _, peer in ledger[ledger[:, 4] + delay == earliest[ledger[:, 1]]]:
        tick = source - onset
        later = []
        for trajectories in trains:
            stamps = trajectories[trial][unit]
            index = np.searchsorted(stamps, tick, side='right')
            if not index or stamps[index - 1] != tick:
                raise ValueError('Source spike missing from matched natural-return trajectory')
            later.append(stamps[index] if index < len(stamps) else np.inf)
        if later[0] + onset <= peer + delay:
            continue
        for side, next_spike in enumerate(later):
            result[conditions[trial], side, area[unit]] += weights[trial] * np.array([1, two <= next_spike - tick < five])
    return result


def archive_data(pair, records, prior_graphs, source, timing_config):
    sessions = [load_recording(label) for label in pair.split('/')]
    for data, *_ in sessions:
        np.testing.assert_equal(data['sha256'], source['config']['mat_sha256'][f"{data['name']}.mat"])
    area = np.repeat((0, 1), tuple(len(data['labels']) for data, *_ in sessions))
    total = {arm: 0 for arm in ARMS}
    doses, extras = ({arm: 0 for arm in NEW} for _ in range(2))
    native_folds, matched_natural = [], []
    for record in sorted(records, key=lambda item: item['fold']):
        fold = record['fold']
        fit_path = FITS / f'{pair.replace("/", "_")}_fold{fold}_fit.npz'
        with np.load(fit_path, allow_pickle=False) as fit:
            n_ids = fit['test_rows']
            layout = [fit[f'real_{key}'] for key in ('conditions', 'groups', 'weights')]
            trials = [sessions[0][1][i] + sessions[1][1][i] for i in n_ids]
            native = count_events(trials, layout, area, TICK_HZ, source['config']['lag_ms'])
            native_folds.append(native.sum(axis=0))
            total['recorded'] += native
            for item in record['graphs']:
                graph = item['graph']
                previous = prior_graphs[pair, fold, graph]
                path = Path(item['raw_path'])
                prior_path = Path(previous['raw_path'])
                baseline_path = Path(previous['prior_raw_path'])
                verify_archive(path, item['raw_sha256'])
                verify_archive(prior_path, previous['raw_sha256'])
                verify_archive(baseline_path, previous['prior_raw_sha256'])
                with (np.load(path, allow_pickle=False) as raw, np.load(prior_path, allow_pickle=False) as prior,
                      np.load(baseline_path, allow_pickle=False) as baseline):
                    np.testing.assert_equal(raw['pair'].item(), pair)
                    np.testing.assert_array_equal([raw['fold'].item(), raw['graph'].item(), raw['seed'].item()],
                                                  [fold, graph, fit['test_seeds'][graph] + TEST_SEED_OFFSET])
                    np.testing.assert_array_equal(area, raw['area'])
                    for key in ('conditions', 'groups', 'weights'):
                        np.testing.assert_array_equal(raw[key], fit[f'sim_{key}'])
                    metrics, measured, extra = inspect_graph(raw, item, prior, native, source['config'], timing_config)
                    matched_natural.append(first_natural_return(raw, baseline, timing_config))
                    for arm, inherited in (('equal_charge_state', baseline), ('fast_packet', baseline), ('relay_packet', prior)):
                        sim_layout = [raw[key] for key in ('conditions', 'groups', 'weights')]
                        hz = round(1. / inherited['dt_s'].item())
                        recounted = count_events(unpack_trains(inherited, arm), sim_layout, area, hz, source['config']['lag_ms'])
                        np.testing.assert_allclose(recounted, raw[f'condition_counts_{arm}'], atol=1e-9, rtol=1e-12)
                        total[arm] += recounted
                    for arm in NEW:
                        total[arm] += metrics[arm]
                        doses[arm] += measured[arm]
                        extras[arm] += extra[arm]
    return total, doses, extras, native_folds, sum(matched_natural)


def score(census):
    n, spikes, short, entry, entry_hits, repeat, repeat_hits, peers, observed, shifted = np.moveaxis(census, -1, 0)
    return dict(short_rate=short / n, spike_rate=spikes / n, entry_probability=entry_hits / entry,
                repeat_probability=repeat_hits / repeat, peer_excess=1000. * (observed - shifted) / peers)


def compare(total, native_folds, target, bootstrap):
    all_scores = {arm: score(np.einsum('dc,cak->dak', bootstrap, table)) for arm, table in total.items()}
    real = all_scores['recorded']
    key = ('short_rate', 'peer_excess')
    reference_folds = score(np.stack(native_folds))
    envelope = {k: [reference_folds[k].min(axis=0), reference_folds[k].max(axis=0)] for k in key}
    statistics = {}
    for arm, scores in all_scores.items():
        for name, values in scores.items():
            np.testing.assert_allclose(values[0], target['points'][arm][name], atol=1e-9, rtol=1e-12)
        if arm == 'recorded':
            continue
        error = {k: np.abs(scores[k] - real[k]) for k in key}
        ranking = {}
        joint_reference = []
        for reference in ('equal_charge_state', 'fast_packet'):
            other = all_scores[reference]
            better = [error[k] < np.abs(other[k] - real[k]) for k in key]
            joint = np.logical_and(*better)
            joint_reference.append(joint)
            ranking[reference] = dict(both_errors_smaller=joint[0], share_condition_draws=joint[1:].mean(axis=0))
        beats_both = np.logical_and(*joint_reference)
        ranking['both_references'] = dict(both_errors_smaller=beats_both[0], share_condition_draws=beats_both[1:].mean(axis=0))
        inside = [(scores[k][0] >= envelope[k][0]) & (scores[k][0] <= envelope[k][1]) for k in key]
        statistics[arm] = dict(points={k: v[0] for k, v in scores.items()}, compare_to=ranking,
                               both_within_native_four_fold_range=np.logical_and(*inside),
                               error={k: error[k][0] for k in key})
    return statistics, envelope


def natural_effect(table, bootstrap):
    samples = np.einsum('dc,carm->darm', bootstrap, table)
    opportunities, hits = np.moveaxis(samples, -1, 0)
    rate = hits / opportunities
    effect = rate[:, 1] - rate[:, 0]
    return dict(arms=('equal_charge_state', 'silent_forward'), opportunities=opportunities[0], hits=hits[0],
                difference=effect[0], percentile95=np.percentile(effect[1:], (2.5, 97.5), axis=0).T)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=OUT / 'summary.json')
    parser.add_argument('--output', type=Path, default=OUT / 'independent_audit.json')
    args = parser.parse_args()
    payload = args.summary.read_bytes()
    source = json.loads(payload)
    if source['status'] != 'complete' or len(source['records']) != 16:
        raise ValueError('Expected a complete four-pair report')
    previous_path = PREVIOUS / 'summary.json'
    verify_archive(previous_path, source['config']['previous_sha256'])
    previous = json.loads(previous_path.read_bytes())
    old_graphs = index_case(previous)
    rng = np.random.default_rng(SEED)
    blocks = rng.multinomial(N_CONDITIONS, np.full(N_CONDITIONS, 1. / N_CONDITIONS), size=source['draws'])
    bootstrap = np.vstack((np.ones(N_CONDITIONS), blocks))
    pairs = {}
    for pair, target in source['pairs'].items():
        selected = [row for row in source['records'] if row['pair'] == pair]
        np.testing.assert_array_equal(sorted(item['fold'] for item in selected), [0, 1, 2, 3])
        for item in selected:
            np.testing.assert_array_equal(sorted(graph['graph'] for graph in item['graphs']), [0, 1])
        total, dose, extra, reference_folds, matched = archive_data(pair, selected, old_graphs, source, previous['config'])
        arms, envelope = compare(total, reference_folds, target, bootstrap)
        for arm in NEW:
            np.testing.assert_allclose(dose[arm], target['dose'][arm], atol=1e-8, rtol=1e-12)
        ratios = np.divide(dose['sparse_strong'], dose['broad_weak'], where=dose['broad_weak'] > 0.,
                           out=np.full_like(dose['sparse_strong'], np.nan))
        pairs[pair] = dict(arms=arms, recorded_four_fold_range=envelope, dose=dose, sparse_divided_by_broad=ratios,
                           first_matched_natural_return=natural_effect(matched, bootstrap),
                           return_before_next_or_five={arm: d[0] / dose[arm][0] for arm, d in extra.items()},
                           return_times_in_window={arm: d[1] for arm, d in extra.items()},
                           mean_return_latency_ms={arm: d[2] * source['config']['charge_pc'] / dose[arm][5]
                                                   for arm, d in extra.items()})
        print(f'Verified raw spike timing, dose and paired summary for {pair}', flush=True)
    report = dict(summary_sha256=hashlib.sha256(payload).hexdigest(), pairs=pairs, draws=source['draws'],
                  dose_rows=source['dose_rows'], area_order=['CIP', 'V3A'],
                  scope='Joint improvement requires smaller absolute errors in both marginal short-gap rate and '
                        'same-area peer timing excess. Native four-fold range is descriptive. Dose before the next '
                        'spike or five milliseconds measures the model source current command per admission.')
    write(args.output, json_nonfinite(report))
    print(args.output)


if __name__ == '__main__':
    main()
