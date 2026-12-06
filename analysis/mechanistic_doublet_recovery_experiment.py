"""Compare source-cell and matched within-area delayed drive after fast pairs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_inward_experiment as prior
import mechanistic_doublet_recovery_model as engine


phase, previous, timing, design, burst, quiet = (prior.phase, prior.previous, prior.timing, prior.design,
                                                  prior.burst, prior.quiet)
inhibitory, postspike = prior.inhibitory, prior.postspike
feedback = prior.prior
OUT = prior.OUT.with_name('mechanistic_doublet_recovery')
BASE = engine.BASE
ARMS = (BASE, *engine.MODES)
GUARDS = {**prior.GUARDS, 'early_probability_error': .04}


def fractions(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0.)


def train_selection(graphs, context, layout, recorded, native, weights, area):
    p = context[0][0]
    hz = round(1. / p.dt_s)
    target = fractions(prior.following_counts(native, weights, area, timing.TICK_HZ))
    target_pairs = feedback.doublet_profile(native, weights, area, timing.TICK_HZ)
    target_bands = inhibitory.short_rates(quiet.bands(native, weights, area, timing.TICK_HZ))
    target_units = feedback.units.profile(native, weights, area, timing.TICK_HZ)
    rows = []
    for arm in ARMS:
        graphs_scored = []
        for net, controls in graphs:
            result = engine.simulate(net, controls, *context, arm=arm)
            counts, _ = phase.prior.readout(result, p, area)
            score = phase.prior.score(recorded, phase.prior.profile(counts, *layout, area))
            spikes = burst.simulated_events(result, p, len(area))
            distribution = fractions(prior.following_counts(spikes, layout[2], area, hz))
            early_error = np.abs(distribution[:, 2] - target[:, 2])
            late_error = float(np.abs(distribution[:, 4] - target[:, 4]).mean())
            pairs = feedback.doublet_profile(spikes, layout[2], area, hz)
            total = inhibitory.short_rates(quiet.bands(spikes, layout[2], area, hz))
            ultra, excess = np.abs(total - target_bands).mean(axis=0)
            unit_score = feedback.units.compare(target_units, feedback.units.profile(spikes, layout[2], area, hz), area)
            graphs_scored.append(dict(score, **unit_score, ultra_mae=ultra, excess_mae=excess,
                                      pair_error=np.abs(np.asarray(pairs['pair_rate']) - target_pairs['pair_rate']).tolist(),
                                      early_probability_error=early_error.tolist(), late_probability_error=late_error,
                                      following_fraction=distribution.tolist(),
                                      sub_ms=postspike.prior.short_first(spikes, layout[2], area, hz).tolist()))
        mean = {key: np.mean([row[key] for row in graphs_scored], axis=0)
                for key in (*GUARDS, 'late_probability_error', 'sub_ms', 'following_fraction')}
        anchor = rows[0] if rows else mean
        eligible = (all(np.all(mean[key] <= np.asarray(anchor[key]) + tolerance) for key, tolerance in GUARDS.items())
                    and np.all(mean['sub_ms'] <= np.maximum(anchor['sub_ms'], postspike.prior.MAX_SUB_MS)))
        rows.append(dict(arm=arm, eligible=bool(eligible), graphs=graphs_scored,
                         **{key: value.tolist() for key, value in mean.items()}))
    return min((row for row in rows if row['eligible']), key=lambda row: row['late_probability_error'])['arm'], rows


def check_deliveries(arrays, stem, events, net, hz, onset, end_step, arm, result):
    step, trial, unit, same = burst.event_order(events)
    gap = np.diff(step)
    recorded = len(net['observed_area'])
    is_e = ~net['inhibitory'][:recorded]
    source = same & (gap >= round(.001 * hz)) & (gap < round(.002 * hz)) & (step[1:] >= onset) & is_e[unit[1:]]
    take = np.flatnonzero(source)
    order = np.lexsort((unit[take + 1], step[take + 1], trial[take + 1]))
    take = take[order]
    if arm != 'repeated_source_cell' and len(take):
        t = trial[take + 1]
        take = take[np.r_[True, t[1:] != t[:-1]]]
    scheduled = len(take)
    s, t, u = (column[take + 1] for column in (step, trial, unit))
    next_gap = np.r_[gap[1:], np.iinfo(np.int32).max] if len(gap) else gap
    followed = np.r_[same[1:], False] if len(same) else same
    delay = round(engine.DELAY_S * hz)
    in_time = s + delay <= end_step
    delivered = in_time & (~followed[take] | (next_gap[take] > delay))
    audit = result['inward_reduction']
    if (scheduled, int(delivered.sum()), int((in_time & ~delivered).sum()), int((~in_time).sum())) != tuple(
            audit['recovery_' + key] for key in ('scheduled', 'delivered', 'canceled', 'pending')):
        raise ValueError('Recovery ledger differs from the modeled source spike train')
    s, t, u = (v[delivered] for v in (s, t, u))
    keys = engine.DELIVERY_FIELDS
    expected_order = np.lexsort((u, t, s))
    for name, want in zip(keys[:3], (s, t, u), strict=True):
        np.testing.assert_array_equal(result[name], want[expected_order], err_msg=name)
    units, route = engine.same_area_permutation(net)
    expected = u[expected_order] if arm != 'same_area_partner' else units[route[np.searchsorted(units, u[expected_order])]]
    np.testing.assert_array_equal(result[keys[3]], expected, err_msg='delayed recovery routing')
    arrays.update({stem + k: result[k] for k in keys})
    return tuple(result[k] for k in keys[:3])


def run_case(job):
    case, from_inward, from_feedback, from_quiet, preparation, i_case, e_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        entry = json.loads(checkpoint.read_text())
        if entry['config'] != config:
            raise ValueError('Existing delayed-recovery checkpoint has different inputs')
        for graph in entry['graphs']:
            phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
        return entry
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        onset = round(-p.start_s * hz)
        end_step = round((p.end_s - p.start_s) * hz)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        train_reference = phase.prior.profile(data['fine_counts5ms'][train],
                                               *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = inhibitory.training_graphs(fit)
        background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
        outward = outward_case['choices']['every_spike']
        held = delayed['selected'][postspike.SOURCE_ARM]
        tau, fraction, prep = (preparation[k] for k in ('inherited_tau_s', 'retimed_fraction', 'selected'))
        if (from_inward['selected'] != 'interruption_and_feedback' or from_inward['inherited_arm'] != from_feedback['selected']
                or from_feedback['inherited_arm'] != from_quiet['selected'] or from_quiet['inherited_arm'] != prep):
            raise ValueError('Unexpected source recovery model lineage')
        inherited_arm = from_feedback['selected']
        context = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, fraction,
                   prep, from_quiet['selected'], inherited_arm)
        winner, train_scores = train_selection(training_graphs, context, train_layout, train_reference, native_train,
                                                data['weights'][train], area)
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)
        real_counts = prior.following_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        if real_counts != from_inward['real_following_counts']:
            raise ValueError('Recorded distribution differs from the frozen intervention')
        layout = design(fit, 'sim_')
        score = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(from_inward['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            old_path = prior.OUT / descriptor['raw_path']
            phase.assert_hash(old_path, descriptor['raw_sha256'])
            with np.load(old_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Comparator belongs to a different network')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                anchor = phase.snapshot(raw, f'{from_inward["selected"]}_graph{graph}_')
            if graph == 0 and fold in (0, 2):
                replay = engine.simulate(net, controls, *context, arm=BASE)
                _, replayed = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(replayed[key], anchor[key], err_msg=key)
            synth_i = net['inhibitory'][:len(area)]
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          synthetic_inhibitory=synth_i, dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s,
                          conditions=layout[0], groups=layout[1], weights=layout[2])
            starts = {}
            for arm in ARMS:
                result = anchor if arm == BASE else engine.simulate(net, controls, *context, arm=arm)
                spikes = burst.simulated_events(result, p, len(area))
                if arm != BASE:
                    feedback.prior.audit_physiology(result, net, p, held, tau, fraction, prep, outward)
                    prior.verify_triggers(spikes, synth_i, hz, result['inward_reduction'])
                    stamps = spikes[0] + onset, spikes[1], spikes[2]
                    feedback.validate_pulses(stamps, synth_i, hz, inherited_arm, end_step, result['deferred_events'])
                    starts[arm] = check_deliveries(arrays, f'{arm}_graph{graph}_', stamps, net, hz, onset, end_step, arm, result)
                rows.append(dict(score(arrays, arm, graph, result), doublets=feedback.doublet_profile(spikes, layout[2], area, hz),
                                 following_counts=prior.following_counts(spikes, layout[2], area, hz),
                                 recovery=result.get('inward_reduction')))
            for direct, partner in zip(starts['source_cell'], starts['same_area_partner'], strict=True):
                np.testing.assert_array_equal(direct, partner, err_msg='First-pair arms must deliver identical source pulses')
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    entry = dict(fold=fold, config=config, selected=winner, train=train_scores, real_following_counts=real_counts,
                 outer=rows, graphs=files)
    phase.save_json(checkpoint, entry)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    ancestry = (prior, feedback, feedback.prior, feedback.prior.prior, inhibitory, postspike, postspike.prior, burst, previous)
    paths = [module.OUT / 'summary.json' for module in ancestry]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(x['status'] != 'complete' or x['config']['recovery_manifest'] != manifest for x in reports):
        raise ValueError('Expected the complete frozen recovery lineage')
    for report in reports:
        for path, expected in report['config']['source_sha256'].items():
            phase.assert_hash(path, expected)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=GUARDS,
                  peak_pa=engine.PEAK_PA, delayed_s=engine.DELAY_S, rise_s=engine.RISE_S, decay_s=engine.DECAY_S,
                  sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)})
    indexed = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(mapping[case['fold']] for mapping in indexed), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    picked = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
              for record in records]
    overall = {}
    for arm in (*ARMS, 'selected'):
        source = picked if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        counts = np.sum([row['following_counts'] for row in rows], axis=0)
        overall[arm] = dict(postspike.mean_scores(source, arm), doublets=feedback.pool([row['doublets'] for row in rows]),
                            following_counts=counts.tolist(), following_fraction=fractions(counts).tolist(),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]))
    reference = reports[0]
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   real_following_counts=reference['real_following_counts'], real_doublets=reference['real_doublets'],
                   real_history_events_per_unit_s=reference['real_history_events_per_unit_s'],
                   following_labels=reference['following_labels'],
                   scope='Four retrospective pair-4 folds. Current arrives only if the source stays silent after the pair. '
                         'One-pulse arms match actual delivered source episodes and waveform exactly. The repeated '
                         'source-cell arm permits additional pulses and tests network-level generalization.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
