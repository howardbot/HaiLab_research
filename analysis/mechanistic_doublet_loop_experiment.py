"""Replay the frozen network with a two-leg within-area E-cell loop."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_loop_model as engine
import mechanistic_doublet_recovery_experiment as prior


phase, previous, timing, burst, design = prior.phase, prior.previous, prior.timing, prior.burst, prior.design
inward, feedback, inhibitory, postspike = prior.prior, prior.feedback, prior.inhibitory, prior.postspike
OUT = prior.OUT.with_name('mechanistic_doublet_loop')
ARMS = (prior.BASE, 'prior_selected', *engine.MODES)
PAIRED_KEYS = ('episodes', 'forward_only', 'closed_loop', 'both')


def spike_trains(events):
    step, trial, unit, _ = burst.event_order(events)
    boundaries = np.r_[0, np.flatnonzero((trial[1:] != trial[:-1]) | (unit[1:] != unit[:-1])) + 1, len(step)]
    return {(int(trial[lo]), int(unit[lo])): step[lo:hi] for lo, hi in zip(boundaries[:-1], boundaries[1:]) if lo < hi}


def audit_loop(events, result, net, onset, finish, hz, arm):
    """Reconstruct the entire forward and return ledger from emitted spikes."""
    units, rotated = engine.recovery.same_area_permutation(net)
    partner_for = dict(zip(units, units[rotated], strict=True))
    trains = spike_trains(events)
    one, two, forward, deadline, back = (round(s * hz) for s in (.001, .002, engine.FORWARD_S,
                                                               engine.RELAY_DEADLINE_S, engine.RETURN_S))
    pairs = []
    for (trial, unit), steps in trains.items():
        if unit not in partner_for:
            continue
        gaps = np.diff(steps)
        for index in np.flatnonzero((steps[1:] >= onset) & (gaps >= one) & (gaps < two)) + 1:
            pairs.append((int(steps[index]), trial, unit, index))
    journal = {stage: [] for stage in engine.STAGES}
    used = set()
    empty = np.empty(0, dtype=np.int32)
    for pair, trial, unit, index in sorted(pairs):
        if arm != 'repeated_loop' and trial in used:
            continue
        used.add(trial)
        partner = partner_for[unit]
        row = (pair, trial, unit, partner)
        journal['pairs'].append((*row, pair))
        source = trains[trial, unit]
        stop = int(source[index + 1]) if index + 1 < len(source) else finish + 1
        forward_step = pair + forward
        if forward_step >= stop or forward_step > finish:
            continue
        journal['forward'].append((*row, forward_step))
        peer = trains.get((trial, partner), empty)
        j = np.searchsorted(peer, forward_step, side='right')
        if j == len(peer) or not peer[j] < stop or not peer[j] <= pair + deadline:
            continue
        relay = int(peer[j])
        journal['relay'].append((*row, relay))
        if relay + back < stop and relay + back <= finish:
            journal['eligible'].append((*row, relay + back))
    packed = {}
    for stage, rows in journal.items():
        key = f'loop_{stage}'
        expected = np.asarray(sorted(rows, key=lambda r: (r[4], r[1], r[2])), dtype=np.int32).reshape(-1, 5)
        np.testing.assert_array_equal(result[key], expected, err_msg=f'{arm} {stage} spike audit')
        packed[key] = expected
    counts = result['inward_reduction']
    assert counts['loop'] == {stage: len(rows) for stage, rows in journal.items()}
    assert counts['loop_return_delivered'] == (0 if arm == 'forward_only' else len(journal['eligible']))
    return packed


def strict_matched(outputs, weights, area, hz, onset):
    """Match first-pair trials through actual spike-triggered return eligibility."""
    (cut, cut_log), (closed, closed_log) = (outputs[arm] for arm in engine.MODES[:2])
    for key in cut_log:
        np.testing.assert_array_equal(cut_log[key], closed_log[key], err_msg=f'matched {key}')
    ten, twenty, end = (round(s * hz) for s in (.010, .020, .500))
    counts = {name: np.zeros(2) for name in PAIRED_KEYS}
    cut_trains, closed_trains = spike_trains(cut), spike_trains(closed)
    for pair, trial, unit, _, due in cut_log['loop_eligible']:
        pair, due = pair - onset, due - onset
        # Compare all observed units through the arrival step of the second leg.
        cut_before = (cut[1] == trial) & (cut[0] <= due)
        closed_before = (closed[1] == trial) & (closed[0] <= due)
        for left, right in zip(cut, closed, strict=True):
            np.testing.assert_array_equal(left[cut_before], right[closed_before],
                                          err_msg='Observed trajectory before matched return')
        if pair + twenty > end:
            continue
        band = []
        for trains in (cut_trains, closed_trains):
            steps = trains[trial, unit]
            following = np.searchsorted(steps, pair, side='right')
            band.append(following < len(steps) and ten <= steps[following] - pair < twenty)
        region, mass = area[unit], weights[trial]
        for key, predicate in zip(PAIRED_KEYS, (True, *band, all(band)), strict=True):
            counts[key][region] += mass * predicate
    return {name: values.tolist() for name, values in counts.items()}


def run_case(job):
    case, inherited_loop, from_inward, from_feedback, from_quiet, preparation, i_case, e_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        report = json.loads(checkpoint.read_text())
        if report['config'] != config:
            raise ValueError('Existing checkpoint has different doublet loop inputs')
        for graph in report['graphs']:
            phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
        return report

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        onset = round(-p.start_s * hz)
        finish = round((p.end_s - p.start_s) * hz)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        reference = phase.prior.profile(data['fine_counts5ms'][train],
                                        *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        training_graphs, train_layout = inhibitory.training_graphs(fit)
        background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
        outward = outward_case['choices']['every_spike']
        held = delayed['selected'][postspike.SOURCE_ARM]
        tau, fraction, prep = (preparation[k] for k in ('inherited_tau_s', 'retimed_fraction', 'selected'))
        if (from_inward['selected'] != 'interruption_and_feedback' or from_inward['inherited_arm'] != from_feedback['selected']
                or from_feedback['inherited_arm'] != from_quiet['selected'] or from_quiet['inherited_arm'] != prep):
            raise ValueError('Unexpected inherited circuit')
        last_choice = inherited_loop['selected']
        assert last_choice in prior.ARMS
        context = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, fraction,
                   prep, from_quiet['selected'], from_feedback['selected'])
        select = engine.recovery.parent.rebind(prior.train_selection, 'engine', engine)
        select = engine.recovery.parent.rebind(select, 'ARMS', (last_choice, *engine.MODES[1:]))
        winner, train_scores = select(training_graphs, context, train_layout, reference, native_train,
                                      data['weights'][train], area)
        winner = 'prior_selected' if winner == last_choice else winner
        real_counts = inward.following_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        if real_counts != inherited_loop['real_following_counts']:
            raise ValueError('Native comparator differs from frozen counts')
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)

        layout = design(fit, 'sim_')
        score = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(inherited_loop['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            old_path = prior.OUT / descriptor['raw_path']
            phase.assert_hash(old_path, descriptor['raw_sha256'])
            with np.load(old_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Frozen comparator belongs to a different graph')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                archived = {arm: phase.snapshot(raw, f'{name}_graph{graph}_') for arm, name in
                            ((prior.BASE, prior.BASE), ('prior_selected', last_choice))}
            if graph == 0 and fold in (0, 2):
                replay = engine.simulate(net, controls, *context, arm=last_choice)
                _, events = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(events[key], archived['prior_selected'][key], err_msg=key)
            graph_units, partner = engine.recovery.same_area_permutation(net)
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          synthetic_inhibitory=net['inhibitory'][:len(area)], dt_s=p.dt_s, start_s=p.start_s,
                          end_s=p.end_s, conditions=layout[0], groups=layout[1], weights=layout[2],
                          loop_source_units=graph_units, loop_partner_units=graph_units[partner])
            outputs = {}
            for arm in ARMS:
                result = archived[arm] if arm in archived else engine.simulate(net, controls, *context, arm=arm)
                spikes = burst.simulated_events(result, p, len(area))
                if arm in engine.MODES:
                    feedback.prior.audit_physiology(result, net, p, held, tau, fraction, prep, outward)
                    inward.verify_triggers(spikes, arrays['synthetic_inhibitory'], hz, result['inward_reduction'])
                    stamps = spikes[0] + onset, spikes[1], spikes[2]
                    journal = audit_loop(stamps, result, net, onset, finish, hz, arm)
                    arrays.update({f'{arm}_graph{graph}_{key}': val for key, val in journal.items()})
                    outputs[arm] = spikes, journal
                rows.append(dict(score(arrays, arm, graph, result),
                                 doublets=feedback.doublet_profile(spikes, layout[2], area, hz),
                                 following_counts=inward.following_counts(spikes, layout[2], area, hz),
                                 recovery=result.get('inward_reduction')))
            matched = strict_matched(outputs, layout[2], area, hz, onset)
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path), strict_matched=matched))
    record = dict(fold=fold, config=config, selected=winner, prior_selected=last_choice, train=train_scores,
                  real_following_counts=real_counts, outer=rows, graphs=files)
    phase.save_json(checkpoint, record)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    ancestry = (prior, inward, feedback, feedback.prior, feedback.prior.prior, inhibitory, postspike,
                postspike.prior, burst, previous)
    paths = [module.OUT / 'summary.json' for module in ancestry]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected the complete frozen doublet lineage')
    for report in reports:
        for path, expected in report['config']['source_sha256'].items():
            phase.assert_hash(path, expected)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=prior.GUARDS,
                  sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)},
                  loop_delays_s=dict(forward=engine.FORWARD_S, relay_deadline=engine.RELAY_DEADLINE_S, back=engine.RETURN_S),
                  pulse={key: getattr(engine.recovery, key) for key in ('PEAK_PA', 'RISE_S', 'DECAY_S')})
    indexed = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(index[case['fold']] for index in indexed), config) for case in cases]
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
                            following_counts=counts.tolist(), following_fraction=prior.fractions(counts).tolist(),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]))
    strict = {key: np.sum([graph['strict_matched'][key] for record in records for graph in record['graphs']], axis=0).tolist()
              for key in PAIRED_KEYS}
    reference = reports[0]
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   real_following_counts=reference['real_following_counts'], real_doublets=reference['real_doublets'],
                   real_history_events_per_unit_s=reference['real_history_events_per_unit_s'],
                   following_labels=reference['following_labels'], strict_matched=dict(area_order=['CIP', 'V3A'], **strict),
                   scope='Four retrospective folds and two simulated graphs per fold, using paired recording 4. '
                         'A distinct same-area simulated E unit must emit a spike before return. The source must '
                         'stay silent through either delivery. Strict matched counts are condition-weighted.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
