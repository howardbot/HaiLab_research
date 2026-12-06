"""Compare fixed-dose, preceding-gap and accumulated-history aftercurrents."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_doublet_loop_experiment as prior
import mechanistic_doublet_memory_model as engine


phase, timing, burst, design = prior.phase, prior.timing, prior.burst, prior.design
inward, feedback, inhibitory, postspike = prior.inward, prior.feedback, prior.inhibitory, prior.postspike
OUT = prior.OUT.with_name('mechanistic_doublet_memory')
BASE = 'prior_selected'
ARMS = (BASE, *engine.MODES)
EDGES_S = (.001, .002, .005, .010, .020)
GUARDS = prior.prior.GUARDS


def history_counts(spikes, weights, area, hz):
    """Preceding-by-following ISI counts with complete late follow-up."""
    tick, trial, unit, same = burst.event_order(spikes)
    matrix = np.zeros((2, 6, 6))
    if len(tick) < 2:
        return matrix
    edges = np.rint(np.asarray(EDGES_S) * hz).astype(int)
    gap = np.diff(tick)
    next_gap = np.r_[gap[1:], edges[-1]]
    next_gap[~np.r_[same[1:], False]] = edges[-1]
    take = same & (tick[1:] >= 0) & (tick[1:] + edges[-1] <= round(.5 * hz))
    previous = np.searchsorted(edges, gap[take], side='right')
    following = np.searchsorted(edges, next_gap[take], side='right')
    np.add.at(matrix, (area[unit[1:][take]], previous, following), weights[trial[1:][take]])
    return matrix


def history_fractions(counts):
    total = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0.)


def train_selection(graphs, context, layout, reference, native, weights, area, last_choice):
    p = context[0][0]
    hz = round(1. / p.dt_s)
    real = history_fractions(history_counts(native, weights, area, timing.TICK_HZ))
    target_pairs = np.asarray(feedback.doublet_profile(native, weights, area, timing.TICK_HZ)['pair_rate'])
    target_bands = inhibitory.short_rates(prior.prior.quiet.bands(native, weights, area, timing.TICK_HZ))
    target_units = feedback.units.profile(native, weights, area, timing.TICK_HZ)
    scores = []
    keys = (*GUARDS, 'late_probability_error', 'sub_ms', 'late_probability')
    for arm in ARMS:
        rows = []
        for net, controls in graphs:
            result = engine.simulate(net, controls, *context, arm=last_choice if arm == BASE else arm)
            counts, _ = phase.prior.readout(result, p, area)
            stats = phase.prior.score(reference, phase.prior.profile(counts, *layout, area))
            spikes = burst.simulated_events(result, p, len(area))
            fractions = history_fractions(history_counts(spikes, layout[2], area, hz))
            candidate = fractions[:, 1:3, 4]
            duo = np.asarray(feedback.doublet_profile(spikes, layout[2], area, hz)['pair_rate'])
            bands = inhibitory.short_rates(prior.prior.quiet.bands(spikes, layout[2], area, hz))
            ultra, excess = np.abs(bands - target_bands).mean(axis=0)
            profile = feedback.units.profile(spikes, layout[2], area, hz)
            rows.append(dict(stats, **feedback.units.compare(target_units, profile, area), ultra_mae=ultra,
                             excess_mae=excess, pair_error=np.abs(duo - target_pairs).tolist(),
                             early_probability_error=np.abs(fractions[:, 1, 2] - real[:, 1, 2]).tolist(),
                             late_probability_error=float(np.abs(candidate - real[:, 1:3, 4]).mean()),
                             late_probability=candidate.tolist(),
                             sub_ms=postspike.prior.short_first(spikes, layout[2], area, hz).tolist()))
        mean = {key: np.mean([row[key] for row in rows], axis=0) for key in keys}
        anchor = scores[0] if scores else mean
        eligible = (all(np.all(mean[key] <= np.asarray(anchor[key]) + margin) for key, margin in GUARDS.items())
                    and np.all(mean['sub_ms'] <= np.maximum(anchor['sub_ms'], postspike.prior.MAX_SUB_MS)))
        scores.append(dict(arm=arm, eligible=bool(eligible), graphs=rows, **{k: v.tolist() for k, v in mean.items()}))
    return min((row for row in scores if row['eligible']), key=lambda row: row['late_probability_error'])['arm'], scores


def audit_deliveries(events, result, units, onset, finish, hz, arm):
    """Check emitted-spike latching and the required uninterrupted silent delay."""
    wait = round(engine.recovery.DELAY_S * hz)
    one, two, cutoff = (round(s * hz) for s in (.001, .002, engine.CUTOFF_S))
    rows = []
    scheduled = canceled = pending = 0
    for (trial, unit), steps in prior.spike_trains(events).items():
        if not units[unit]:
            continue
        trace = 1.
        for index, step in enumerate(steps[1:], 1):
            gap = int(step - steps[index - 1])
            latest = np.exp(-gap / (engine.TRACE_TAU_S * hz))
            signal = trace * latest if arm == 'spike_trace' else latest
            trace = 1. + signal
            if arm == 'pair_320':
                fraction = float(one <= gap < two)
            elif arm == 'last_gap' and gap >= cutoff:
                fraction = 0.
            else:
                fraction = float(np.clip((signal - engine.FLOOR) / (engine.SATURATION - engine.FLOOR), 0., 1.))
            if step < onset or fraction <= 0.:
                continue
            due = int(step) + wait
            scheduled += 1
            if index + 1 < len(steps) and steps[index + 1] <= due:
                canceled += 1
            elif due > finish:
                pending += 1
            else:
                rows.append((due, trial, unit, gap, engine.PEAK_PA * fraction))
    counts = dict(scheduled=scheduled, delivered=len(rows), canceled=canceled, pending=pending)
    if result['inward_reduction']['memory'] != counts:
        raise ValueError(f'{arm} aftercurrent ledger disagrees with emitted spikes')
    expected = np.asarray(sorted(rows), dtype=float).reshape(-1, 5)
    actual = result['memory_deliveries']
    np.testing.assert_array_equal(actual[:, :4], expected[:, :4], err_msg=f'{arm} aftercurrent location')
    np.testing.assert_allclose(actual[:, 4], expected[:, 4], rtol=1e-12, atol=1e-11, err_msg=f'{arm} aftercurrent dose')
    return actual


def run_case(job):
    case, recovery_case, from_inward, from_feedback, from_quiet, preparation, i_case, e_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        record = json.loads(checkpoint.read_text())
        if record['config'] != config:
            raise ValueError('Existing checkpoint has different recovery inputs')
        for graph in record['graphs']:
            phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
        return record

    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = prior.previous.source_fit(case, fit, config)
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
        last_choice = recovery_case['selected']
        context = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, fraction,
                   prep, from_quiet['selected'], from_feedback['selected'])
        winner, train_scores = train_selection(training_graphs, context, train_layout, reference, native_train,
                                               data['weights'][train], area, last_choice)
        real = history_counts(native, fit['real_weights'], area, timing.TICK_HZ)
        np.testing.assert_array_equal(real[:, 1], recovery_case['real_following_counts'])
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=winner)), flush=True)

        layout = design(fit, 'sim_')
        score = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, descriptor in enumerate(recovery_case['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += prior.previous.TEST_SEED_OFFSET
            path = prior.prior.OUT / descriptor['raw_path']
            phase.assert_hash(path, descriptor['raw_sha256'])
            with np.load(path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Frozen comparator belongs to a different graph')
                for name, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], expected)
                archived = phase.snapshot(raw, f'{last_choice}_graph{graph}_')
            if graph == 0 and fold in (0, 2):
                replay = engine.simulate(net, controls, *context, arm=last_choice)
                _, events = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(events[key], archived[key], err_msg=key)
            synth_i = net['inhibitory'][:len(area)]
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          synthetic_inhibitory=synth_i, dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s,
                          conditions=layout[0], groups=layout[1], weights=layout[2])
            for arm in ARMS:
                result = archived if arm == BASE else engine.simulate(net, controls, *context, arm=arm)
                spikes = burst.simulated_events(result, p, len(area))
                if arm != BASE:
                    feedback.prior.audit_physiology(result, net, p, held, tau, fraction, prep, outward)
                    inward.verify_triggers(spikes, synth_i, hz, result['inward_reduction'])
                    absolute = spikes[0] + onset, spikes[1], spikes[2]
                    arrays[f'{arm}_graph{graph}_memory_deliveries'] = audit_deliveries(absolute, result, ~synth_i,
                                                                                   onset, finish, hz, arm)
                counts = history_counts(spikes, layout[2], area, hz)
                np.testing.assert_array_equal(counts[:, 1], inward.following_counts(spikes, layout[2], area, hz))
                rows.append(dict(score(arrays, arm, graph, result), history_counts=counts.tolist(),
                                 following_counts=counts[:, 1].tolist(), recovery=result.get('inward_reduction')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    record = dict(fold=fold, config=config, selected=winner, prior_selected=last_choice, train=train_scores,
                  real_history_counts=real.tolist(), outer=rows, graphs=files)
    phase.save_json(checkpoint, record)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    ancestry = (prior.prior, inward, feedback, feedback.prior, feedback.prior.prior, inhibitory,
                postspike, postspike.prior, burst, prior.previous)
    paths = [module.OUT / 'summary.json' for module in ancestry]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected the complete frozen recovery lineage')
    for report in reports:
        for path, digest in report['config']['source_sha256'].items():
            phase.assert_hash(path, digest)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=GUARDS,
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)},
                  sources={str(path): phase.digest(path) for path in paths}, peak_pa=engine.PEAK_PA,
                  trace_tau_s=engine.TRACE_TAU_S, cutoff_s=engine.CUTOFF_S, delay_s=engine.recovery.DELAY_S,
                  rise_s=engine.recovery.RISE_S, decay_s=engine.recovery.DECAY_S,
                  selection='Equal weight to both areas and preceding intervals 1–2 ms and 2–5 ms. '
                            'Minimize training absolute error on next-spike probability in 10–20 ms.')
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
        counts = np.sum([row['history_counts'] for row in rows], axis=0)
        overall[arm] = dict(postspike.mean_scores(source, arm), history_counts=counts.tolist(),
                            following_counts=counts[:, 1].tolist(), following_fraction=history_fractions(counts)[:, 1].tolist(),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]))
    real = np.sum([record['real_history_counts'] for record in records], axis=0)
    reference = reports[0]
    np.testing.assert_array_equal(real[:, 1], reference['real_following_counts'])
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   real_history_counts=real.tolist(), real_following_counts=real[:, 1].tolist(),
                   real_history_events_per_unit_s=reference['real_history_events_per_unit_s'],
                   following_labels=reference['following_labels'], interval_edges_s=EDGES_S,
                   scope='Pair 4, four retrospective trial folds and two different simulated graphs per fold. '
                         'Every new treatment uses only its own emitted spike history. The reference is the stronger '
                         'direct recovery model, preserved per fold from the prior model comparison.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
