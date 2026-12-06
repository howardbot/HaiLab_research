"""Compare withdrawal of inward drive with inherited outward feedback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import mechanistic_doublet_feedback_experiment as prior
import mechanistic_doublet_inward_model as engine


phase, previous, timing, design, burst, quiet = (prior.phase, prior.previous, prior.timing, prior.design,
                                                  prior.burst, prior.quiet)
inhibitory, postspike = prior.inhibitory, prior.postspike
OUT = prior.OUT.with_name('mechanistic_doublet_inward')
BASE, ABLATED = engine.BASE, engine.ABLATED
ARMS = (BASE, ABLATED, *engine.MODES)
GUARDS = prior.GUARDS


def simulate(net, controls, *params):
    *context, arm = params
    return engine.simulate(net, controls, *context, arm=arm)


def train(graphs, context, layout, actual, native, weights, area):
    calibrate = engine.rebind(prior.calibrate, 'ARMS', ARMS)
    calibrate = engine.rebind(calibrate, 'engine', SimpleNamespace(simulate=simulate))
    return calibrate(graphs, context, layout, actual, native, weights, area)


def following_counts(spikes, weights, area, hz):
    """Complete 20 ms follow-up after a pair, including trial-end censoring."""
    tick, trial, unit, same = burst.event_order(spikes)
    if len(tick) < 2:
        return np.zeros((2, 6)).tolist()
    gap = np.diff(tick)
    one, two, five, ten, twenty = (round(ms * hz / 1000) for ms in (1, 2, 5, 10, 20))
    next_gap = np.r_[gap[1:], twenty]
    next_gap[~np.r_[same[1:], False]] = twenty
    check = same & (gap >= one) & (gap < two) & (tick[1:] >= 0) & (tick[1:] + twenty <= round(.5 * hz))
    region = area[unit[1:][check]]
    mass = weights[trial[1:][check]]
    band = np.searchsorted([one, two, five, ten, twenty], next_gap[check], side='right')
    return np.bincount(6 * region + band, weights=mass, minlength=12).reshape(2, 6).tolist()


def verify_triggers(spikes, synth_i, hz, stats):
    tick, _, unit, same = burst.event_order(spikes)
    gap = np.diff(tick)
    lo, hi = (round(ms * hz / 1000) for ms in (1, 2))
    triggered = same & (gap >= lo) & (gap < hi) & ~synth_i[unit[1:]]
    if int(triggered.sum()) != stats['inward_interruption_triggers']:
        raise ValueError('An inward interruption did not correspond to a completed E pair')


def run_case(job):
    case, doublet_case, quiet_case, preparation, i_case, e_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        row = json.loads(checkpoint.read_text())
        if row['config'] != config:
            raise ValueError('The inward interruption checkpoint uses different inputs')
        for item in row['graphs']:
            phase.assert_hash(OUT / item['raw_path'], item['raw_sha256'])
        return row
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, fit_train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        n_steps = round((p.end_s - p.start_s) / p.dt_s)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        actual = phase.prior.profile(data['fine_counts5ms'][fit_train],
                                    *(data[key][fit_train] for key in ('condition', 'group', 'weights')), area)
        graphs, train_layout = inhibitory.training_graphs(fit)
        background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
        held = delayed['selected'][postspike.SOURCE_ARM]
        outward = outward_case['choices']['every_spike']
        tau, fraction, chosen = (preparation[key] for key in ('inherited_tau_s', 'retimed_fraction', 'selected'))
        inherited_arm = doublet_case['selected']
        if (chosen != quiet_case['inherited_arm'] or doublet_case['inherited_arm'] != quiet_case['selected']
                or inherited_arm not in prior.engine.MODES):
            raise ValueError('The frozen four-arm design requires the previous feedback and quiet-tail policies')
        context = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, fraction,
                   chosen, quiet_case['selected'], inherited_arm)
        selected, training = train(graphs, context, train_layout, actual, native_train, data['weights'][fit_train], area)
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=selected)), flush=True)

        weights = fit['real_weights']
        real_doublets = prior.doublet_profile(native, weights, area, timing.TICK_HZ)
        if real_doublets != doublet_case['real_doublets']:
            raise ValueError('Native doublet targets differ from the frozen source')
        layout = design(fit, 'sim_')
        holdout = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, desc in enumerate(doublet_case['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            old_path = prior.OUT / desc['raw_path']
            phase.assert_hash(old_path, desc['raw_sha256'])
            with np.load(old_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Parent archive uses another simulation context')
                for key, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[key], expected)
                anchors = {arm: phase.snapshot(raw, f'{source_arm}_graph{graph}_')
                           for arm, source_arm in ((BASE, inherited_arm), (ABLATED, prior.BASE))}
            if graph == 0 and fold in (0, 2):
                replay = simulate(net, controls, *context, BASE)
                _, observed = phase.prior.readout(replay, p, area)
                for key in phase.EVENTS:
                    np.testing.assert_array_equal(observed[key], anchors[BASE][key], err_msg=key)
            synth_i = net['inhibitory'][:len(area)]
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area, synthetic_inhibitory=synth_i,
                          dt_s=p.dt_s, start_s=p.start_s, end_s=p.end_s, conditions=layout[0], groups=layout[1], weights=layout[2])
            for arm in ARMS:
                result = anchors[arm] if arm in anchors else simulate(net, controls, *context, arm)
                spikes = burst.simulated_events(result, p, len(area))
                if arm in engine.MODES:
                    prior.prior.audit_physiology(result, net, p, held, tau, fraction, chosen, outward)
                    verify_triggers(spikes, synth_i, hz, result['inward_reduction'])
                    if arm == 'interruption_and_feedback':
                        stamps = spikes[0] + round(-p.start_s / p.dt_s), spikes[1], spikes[2]
                        prior.validate_pulses(stamps, synth_i, hz, inherited_arm, n_steps, result['deferred_events'])
                rows.append(dict(holdout(arrays, arm, graph, result), doublets=prior.doublet_profile(spikes, layout[2], area, hz),
                                 following_counts=following_counts(spikes, layout[2], area, hz),
                                 inward=result.get('inward_reduction'), feedback=result.get('deferred_events')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    row = dict(fold=fold, config=config, selected=selected, inherited_arm=inherited_arm, train=training,
               real_doublets=real_doublets, real_following_counts=following_counts(native, weights, area, timing.TICK_HZ),
               outer=rows, graphs=files)
    phase.save_json(checkpoint, row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    parents = (prior, prior.prior, prior.prior.prior, inhibitory, postspike, postspike.prior, burst, previous)
    paths = [module.OUT / 'summary.json' for module in parents]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected all four folds from the frozen pair-4 recovery lineage')
    for report in reports:
        for name, sha in report['config']['source_sha256'].items():
            phase.assert_hash(name, sha)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=GUARDS,
                  gate_window_s=engine.WINDOW_S, sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)})
    by_fold = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(mapping[case['fold']] for mapping in by_fold), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    picked = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
              for record in records]
    overall = {}
    for arm in (*ARMS, 'selected'):
        source = picked if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        overall[arm] = dict(postspike.mean_scores(source, arm), doublets=prior.pool([row['doublets'] for row in rows]),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]),
                            following_counts=np.sum([row['following_counts'] for row in rows], axis=0).tolist())
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   real_bands=reports[0]['real_bands'], real_doublets=reports[0]['real_doublets'],
                   real_history_events_per_unit_s=reports[0]['real_history_events_per_unit_s'],
                   real_following_counts=np.sum([row['real_following_counts'] for row in records], axis=0).tolist(),
                   following_labels=['<1', '1–2', '2–5', '5–10', '10–20', 'No spike before 20'],
                   scope='Four retrospective pair-4 folds. Triggered by a completed [1,2) ms modeled E pair. '
                         'The interruption suppresses only the inward post-spike waveform for the next 5 ms. '
                         'Factorial arms retain or remove the previous extra outward doublet feedback.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
