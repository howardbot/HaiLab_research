"""Compare late preintegration and delayed burst feedback as paired interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_preintegrating_reset_experiment as prior
import mechanistic_preparation_feedback_model as engine


retiming = prior.prior
rotation = retiming.prior
phase, previous, timing, design, burst, quiet, history, units = (prior.phase, prior.previous, prior.timing, prior.design,
                                                                prior.burst, prior.quiet, prior.history, prior.units)
inhibitory, postspike = prior.inhibitory, prior.postspike
OUT = prior.OUT.with_name('mechanistic_preparation_feedback')
BASE = engine.BASE
ARMS = (BASE, *engine.MODES)
GUARDS = {**prior.GUARDS, 'continuation_error': .018}
ERROR_FLOORS = (.005, .05)


def run(net, controls, context, arm):
    *args, tau, retimed_fraction, binary_fallback = context
    if tau == 0.:
        return prior.simulate(net, controls, (*args, tau, retimed_fraction, binary_fallback), prior.BASE)
    return engine.simulate(net, controls, *args, tau, retimed_fraction, arm)


def train_choice(graphs, context, layout, real, native, weights, area):
    p = context[0][0]
    hz = round(1. / p.dt_s)
    target_bands = inhibitory.short_rates(quiet.bands(native, weights, area, timing.TICK_HZ))
    target = np.asarray(history.history_profile(native, weights, area, timing.TICK_HZ)['events_per_unit_s'])[:, 2]
    target_units = units.profile(native, weights, area, timing.TICK_HZ)
    rows = []
    for arm in (ARMS if context[-3] > 0. else (BASE,)):
        scores = []
        for net, controls in graphs:
            generated = run(net, controls, context, arm)
            counts, _ = phase.prior.readout(generated, p, area)
            population = phase.prior.score(real, phase.prior.profile(counts, *layout, area))
            spikes = burst.simulated_events(generated, p, len(area))
            profile = history.history_profile(spikes, layout[2], area, hz)
            focused = np.asarray(profile['events_per_unit_s'])[:, 2]
            bands = inhibitory.short_rates(quiet.bands(spikes, layout[2], area, hz))
            ultra, excess = np.abs(bands - target_bands).mean(axis=0)
            error = np.abs(focused - target)
            score = units.compare(target_units, units.profile(spikes, layout[2], area, hz), area)
            scores.append(dict(population, **score, ultra_mae=ultra, excess_mae=excess, focus=focused.tolist(),
                               short_error=float(error[:, 0].mean()), continuation_error=error[:, 1].tolist(),
                               sub_ms=postspike.prior.short_first(spikes, layout[2], area, hz).tolist()))
        mean = {key: np.mean([score[key] for score in scores], axis=0)
                for key in (*GUARDS, 'short_error', 'sub_ms', 'focus')}
        reference = rows[0] if rows else mean
        eligible = (all(np.all(mean[key] <= np.asarray(reference[key]) + margin) for key, margin in GUARDS.items())
                    and np.all(mean['sub_ms'] <= np.maximum(reference['sub_ms'], postspike.prior.MAX_SUB_MS)))
        scale = np.maximum((reference['short_error'], np.mean(reference['continuation_error'])), ERROR_FLOORS)
        error = np.asarray((mean['short_error'], np.mean(mean['continuation_error'])))
        rows.append(dict(arm=arm, eligible=bool(eligible), graphs=scores, joint_error=float((error / scale).mean()),
                         **{key: val.tolist() for key, val in mean.items()}))
    return min((row for row in rows if row['eligible']), key=lambda row: row['joint_error'])['arm'], rows


def run_case(job):
    case, preparation, retimed, rotated, graded, i_case, e_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    output = OUT / f'fold{fold}.json'
    if output.exists():
        row = json.loads(output.read_text())
        if row['config'] != config:
            raise ValueError('Existing checkpoint used different preparation inputs')
        for desc in row['graphs']:
            phase.assert_hash(OUT / desc['raw_path'], desc['raw_sha256'])
        return row
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        hz = round(1. / p.dt_s)
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        native_train = timing.trial_events(sessions, fit['train_rows'])
        native = timing.trial_events(sessions, fit['test_rows'])
        real = phase.prior.profile(data['fine_counts5ms'][train],
                                   *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        graphs, train_layout = inhibitory.training_graphs(fit)
        outward = outward_case['choices']['every_spike']
        background = transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected']
        held = delayed['selected'][postspike.SOURCE_ARM]
        tau, fraction = preparation['inherited_tau_s'], preparation['retimed_fraction']
        if (tau != graded['tau_s'] or tau != rotated['inherited_tau_s'] or fraction != retimed['selected_fraction']
                or preparation['selected'] != ('advance_clamp' if tau > 0. else prior.BASE)):
            raise ValueError('Frozen preparation policy does not match the expected active and fallback arms')
        context = (setup, background, outward, held, e_case['fraction'], i_case['tau_s'], tau, fraction, graded['selected'])
        selected, train_rows = train_choice(graphs, context, train_layout, real, native_train, data['weights'][train], area)
        print(json.dumps(dict(stage='calibrated', fold=fold, selected=selected)), flush=True)
        real_weights = fit['real_weights']
        recorded_bands = quiet.bands(native, real_weights, area, timing.TICK_HZ)
        recorded_history = history.history_profile(native, real_weights, area, timing.TICK_HZ)
        target_units = units.profile(native, real_weights, area, timing.TICK_HZ)
        if (recorded_bands, recorded_history, target_units) != tuple(preparation[key] for key in ('real_bands', 'real_history', 'real_units')):
            raise ValueError('Native targets differ from the frozen release experiment')

        layout = design(fit, 'sim_')
        score = inhibitory.score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, desc in enumerate(preparation['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            source_path = prior.OUT / desc['raw_path']
            phase.assert_hash(source_path, desc['raw_sha256'])
            with np.load(source_path, allow_pickle=False) as raw:
                if (int(raw['fold']), int(raw['graph']), int(raw['seed'])) != (fold, graph, controls['seed']):
                    raise ValueError('Archived preparation graph or seed differs')
                for key, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[key], expected)
                anchor = phase.snapshot(raw, f'{preparation["selected"]}_graph{graph}_')
                access = raw['trial_access'] if tau > 0. else None
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], dt_s=p.dt_s, start_s=p.start_s,
                          end_s=p.end_s, reset_mv=p.reset_mv, threshold_mv=p.threshold_mv, area=area,
                          conditions=layout[0], groups=layout[1], weights=layout[2], synthetic_inhibitory=net['inhibitory'][:len(area)])
            if access is not None:
                arrays['trial_access'] = access
            for arm in ARMS:
                if arm == BASE or tau == 0.:
                    result = anchor
                    release = next(item['release_voltage'] for item in preparation['outer']
                                   if item['arm'] == preparation['selected'] and item['graph'] == graph)
                else:
                    result = run(net, controls, context, arm)
                    np.testing.assert_array_equal(result['allocation'].trial_access[:, :len(area)], access)
                    engine.parent.validate_clock(result, net, p.dt_s, held['hold_s'], tau, 'advance_clamp')
                    if fraction > 0.:
                        engine.retimed.validate_launches(result, p.dt_s, tau, outward['jump_ns'], fraction)
                    engine.validate_feedback(result, net, p.dt_s, outward['jump_ns'], arm)
                    release = prior.record_release(arrays, arm, graph, result, p, area, layout[2])
                spikes = burst.simulated_events(result, p, len(area))
                profile = units.profile(spikes, layout[2], area, hz)
                rows.append(dict(score(arrays, arm, graph, result), unit_profile=profile,
                                 unit_error=units.compare(target_units, profile, area), release_voltage=release,
                                 feedback_events=result.get('deferred_events')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    row = dict(fold=fold, config=config, selected=selected, inherited_tau_s=tau, retimed_fraction=fraction, train=train_rows,
               real_bands=recorded_bands, real_history=recorded_history, real_units=target_units, outer=rows, graphs=files)
    phase.save_json(output, row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    inputs = (prior, retiming, rotation, rotation.prior, inhibitory, postspike, postspike.prior, burst, previous)
    paths = [module.OUT / 'summary.json' for module in inputs]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in reports):
        raise ValueError('Expected four complete folds of the frozen pair-4 experiment')
    for report in reports:
        for name, sha in report['config']['source_sha256'].items():
            phase.assert_hash(name, sha)
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], train_guards=GUARDS,
                  error_floors=list(ERROR_FLOORS), preparation_s=engine.PREPARATION_S, feedback_fraction=engine.FEEDBACK_FRACTION,
                  feedback_delay_s=engine.deferred.DELAY_S, sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)})
    fold_maps = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR} for report in reports]
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(mapping[case['fold']] for mapping in fold_maps), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    selected = [dict(outer=[dict(row, arm='selected') for row in record['outer'] if row['arm'] == record['selected']])
                for record in records]
    overall = {}
    for arm in (*ARMS, 'selected'):
        source = selected if arm == 'selected' else records
        rows = [row for record in source for row in record['outer'] if row['arm'] == arm]
        overall[arm] = dict(postspike.mean_scores(source, arm), units=rotation.mean_unit_scores(rows),
                            history_events_per_unit_s=inhibitory.history_rates([row['history'] for row in rows]),
                            release_voltage=prior.pool_release(rows))
    reference = reports[0]
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   real_bands=reference['real_bands'], real_units=reference['real_units'],
                   real_history_events_per_unit_s=reference['real_history_events_per_unit_s'],
                   scope='Retrospective pair-4. Opening extends preintegration to the last 0.6 ms before release for '
                         'rotation-assigned E with a preceding 2–5 ms gap. Feedback is an additional event after 1.9 ms '
                         'on every modeled E launch with that preceding gap. The inherited clocks and outward retiming '
                         'policy are frozen. Selected results apply the joint training criterion and frozen guards.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
