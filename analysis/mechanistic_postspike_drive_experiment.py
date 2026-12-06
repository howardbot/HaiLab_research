"""Test inward aftercurrent reductions on the frozen delayed-feedback pair-4 network."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_deferred_burst_experiment as prior
import mechanistic_postspike_drive_model as engine


phase, previous, design, timing, burst, quiet = prior.phase, prior.previous, prior.design, prior.timing, prior.burst, prior.quiet
OUT = prior.OUT.with_name('mechanistic_postspike_drive')
SOURCE_ARM = 'deferred_stronger'
ARMS = ('every_spike', SOURCE_ARM, *engine.PRESSURE_MODES)
FRACTIONS = (1., .65, .40, .20)


def simulate(net, controls, setup, background, outward, held, fraction, mode):
    return engine.simulate(net, controls, setup, background, outward['jump_ns'], outward['dc_pa'],
                           held['hold_s'], held['gain'], mode, fraction)


def train_selection(networks, setup, background, outward, held, real, bands, layout):
    p = setup[0]
    base = next(row for row in held['candidates'] if row['hold_s'] == held['hold_s'])
    keys = ('excess_mae', 'ultra_mae', 'rate_mae_hz', 'psth_rmse_hz', 'zero_lag_abs_error', 'variance_log_error', 'sub1')
    candidates = [dict(fraction=1., eligible=True, **{key: base[key] for key in keys})]
    for fraction in FRACTIONS[1:]:
        results = []
        for net, controls in networks:
            area = net['observed_area']
            result = simulate(net, controls, setup, background, outward, held, fraction, 'protect_first')
            metrics = quiet.train_score(result, p, area, real, bands, layout)
            spikes = burst.simulated_events(result, p, len(area))
            results.append(dict(metrics, sub1=prior.short_first(spikes, layout[2], area, round(1. / p.dt_s)).tolist(),
                                inward_reduction=result['inward_reduction']))
        mean = {key: np.mean([row[key] for row in results], axis=0) for key in keys}
        passed = (mean['ultra_mae'] <= base['ultra_mae'] + .003
                  and mean['rate_mae_hz'] <= base['rate_mae_hz'] + .50
                  and mean['psth_rmse_hz'] <= base['psth_rmse_hz'] + .50
                  and np.all(mean['zero_lag_abs_error'] <= np.asarray(base['zero_lag_abs_error']) + .015)
                  and mean['variance_log_error'] <= base['variance_log_error'] + .20
                  and np.all(mean['sub1'] <= prior.MAX_SUB_MS))
        candidates.append(dict(fraction=fraction, eligible=bool(passed), graphs=results,
                               **{key: val.tolist() for key, val in mean.items()}))
    best = min((row for row in candidates if row['eligible']), key=lambda row: row['excess_mae'])
    return best['fraction'], candidates


def run_case(job):
    case, old, burst_case, transfer_case, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        entry = json.loads(checkpoint.read_text())
        if entry['config'] != config:
            raise ValueError('Incompatible existing case')
        for graph in entry['graphs']:
            phase.assert_hash(OUT / graph['raw_path'], graph['raw_sha256'])
        return entry
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        native_sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        real_train = phase.prior.profile(data['fine_counts5ms'][train], *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        train_bands = quiet.bands(timing.trial_events(native_sessions, fit['train_rows']), data['weights'][train], area, timing.TICK_HZ)
        branch, = np.flatnonzero(fit['variant_names'] == 'marginalburst_candidate')
        train_path = str(fit['train_archive_paths'][branch])
        phase.assert_hash(train_path, str(fit['train_archive_sha256'][branch]))
        with np.load(train_path, allow_pickle=False) as training:
            if str(training['stage']) != 'train':
                raise ValueError('Expected training graph archive')
            for actual, expected in zip(design(training, 'sim_'), design(fit, 'sim_train_'), strict=True):
                np.testing.assert_array_equal(actual, expected)
            groups = training['sim_groups']
            take = np.isin(groups, np.unique(groups)[:2])
            train_layout = design(training, 'sim_', take)
            graphs = [burst.joint.read_train_graph(training, graph, take) for graph in range(2)]
        for net, controls in graphs:
            if net['graph_seed'] in fit['test_graph_seeds'] or controls['seed'] in fit['test_seeds']:
                raise ValueError('Train and holdout graph or seed overlap')
            controls['seed'] += quiet.TRAIN_OFFSET
        outward = burst_case['choices']['every_spike']
        background = (transfer_case['rms_pa'], transfer_case['post_scale'], transfer_case['calibration']['selected'])
        held = old['selected'][SOURCE_ARM]
        if held['hold_s'] <= 0.:
            raise ValueError('Expected an active frozen deferred arm')
        fraction, train_rows = train_selection(graphs, setup, background, outward, held, real_train, train_bands, train_layout)
        print(json.dumps(dict(stage='calibrated', fold=fold, inward_fraction=fraction)), flush=True)

        actual = phase.prior.profile(fit['real_counts5ms'], *design(fit, 'real_'), area)
        native = timing.trial_events(native_sessions, fit['test_rows'])
        recorded_bands = quiet.bands(native, fit['real_weights'], area, timing.TICK_HZ)
        if recorded_bands != old['real_bands']:
            raise ValueError('Real interval reference differs from frozen study')
        real_timing = timing.timing_profile(native, fit['real_weights'], area, timing.TICK_HZ)
        real_isi = [item['isi_cdf'][2] for item in real_timing]
        layout = design(fit, 'sim_')
        rows, files = [], []
        for graph in range(2):
            net, controls = phase.load_graph(frozen, graph)
            if net['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            source = old['graphs'][graph]
            path = prior.OUT / source['raw_path']
            phase.assert_hash(path, source['raw_sha256'])
            with np.load(path, allow_pickle=False) as raw:
                if (int(raw['graph']), int(raw['fold']), int(raw['seed'])) != (graph, fold, controls['seed']):
                    raise ValueError('Prior simulation graph identity differs')
                for field, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[field], expected)
                preserved = {arm: phase.snapshot(raw, f'{arm}_graph{graph}_') for arm in ARMS[:2]}
            if fold == 2 and graph == 0:
                replay = simulate(net, controls, setup, background, outward, held, 1., 'uniform_reduction')
                _, observed = phase.prior.readout(replay, p, area)
                for field in phase.EVENTS:
                    np.testing.assert_array_equal(observed[field], preserved[SOURCE_ARM][field], err_msg=field)
            arms = dict(preserved)
            for mode in engine.PRESSURE_MODES:
                arms[mode] = (preserved[SOURCE_ARM] if fraction == 1. else
                              simulate(net, controls, setup, background, outward, held, fraction, mode))
                if fraction != 1.:
                    launches = quiet.validate_clock(arms[mode], net, p.dt_s, held['hold_s'])
                    if launches != arms[mode]['deferred_events']['scheduled']:
                        raise ValueError('Inherited delayed conductance has changed scheduling')
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area, dt_s=p.dt_s, start_s=p.start_s,
                          conditions=layout[0], groups=layout[1], weights=layout[2])
            for arm, events in arms.items():
                metrics = phase.save_comparison(arrays, arm, graph, events, p, area, layout, actual, real_isi)
                spike_events = burst.simulated_events(events, p, len(area))
                hz = round(1. / p.dt_s)
                profile = timing.timing_profile(spike_events, layout[2], area, hz)
                rows.append(dict(metrics, timing=timing.errors(real_timing, profile),
                                 bands=quiet.bands(spike_events, layout[2], area, hz),
                                 inward_reduction=events.get('inward_reduction')))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    result = dict(fold=fold, config=config, fraction=fraction, train=train_rows, real_bands=recorded_bands,
                  outer=rows, graphs=files)
    phase.save_json(checkpoint, result)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return result


def mean_scores(records, arm):
    rows = [row for case in records for row in case['outer'] if row['arm'] == arm]
    metrics = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in phase.SCORE_KEYS}
    metrics['bands'] = {key: np.mean([row['bands'][key] for row in rows], axis=0).tolist()
                        for key in ('fractions', 'events_per_unit_s')}
    metrics['timing'] = [{key: np.mean([row['timing'][area][key] for row in rows], axis=0).tolist()
                          for key in rows[0]['timing'][area]} for area in range(2)]
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    input_paths = [module.OUT / 'summary.json' for module in (prior, burst, previous)]
    earlier, outward, transfer = [json.loads(path.read_text()) for path in input_paths]
    if len(cases) != 4 or any(report['status'] != 'complete' or report['config']['recovery_manifest'] != manifest
                              for report in (earlier, outward, transfer)):
        raise ValueError('Expected a common parent and four recording folds')
    for report in (earlier, outward, transfer):
        for path, sha in report['config']['source_sha256'].items():
            phase.assert_hash(path, sha)
    saved = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR}
             for report in (earlier, outward, transfer)]
    config = dict(recovery_manifest=manifest, mat_sha256=earlier['config']['mat_sha256'], fractions=list(FRACTIONS),
                  sources={str(path): phase.digest(path) for path in input_paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)})
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(lookup[case['fold']] for lookup in saved), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    summary = dict(status='complete', pair=burst.PAIR, config=config, cases=len(records), records=records, arms=ARMS,
                   bands_ms=quiet.BAND_EDGES_MS, overall={arm: mean_scores(records, arm) for arm in ARMS},
                   real_bands={key: np.mean([row['real_bands'][key] for row in records], axis=0).tolist()
                               for key in ('fractions', 'events_per_unit_s')},
                   scope='Retrospective same pair-4 holdouts. Inward amplitude fraction selected on train only; '
                   'uniform control uses the identical selected reduction without protecting first 1.9 ms. '
                   'Outward waveform, delayed feedback, tonic offset, graph and input draws are paired.')
    phase.save_json(OUT / 'summary.json', summary)
    print(json.dumps({arm: m['bands']['fractions'] for arm, m in summary['overall'].items()}), flush=True)


if __name__ == '__main__':
    main()
