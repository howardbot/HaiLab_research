"""Test faster inhibitory-cell aftercurrent decay on frozen pair-4 folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_burst_history_metrics as history
import mechanistic_inhibitory_aftercurrent_model as engine
import mechanistic_postspike_drive_experiment as parent


phase, previous, design, timing, burst, quiet = (parent.phase, parent.previous, parent.design,
                                                parent.timing, parent.burst, parent.quiet)
OUT = parent.OUT.with_name('mechanistic_inhibitory_aftercurrent')
BASE = 'protect_first'
ARMS = (BASE, *engine.MODES)
TAUS = (engine.INHERITED_TAU_S, .00325, .00225)
GUARDS = {'rate_mae_hz': .35, 'psth_rmse_hz': .40, 'variance_log_error': .15,
          'zero_lag_abs_error': .015, 'ultra_mae': .025}


def short_rates(bands):
    rates = np.asarray(bands['events_per_unit_s'])
    return np.column_stack((rates[:, :3].sum(axis=1), rates[:, 3]))


def train_selection(graphs, setup, background, outward, held, e_fraction, real, target, layout):
    rows = []
    keys = ('excess_mae', *GUARDS)
    for tau in TAUS:
        scores = []
        for net, controls in graphs:
            area = net['observed_area']
            p = setup[0]
            result = engine.simulate(net, controls, setup, background, outward, held, e_fraction, tau, 'faster_decay')
            counts, _ = phase.prior.readout(result, p, area)
            score = phase.prior.score(real, phase.prior.profile(counts, *layout, area))
            spikes = burst.simulated_events(result, p, len(area))
            rates = short_rates(quiet.bands(spikes, layout[2], area, round(1. / p.dt_s)))
            error = np.abs(rates - target).mean(axis=0)
            scores.append(dict(score, ultra_mae=error[0], excess_mae=error[1], rates=rates.tolist()))
        mean = {key: np.mean([item[key] for item in scores], axis=0) for key in keys}
        anchor = mean if not rows else rows[0]
        eligible = all(np.all(mean[key] <= np.asarray(anchor[key]) + margin) for key, margin in GUARDS.items())
        rows.append(dict(tau_s=tau, eligible=eligible, graphs=scores, **{key: val.tolist() for key, val in mean.items()}))
    best = min((row for row in rows if row['eligible']), key=lambda row: row['excess_mae'])
    return best['tau_s'], rows


def training_graphs(fit):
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
        layout = design(training, 'sim_', take)
        graphs = [burst.joint.read_train_graph(training, graph, take) for graph in range(2)]
    for net, controls in graphs:
        if net['graph_seed'] in fit['test_graph_seeds'] or controls['seed'] in fit['test_seeds']:
            raise ValueError('Train and holdout graph or seed overlap')
        controls['seed'] += quiet.TRAIN_OFFSET
    return graphs, layout


def score_holdout(fit, p, area, native, layout):
    real = phase.prior.profile(fit['real_counts5ms'], *design(fit, 'real_'), area)
    timing_real = timing.timing_profile(native, fit['real_weights'], area, timing.TICK_HZ)
    real_isi = [item['isi_cdf'][2] for item in timing_real]

    def score(arrays, arm, graph, events):
        metrics = phase.save_comparison(arrays, arm, graph, events, p, area, layout, real, real_isi)
        spikes = burst.simulated_events(events, p, len(area))
        hz = round(1. / p.dt_s)
        inhibitory = arrays['synthetic_inhibitory'][spikes[2]]
        bands = quiet.bands(spikes, layout[2], area, hz)
        briefer = history.history_profile(spikes, layout[2], area, hz)
        synthetic_i = history.history_profile(tuple(column[inhibitory] for column in spikes), layout[2], area, hz)
        profiles = timing.timing_profile(spikes, layout[2], area, hz)
        return dict(metrics, bands=bands, history=briefer, inhibitory_history=synthetic_i,
                    timing=timing.errors(timing_real, profiles), treatment=events.get('inhibitory_treatment'))

    return score


def run_case(job):
    case, prior_case, delayed, outward_case, transfer, config = job
    fold = case['fold']
    checkpoint = OUT / f'fold{fold}.json'
    if checkpoint.exists():
        entry = json.loads(checkpoint.read_text())
        if entry['config'] != config:
            raise ValueError('Incompatible existing inhibitory aftercurrent case')
        for file in entry['graphs']:
            phase.assert_hash(OUT / file['raw_path'], file['raw_sha256'])
        return entry
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in burst.PAIR.split('/')]
        train_profile = phase.prior.profile(data['fine_counts5ms'][train],
                                            *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        train_bands = quiet.bands(timing.trial_events(sessions, fit['train_rows']),
                                  data['weights'][train], area, timing.TICK_HZ)
        graphs, train_layout = training_graphs(fit)
        outward = outward_case['choices']['every_spike']
        background = transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected']
        held = delayed['selected'][parent.SOURCE_ARM]
        e_fraction = prior_case['fraction']
        tau, train_results = train_selection(graphs, setup, background, outward, held, e_fraction,
                                             train_profile, short_rates(train_bands), train_layout)
        print(json.dumps(dict(stage='calibrated', fold=fold, inhibitory_tau_s=tau)), flush=True)

        native = timing.trial_events(sessions, fit['test_rows'])
        real_bands = quiet.bands(native, fit['real_weights'], area, timing.TICK_HZ)
        if real_bands != prior_case['real_bands']:
            raise ValueError('Native recording targets differ from the inherited comparator')
        real_history = history.history_profile(native, fit['real_weights'], area, timing.TICK_HZ)
        layout = design(fit, 'sim_')
        score = score_holdout(fit, p, area, native, layout)
        rows, files = [], []
        for graph, manifest in enumerate(prior_case['graphs']):
            net, controls = phase.load_graph(frozen, graph)
            if (net['graph_seed'], controls['seed']) != (fit['test_graph_seeds'][graph], fit['test_seeds'][graph]):
                raise ValueError('Unexpected held-out graph or seed')
            controls['seed'] += previous.TEST_SEED_OFFSET
            old_path = parent.OUT / manifest['raw_path']
            phase.assert_hash(old_path, manifest['raw_sha256'])
            with np.load(old_path, allow_pickle=False) as raw:
                if (int(raw['graph']), int(raw['fold']), int(raw['seed'])) != (graph, fold, controls['seed']):
                    raise ValueError('Prior simulation graph identity differs')
                for field, expected in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[field], expected)
                baseline = phase.snapshot(raw, f'{BASE}_graph{graph}_')
            if graph == 0 and fold == 0:
                replay = engine.simulate(net, controls, setup, background, outward, held,
                                         e_fraction, engine.INHERITED_TAU_S, 'faster_decay')
                _, observed = phase.prior.readout(replay, p, area)
                for field in phase.EVENTS:
                    np.testing.assert_array_equal(observed[field], baseline[field], err_msg=field)
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area,
                          dt_s=p.dt_s, start_s=p.start_s, conditions=layout[0], groups=layout[1], weights=layout[2],
                          synthetic_inhibitory=net['inhibitory'][:len(area)])
            rows.append(score(arrays, BASE, graph, baseline))
            for mode in engine.MODES:
                events = baseline if tau == engine.INHERITED_TAU_S else engine.simulate(
                    net, controls, setup, background, outward, held, e_fraction, tau, mode)
                if tau != engine.INHERITED_TAU_S:
                    launches = quiet.validate_clock(events, net, p.dt_s, held['hold_s'])
                    if launches != events['deferred_events']['scheduled']:
                        raise ValueError('Inherited quiet-triggered outward current changed scheduling')
                rows.append(score(arrays, mode, graph, events))
            path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(OUT / path, arrays)
            files.append(dict(graph=graph, raw_path=str(path), raw_sha256=phase.digest(OUT / path)))
    record = dict(fold=fold, config=config, tau_s=tau, train=train_results, real_bands=real_bands,
                  real_history=real_history, outer=rows, graphs=files)
    phase.save_json(checkpoint, record)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return record


def history_rates(profiles):
    return np.mean([item['events_per_unit_s'] for item in profiles], axis=0).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    paths = [module.OUT / 'summary.json' for module in (parent, parent.prior, burst, previous)]
    reports = [json.loads(path.read_text()) for path in paths]
    if len(cases) != 4 or any(item['status'] != 'complete' or item['config']['recovery_manifest'] != manifest
                              for item in reports):
        raise ValueError('Expected the complete inherited pair-4 comparison')
    for report in reports:
        for path, sha in report['config']['source_sha256'].items():
            phase.assert_hash(path, sha)
    maps = [{row['fold']: row for row in report['records'] if row.get('pair', burst.PAIR) == burst.PAIR}
            for report in reports]
    config = dict(recovery_manifest=manifest, mat_sha256=reports[0]['config']['mat_sha256'], tau_s=list(TAUS),
                  train_guards=GUARDS, sources={str(path): phase.digest(path) for path in paths},
                  source_sha256={str(Path(path).resolve()): phase.digest(path)
                                 for path in (__file__, engine.__file__, history.__file__)})
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, *(lookup[case['fold']] for lookup in maps), config) for case in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    overall = {arm: parent.mean_scores(records, arm) for arm in ARMS}
    for arm in ARMS:
        rows = [row for record in records for row in record['outer'] if row['arm'] == arm]
        for profile in ('history', 'inhibitory_history'):
            overall[arm][profile + '_events_per_unit_s'] = history_rates([row[profile] for row in rows])
    summary = dict(status='complete', pair=burst.PAIR, config=config, records=records, overall=overall,
                   previous_interval_ms=history.PREVIOUS_INTERVALS, current_interval_ms=history.CURRENT_INTERVALS,
                   real_history_events_per_unit_s=history_rates([row['real_history'] for row in records]),
                   real_bands={key: np.mean([row['real_bands'][key] for row in records], axis=0).tolist()
                               for key in ('fractions', 'events_per_unit_s')},
                   scope='Same four retrospective pair-4 folds. Train picks inhibitory inward decay only. '
                         'Amplitude control matches post-clamp charge for an isolated pulse, leaving outward intact. '
                         'Inhibitory-only history uses the full region exposure and purely synthetic cell labels.')
    phase.save_json(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
