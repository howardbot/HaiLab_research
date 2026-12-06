"""Test quiet-period early release on the four held-out pair-4 folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_burst_control_experiment as burst
import mechanistic_quiet_doublet_model as engine


phase, previous, design, timing = burst.phase, burst.previous, burst.design, burst.timing
OUT = burst.OUT.with_name('mechanistic_quiet_doublet')
ARMS = ('every_spike', 'quiet_clock', 'quiet_doublet')
HOLDS_S = (0., .0015, .0011, .0008)
TRAIN_OFFSET = 690000023
BAND_EDGES_MS = (1., 1.6, 1.8, 2., 5.)


def bands(events, weights, area, hz):
    tick, trial, unit, same = burst.event_order(events)
    take = same & (tick[:-1] >= 0) & (tick[1:] < round(.5 * hz))
    gaps = np.diff(tick)[take]
    region = area[unit[1:][take]]
    mass = weights[trial[1:][take]]
    denominator = np.bincount(region, weights=mass, minlength=2)
    edges = np.rint(np.asarray(BAND_EDGES_MS) * hz / 1000).astype(int)
    counts = np.array([np.bincount(region, weights=mass * ((gaps >= lo) & (gaps < hi)), minlength=2)
                       for lo, hi in zip(edges[:-1], edges[1:], strict=True)])
    return dict(fractions=(counts / denominator).T.tolist(),
                events_per_unit_s=(counts / (weights.sum() * np.bincount(area) * .5)).T.tolist())


def simulate(network, settings, setup, background, outward, duration, relax):
    return engine.simulate(network, settings, setup, background, outward['jump_ns'], outward['dc_pa'], duration, relax)


def validate_clock(result, net, dt, duration):
    step, trial, unit, hold, clamp = (result[key] for key in ('spike_step', 'spike_trial', 'spike_unit',
                                                            'spike_refractory_steps', 'spike_reset_clamp_steps'))
    order = np.lexsort((step, unit, trial))
    step, trial, unit, hold, clamp = (values[order] for values in (step, trial, unit, hold, clamp))
    same = (trial[1:] == trial[:-1]) & (unit[1:] == unit[:-1])
    gap = np.diff(step)
    if np.any(gap[same] <= hold[:-1][same]):
        raise AssertionError('A spike preceded its own release')
    previous = np.r_[step[0], np.where(same, gap, step[1:])]
    units = engine.phenotype.allocate(net)[engine.phenotype.SPARSE] < engine.phenotype.STANDARD_STEPS
    eligible = units[unit] & (previous >= round(engine.QUIET_S / dt))
    short = round(duration / dt)
    np.testing.assert_array_equal(hold, np.where(eligible, short, engine.phenotype.STANDARD_STEPS))
    recovery_units = engine.burst.recovery.feedback_units(net)
    expected_window = np.where(np.isin(unit, recovery_units), round((.0018 - engine.burst.recovery.RESET_CLAMP_S) / dt), 0)
    np.testing.assert_array_equal(hold - clamp, expected_window)
    return int(eligible.sum())


def train_score(result, p, area, real, record_bands, design_values):
    counts, _ = phase.prior.readout(result, p, area)
    profile = phase.prior.profile(counts, *design_values, area)
    metrics = phase.prior.score(real, profile)
    gaps = bands(burst.simulated_events(result, p, len(area)), design_values[2], area, round(1. / p.dt_s))
    diff = np.asarray(gaps['fractions']) - np.asarray(record_bands['fractions'])
    return dict(bands=gaps, ultra_mae=float(np.abs(diff[:, :3].sum(axis=1)).mean()),
                excess_mae=float(np.abs(diff[:, 3]).mean()), **metrics)


def calibrate(networks, setup, background, outward, real, real_bands, train_design):
    p = setup[0]
    rows = []
    reference = None
    for duration in HOLDS_S:
        scores = [train_score(simulate(net, controls, setup, background, outward, duration, True), p,
                              net['observed_area'], real, real_bands, train_design) for net, controls in networks]
        mean = {field: np.mean([score[field] for score in scores], axis=0) for field in
                ('ultra_mae', 'excess_mae', 'rate_mae_hz', 'psth_rmse_hz', 'variance_log_error', 'zero_lag_abs_error')}
        if reference is None:
            reference = mean
        eligible = (mean['excess_mae'] <= reference['excess_mae'] + .015
                    and mean['rate_mae_hz'] <= reference['rate_mae_hz'] + .5
                    and mean['psth_rmse_hz'] <= reference['psth_rmse_hz'] + .5
                    and mean['variance_log_error'] <= reference['variance_log_error'] + .15
                    and np.all(mean['zero_lag_abs_error'] <= reference['zero_lag_abs_error'] + .015))
        rows.append(dict(hold_s=duration, eligible=bool(eligible), **{field: value.tolist() for field, value in mean.items()},
                         graphs=scores))
    winner = min((row for row in rows if row['eligible']), key=lambda row: row['ultra_mae'] + .5 * row['excess_mae'])
    return winner['hold_s'], rows


def run_case(job):
    case, prior, transfer, config, out = job
    fold = case['fold']
    checkpoint = out / f'fold{fold}.json'
    if checkpoint.exists():
        entry = json.loads(checkpoint.read_text())
        if entry['config'] != config:
            raise ValueError('Incompatible existing case')
        for graph in entry['graphs']:
            phase.assert_hash(out / graph['raw_path'], graph['raw_sha256'])
        return entry
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as fit,
          np.load(case['baseline']['raw_path'], allow_pickle=False) as frozen):
        data, train, _ = previous.source_fit(case, fit, config)
        setup = phase.load_and_validate(source, case)
        p, area = setup[0], fit['area']
        sessions = [timing.native_trial_spikes(timing.load(name)) for name in case['pair'].split('/')]
        real_train = phase.prior.profile(data['fine_counts5ms'][train], *(data[key][train] for key in ('condition', 'group', 'weights')), area)
        train_bands = bands(timing.trial_events(sessions, fit['train_rows']), data['weights'][train], area, timing.TICK_HZ)
        recorded = phase.prior.profile(fit['real_counts5ms'], *design(fit, 'real_'), area)
        native = timing.trial_events(sessions, fit['test_rows'])
        recorded_bands = bands(native, fit['real_weights'], area, timing.TICK_HZ)
        recorded_timing = timing.timing_profile(native, fit['real_weights'], area, timing.TICK_HZ)
        real_isi = [item['isi_cdf'][2] for item in recorded_timing]
        branch, = np.flatnonzero(fit['variant_names'] == 'marginalburst_candidate')
        path = str(fit['train_archive_paths'][branch])
        phase.assert_hash(path, str(fit['train_archive_sha256'][branch]))
        with np.load(path, allow_pickle=False) as archive:
            if str(archive['stage']) != 'train':
                raise ValueError('Expected training archive')
            for actual, expected in zip(design(archive, 'sim_'), design(fit, 'sim_train_'), strict=True):
                np.testing.assert_array_equal(actual, expected)
            groups = archive['sim_groups']
            take = np.isin(groups, np.unique(groups)[:2])
            train_layout = design(archive, 'sim_', take)
            networks = [burst.joint.read_train_graph(archive, graph, take) for graph in range(2)]
        for net, controls in networks:
            if net['graph_seed'] in fit['test_graph_seeds'] or controls['seed'] in fit['test_seeds']:
                raise ValueError('Training and holdout overlap')
            controls['seed'] += TRAIN_OFFSET
        outward = prior['choices']['every_spike']
        background = (transfer['rms_pa'], transfer['post_scale'], transfer['calibration']['selected'])
        duration, candidates = calibrate(networks, setup, background, outward, real_train, train_bands, train_layout)
        print(json.dumps(dict(stage='calibrated', fold=fold, hold_s=duration)), flush=True)
        layout = design(fit, 'sim_')
        outer = []
        files = []
        for graph in range(2):
            network, controls = phase.load_graph(frozen, graph)
            if network['graph_seed'] != fit['test_graph_seeds'][graph] or controls['seed'] != fit['test_seeds'][graph]:
                raise ValueError('Unexpected held-out graph and seed')
            origin = prior['graphs'][graph]
            path = burst.OUT / origin['raw_path']
            phase.assert_hash(path, origin['raw_sha256'])
            controls['seed'] += previous.TEST_SEED_OFFSET
            with np.load(path, allow_pickle=False) as raw:
                if (int(raw['graph']), int(raw['fold']), int(raw['seed'])) != (graph, fold, controls['seed']):
                    raise ValueError('Parent raw archive identity differs')
                for name, value in zip(('conditions', 'groups', 'weights'), layout, strict=True):
                    np.testing.assert_array_equal(raw[name], value)
                baseline = phase.snapshot(raw, f'every_spike_graph{graph}_')
            arrays = dict(pair=burst.PAIR, fold=fold, graph=graph, seed=controls['seed'], area=area, dt_s=p.dt_s,
                          start_s=p.start_s, conditions=layout[0], groups=layout[1], weights=layout[2])
            for arm in ARMS:
                active = duration > 0. and arm != 'every_spike'
                result = (simulate(network, controls, setup, background, outward, duration, arm == 'quiet_doublet')
                          if active else baseline)
                clocks = validate_clock(result, network, p.dt_s, duration) if active else 0
                metrics = phase.save_comparison(arrays, arm, graph, result, p, area, layout, recorded, real_isi)
                events = burst.simulated_events(result, p, len(area))
                full_timing = timing.timing_profile(events, layout[2], area, round(1. / p.dt_s))
                outer.append(dict(metrics, shortened_launches=clocks, timing=timing.errors(recorded_timing, full_timing),
                                  bands=bands(events, layout[2], area, round(1. / p.dt_s))))
            raw_path = Path('raw') / f'fold{fold}_graph{graph}.npz'
            phase.atomic_savez(out / raw_path, arrays)
            files.append(dict(graph=graph, raw_path=str(raw_path), raw_sha256=phase.digest(out / raw_path)))
    row = dict(fold=fold, config=config, hold_s=duration, candidates=candidates, outer=outer,
               real_bands=recorded_bands, graphs=files)
    phase.save_json(checkpoint, row)
    print(json.dumps(dict(stage='complete', fold=fold)), flush=True)
    return row


def summarize(records):
    result = {}
    for arm in ARMS:
        rows = [row for case in records for row in case['outer'] if row['arm'] == arm]
        result[arm] = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in phase.SCORE_KEYS}
        result[arm]['bands'] = {key: np.mean([row['bands'][key] for row in rows], axis=0).tolist()
                                for key in ('fractions', 'events_per_unit_s')}
        result[arm]['timing'] = [{key: np.mean([row['timing'][area][key] for row in rows], axis=0).tolist()
                                  for key in rows[0]['timing'][area]} for area in range(2)]
        result[arm]['shortened_launches'] = sum(row['shortened_launches'] for row in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cases, manifest = phase.prior.prepare()
    cases = [case for case in cases if case['pair'] == burst.PAIR]
    source_paths = (burst.OUT / 'summary.json', previous.OUT / 'summary.json')
    parent, transfer = [json.loads(path.read_text()) for path in source_paths]
    if len(cases) != 4 or any(report['config']['recovery_manifest'] != manifest for report in (parent, transfer)):
        raise ValueError('Expected consistent four-fold input archives')
    old = {row['fold']: row for row in parent['records']}
    background = {row['fold']: row for row in transfer['records'] if row['pair'] == burst.PAIR}
    for report in (parent, transfer):
        for path, sha in report['config']['source_sha256'].items():
            phase.assert_hash(path, sha)
    config = dict(recovery_manifest=manifest, sources={str(path): phase.digest(path) for path in source_paths},
                  mat_sha256=parent['config']['mat_sha256'], holds_s=HOLDS_S, quiet_s=engine.QUIET_S,
                  source_sha256={str(Path(path).resolve()): phase.digest(path) for path in (__file__, engine.__file__)})
    config = json.loads(json.dumps(config))
    (OUT / 'raw').mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_case, [(case, old[case['fold']], background[case['fold']], config, OUT) for case in cases]))
    report = dict(status='complete', pair=burst.PAIR, cases=len(rows), config=config, arms=ARMS, bands_ms=BAND_EDGES_MS,
                  overall=summarize(rows), records=rows,
                  real_bands={key: np.mean([row['real_bands'][key] for row in rows], axis=0).tolist()
                              for key in ('fractions', 'events_per_unit_s')},
                  scope='Pair-4 retrospective paired holdout, same graphs, inputs, random trials and DC. Shortened hold and clamp '
                  'are latched for a fixed synthetic E subset after 15 ms of own-cell silence. Both short-clock arms use the '
                  'same training-selected hold; only quiet_doublet omits the extra outward jump on those spikes.')
    phase.save_json(OUT / 'summary.json', report)
    print(json.dumps({key: row['bands']['fractions'] for key, row in report['overall'].items()}), flush=True)


if __name__ == '__main__':
    main()
