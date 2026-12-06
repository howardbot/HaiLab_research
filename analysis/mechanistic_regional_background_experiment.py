"""Test independent slow regional drive on the low-variance CIP_2/V3A_2 recording."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_fast_background_experiment as fast
import mechanistic_phase_background_model as engine


PAIR = 'CIP_2/V3A_2'
OUT = fast.parent.OUT.with_name('mechanistic_regional_background')
AMPLITUDES_PA = (0., 10., 20., 30., 40.)
INITIAL_DRIVER_SHA256 = 'eaacaa7f32135f7fe0bb3baebad84b39826d335d0ebfbca23de24802576f6b7a'
RATE_MARGIN_HZ = .5
PSTH_MARGIN_HZ = .5
ARMS = ('frozen', 'slow_regional')
METRICS = ('rate_mae_hz', 'psth_rmse_hz', 'variance_ratio', 'variance_log_error', 'zero_lag',
           'zero_lag_abs_error', 'timing_contrast', 'timing_contrast_abs_error', 'lag_rmse', 'short_isi_abs_error')


def design(archive, prefix, take=slice(None)):
    return tuple(archive[prefix + key][take] for key in ('conditions', 'groups', 'weights'))


def simulate(network, controls, setup, amplitude):
    p, mechanism, pulses, rise = setup
    visual = fast.parent.VISUAL
    waveform = visual.waveform.match(p.dt_s, p.refractory_s, controls['aftercurrent_peak_pa'], visual.SPEED)
    ref_steps = np.full(len(network['area']), round(p.refractory_s / p.dt_s), dtype=int)
    return engine.simulate(network, p, pulses, rms_pa=0., shared=False, regional_rms_pa=amplitude, **controls,
                           mechanism=mechanism, tau_by_area=rise, **visual.MODEL,
                           earlier_waveform=waveform, state_threshold=visual.state.THRESHOLD,
                           refractory_steps_by_unit=ref_steps)


def fit_amplitude(archive, training, setup, area, train_profile, amplitudes, cached):
    if str(training['stage']) != 'train':
        raise ValueError('Expected the frozen training archive')
    for expected, actual in zip(design(archive, 'sim_train_'), design(training, 'sim_'), strict=True):
        np.testing.assert_array_equal(expected, actual)
    groups = training['sim_groups']
    take = np.isin(groups, np.unique(groups)[:fast.TRAIN_DESIGN_GROUPS])
    train_design = design(training, 'sim_', take)
    network, controls = fast.training_graph(training, take)
    if network['graph_seed'] in archive['test_graph_seeds'] or controls['seed'] in archive['test_seeds']:
        raise ValueError('Calibration graph or seed overlaps a held-out case')
    candidates = []
    for amplitude in amplitudes:
        if amplitude in cached:
            candidates.append(cached[amplitude].copy())
            continue
        result = simulate(network, controls, setup, amplitude)
        counts, _ = fast.readout(result, setup[0], area)
        metrics = fast.score(train_profile, fast.profile(counts, *train_design, area))
        candidates.append(dict(rms_pa=amplitude, **metrics))
    base = candidates[0]
    for row in candidates:
        row['eligible'] = bool(row['rate_mae_hz'] <= base['rate_mae_hz'] + RATE_MARGIN_HZ and
                               row['psth_rmse_hz'] <= base['psth_rmse_hz'] + PSTH_MARGIN_HZ)
    selected = min((row for row in candidates if row['eligible']), key=lambda row: row['variance_log_error'])
    return selected['rms_pa'], candidates


def run_case(job):
    case, out, provenance, cache = job
    fold = case['fold']
    raw_path = out / 'raw' / f'fold{fold}.npz'
    checkpoint = out / f'fold{fold}.json'
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved['provenance'] != provenance:
            raise ValueError(f'Incompatible checkpoint: {checkpoint}')
        fast.assert_hash(raw_path, saved['raw_sha256'])
        return saved
    base = case['baseline']
    sources = {case['source_path']: case['source_sha256'], case['parent_fit_path']: case['parent_fit_sha256'],
               base['raw_path']: base['raw_sha256']}
    for path, checksum in sources.items():
        fast.assert_hash(path, checksum)
    with (np.load(case['source_path'], allow_pickle=False) as source,
          np.load(case['parent_fit_path'], allow_pickle=False) as archive,
          np.load(base['raw_path'], allow_pickle=False) as outer):
        setup = fast.load_and_validate(source, case)
        area = archive['area']
        data = fast.fit.real_data(tuple(PAIR.split('/')))
        for name, checksum in data['sources'].items():
            if checksum != provenance['mat_sha256'][name]:
                raise ValueError(f'Recording provenance changed: {name}')
        np.testing.assert_array_equal(data['area'], area)
        train = np.isin(data['source_rows'], archive['train_rows'])
        test = np.isin(data['source_rows'], archive['test_rows'])
        if np.any(train & test):
            raise ValueError('Training and held-out trials overlap')
        np.testing.assert_array_equal(data['source_rows'][train], archive['train_rows'])
        np.testing.assert_array_equal(data['source_rows'][test], archive['test_rows'])
        np.testing.assert_array_equal(data['fine_counts5ms'][test], archive['real_counts5ms'])
        train_fields = tuple(data[key][train] for key in ('condition', 'group', 'weights'))
        train_profile = fast.profile(data['fine_counts5ms'][train], *train_fields, area)
        branch, = np.flatnonzero(archive['variant_names'] == 'marginalburst_candidate')
        train_path = str(archive['train_archive_paths'][branch])
        sources[train_path] = str(archive['train_archive_sha256'][branch])
        fast.assert_hash(train_path, sources[train_path])
        cached = {}
        if cache is not None:
            fast.assert_hash(cache, provenance['train_cache_sha256'][str(cache)])
            first = json.loads(cache.read_text())
            expected = {key: val for key, val in provenance.items()
                        if key not in ('train_cache_sha256', 'driver_sha256', 'amplitudes_pa')}
            expected.update(driver_sha256=INITIAL_DRIVER_SHA256, amplitudes_pa=list(AMPLITUDES_PA))
            if first['provenance'] != expected or first['sources'] != sources or first['fold'] != fold:
                raise ValueError(f'Incompatible initial training cache: {cache}')
            cached = {row['rms_pa']: row for row in first['train']}
            if set(cached) != set(AMPLITUDES_PA):
                raise ValueError(f'Incomplete initial training cache: {cache}')
        with np.load(train_path, allow_pickle=False) as training:
            selected, candidates = fit_amplitude(archive, training, setup, area, train_profile,
                                                 provenance['amplitudes_pa'], cached)
        print(json.dumps(dict(stage='train_selected', fold=fold, rms_pa=selected)), flush=True)

        heldout = fast.profile(archive['real_counts5ms'], *design(archive, 'real_'), area)
        heldout_design = design(archive, 'sim_')
        numerators, denominators = fast.fit.real_isi(data, test)
        real_short = numerators[:, 2] / denominators
        p = setup[0]
        arrays = dict(area=area, dt_s=p.dt_s, start_s=p.start_s, pair=PAIR, fold=fold, rms_pa=selected,
                      real_variance=heldout[2], real_lag=heldout[1], real_curve=heldout[0],
                      conditions=heldout_design[0], groups=heldout_design[1], weights=heldout_design[2])
        rows = []
        for graph in range(2):
            network, controls = fast.load_graph(outer, graph)
            if network['graph_seed'] != archive['test_graph_seeds'][graph] or controls['seed'] != archive['test_seeds'][graph]:
                raise ValueError('Held-out graph or seed differs from the frozen reference')
            prefix = f'outer_graph{graph}_'
            frozen = {key: outer[prefix + key] for key in ('n_trials', 'spike_step', 'spike_trial', 'spike_unit')}
            changed = simulate(network, controls, setup, selected) if selected else frozen
            for arm, events in zip(ARMS, (frozen, changed), strict=True):
                counts, observed = fast.readout(events, p, area)
                profile = fast.profile(counts, *heldout_design, area)
                short = fast.short_gaps(observed, p, area)
                records = dict(observed, lag=profile[1], curve=profile[0], variance=profile[2])
                arrays.update({f'{arm}_graph{graph}_{key}': value for key, value in records.items()})
                rows.append(dict(arm=arm, graph=graph, **fast.score(heldout, profile),
                                 fraction_isi_under_5ms=short.tolist(), short_isi_abs_error=abs(real_short - short).tolist()))

    fast.atomic_savez(raw_path, arrays)
    saved = dict(pair=PAIR, fold=fold, rms_pa=selected, train=candidates, outer=rows, sources=sources,
                 real_zero_lag=heldout[1][:, fast.ZERO].tolist(), provenance=provenance,
                 raw_sha256=fast.digest(raw_path))
    fast.save_json(checkpoint, saved)
    print(json.dumps(dict(stage='case_complete', fold=fold, rms_pa=selected)), flush=True)
    return saved


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output-dir', type=Path, default=OUT)
    cli.add_argument('--amplitudes', type=float, nargs='+', default=AMPLITUDES_PA)
    cli.add_argument('--reuse-initial-training', type=Path)
    args = cli.parse_args()
    if (args.amplitudes[0] != 0 or not np.isfinite(args.amplitudes).all()
            or any(a >= b for a, b in zip(args.amplitudes, args.amplitudes[1:]))):
        cli.error('Use finite strictly increasing amplitudes starting at 0 pA')
    cases, parent_sha = fast.prepare()
    cases = [case for case in cases if case['pair'] == PAIR]
    if {case['fold'] for case in cases} != set(range(4)) or len(cases) != 4:
        raise ValueError(f'Expected four complete folds for {PAIR}')
    manifest = json.loads((fast.parent.OUT / 'manifest.json').read_text())
    mat_hashes = {Path(key).stem: value for key, value in manifest['input_sha256'].items() if Path(key).suffix == '.mat'}
    provenance = dict(driver_sha256=fast.digest(__file__), engine_sha256=fast.digest(engine.__file__),
                      helper_sha256=fast.digest(fast.__file__), parent_sha256=parent_sha,
                      mat_sha256=mat_hashes, amplitudes_pa=list(args.amplitudes), train_groups=fast.TRAIN_DESIGN_GROUPS,
                      rate_guard_margin_hz=RATE_MARGIN_HZ, psth_guard_margin_hz=PSTH_MARGIN_HZ,
                      regional_tau_s=engine.REGIONAL_TAU_S)
    caches = {case['fold']: None for case in cases}
    if args.reuse_initial_training is not None:
        caches = {fold: args.reuse_initial_training.resolve() / f'fold{fold}.json' for fold in caches}
        provenance['train_cache_sha256'] = {str(path): fast.digest(path) for path in caches.values()}
    (args.output_dir / 'raw').mkdir(parents=True, exist_ok=True)
    jobs = [(case, args.output_dir, provenance, caches[case['fold']]) for case in sorted(cases, key=lambda case: case['fold'])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(run_case, jobs))
    overall = {}
    for arm in ARMS:
        rows = [row for record in records for row in record['outer'] if row['arm'] == arm]
        overall[arm] = {name: np.mean([row[name] for row in rows], axis=0).tolist() for name in METRICS}
    result = dict(status='complete', scope='Retrospective low-variance pair. Independent regional noise only. '
                  'Amplitude is selected by TRAIN log-variance error with rate and PSTH safeguards. PRE then POST; CIP then V3A.',
                  cases=len(records), pair=PAIR, provenance=provenance, records=records, overall=overall,
                  real_zero_lag=np.mean([row['real_zero_lag'] for row in records], axis=0).tolist())
    fast.save_json(args.output_dir / 'summary.json', result)
    print(json.dumps(overall), flush=True)


if __name__ == '__main__':
    main()
