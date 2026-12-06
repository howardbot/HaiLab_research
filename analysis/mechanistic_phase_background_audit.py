"""Recount the phase experiment on symmetric lag windows and equal epochs."""

import json
from pathlib import Path

import numpy as np

from mechanistic_clockrefine_experiment import assert_hash, digest, save_json
from mechanistic_phase_background_experiment import ARMS, OUT
from mechanistic_structure_pairing import balanced_grid, population, residual
from mechanistic_timing_reliability import matched_rows


LAGS = np.arange(-10, 11)
INTERVALS = (slice(0, 50), slice(50, 100), slice(100, 150))


def counts(archive, stem):
    area = archive['area']
    step = archive[stem + 'spike_step']
    unit = archive[stem + 'spike_unit']
    trial = archive[stem + 'spike_trial']
    dt, start = (float(archive[name]) for name in ('dt_s', 'start_s'))
    bins = (step - round((-.25 - start) / dt)) // round(.005 / dt)
    keep = (bins >= 0) & (bins < 150)
    values = np.zeros((int(archive[stem + 'n_trials']), 150, len(area)), dtype=np.int16)
    np.add.at(values, (trial[keep], bins[keep], unit[keep]), 1)
    return values


def correlation(first, second):
    return float(np.sum(first * second) / (np.linalg.norm(first) * np.linalg.norm(second)))


def timing(rows, area):
    grid, _ = balanced_grid([rows])
    activity = residual(population(grid, area)).reshape(-1, 150, 2)
    output = []
    for interval in INTERVALS:
        x, y = activity[:, interval].transpose(2, 0, 1)
        start, end = 10, x.shape[1] - 10
        values = np.array([(correlation(x[:, start:end], y[:, start + k:end + k])
                            + correlation(x[:, start - k:end - k], y[:, start:end])) / 2 for k in LAGS])
        output.append([correlation(x, y), values[abs(LAGS) <= 1].mean() - values[abs(LAGS) >= 4].mean()])
    return np.asarray(output)


def verify(summary_path):
    summary = json.loads(summary_path.read_text())
    earlier_path = Path(summary['config']['stationary_summary'])
    assert_hash(earlier_path, summary['config']['stationary_sha256'])
    earlier = json.loads(earlier_path.read_text())
    case_keys = {(case['pair'], case['fold']) for case in summary['records']}
    if len(case_keys) != len(summary['records']) or len(case_keys) != 16:
        raise ValueError('Expected sixteen unique held-out cases')
    inputs = {(case['pair'], case['fold']): case for case in earlier['records']}
    rows = []
    for case in summary['records']:
        pair, fold = case['pair'], case['fold']
        raw_path = summary_path.parent / 'raw' / (pair.replace('/', '_') + f'_fold{fold}.npz')
        assert_hash(raw_path, case['archive_sha256'])
        fit_path, = (Path(name) for name in inputs[pair, fold]['sources'] if name.endswith('_fit.npz'))
        assert_hash(fit_path, inputs[pair, fold]['sources'][str(fit_path)])
        with (np.load(raw_path, allow_pickle=False) as archive,
              np.load(fit_path, allow_pickle=False) as fit):
            area = fit['area']
            weights, _ = matched_rows(fit)
            keep = weights > 0
            recorded = timing(dict(counts=fit['real_counts5ms'][keep], condition=fit['real_conditions'][keep],
                                   block=fit['real_groups'][keep], rows=fit['test_rows'][keep]), area)
            design = dict(condition=archive['conditions'], block=archive['groups'], rows=np.arange(len(archive['groups'])))
            for arm in ARMS:
                for graph in range(2):
                    simulated = timing(dict(design, counts=counts(archive, f'{arm}_graph{graph}_')), area)
                    rows.append(dict(pair=pair, fold=fold, arm=arm, graph=graph,
                                     real=recorded.tolist(), simulated=simulated.tolist(),
                                     abs_error=np.abs(recorded - simulated).tolist(),
                                     drop_error=np.abs((recorded[0] - recorded[1:].mean(axis=0))
                                                       - (simulated[0] - simulated[1:].mean(axis=0))).tolist()))
    means = {arm: {field: np.mean([row[field] for row in rows if row['arm'] == arm], axis=0).tolist()
                   for field in ('real', 'simulated', 'abs_error', 'drop_error')} for arm in ARMS}
    return dict(source_sha256=digest(__file__), summary_sha256=digest(summary_path),
                scope='Balanced exact condition cells. Equal 250 ms windows. Columns are r0 and fixed-anchor near-minus-flank.',
                windows_ms=[[-250, 0], [0, 250], [250, 500]], overall=means, rows=rows)


if __name__ == '__main__':
    audit = verify(OUT / 'summary.json')
    save_json(OUT / 'equal_epochs_audit.json', audit)
    print(json.dumps(audit['overall']), flush=True)
