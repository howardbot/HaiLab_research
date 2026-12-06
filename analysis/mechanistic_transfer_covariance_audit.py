"""Check held-out transfer variance by separating unit and cross-unit terms."""

import argparse
import json
from pathlib import Path

import numpy as np

from mechanistic_clockrefine_experiment import ROOT, assert_hash, digest, save_json
from mechanistic_fast_background_experiment import prepare
from simulation_statistics import collapse_group_condition_cells


OUT = ROOT / 'results/simulation_network/mechanistic_transfer_background'
ARMS = ('frozen', 'fast_only', 'partitioned')
COMPONENTS = ('total', 'unit_diagonal', 'cross_unit')


def components(counts, condition, group, weights, area):
    cells, conditions, groups, _ = collapse_group_condition_cells(counts, condition, group, weights)
    n_conditions, n_groups = len(np.unique(conditions)), len(np.unique(groups))
    if (n_conditions < 2 or n_groups < 2 or len(cells) != n_conditions * n_groups
            or not np.all(conditions.reshape(n_groups, n_conditions) == np.unique(conditions))):
        raise ValueError('Expected a complete matched condition-by-block layout')
    matrix = cells.reshape(n_groups, n_conditions, len(area))
    residual = matrix - matrix.mean(axis=0, keepdims=True) - matrix.mean(axis=1, keepdims=True) + matrix.mean(axis=(0, 1))
    dof = (n_conditions - 1) * (n_groups - 1)
    result = []
    for region in range(2):
        unit = residual[..., area == region]
        norm = dof * unit.shape[-1] ** 2
        diagonal = np.sum(unit ** 2) / norm
        total = np.sum(unit.sum(axis=-1) ** 2) / norm
        result.append([total, diagonal, total - diagonal])
    return np.asarray(result)


def native_counts(raw, arm, area):
    stem = arm + '_graph0_'
    dt_s, start_s = float(raw['dt_s']), float(raw['start_s'])
    first = round(-start_s / dt_s)
    last = first + round(.500 / dt_s)
    steps, trials, units = (raw[stem + 'spike_' + key] for key in ('step', 'trial', 'unit'))
    inside = (steps >= first) & (steps < last)
    n_trials = int(raw[stem + 'n_trials'])
    flat = np.bincount(trials[inside] * len(area) + units[inside], minlength=n_trials * len(area))
    return flat.reshape(n_trials, len(area))


def averages(rows, arm):
    data = [row for row in rows if row['arm'] == arm]
    recorded = np.asarray([row['recorded'] for row in data])
    simulated = np.asarray([row['simulated'] for row in data])
    return dict(recorded=recorded.mean(axis=0).tolist(), simulated=simulated.mean(axis=0).tolist(),
                normalized_mae=np.abs(simulated - recorded).mean(axis=0).tolist())


def audit(report_path):
    report = json.loads(report_path.read_text())
    manifest, manifest_sha = prepare()
    cases = {(row['pair'], row['fold']): row for row in manifest}
    rows = []
    for fold in report['records']:
        pair, index = fold['pair'], fold['fold']
        source = cases[pair, index]
        if (fold['parent_fit'], fold['parent_fit_sha256']) != (source['parent_fit_path'], source['parent_fit_sha256']):
            raise ValueError(f'Unexpected fit source for {pair}, fold {index}')
        assert_hash(source['parent_fit_path'], source['parent_fit_sha256'])
        with np.load(source['parent_fit_path'], allow_pickle=False) as fit:
            area = fit['area']
            design = [fit['real_' + key] for key in ('conditions', 'groups', 'weights')]
            recorded = components(fit['real_counts5ms'][:, 50:].sum(axis=1), *design, area)
        for graph in fold['graphs']:
            number = graph['graph']
            filename = f"{pair.replace('/', '_')}_fold{index}_graph{number}.npz"
            path = report_path.parent / 'raw' / filename
            assert_hash(path, graph['raw_sha256'])
            by_arm = {row['arm']: row for row in fold['outer'] if row['graph'] == number}
            if set(by_arm) != set(ARMS):
                raise ValueError(f'Missing expected arm in {filename}')
            with np.load(path, allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw['area'], area)
                np.testing.assert_allclose(raw['real_variance'], recorded[:, 0], rtol=0, atol=1e-12)
                design = [raw[key] for key in ('conditions', 'groups', 'weights')]
                for arm in ARMS:
                    simulated = components(native_counts(raw, arm, area), *design, area)
                    normalized = simulated / recorded[:, :1]
                    np.testing.assert_allclose(normalized[:, 0], by_arm[arm]['variance_ratio'], rtol=0, atol=1e-12)
                    rows.append(dict(pair=pair, fold=index, graph=number, arm=arm,
                                     recorded=(recorded / recorded[:, :1]).tolist(), simulated=normalized.tolist()))
    if len(rows) != 72 or len({(r['pair'], r['fold'], r['graph'], r['arm']) for r in rows}) != 72:
        raise ValueError('Expected 3 recording pairs × 4 folds × 2 graphs × 3 arms')
    by_pair = {}
    for pair in sorted({row['pair'] for row in rows}):
        subset = [row for row in rows if row['pair'] == pair]
        by_pair[pair] = {arm: averages(subset, arm) for arm in ARMS}
    return dict(status='complete', cases=len(rows), report_sha256=digest(report_path), source_sha256=digest(__file__),
                manifest_sha256=manifest_sha, window_ms=[0, 500], components=COMPONENTS, areas=['CIP', 'V3A'],
                units='Each contribution is divided by its measured area total before averaging.', by_pair=by_pair, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=OUT / 'summary.json')
    args = parser.parse_args()
    result = audit(args.report)
    save_json(args.report.with_name('covariance_audit.json'), result)
    print(json.dumps(result['by_pair']), flush=True)


if __name__ == '__main__':
    main()
