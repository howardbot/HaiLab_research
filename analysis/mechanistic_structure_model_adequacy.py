"""Audit absolute adequacy of TRAIN-selected circuits from archived activity."""

from collections import defaultdict
from itertools import combinations
import json

import numpy as np

from mechanistic_structure_constraints import (
    FAMILIES, MATCHED_FAMILIES, OUT as CONSTRAINTS, ROOT, SOURCE, ZERO,
    assert_hash, digest, error, rates, read_json, save_json,
)
from mechanistic_lif_validation import (
    area_curve, covariance, lagged_correlation, population_residuals,
)


OUT = ROOT / 'results/mechanistic_structure_model_adequacy'
MARGIN = 2.0
AREAS = ('CIP', 'V3A')
GATES = (
    'rate', 'psth', 'variance_cip', 'variance_v3a', 'variance_both',
    'rate_then_psth', 'rate_then_psth_then_variance',
)


def profile(counts, condition, group, weights, area):
    curve = area_curve(counts, area, weights)
    residual, dof = population_residuals(counts, condition, group, weights, area)
    variance = np.diag(covariance(residual, dof))
    if np.any(~np.isfinite(variance)) or np.any(variance <= 0):
        raise ValueError('Each area must have a positive finite residual count variance')
    return curve, lagged_correlation(residual), variance


def difference(recorded, candidate):
    return dict(
        **error(recorded[:2], candidate[:2]),
        variance_abs_log_error=np.abs(np.log(candidate[2]) - np.log(recorded[2])).tolist(),
        real_zero_lag=float(recorded[1][ZERO]),
        simulated_zero_lag=float(candidate[1][ZERO]),
    )


def verify_design(fit):
    condition, group, weights = (fit['real_' + name] for name in ('conditions', 'groups', 'weights'))
    conditions, groups = np.unique(condition), np.unique(group)
    if len(conditions) != 96 or len(groups) != 2:
        raise ValueError('Expected both held-out groups to represent all 96 conditions')
    cells = np.column_stack((condition, group))
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    mass = np.bincount(inverse, weights=weights)
    if len(mass) != 192 or not np.allclose(mass, mass[0]):
        raise ValueError('Expected equal weight for all 192 condition-by-group cells')


def repeatability(folds):
    rows = np.concatenate([value['trial_rows'] for value in folds.values()])
    if len(folds) != 4 or len(np.unique(rows)) != len(rows):
        raise ValueError('Expected four disjoint held-out trial pools per pair')
    contrasts = [
        dict(left_fold=left, right_fold=right,
             **difference(first['profile'], second['profile']))
        for (left, first), (right, second) in combinations(sorted(folds.items()), 2)
    ]
    curve = float(np.mean([value['psth_rmse_hz'] for value in contrasts]))
    variance = np.mean([value['variance_abs_log_error'] for value in contrasts], axis=0)
    return dict(
        fold_trials={fold: len(value['trial_rows']) for fold, value in folds.items()},
        comparisons=contrasts,
        mean_psth_rmse_hz=curve,
        mean_variance_abs_log_ratio=variance.tolist(),
        psth_limit_hz=MARGIN * curve,
        variance_abs_log_error_limit=(MARGIN * variance).tolist(),
        mean_zero_lag_abs_difference=float(np.mean([x['zero_lag_abs_error'] for x in contrasts])),
    )


def assess(recorded, simulated, limits):
    details = difference(recorded, simulated)
    real_rates = rates(recorded[0])
    rate_error = np.abs(rates(simulated[0]) - real_rates)
    rate_limit = np.maximum(1.0, .1 * real_rates)
    rate = bool(np.all(rate_error <= rate_limit))
    psth = details['psth_rmse_hz'] <= limits['psth_limit_hz']
    cip, v3a = (bool(value <= limit) for value, limit in zip(
        details['variance_abs_log_error'], limits['variance_abs_log_error_limit'], strict=True
    ))
    return dict(
        **details, rate_abs_error_hz=rate_error.tolist(), rate_limit_hz=rate_limit.tolist(),
        real_variance=recorded[2].tolist(), simulated_variance=simulated[2].tolist(),
        gates=dict(rate=rate, psth=psth, variance_cip=cip, variance_v3a=v3a,
                   variance_both=cip and v3a, rate_then_psth=rate and psth,
                   rate_then_psth_then_variance=rate and psth and cip and v3a),
    )


def zero_lag_summary(cases):
    if not cases:
        return None
    return {key: float(np.mean([value[key] for value in cases]))
            for key in ('real_zero_lag', 'simulated_zero_lag', 'zero_lag_abs_error')}


def variance_summary(cases):
    if not cases:
        return None
    real = np.asarray([value['real_variance'] for value in cases])
    simulated = np.asarray([value['simulated_variance'] for value in cases])
    ratio = simulated / real
    return dict(mean_simulated_over_real=ratio.mean(axis=0).tolist(),
                range_simulated_over_real=[ratio.min(axis=0).tolist(), ratio.max(axis=0).tolist()],
                below_real_counts=(ratio < 1).sum(axis=0).tolist())


def gate_summary(rows, families):
    result = {}
    for gate in GATES:
        selected = [row for row in rows if all(row['families'][family]['gates'][gate] for family in families)]
        result[gate] = dict(
            count=len(selected),
            by_pair={pair: sum(row['pair'] == pair for row in selected)
                     for pair in sorted({row['pair'] for row in rows})},
            cases=[{key: row[key] for key in ('pair', 'fold', 'graph')} for row in selected],
            zero_lag_by_family={family: zero_lag_summary([row['families'][family] for row in selected])
                                for family in families},
            variance_by_family={family: variance_summary([row['families'][family] for row in selected])
                                for family in families},
        )
    return result


def replay_reference(rows, main, prior):
    if main['rate']['cases'] != prior['common_rate_graphs']:
        raise AssertionError('The previous common rate support did not replay')
    for family in MATCHED_FAMILIES:
        observed = main['rate']['zero_lag_by_family'][family]
        expected = prior['common_rate_support'][family]
        for key, value in observed.items():
            np.testing.assert_array_equal(value, expected[key])
    for family in FAMILIES:
        simulated = [row['families'][family] for row in rows]
        actual = zero_lag_summary(simulated)
        expected = prior['all_graphs'][family]
        for key, value in actual.items():
            np.testing.assert_array_equal(value, expected[key])
    return dict(common_rate_support=len(main['rate']['cases']), matched_and_full_zero_lag_exact=True)


def main():
    manifest_path = SOURCE / 'manifest.json'
    prior_path = CONSTRAINTS / 'summary.json'
    sources = {str(path): digest(path) for path in (manifest_path, prior_path)}
    manifest = json.loads(read_json(manifest_path))
    if manifest['status'] != 'complete':
        raise ValueError('A complete archived sweep is required')
    recordings, simulations = defaultdict(dict), []
    for filename, checksum in sorted(manifest['output_fit_sha256'].items()):
        path = SOURCE / filename
        assert_hash(path, checksum)
        sources[str(path)] = checksum
        with np.load(path, allow_pickle=False) as fit:
            verify_design(fit)
            pair, fold, area = str(fit['pair']), int(fit['fold']), fit['area']
            real_metadata = [fit['real_' + key] for key in ('conditions', 'groups', 'weights')]
            sim_metadata = [fit['sim_' + key] for key in ('conditions', 'groups', 'weights')]
            recordings[pair][fold] = dict(
                profile=profile(fit['real_counts5ms'], *real_metadata, area),
                trial_rows=fit['test_rows'],
            )
            indices = dict(zip(map(str, fit['family_names']), fit['family_selected_indices'], strict=True))
            draws = fit['all_sim_counts5ms']
            if tuple(indices) != FAMILIES or draws.shape[1] != 2:
                raise ValueError('Expected two archived graph draws for each of eight families')
            for graph in range(draws.shape[1]):
                candidates = {family: profile(draws[index, graph], *sim_metadata, area)
                              for family, index in indices.items()}
                simulations.append((pair, fold, graph, candidates))

    repeat = {pair: repeatability(folds) for pair, folds in recordings.items()}
    rows = [
        dict(pair=pair, fold=fold, graph=graph, families={
            family: assess(recordings[pair][fold]['profile'], candidate, repeat[pair])
            for family, candidate in candidates.items()
        })
        for pair, fold, graph, candidates in simulations
    ]
    if len(rows) != 32 or len(repeat) != 4:
        raise ValueError('Expected 32 graph observations from four recording pairs')
    common = dict(main_four=gate_summary(rows, MATCHED_FAMILIES), all_eight=gate_summary(rows, FAMILIES))
    by_family = {family: gate_summary(rows, (family,)) for family in FAMILIES}
    replay = replay_reference(rows, common['main_four'], json.loads(read_json(prior_path)))
    output = dict(
        status='complete', graph_observations=len(rows), recording_pairs=len(repeat), areas=AREAS,
        main_families=MATCHED_FAMILIES, all_families=FAMILIES, margin=MARGIN,
        rate_order=('CIP baseline', 'V3A baseline', 'CIP 0–500 ms', 'V3A 0–500 ms'),
        real_repeatability_by_pair=repeat, gate_counts_by_family=by_family, common_support=common,
        archive_replay=replay, rows=rows, input_sha256=sources, source_sha256=digest(__file__),
        scope='Retrospective sensitivity using TRAIN-selected candidates and weighted held-out cells. '
              'Four disjoint 96-condition, two-group sets per recording give six overlapping comparisons. '
              'Variance is the condition-and-group residual 0–500 ms population spike-count variance '
              'for each area. The twofold repeatability margin is an analysis convention. '
              'Gate outcomes assess these implementations and provide no test of anatomical existence.',
    )
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / 'summary.json', output)
    print(json.dumps(dict(
        common={group: {gate: row['count'] for gate, row in result.items()} for group, result in common.items()},
        family={name: {gate: result[gate]['count'] for gate in GATES} for name, result in by_family.items()},
        archive_replay=replay,
    ), indent=2))


if __name__ == '__main__':
    main()
