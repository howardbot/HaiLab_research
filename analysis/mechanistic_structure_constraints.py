"""Assess what the archived CIP–V3A candidate circuits explain about cross-area structure."""

from collections import defaultdict
import csv
from itertools import combinations
import json

import numpy as np

from mechanistic_clockrefine_experiment import ROOT, assert_hash, digest, read_json, save_json
from mechanistic_crossarea_recovery import FAMILIES, OUT as RECOVERY, SOURCE, extract_features
from mechanistic_lif_validation import LAGS, PRE_BINS, area_curve, lagged_correlation, population_residuals


OUT = ROOT / 'results/mechanistic_structure_constraints'
MATCHED_FAMILIES = ('local', 'shared', 'direct_ff', 'relay_ff')
FORWARD = ('direct_ff', 'relay_ff')
ZERO = int(np.flatnonzero(LAGS == 0)[0])


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def profile(counts, condition, group, weights, area):
    curve = area_curve(counts, area, weights)
    residual, _ = population_residuals(counts, condition, group, weights, area)
    return curve, lagged_correlation(residual)


def rates(curve):
    return np.r_[curve[:PRE_BINS].mean(0), curve[PRE_BINS:].mean(0)]


def lead_index(lag):
    """Positive values mean larger correlation with V3A leading by 5–20 ms."""
    return float(lag[ZERO - 4:ZERO].mean() - lag[ZERO + 1:ZERO + 5].mean())


def error(real, simulated):
    real_curve, real_lag = real
    sim_curve, sim_lag = simulated
    return dict(psth_rmse_hz=float(np.sqrt(np.mean((real_curve[PRE_BINS:] - sim_curve[PRE_BINS:]) ** 2))),
                lag_rmse=float(np.sqrt(np.mean((real_lag - sim_lag) ** 2))),
                zero_lag_abs_error=float(abs(real_lag[ZERO] - sim_lag[ZERO])),
                v3a_lead_abs_error=abs(lead_index(real_lag) - lead_index(sim_lag)))


def means(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def main():
    manifest_path = SOURCE / 'manifest.json'
    timing_path = ROOT / 'results/mechanistic_crossarea_timing/summary.csv'
    classifier_path = RECOVERY / 'train_only_classifiers.npz'
    labels_path = RECOVERY / 'predictions.csv'
    sources = {str(path): digest(path) for path in (manifest_path, timing_path, classifier_path, labels_path)}
    manifest = json.loads(read_json(manifest_path))
    if manifest['status'] != 'complete':
        raise ValueError('Expected a complete cross-area sweep')
    exact = defaultdict(list)
    for row in read_csv(timing_path):
        if (float(row['tau_s']) == .005 and row['model'].startswith('family_')
                and row['area'] in ('CIP', 'V3A')):
            key = (row['pair'], int(row['fold']), int(row['graph_index']), row['model'].removeprefix('family_'))
            exact[key].append(float(row['signed_mean_discrepancy']))
    archived_labels = {(row['pair'], int(row['fold']), int(row['graph']), row['true_family']): row['predicted_family']
                       for row in read_csv(labels_path)}
    forward_ids = [FAMILIES.index(name) for name in FORWARD]
    recording, rows, binary = defaultdict(list), [], []
    with np.load(classifier_path, allow_pickle=False) as classifier:
        for filename, sha in sorted(manifest['output_fit_sha256'].items()):
            path = SOURCE / filename
            assert_hash(path, sha)
            sources[str(path)] = sha
            with np.load(path, allow_pickle=False) as fit:
                pair, fold = str(fit['pair']), int(fit['fold'])
                area = fit['area']
                real_meta = [fit['real_' + key] for key in ('conditions', 'groups', 'weights')]
                sim_meta = [fit['sim_' + key] for key in ('conditions', 'groups', 'weights')]
                real = profile(fit['real_counts5ms'], *real_meta, area)
                real_rates = rates(real[0])
                recording[pair].append(dict(fold=fold, curve=real[0], lag=real[1], rows=fit['test_rows']))
                selected = dict(zip(map(str, fit['family_names']), fit['family_selected_indices'], strict=True))
                matching, = np.flatnonzero((classifier['pair'] == pair) & (classifier['fold'] == fold))
                centroids = classifier['centroids'][matching]
                draws = fit['all_sim_counts5ms']
                for graph in range(2):
                    seen = {}
                    for family, index in selected.items():
                        counts = draws[index, graph]
                        simulated = profile(counts, *sim_meta, area)
                        fit_rate_error = abs(rates(simulated[0]) - real_rates)
                        raw_u = exact[pair, fold, graph, family]
                        if len(raw_u) != 2:
                            raise ValueError('Expected exact-timing scores for both areas')
                        seen[family] = dict(**error(real, simulated), simulated_zero_lag=float(simulated[1][ZERO]),
                                            real_zero_lag=float(real[1][ZERO]),
                                            population_time_u=float(np.mean(raw_u)),
                                            rate_guard=bool(np.all(fit_rate_error <= np.maximum(1., .1 * real_rates))))
                        converted = counts.reshape(len(counts), 75, 2, len(area)).sum(2)
                        feature = extract_features(converted, *sim_meta, area)
                        if not feature['valid']:
                            raise ValueError('Unexpected invalid archived feature')
                        scaled = (feature['features'] - classifier['mean'][matching]) / classifier['sd'][matching]
                        distances = np.sum((centroids - scaled) ** 2, axis=1)
                        if FAMILIES[int(np.argmin(distances))] != archived_labels[pair, fold, graph, family]:
                            raise AssertionError('Eight-family predictions failed exact replay')
                        if family in FORWARD:
                            predict = FORWARD[int(np.argmin(distances[forward_ids]))]
                            binary.append(dict(pair=pair, fold=fold, graph=graph, known=family, predicted=predict))
                    rows.append(dict(pair=pair, fold=fold, graph=graph, families=seen))

    matched = [row for row in rows if all(row['families'][name]['rate_guard'] for name in MATCHED_FAMILIES)]
    if not matched or len(rows) != 32 or len(binary) != 64:
        raise AssertionError('Expected 32 graph observations and 64 binary labels')

    real_by_pair = {}
    empirical_errors = []
    for pair, folds in recording.items():
        if len(folds) != 4 or len(np.unique(np.concatenate([x['rows'] for x in folds]))) != sum(len(x['rows']) for x in folds):
            raise ValueError('Expected four disjoint real recording sets per pair')
        lags = np.stack([row['lag'] for row in folds])
        average = lags.mean(0)
        real_by_pair[pair] = dict(zero_lag=float(average[ZERO]), mean_peak_lag_ms=int(5 * LAGS[np.argmax(average)]),
                                  zero_lag_by_fold=lags[:, ZERO].tolist(),
                                  v3a_lead_index_by_fold=[lead_index(lag) for lag in lags])
        for aa, bb in combinations(folds, 2):
            empirical_errors.append(error((aa['curve'], aa['lag']), (bb['curve'], bb['lag'])))

    def summary(cases, names):
        return {name: means([{k: v for k, v in row['families'][name].items() if k != 'rate_guard'}
                            for row in cases]) for name in names}

    confusion = {name: {pred: sum(x['known'] == name and x['predicted'] == pred for x in binary)
                        for pred in FORWARD} for name in FORWARD}
    result = dict(real_by_pair=real_by_pair, real_real_reference=means(empirical_errors),
                  all_graphs=summary(rows, FAMILIES), common_rate_support=summary(matched, MATCHED_FAMILIES),
                  common_rate_graphs=[{key: row[key] for key in ('pair', 'fold', 'graph')} for row in matched],
                  binary_forward=dict(correct=sum(row['known'] == row['predicted'] for row in binary),
                                      attempted=len(binary), confusion=confusion, predictions=binary),
                  rows=rows, input_sha256=sources, source_sha256=digest(__file__),
                  scope='Retrospective comparison. Simulation draws and folds reuse four recording pairs. '
                        'Real–real contrasts share underlying sets between comparisons. '
                        'The held-out rate filter is a sensitivity check and did not select parameters. '
                        'The binary test restricts the frozen eight-family classifier to two centroids. '
                        'Neither statistic alone identifies anatomical connectivity.')
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / 'summary.json', result)
    print(json.dumps({key: result[key] for key in ('real_by_pair', 'real_real_reference', 'common_rate_support')}, indent=2))
    print(f"{len(matched)} rate-matched graph observations; {result['binary_forward']['correct']}/64 forward labels recovered")


if __name__ == '__main__':
    main()
