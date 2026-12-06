"""Compare condition-matched recording blocks in the perturbation readout window."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from mechanistic_clockrefine_experiment import assert_hash, read_json, save_json
from mechanistic_recoverycomponents_experiment import OUT as PARENT
from mechanistic_timing_reliability import matched_rows
from paired_area_followup import PAIRS


def block_reference(start_s, duration_s):
    window = np.asarray([start_s, start_s + duration_s])
    # The archived count tensor starts at -250 ms on the native evaluation grid.
    bins = np.rint((window + .250) / .005).astype(int)
    if not np.allclose(bins * .005 - .250, window, atol=1e-12, rtol=0):
        raise ValueError('Recording window must align to the archived 5 ms bins')
    manifest = json.loads(read_json(PARENT / 'manifest.json'))
    pairs = {}
    for cip, v3a in PAIRS:
        folds = []
        all_differences = []
        source_rows = []
        for fold in range(4):
            name = f'{cip}_{v3a}_fold{fold}_case.json'
            path = PARENT / name
            assert_hash(path, manifest['case_files_sha256'][name])
            case = json.loads(read_json(path))
            fit_path = Path(case['parent_fit_path'])
            assert_hash(fit_path, case['parent_fit_sha256'])
            with np.load(fit_path, allow_pickle=False) as fit:
                weights, _ = matched_rows(fit)
                counts = fit['real_counts5ms']
                if counts.shape[1] != 150 or not 0 <= bins[0] < bins[1] <= counts.shape[1]:
                    raise ValueError('Unexpected archived time-grid dimensions')
                window_counts = counts[:, bins[0]:bins[1], :].sum(axis=1)
                rows = fit['test_rows'][weights > 0]
                source_rows.append(rows)
                unit_counts = weights @ window_counts
                area = fit['area']
                rate_hz = [float(unit_counts[area == region].mean() / duration_s) for region in (0, 1)]
                folds.append(dict(fold=fold, source=str(fit_path), source_sha256=case['parent_fit_sha256'],
                                  rate_hz=rate_hz, matched_trials=len(rows)))
        all_rows = np.concatenate(source_rows)
        if len(np.unique(all_rows)) != len(all_rows):
            raise ValueError(f'Recording blocks overlap: {cip}/{v3a}')
        for left, right in combinations(folds, 2):
            all_differences.append(abs(np.subtract(left['rate_hz'], right['rate_hz'])).tolist())
        pairs[f'{cip}/{v3a}'] = dict(folds=folds, abs_pairwise_rate_difference_hz=all_differences,
                                    mean_abs_rate_difference_hz=np.mean(all_differences, axis=0).tolist())
    combined = np.concatenate([value['abs_pairwise_rate_difference_hz'] for value in pairs.values()])
    return dict(window_s=window.tolist(), areas=['CIP', 'V3A'], by_pair=pairs,
                mean_abs_difference_hz=combined.mean(axis=0).tolist(),
                median_abs_difference_hz=np.median(combined, axis=0).tolist(),
                scope='Condition-matched disjoint blocks from the original single-presentation recordings. '
                      'Descriptive variability scale; pairwise contrasts overlap in their underlying blocks.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    completed = json.loads(read_json(args.manifest))
    if completed['status'] != 'complete':
        raise ValueError('Expected a complete paired simulation run')
    config = completed['config']
    reference = block_reference(config['perturbation']['onset_s'], config['readout_window_s'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, reference)
    print(json.dumps({key: reference[key] for key in ('window_s', 'mean_abs_difference_hz',
                                                      'median_abs_difference_hz')}), flush=True)


if __name__ == '__main__':
    main()
