"""Recount target events by waveform launched at their anchor in the raw traces."""
from pathlib import Path
import json
import numpy as np

import mechanistic_aftercurrentmatchedgate_visual as v
from mechanistic_clockrefine_experiment import digest, save_json


def encode(step, trial, unit, trials, units):
    return (step.astype(np.int64) * trials + trial) * units + unit


def profile(raw, graph, area, readout, weights, dt, origin):
    prefix = f'outer_graph{graph}_'
    network_units = len(raw[prefix + 'network_area'])
    n_trials = len(weights)
    step, trial, unit = v.timing.simulated_events(raw, graph, readout)
    train = trial.astype(np.int64) * len(area) + unit
    order = np.lexsort((step, train))
    step, trial, unit, train = (r[order] for r in (step, trial, unit, train))
    gap = np.diff(step)
    same = np.diff(train) == 0
    start, stop, last = np.rint((np.asarray([.05, .10, .25]) - origin) / dt).astype(int)
    fine, upper, previous = np.rint(np.asarray([.002, .0022, .012]) / dt).astype(int)
    focal = same[:-1] & same[1:] & (gap[:-1] < previous) & (step[1:-1] >= start) & (step[1:-1] < stop)
    hit = (gap[1:] >= fine) & (gap[1:] < upper) & (step[2:] < last)
    t0, trial0, unit0 = (r[1:-1][focal] for r in (step, trial, unit))
    anchors = encode(t0, trial0, readout[unit0], n_trials, network_units)
    triggered = encode(*(raw[prefix + 'marginalburst_' + k] for k in ('step', 'trial', 'unit')),
                       n_trials, network_units)
    fast_field = prefix + 'aftercurrent_state_uses_earlier'
    fast = raw[fast_field] if fast_field in raw else np.zeros(len(triggered), dtype=bool)
    branch = np.isin(anchors, triggered).astype(int) + np.isin(anchors, triggered[fast]).astype(int)
    hit = hit[focal]
    fields = (area[unit0], branch)
    eligible = np.zeros((2, 3), float)
    hits = np.zeros_like(eligible)
    np.add.at(eligible, fields, weights[trial0])
    np.add.at(hits, fields, weights[trial0] * hit)
    norm = .05 * np.bincount(area, minlength=2)
    return eligible / norm[:, None], hits / norm[:, None]



def main():
    root = v.SOURCE
    manifest = json.loads((root / 'manifest.json').read_text())
    results = {arm: [] for arm in v.ARMS}
    for name in sorted(manifest['case_files_sha256']):
        case = json.loads((root / name).read_text())
        with np.load(case['parent_fit_path'], allow_pickle=False) as fit:
            area, readout = fit['area'], fit['readout_indices']
            weights = v.timing.clock.balanced_weights(*(fit['sim_' + key] for key in ('conditions', 'groups', 'weights')))
        for entry in case['variants']:
            with np.load(entry['raw_path'], allow_pickle=False) as raw:
                p = json.loads(str(raw['parameters_json']))
                for graph in range(2):
                    result = profile(raw, graph, area, readout, weights, p['dt_s'], p['start_s'])
                    results[entry['name']].append(((case['pair'], case['fold'], graph), result))

    summary = json.loads((v.DIAGNOSTICS / 'summary.json').read_text())
    scores = {(g['pair'], g['fold'], g['graph']): g for g in summary['graphs']}

    counts = {}
    for arm, rows in results.items():
        for key, (_, hits) in rows:
            np.testing.assert_allclose(hits.sum(1), scores[key][arm]['primary_bins'][v.timing.TARGET_BIN], rtol=0., atol=1e-12)
        opportunities, targets = np.mean([stats for _, stats in rows], axis=0)
        counts[arm] = dict(eligible_anchors_per_unit_s=opportunities.tolist(),
                           target_intervals_per_unit_s=targets.tolist())

    local, uniform = v.LOCAL, v.UNIFORM
    graph_rows = summary['graphs']
    launches = np.asarray([[row[arm]['launch_counts'] for arm in (local, uniform)] for row in graph_rows])
    fraction = v.fraction(launches)
    realized_difference = 100 * abs(fraction[:, 0, :, 2:] - fraction[:, 1, :, 2:])
    assert np.isfinite(realized_difference).all()
    maximum_difference = realized_difference.max(axis=(1, 2))
    error = np.asarray([[abs(np.asarray(row[arm]['primary_bins'][v.timing.TARGET_BIN])
                            - np.asarray(row[v.RECORDING]['primary_bins'][v.timing.TARGET_BIN])).mean()
                         for arm in (local, uniform)] for row in graph_rows])
    difference = error[:, 0] - error[:, 1]
    sensitivity = {}
    for maximum in (2., 5.):
        keep = maximum_difference <= maximum
        sensitivity[str(maximum)] = dict(paired_graphs=int(keep.sum()),
                                         local_minus_uniform_mae=float(difference[keep].mean()) if keep.any() else None)

    output = v.DIAGNOSTICS / 'anchor_attribution.json'
    save_json(output, dict(status='complete', paired_graphs=len(graph_rows), areas=v.timing.clock.AREAS,
                           categories=('no_aftercurrent', 'original_waveform', 'earlier_waveform'),
                           model_anchor_densities=counts, matching_sensitivity_by_max_percentage_point_difference=sensitivity,
                           driver_sha256=digest(Path(__file__)),
                           run_sha256=digest(root / 'manifest.json'),
                           score_sha256=digest(v.DIAGNOSTICS / 'summary.json'),
                           scope='Raw-event decomposition. Target events are 2.0–2.2 ms gaps after a gap under 12 ms. '
                                 'The anchor must fall in 50–100 ms, with both target spikes inside 0–250 ms. '
                                 'Sensitivity keeps graphs whose realized recruitment differs by at most the given '
                                 'number of percentage points in both areas and both 25 ms focal bins.'))
    print(f'Verified and classified focal events for {len(graph_rows)} paired graphs.')


if __name__ == '__main__':
    main()
