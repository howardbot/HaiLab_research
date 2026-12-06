"""Link autonomous consecutive spikes to aftercurrent-trigger and recovery-release events."""

import json
from pathlib import Path

import numpy as np

from mechanistic_aftercurrenttiming_experiment import ARMS, OUT
from mechanistic_clockrefine_experiment import assert_hash, digest, save_json
from mechanistic_clockrefine_visual import balanced_weights, integer_edges


FOCAL_S = (.05, .10)
GAP_EDGES_MS = (1.8, 2., 2.2, 2.4, 3., 4., 12.)


def inspect(raw, graph, weights, p):
    stem = f'outer_graph{graph}_'
    n = len(raw[stem + 'network_area'])
    area = raw[stem + 'network_area']
    dt = p['dt_s']
    stride = 1 + round((p['end_s'] - p['start_s']) / dt)
    recovery_ticks = round(p['refractory_s'] / dt)

    def decode(group):
        step, trial, unit = [raw[stem + group + key].astype(np.int64) for key in ('step', 'trial', 'unit')]
        return step, trial, unit, stride * (n * trial + unit) + step

    s, t, unit, spike = decode('spike_')
    ts, tt, tu, triggered = decode('marginalburst_')
    _, _, _, released = decode('recovery_voltage_release_')
    release_active = raw[stem + 'recovery_input_release_active']
    release_mv = raw[stem + 'recovery_voltage_release_mv']
    begin, end = integer_edges(np.asarray(FOCAL_S) - p['start_s'], dt)
    past_gap = raw[stem + 'marginalburst_gap_steps']
    cutoffs = integer_edges(np.asarray(GAP_EDGES_MS) / 1000., dt)
    use = (ts >= begin) & (ts < end) & (past_gap >= 0) & (past_gap < cutoffs[-1])
    ts, tt, tu, triggered = (v[use] for v in (ts, tt, tu, triggered))
    # Both arrays are unique because there is at most one spike/step/cell/trial.
    order = np.argsort(spike)
    at = np.searchsorted(spike[order], triggered)
    assert np.array_equal(spike[order[at]], triggered)
    following = order[np.minimum(at + 1, len(order) - 1)]
    has_next = (t[following] == tt) & (unit[following] == tu) & (s[following] > ts)
    gaps = np.where(has_next, s[following] - ts, -1)
    lookup = np.argsort(released)
    release = lookup[np.searchsorted(released[lookup], triggered + recovery_ticks)]
    assert np.array_equal(released[release], triggered + recovery_ticks)
    summaries = []
    for region in range(2):
        in_area = area[tu] == region
        good = in_area & release_active[release]
        event_weight = weights[tt]
        total = event_weight[in_area].sum()
        eligible = event_weight[good].sum()
        assert total > 0 and eligible > 0
        voltage = float(np.average(release_mv[release[good]], weights=event_weight[good]))
        events = [event_weight[in_area & (gaps >= a) & (gaps < b)].sum()
                  for a, b in zip(cutoffs[:-1], cutoffs[1:], strict=True)]
        summaries.append(dict(anchors_weight=float(total), open_release_fraction=float(eligible / total),
                              mean_open_release_mv=voltage,
                              following_gap_per_1000_anchors=(1000 * np.asarray(events) / total).tolist()))
    return summaries


def main():
    run_path = OUT / 'manifest.json'
    run = json.loads(run_path.read_text())
    assert run['status'] == 'complete' and tuple(run['variant_names']) == ARMS
    records = []
    for name, expected in sorted(run['case_files_sha256'].items()):
        case_path = OUT / name
        assert_hash(case_path, expected)
        case = json.loads(case_path.read_text())
        observations = {}
        for arm in case['variants']:
            assert_hash(arm['raw_path'], arm['raw_sha256'])
            with np.load(arm['raw_path'], allow_pickle=False) as raw:
                weights = balanced_weights(*(raw['sim_' + x] for x in ('conditions', 'groups', 'weights')))
                p = json.loads(str(raw['parameters_json']))
                observations[arm['name']] = [inspect(raw, graph, weights, p) for graph in range(2)]
        records.append(dict(pair=case['pair'], fold=case['fold'], observations=observations))
    assert len(records) == 16
    means = {}
    for arm in ARMS:
        regions = []
        for i in range(2):
            rows = [g[i] for r in records for g in r['observations'][arm]]
            regions.append({k: np.mean([row[k] for row in rows], axis=0).tolist() for k in rows[0]})
        means[arm] = regions
    save_json(OUT / 'release_attribution.json', dict(status='complete', manifest_sha256=digest(run_path),
              script_sha256=digest(Path(__file__)), areas=('CIP', 'V3A'), anchor_window_s=FOCAL_S,
              gap_edges_ms=GAP_EDGES_MS, means=means, cases=records,
              scope='Original resource-triggered E anchors with a preceding ISI below 12 ms. Denominator includes '
                    'all such spikes, even without a next spike in the histogram window. Release voltage averaged '
                    'among input-gate-open releases. Synthetic association; the eligible anchors can differ across arms.'))
    print(json.dumps(means, indent=2), flush=True)


if __name__ == '__main__':
    main()
