"""Locate changes in successive short intervals relative to the declared input gate."""

import json
from pathlib import Path

import numpy as np

import mechanistic_earlygap_localization as localization
from mechanistic_aftercurrentstategate_experiment import ARMS, GATED, OUT
from mechanistic_aftercurrentstategate_state import THRESHOLD
from mechanistic_clockrefine_experiment import digest, save_json
from mechanistic_clockrefine_visual import balanced_weights, integer_edges
from mechanistic_relayablation_experiment import verified


WINDOW_S = (.05, .10)
RECORDING = 'recording'


def count_inside_outside(events, weights, area, release_bounds, dt, origin):
    step, trial, unit = events
    train = trial.astype(np.int64) * len(area) + unit
    order = np.lexsort((step, train))
    s, t, u, train = (v[order] for v in (step, trial, unit, train))
    gaps = np.diff(s)
    same = np.diff(train) == 0
    narrow, stop, prior_stop = integer_edges([.002, .0022, .012], dt)
    lo, hi, last = integer_edges(np.asarray([*WINDOW_S, .25]) - origin, dt)
    valid = (same[1:] & same[:-1] & (gaps[1:] >= narrow) & (gaps[1:] < stop) & (gaps[:-1] < prior_stop)
             & (s[1:-1] >= lo) & (s[1:-1] < hi) & (s[2:] < last))
    anchors, trials, regions = s[1:-1][valid], t[1:-1][valid], area[u[1:-1][valid]]
    scores = []
    for region in range(2):
        first, end = integer_edges(np.asarray(release_bounds[region]) - origin, dt)
        in_gate = (anchors >= first) & (anchors < end)
        members = regions == region
        normalizer = np.count_nonzero(area == region) * (WINDOW_S[1] - WINDOW_S[0])
        scores.append([float(weights[trials[members & in_phase]].sum() / normalizer)
                       for in_phase in (in_gate, ~in_gate)])
    return scores


def gate_bounds(profile, p):
    bounds = []
    for region in range(2):
        starts = np.flatnonzero(profile[:-1, region] >= THRESHOLD)
        assert starts.size and np.all(np.diff(starts) == 1)
        # Event stamps are one step after the launch state's integration START.
        bounds.append([p['start_s'] + (starts[0] + 1) * p['dt_s'],
                       p['start_s'] + (starts[-1] + 2) * p['dt_s']])
    return bounds


def score_case(case, fingerprints):
    raws = {a['name']: verified(a['raw_path'], a['raw_sha256'], fingerprints) for a in case['variants']}
    fit_path = verified(case['parent_fit_path'], case['parent_fit_sha256'], fingerprints)
    graphs = []
    with np.load(fit_path, allow_pickle=False) as fit, np.load(raws[GATED], allow_pickle=False) as candidate:
        weights = {name: balanced_weights(*(fit[prefix + key] for key in ('conditions', 'groups', 'weights')))
                   for name, prefix in ((RECORDING, 'real_'), (GATED, 'sim_'))}
        real = localization.recorded_events(fit, fingerprints)
        area, readout = fit['area'], fit['readout_indices']
        p = json.loads(str(candidate['parameters_json']))
        for graph in range(2):
            prefix = f'outer_graph{graph}_'
            bounds = gate_bounds(candidate[prefix + 'aftercurrent_state_exc_drive'], p)
            status = candidate[prefix + 'aftercurrent_state_uses_earlier']
            triggers = candidate[prefix + 'marginalburst_step']
            assert np.all(p['start_s'] + triggers[status] * p['dt_s'] < .10)
            rates = {RECORDING: count_inside_outside(real, weights[RECORDING], area, bounds, 1 / 30000., 0.)}
            for name, path in raws.items():
                with np.load(path, allow_pickle=False) as data:
                    unit = data[prefix + 'spike_unit']
                    lookup = np.full(len(data[prefix + 'network_area']), -1, dtype=int)
                    lookup[readout] = np.arange(len(readout))
                    unit = lookup[unit]
                    keep = unit >= 0
                    events = (*(data[prefix + 'spike_' + key][keep] for key in ('step', 'trial')), unit[keep])
                    rates[name] = count_inside_outside(events, weights[GATED], area, bounds, p['dt_s'], p['start_s'])
            graphs.append(dict(graph=graph, event_gate_bounds_s=bounds, focal_density_hz=rates,
                               faster_triggers=int(status.sum())))
    return dict(pair=case['pair'], fold=case['fold'], graphs=graphs)


def main():
    path = OUT / 'manifest.json'
    run = json.loads(path.read_text())
    assert run['status'] == 'complete' and tuple(run['variant_names']) == ARMS
    fingerprints = {str(path): digest(path)}
    cases = [score_case(json.loads(verified(OUT / name, expected, fingerprints).read_text()), fingerprints)
             for name, expected in sorted(run['case_files_sha256'].items())]
    graphs = [g for case in cases for g in case['graphs']]
    assert len(graphs) == 32
    values = {arm: np.mean([g['focal_density_hz'][arm] for g in graphs], axis=0).tolist()
              for arm in (RECORDING, *ARMS)}
    fast_count = sum(g['faster_triggers'] for g in graphs)
    save_json(OUT / 'gate_attribution.json', dict(status='complete', manifest_sha256=digest(path),
              script_sha256=digest(Path(__file__)), anchors_in_window_s=WINDOW_S, areas=('CIP', 'V3A'),
              columns=('inside_gate', 'outside_gate'), faster_triggers_total=fast_count,
              mean_focal_density_hz=values, cases=cases, input_sha256=fingerprints,
              scope='Use the candidate causal visual gate windows for all four sets of spike trains. '
                    'Densities share the entire 50 ms denominator and sum to the focal score. '
                    'This is a time-window attribution; it does not pair individual spikes across conditions.'))
    print(json.dumps(dict(faster_triggers=fast_count, mean_focal_density_hz=values), indent=2), flush=True)


if __name__ == '__main__':
    main()
