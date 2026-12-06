"""Measure post-pulse opportunities for selecting the fast aftercurrent waveform."""

import json
from pathlib import Path

import numpy as np

import mechanistic_aftercurrentstatepulse_experiment as model
import mechanistic_terminalpulse_visual as scoring
from mechanistic_clockrefine_experiment import digest, save_json
from mechanistic_relayablation_experiment import verified


COMPARISONS = {
    'final': 'blank',
    **{f'{spacing}_{count}_prior_final': f'{spacing}_{count}_prior'
       for spacing in model.pulse.GAPS_S for count in ('one', 'two')},
}


def run_observations(raw, dt, origin, onset, area):
    """Use START intervals for exposure duration and END-arrival anchors for triggers."""
    threshold = float(raw['aftercurrent_state_threshold'])
    state = raw['aftercurrent_state_exc_drive']
    step = raw['marginalburst_step']
    region = area[raw['marginalburst_unit']]
    choice = raw['aftercurrent_state_uses_earlier']
    np.testing.assert_array_equal(choice, state[step - 1, region] >= threshold)
    result = []
    for a, arrival in enumerate(onset):
        end = round((model.pulse.FINAL_S + scoring.WINDOWS_S[0][1] - origin) / dt)
        local = (region == a) & (step > arrival) & (step < end)
        visual = state[arrival:end, a]
        result.append(dict(state_at_local_arrival=float(visual[0]), peak_state_after_local_arrival=float(visual.max()),
                           fast_state_duration_ms=float(1000 * dt * np.count_nonzero(visual >= model.THRESHOLD)),
                           trigger_count=int(local.sum()), faster_count=int(choice[local].sum())))
    return result


def analyze(case, hashes):
    with np.load(verified(case['parent_resource_path'], case['parent_resource_sha256'], hashes), allow_pickle=False) as source:
        area = source[f"outer_graph{case['graph']}_network_area"]
    scenarios = {row['name']: row for row in case['runs']}
    record = {}
    for name, omission in COMPARISONS.items():
        current, omitted = scenarios[name], scenarios[omission]
        assert current['commands_s'][-1] == model.pulse.FINAL_S
        dt, origin = case['dt_s'], case['start_s']
        arrival = [anchors[-1] for anchors in current['expected_anchor_steps']]
        with (np.load(verified(current['raw_path'], current['raw_sha256'], hashes), allow_pickle=False) as raw,
              np.load(verified(omitted['raw_path'], omitted['raw_sha256'], hashes), allow_pickle=False) as without):
            observed = run_observations(raw, dt, origin, arrival, area)
            tail = run_observations(without, dt, origin, arrival, area)
            for a, (measured, matched) in enumerate(zip(observed, tail, strict=True)):
                received = raw['aftercurrent_state_exc_drive'][:, a]
                omitted_profile = without['aftercurrent_state_exc_drive'][:, a]
                np.testing.assert_array_equal(received[:arrival[a]], omitted_profile[:arrival[a]])
                assert matched['fast_state_duration_ms'] == 0.
                if case['arm'] == model.GATED:
                    assert matched['faster_count'] == 0
                measured.update(omission_trigger_count=matched['trigger_count'], omission_faster_count=matched['faster_count'])
            record[name] = observed
    return dict(pair=case['pair'], graph=case['graph'], arm=case['arm'], scenarios=record)


def main():
    manifest_path = model.OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == model.ARMS
    hashes = {str(manifest_path): digest(manifest_path)}
    records = []
    for name, expected in sorted(manifest['case_files_sha256'].items()):
        case = json.loads(verified(model.OUT / name, expected, hashes).read_text())
        if case['arm'] != model.BASE:
            records.append(analyze(case, hashes))
    assert len(records) == 16
    # In the always-earlier branch the eligibility mask is unrestricted, so report visual exposure from the gated branch.
    gated = [r for r in records if r['arm'] == model.GATED]
    results = {}
    for name in COMPARISONS:
        rows = [row for graph in gated for row in graph['scenarios'][name]]
        durations = [r['fast_state_duration_ms'] for r in rows]
        totals = [sum(r[key] for r in rows) for key in ('trigger_count', 'faster_count')]
        results[name] = dict(mean_fast_state_duration_ms=float(np.mean(durations)),
                             minimum_fast_state_duration_ms=min(durations), maximum_fast_state_duration_ms=max(durations),
                             graph_area_with_faster_state=int(np.count_nonzero(durations)),
                             total_triggers=totals[0], total_faster_triggers=totals[1],
                             fraction_faster_triggers=totals[1] / totals[0],
                             min_max_peak_state=[min(r['peak_state_after_local_arrival'] for r in rows),
                                                 max(r['peak_state_after_local_arrival'] for r in rows)])
    save_json(model.OUT / 'gate_exposure.json', dict(status='complete', input_sha256=hashes,
              script_sha256=digest(Path(__file__)), manifest_sha256=digest(manifest_path), areas=('CIP', 'V3A'),
              scopes='From local arrival of the final pulse through 120 ms after the fixed final visual command. '
                     'Durations describe normalized visual excitation. Trigger counts pertain to continued autonomous spikes.',
              paired_graph_areas=16, summaries=results, graphs=records))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
