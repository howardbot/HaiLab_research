"""Independent per-spike selector, shared resource and two-waveform bank replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from audit_mechanistic_aftercurrentheterogeneity import event_and_timing, parent_record, recorded_focal
from audit_mechanistic_aftercurrenttiming import BASE, EARLIER, recovery_gate_replay, verify_recruitment, verify_waveform
from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, assert_equal_arrays, burst, edges, finalize_values,
    read_json, real_phase_density, sha, verify_path,
)
from audit_mechanistic_recoveryvoltage import CLOCK
from audit_mechanistic_relayablation import GRAPH_FIXED, HEADER_FIXED, raw_id, real_antecedent_density
from audit_mechanistic_terminaldepression import event_data
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_aftercurrentstategate'
PARENT = RUN.with_name('mechanistic_aftercurrenttiming')
RESOURCE = RUN.with_name('mechanistic_resourcerecovery')
OUTPUT = ROOT / 'results/mechanistic_aftercurrentstategate_audit/final_audit.json'
GATED = 'aftercurrent_visual_state_gated'
ARMS = (BASE, EARLIER, GATED)
THRESHOLD = .50
EARLIER_BANK = ('aftercurrent_state_earlier_trace', 'aftercurrent_state_earlier_final')
ARCHIVED_BANK = ('marginalburst_state_trace', 'marginalburst_state_final')
SELECTION_WINDOWS = (*PHASES, (.05, .10))


def exponent_bank(p, recruitment, take, launch, taus, positions):
    """Independently superimpose past impulses in each trial and each state time constant."""
    n_trials, targets, stop = (recruitment[key] for key in ('n_trials', 'targets', 'step_stop'))
    trigger = recruitment['trigger']
    window = np.zeros((stop + 1, len(targets)))
    first = take & (trigger['trial'] == 0)
    window[trigger['step'][first], recruitment['lookup'][trigger['unit'][first]]] = launch[first]
    recorded = np.zeros((len(positions), 3, len(targets)))
    final = np.zeros((3, n_trials, len(targets)))
    for index, tau in enumerate(taus):
        recorded[:, index] = lfilter([1.], [1., -np.exp(-p.dt_s / tau)], window, axis=0)[positions]
        summed = launch[take] * np.exp(-(stop - trigger['step'][take]) * p.dt_s / tau)
        final[index] = np.bincount(trigger['serial'][take], weights=summed,
                                    minlength=n_trials * len(targets)).reshape(final.shape[1:])
    return recorded, final


def observed_selection_bins(triggers, high, area, p):
    """Count selections by true emitted END-sample spike time."""
    record = []
    for left, right in SELECTION_WINDOWS:
        lo, hi = edges(p.dt_s, (left - p.start_s, right - p.start_s))
        selected = (lo <= triggers['step']) & (triggers['step'] < hi)
        target_region = area[triggers['unit'][selected]]
        count = np.bincount(target_region, minlength=2)
        hi_count = np.bincount(area[triggers['unit'][selected & high]], minlength=2)
        record.append(np.stack((count, hi_count)))
    return np.asarray(record)


def compare_banks(raw, prefix, p, recruitment, high, launch, low_waveform, high_waveform,
                  low_fields, high_fields, selected_log):
    """Replay overlapping low/high responses; check support and the effective net current."""
    def get(field):
        return raw[prefix + field]

    pos = np.rint((get('trace_times_s') - p.start_s) / p.dt_s).astype(int)
    ns = recruitment['step_stop']
    np.testing.assert_array_equal(pos, np.r_[np.arange(0, ns, p.record_every_n), ns])
    flags = get(selected_log)
    assert flags.dtype == np.bool_ or np.all(np.isin(flags, [0, 1]))
    np.testing.assert_array_equal(flags.astype(bool), high)
    expected_jump = launch * np.where(high, high_waveform['jump_scale'], low_waveform['jump_scale'])
    actual_jump = get('marginalburst_jump_pa')
    np.testing.assert_allclose(actual_jump, expected_jump, rtol=0., atol=9e-10)
    n_values, residual = 0, []
    currents = np.zeros((len(pos), len(recruitment['targets'])))
    for select, shape, field_pair in ((~high, low_waveform, low_fields), (high, high_waveform, high_fields)):
        candidate, final = exponent_bank(p, recruitment, select, expected_jump, shape['tau_s'], pos)
        for saved, model in zip(field_pair, (candidate, final), strict=True):
            stored = get(saved)[:, :3] if saved == 'marginalburst_state_trace' else get(saved)
            if saved == 'marginalburst_state_final':
                stored = stored[:3]
            np.testing.assert_allclose(stored, model, rtol=0., atol=2e-9)
            n_values += model.size
            residual.append(float(np.max(abs(stored - model), initial=0.)))
        coeff = np.asarray([shape['outward_ratio'] - 1., 1., -shape['outward_ratio']])
        currents += np.einsum('tcu,c->tu', candidate, coeff)
    own = recruitment['own']
    first = own['trial'] == 0
    own_spikes = np.full((ns + 1, len(recruitment['targets'])), -int(edges(p.dt_s, .012)), dtype=int)
    own_spikes[own['step'][first], own['lookup'][own['unit'][first]]] = own['step'][first]
    np.testing.assert_array_equal(np.maximum.accumulate(own_spikes, axis=0)[pos], get('marginalburst_state_trace')[:, 3])
    np.testing.assert_array_equal(own['last'], get('marginalburst_state_final')[3].ravel())
    return dict(waveform_states_checked=n_values, maximum_waveform_error_pa=max(residual),
                max_launch_error_pa=float(np.max(abs(expected_jump - actual_jump), initial=0.)),
                trace_current_pa=currents)


def selector(raw, reference, prefix, p, recruitment):
    """Use the counterfactual-common input archive, read at START of the spike-producing step."""
    state = reference['input_profile_exc_drive']
    assert state.shape == (recruitment['step_stop'] + 1, 2)
    np.testing.assert_array_equal(raw[prefix + 'aftercurrent_state_exc_drive'], state)
    assert float(raw[prefix + 'aftercurrent_state_threshold']) == THRESHOLD
    trigger = recruitment['trigger']
    area = raw[prefix + 'network_area']
    drive_at_spike = state[trigger['step'] - 1, area[trigger['unit']]]
    np.testing.assert_array_equal(raw[prefix + 'aftercurrent_state_trigger_exc_drive'], drive_at_spike)
    active = drive_at_spike >= THRESHOLD
    end_counterfactual = state[trigger['step'], area[trigger['unit']]] >= THRESHOLD
    spike_bins = observed_selection_bins(trigger, active, area, p)
    return active, dict(selection_counts=spike_bins, start_end_disagreement=int((active != end_counterfactual).sum()),
                        trigger_count=len(active), earlier_count=int(active.sum()),
                        earlier_support_by_region=(state[:-1] >= THRESHOLD).sum(axis=0))


def current_observation(raw, prefix, p, combined):
    """Verify reconstructed two-bank current is the one actually injected into trial zero."""
    def get(field):
        return raw[prefix + field]

    targets = get('marginalburst_units')
    measured = get('current_trace_pa')[:-1, targets].astype(float)
    baseline = get('network_baseline_current_pa')[targets]
    visual = get('visual_current_trace_pa')[:-1, targets].astype(float)
    noise = get('noise_trace')[:-1, targets] * p.noise_sd_pa
    adaptation = get('adaptation_trace_pa')[:-1, targets].astype(float)
    axial = get('dendritic_axial_to_soma_trace_pa')[:-1]
    fast = get('feedback_fast_trace_pa')[:-1, targets]
    slow = get('feedback_slow_trace_pa')[:-1, targets]
    expected = baseline + visual + noise - adaptation + axial + fast - slow + combined[:-1]
    np.testing.assert_allclose(measured, expected, rtol=0., atol=4e-4)
    return dict(delivered_current_samples=int(measured.size), maximum_total_current_error_pa=float(np.max(abs(measured - expected))))


def gating_times(raw, p):
    """Convert channel-availability runs to actual START integration times."""
    state = raw['input_profile_exc_drive'][:-1] >= THRESHOLD
    rows = []
    for region in range(2):
        changes = np.diff(state[:, region].astype(int), prepend=0, append=0)
        begin, end = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
        rows.append(np.column_stack((p.start_s + begin * p.dt_s, p.start_s + end * p.dt_s)))
    return rows


def verify_full_gated_archive(raw, reference, earlier, prefix, p, events, representative):
    state = verify_recruitment(raw, reference, prefix, p, events, representative)
    low = verify_waveform(reference, reference, prefix, p, BASE)
    fast = verify_waveform(earlier, reference, prefix, p, EARLIER)
    for field, key in (('taus_s', 'tau_s'), ('jump_scale', 'jump_scale'), ('outward_ratio', 'outward_ratio')):
        np.testing.assert_allclose(raw[prefix + f'aftercurrent_state_earlier_{field}'], fast[key], rtol=0., atol=2e-13)
    high, result = selector(raw, reference, prefix, p, state)
    both = compare_banks(raw, prefix, p, state, high, state['baseline_launch_pa'], low, fast,
                         ARCHIVED_BANK, EARLIER_BANK, 'aftercurrent_state_uses_earlier')
    result.update(current_observation(raw, prefix, p, both.pop('trace_current_pa')))
    result.update(both, gate_open_s=gating_times(reference, p), private_spikes_checked=state['private_eligibility_checked'])
    if representative:
        result['synaptic_gate_decisions_replayed'] = recovery_gate_replay(raw, prefix, p, events, state['targets'])
    return result


def audit_case(case, manifest, timing_manifest, resource_manifest, run, representative):
    ancestor = parent_record(case, 'parent_timing_case', PARENT, timing_manifest)
    resource = parent_record(case, 'parent_resource_case', RESOURCE, resource_manifest)
    for field in ('parent_resource_case_path', 'parent_resource_case_sha256', 'resource_path', 'resource_sha256'):
        assert case[field] == ancestor[field]
    assert tuple(row['name'] for row in case['variants']) == ARMS
    baseline, earlier, gated = case['variants']
    for arm in (baseline, earlier):
        assert raw_id(arm) == raw_id(next(row for row in ancestor['variants'] if row['name'] == arm['name']))
        assert arm['reused'] and arm['network_runs'] == 0
    assert raw_id(baseline) == raw_id(next(row for row in resource['variants'] if row['name'] == BASE))
    paths = {row['name']: verify_path(*raw_id(row)) for row in case['variants']}
    assert resource_manifest['raw_output_sha256'][str(paths[BASE].relative_to(RESOURCE))] == baseline['raw_sha256']
    assert timing_manifest['raw_output_sha256'][str(paths[EARLIER].relative_to(PARENT))] == earlier['raw_sha256']
    candidate_path = str(paths[GATED].relative_to(run))
    assert manifest['raw_output_sha256'][candidate_path] == gated['raw_sha256']
    assert not gated['reused'] and gated['network_runs'] == 2
    assert gated['aftercurrent_state_threshold'] == THRESHOLD
    assert case['provenance']['driver_sha256'] == manifest['script_sha256']
    assert case['provenance']['engine_sha256'] == manifest['engine_sha256']
    assert case['provenance']['parent_timing_case_sha256'] == case['parent_timing_case_sha256']
    assert case['provenance']['resource_sha256'] == case['resource_sha256']
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    with (np.load(paths[BASE], allow_pickle=False) as reference,
          np.load(paths[EARLIER], allow_pickle=False) as fast,
          np.load(paths[GATED], allow_pickle=False) as gated_raw,
          np.load(fit_path, allow_pickle=False) as fit):
        p = Parameters(**json.loads(str(reference['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == CLOCK
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        assert_equal_arrays(reference, fit, ('area', 'readout_indices', 'sim_conditions', 'sim_groups', 'sim_weights'))
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        profiles = [k for k in reference.files if k.startswith('input_profile_')]
        real_timing = real_phase_density(fit)
        real_context = real_antecedent_density(fit)
        real_focal = recorded_focal(fit)
        area = fit['area']
        assert str(gated_raw['source_sha256']) == manifest['script_sha256']
        assert str(gated_raw['engine_sha256']) == manifest['engine_sha256']
        assert str(gated_raw['parent_resource_archive_path']) == case['resource_path']
        assert str(gated_raw['parent_resource_archive_sha256']) == case['resource_sha256']
        assert float(gated_raw['aftercurrent_state_threshold']) == THRESHOLD
        models = {}
        for name, raw in ((BASE, reference), (EARLIER, fast), (GATED, gated_raw)):
            assert str(raw['variant_name']) == name
            assert_equal_arrays(raw, reference, (*HEADER_FIXED, *profiles))
            graphs = []
            for index in range(2):
                prefix = f'outer_graph{index}_'
                network = {key for key in reference.files if key.startswith(prefix + 'network_')}
                assert network == {key for key in raw.files if key.startswith(prefix + 'network_')}
                frozen = [prefix + field for field in GRAPH_FIXED
                          if name != EARLIER or field != 'marginalburst_outward_jump_ratio']
                assert_equal_arrays(raw, reference, sorted(network) + frozen)
                assert int(raw[prefix + 'simulation_seed']) == int(fit['test_seeds'][index])
                assert int(raw[prefix + 'network_graph_seed']) == int(fit['test_graph_seeds'][index])
                events = event_data(raw, prefix, p, weights)
                scored = event_and_timing(raw, prefix, p, events, weights, area)
                if name == GATED:
                    scored.update(selector_replay=verify_full_gated_archive(raw, reference, fast, prefix, p, events,
                                                                          representative and index == 0))
                graphs.append(scored)
            models[name] = graphs
    return dict(pair=case['pair'], fold=case['fold'], observed_area=area, real_focal_density=real_focal,
                real_timing=real_timing, real_antecedent=real_context, model=models), {candidate_path: gated['raw_sha256']}


def summarize(cases):
    truth = np.asarray([row['real_timing'] for row in cases])
    context = np.asarray([row['real_antecedent'] for row in cases])
    focal_truth = np.asarray([[x['real_focal_density'][x['observed_area'] == region].mean()
                               for region in range(2)] for x in cases])
    result = {}
    for arm in ARMS:
        src = [case['model'][arm] for case in cases]
        timings = np.asarray([[graph['regional_density'] for graph in row] for row in src])
        paired_context = np.asarray([[graph['antecedent_density'] for graph in row] for row in src])
        focal = np.asarray([[[g['focal_per_unit'][case['observed_area'] == r].mean() for r in range(2)]
                             for g in row] for row, case in zip(src, cases, strict=True)])
        rates, parent_rates = [np.asarray([[g['class_rates_hz'] for g in row['model'][branch]] for row in cases])
                              for branch in (arm, BASE)]
        max_abs = abs(rates - parent_rates).max(axis=(-2, -1))
        result[arm] = dict(phase_error=abs(timings - truth[:, None]).mean(axis=(0, 1, 3)),
                           model_context_density=paired_context.mean(axis=(0, 1)),
                           context_error=abs(paired_context - context[:, None]).mean(axis=(0, 1, 3)),
                           focal_density_by_region=focal.mean(axis=(0, 1)),
                           focal_mae_by_region=abs(focal - focal_truth[:, None]).mean(axis=(0, 1)),
                           real_focal_density_by_region=focal_truth.mean(axis=0),
                           max_ei_rate_change_by_phase=max_abs.max(axis=(0, 1)),
                           ei_rate_matched_by_phase=(max_abs <= 1. + 1e-10).sum(axis=(0, 1)))
    checked = [g['selector_replay'] for row in cases for g in row['model'][GATED]]
    counts = np.sum([graph['selection_counts'] for graph in checked], axis=0)
    result['selector_replay'] = dict(trigger_count_by_phase_and_area=counts[:, 0],
                                    earlier_selected_by_phase_and_area=counts[:, 1],
                                    earlier_fraction_by_phase_and_area=np.divide(counts[:, 1], counts[:, 0],
                                       out=np.zeros_like(counts[:, 1], dtype=float), where=counts[:, 0] > 0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path, provenance_path = run / 'manifest.json', run / 'execution_provenance.json'
    parent_path, resource_path = PARENT / 'manifest.json', RESOURCE / 'manifest.json'
    manifest, provenance, parent, resource = map(read_json, (manifest_path, provenance_path, parent_path, resource_path))
    assert manifest['status'] == parent['status'] == resource['status'] == 'complete'
    assert tuple(manifest['variant_names']) == ARMS and all(manifest[k] == v for k, v in provenance.items())
    assert manifest['state_threshold'] == THRESHOLD
    source = Path(__file__).resolve()
    driver = ROOT / 'analysis/mechanistic_aftercurrentstategate_experiment.py'
    model = ROOT / 'analysis/mechanistic_aftercurrentstategate_model.py'
    selector_source = ROOT / 'analysis/mechanistic_aftercurrentstategate_state.py'
    waveform = ROOT / 'analysis/mechanistic_aftercurrenttiming_waveform.py'
    assert sha(driver) == manifest['script_sha256'] and sha(model) == manifest['engine_sha256']
    assert sha(selector_source) == manifest['state_sha256'] and sha(waveform) == manifest['waveform_sha256']
    inputs = {str(path): sha(path) for path in (manifest_path, provenance_path, parent_path, resource_path)}
    inputs.update(manifest['input_sha256'])
    for path, checksum in inputs.items():
        verify_path(path, checksum)
    cases, archives, replays = [], {}, []
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / name, checksum)
        case = read_json(path)
        if case['resource_replay'] is not None:
            replays.append(case['resource_replay'])
        result, kept = audit_case(case, manifest, parent, resource, run, representative=case['fold'] == 0)
        assert not archives.keys() & kept.keys()
        archives.update(kept)
        cases.append(result)
        inputs.update({str(path): checksum, **{v['raw_path']: v['raw_sha256'] for v in case['variants']}})
        print(json.dumps(dict(status='aftercurrentstategate_case_pass', pair=result['pair'], fold=result['fold'])), flush=True)
    assert len(cases) == len({(r['pair'], r['fold']) for r in cases}) == 16
    assert archives == manifest['raw_output_sha256']
    assert len(replays) == 1 and replays == [manifest['exact_resource_replay']]
    assert manifest['verification_runs'] == 2 and (replays[0]['disabled']['identical_fields'],
                                                   replays[0]['always_earlier']['identical_fields']) == (138, 141)
    graphs = [g['selector_replay'] for case in cases for g in case['model'][GATED]]
    assert len(graphs) == manifest['network_runs'] == 32 and manifest['reused_network_runs'] == 64
    assert sum('synaptic_gate_decisions_replayed' in graph for graph in graphs) == 4
    counts = ('trigger_count', 'earlier_count', 'private_spikes_checked', 'waveform_states_checked',
              'delivered_current_samples', 'synaptic_gate_decisions_replayed', 'start_end_disagreement')
    totals = {key: sum(g.get(key, 0) for g in graphs) for key in counts}
    payload = dict(all_checks_passed=True, fits=len(cases), paired_graphs=32, physical_runs=len(graphs),
                   reused_graph_arms=manifest['reused_network_runs'], verification_runs=manifest['verification_runs'],
                   exact_gate_extremes=replays[0], **totals,
                   maximum_waveform_error_pa=max(g['maximum_waveform_error_pa'] for g in graphs),
                   maximum_launch_error_pa=max(g['max_launch_error_pa'] for g in graphs),
                   maximum_total_current_error_pa=max(g['maximum_total_current_error_pa'] for g in graphs),
                   phase_windows_s=PHASES, selection_windows_s=SELECTION_WINDOWS, feature_names=FEATURES,
                   summary=summarize(cases), cases=cases,
                   scope=('Native exact START regional stimulus state chooses the waveform for each endogenous '
                          'END-stamped observed-E recruitment. Each choice shares a cell-level resource; both fixed '
                          'bank responses overlap in the membrane current and independently reproduce archived states.'),
                   input_sha256=inputs,
                   source_sha256={str(path): sha(path) for path in (source, driver, model, selector_source, waveform)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False, default=finalize_values) + '\n')
    temporary.replace(args.output)
    print(json.dumps({k: payload[k] for k in ('all_checks_passed', 'physical_runs', *counts)}), flush=True)


if __name__ == '__main__':
    main()
