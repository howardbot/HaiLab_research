"""Independently verify frozen phase budgets and attained routing effects."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_mechanistic_aftercurrentheterogeneity import event_and_timing, parent_record, recorded_focal
from audit_mechanistic_aftercurrentlocalgate import event_components, matched_event_index
from audit_mechanistic_aftercurrentstategate import (
    ARCHIVED_BANK, EARLIER_BANK, GATED as VISUAL, compare_banks, current_observation,
)
from audit_mechanistic_aftercurrenttiming import BASE, EARLIER, verify_recruitment, verify_waveform
from audit_mechanistic_clockrefine import (
    FEATURES, PHASES, ROOT, edges, assert_equal_arrays, burst,
    finalize_values, read_json, real_phase_density, sha, verify_path,
)
from audit_mechanistic_recoveryvoltage import CLOCK
from audit_mechanistic_relayablation import GRAPH_FIXED, HEADER_FIXED, raw_id, real_antecedent_density
from audit_mechanistic_terminaldepression import event_data
from mechanistic_lif import Parameters


RUN = ROOT / 'results/simulation_network/mechanistic_aftercurrentmatchedgate'
PARENT = RUN.with_name('mechanistic_aftercurrentlocalgate')
TIMING = RUN.with_name('mechanistic_aftercurrenttiming')
RESOURCE = RUN.with_name('mechanistic_resourcerecovery')
OUTPUT = ROOT / 'results/mechanistic_aftercurrentmatchedgate_audit/final_audit.json'
LOCAL, UNIFORM = 'aftercurrent_phase_matched_local', 'aftercurrent_phase_matched_uniform'
ARMS = (BASE, VISUAL, LOCAL, UNIFORM)
MODES = {LOCAL: 'local', UNIFORM: 'uniform'}
BIN_EDGES = np.array([0., .025, .050, .075, .100])
VISUAL_SELECTION_STATE = .50
UINT_MASK = (1 << 64) - 1


def event_hash(triggers, seed):
    """Integer scalar formulation for independent calibration/selection verification."""
    salt = ((seed ^ 0xD6403F8D) * 0xD1342543DE82EF95 + 0x9E3779B97F4A7C15) & UINT_MASK
    hashes = []
    for step, trial, unit in zip(*(triggers[key] for key in ('step', 'trial', 'unit')), strict=True):
        code = (int(step) << 40) | (int(trial) << 20) | int(unit)
        v = (code + salt) & UINT_MASK
        v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & UINT_MASK
        v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & UINT_MASK
        hashes.append(v ^ (v >> 31))
    return np.asarray(hashes, dtype=np.uint64)


def selector_inputs(raw, prefix, p, events, state, synaptic_audit):
    own, trigger = state['own'], state['trigger']
    area = raw[prefix + 'network_area'][trigger['unit']]
    at = trigger['step'] - 1
    bins = np.searchsorted(edges(p.dt_s, BIN_EDGES - p.start_s), at, side='right') - 1
    visual = raw['input_profile_exc_drive'][at, area]
    type_valid = (bins >= 0) & (bins < len(BIN_EDGES) - 1) & (visual > 0.)
    bins[~type_valid] = -1
    resolved = own['step'] + int(edges(p.dt_s, p.refractory_s)) <= events[-1]
    raw_drive = raw[prefix + 'recovery_input_release_drive_pa']
    assert len(raw_drive) == resolved.sum()
    matched = matched_event_index(own, trigger, events[-1])
    assert np.all(resolved[matched][type_valid])
    exact = np.full(len(own['step']), np.nan)
    exact[resolved] = raw_drive
    if synaptic_audit:
        derived = event_components(raw, prefix, p, events, own, state['targets'])
        exact[~resolved] = derived[~resolved]
        residual = float(np.max(abs(derived[matched] - exact[matched]), initial=0.))
    else:
        residual = 0.
    return dict(area=area, phase=bins, visual=visual, drive=exact[matched], residual=residual,
                marks=event_hash(trigger, int(raw[prefix + 'network_graph_seed'])))


def calibration_plan(inputs, seed):
    n = len(BIN_EDGES) - 1
    shape = (n, 2)
    budget = dict(phase_edges_s=BIN_EDGES.copy(), hash_seed=np.uint64(seed), eligible_counts=np.zeros(shape, dtype=int),
                  target_counts=np.zeros(shape, dtype=int), share_by_bin_area=np.zeros(shape),
                  threshold_pa_by_bin_area=np.full(shape, np.inf), strictly_above_counts=np.zeros(shape, dtype=int),
                  tie_hash_upper_by_bin_area=np.zeros(shape, dtype=np.uint64),
                  tie_enabled_by_bin_area=np.zeros(shape, dtype=bool),
                  uniform_hash_upper_by_bin_area=np.zeros(shape, dtype=np.uint64))
    for loc in np.ndindex(shape):
        take = (inputs['phase'] == loc[0]) & (inputs['area'] == loc[1])
        ordered = np.sort(inputs['drive'][take])[::-1]
        marks = inputs['marks'][take]
        size = len(ordered)
        count = int((inputs['visual'][take] >= VISUAL_SELECTION_STATE).sum())
        budget['eligible_counts'][loc] = size
        budget['target_counts'][loc] = count
        if size:
            budget['share_by_bin_area'][loc] = count / size
        if count == 0:
            continue
        if count == size:
            budget['threshold_pa_by_bin_area'][loc] = -np.inf
            budget['strictly_above_counts'][loc] = size
            continue
        cutoff = ordered[count - 1]
        strict = (ordered > cutoff).sum()
        budget['threshold_pa_by_bin_area'][loc] = cutoff
        budget['strictly_above_counts'][loc] = strict
        budget['tie_enabled_by_bin_area'][loc] = True
        budget['tie_hash_upper_by_bin_area'][loc] = np.sort(marks[inputs['drive'][take] == cutoff])[count - strict - 1]
        budget['uniform_hash_upper_by_bin_area'][loc] = np.sort(marks)[count - 1]
    return budget


def expected_flags(inputs, plan, mode):
    area, phase, mark = (inputs[field] for field in ('area', 'phase', 'marks'))
    eligible = phase >= 0
    use = np.flatnonzero(eligible)
    cell = (phase[use], area[use])
    flags = np.zeros(len(phase), dtype=bool)
    if mode == 'uniform':
        portion = plan['share_by_bin_area'][cell]
        upper = plan['uniform_hash_upper_by_bin_area'][cell]
        flags[use] = (portion == 1.) | ((portion > 0.) & (mark[use] <= upper))
    else:
        here = inputs['drive'][use]
        cut = plan['threshold_pa_by_bin_area'][cell]
        cutoff_hash = plan['tie_hash_upper_by_bin_area'][cell]
        ties = plan['tie_enabled_by_bin_area'][cell]
        flags[use] = (here > cut) | (ties & (here == cut) & (mark[use] <= cutoff_hash))
    return flags


def selection_budget(ready, states, flags, p):
    area, phase, drive = (ready[k] for k in ('area', 'phase', 'drive'))
    seen = phase >= 0
    assert not np.any(flags[~seen])
    bound = 2 * (len(BIN_EDGES) - 1)
    index = 2 * phase + area
    launch = states['baseline_launch_pa']
    start_time_ms = 1000. * (p.start_s + (states['trigger']['step'] - 1) * p.dt_s)
    fields = dict(eligible_count=(seen, None), selected_count=(flags, None),
                  eligible_start_time_ms=(seen, start_time_ms), selected_start_time_ms=(flags, start_time_ms),
                  eligible_equivalent_base_jump_pa=(seen, launch), selected_equivalent_base_jump_pa=(flags, launch),
                  selected_synaptic_drive_pa=(flags, drive), selected_input_state=(flags, ready['visual']))
    out = {}
    for key, (mask, value) in fields.items():
        values = None if value is None else value[mask]
        out[key] = np.bincount(index[mask], weights=values, minlength=bound).reshape(-1, 2)
    return out


def verified_candidate(raw, reference, prefix, p, events, waveforms, plan, mode, sample):
    def get(field):
        return raw[prefix + field]

    state = verify_recruitment(raw, reference, prefix, p, events, sample)
    ready = selector_inputs(raw, prefix, p, events, state, True)
    for name, value in plan.items():
        np.testing.assert_array_equal(get('matched_gate_plan_' + name), value, err_msg=name)
    assert str(get('aftercurrent_matched_selection_mode')) == mode
    flags = expected_flags(ready, plan, mode)
    np.testing.assert_array_equal(get('aftercurrent_matched_phase_bin'), ready['phase'])
    np.testing.assert_array_equal(get('aftercurrent_matched_uniform_draw'), (ready['marks'] >> np.uint64(11)).astype(float) / (1 << 53))
    np.testing.assert_allclose(get('aftercurrent_local_trigger_drive_pa'), ready['drive'], rtol=0., atol=3e-10)
    np.testing.assert_array_equal(get('aftercurrent_state_uses_earlier'), flags)
    np.testing.assert_array_equal(get('aftercurrent_state_exc_drive'), reference['input_profile_exc_drive'])
    low, high = waveforms
    for field, key in (('taus_s', 'tau_s'), ('jump_scale', 'jump_scale'), ('outward_ratio', 'outward_ratio')):
        np.testing.assert_allclose(get(f'aftercurrent_state_earlier_{field}'), high[key], rtol=0., atol=2e-13)
    compare = compare_banks(raw, prefix, p, state, flags, state['baseline_launch_pa'], low, high,
                            ARCHIVED_BANK, EARLIER_BANK, 'aftercurrent_state_uses_earlier')
    current = current_observation(raw, prefix, p, compare.pop('trace_current_pa'))
    return dict(trigger_total=len(flags), selected_total=int(flags.sum()), local_drive_residual_pa=ready['residual'],
                actual_budget=selection_budget(ready, state, flags, p), **compare, **current)


def audit_case(case, manifest, parent, resource_manifest, timing_manifest, run):
    prior = parent_record(case, 'parent_local_gate_case', PARENT, parent)
    resource = parent_record(case, 'parent_resource_case', RESOURCE, resource_manifest)
    timing = parent_record(case, 'parent_timing_case', TIMING, timing_manifest)
    assert tuple(row['name'] for row in case['variants']) == ARMS
    for field in ('resource_path', 'resource_sha256'):
        assert case[field] == prior[field]
    entries = {arm['name']: arm for arm in case['variants']}
    base = entries[BASE]
    assert raw_id(base) == (case['resource_path'], case['resource_sha256'])
    assert raw_id(base) == raw_id(next(a for a in resource['variants'] if a['name'] == BASE))
    expected = {v['name']: raw_id(v) for v in prior['variants']}
    for label in (BASE, VISUAL):
        arm = entries[label]
        assert arm['reused'] and arm['network_runs'] == 0 and raw_id(arm) == expected[label]
    early = next(a for a in timing['variants'] if a['name'] == EARLIER)
    earlier_path = verify_path(*raw_id(early))
    assert timing_manifest['raw_output_sha256'][str(earlier_path.relative_to(TIMING))] == early['raw_sha256']
    paths = {name: verify_path(*raw_id(arm)) for name, arm in entries.items()}
    inventory = {}
    for name, mode in MODES.items():
        assert entries[name]['matched_selection_mode'] == mode
        assert not entries[name]['reused'] and entries[name]['network_runs'] == 2
        file = str(paths[name].relative_to(run))
        assert manifest['raw_output_sha256'][file] == entries[name]['raw_sha256']
        inventory[file] = entries[name]['raw_sha256']
    fit_path = verify_path(case['parent_fit_path'], case['parent_fit_sha256'])
    assert case['provenance']['resource_sha256'] == case['resource_sha256']
    assert case['provenance']['parent_local_gate_case_sha256'] == case['parent_local_gate_case_sha256']
    assert case['provenance']['driver_sha256'] == manifest['script_sha256']
    for key in ('engine_sha256', 'state_sha256', 'waveform_sha256', 'calibration_sha256'):
        assert case['provenance'][key] == manifest[key]
    with (np.load(paths[BASE], allow_pickle=False) as reference, np.load(earlier_path, allow_pickle=False) as earlier,
          np.load(fit_path, allow_pickle=False) as fit):
        p = Parameters(**json.loads(str(reference['parameters_json'])))
        assert (p.dt_s, p.refractory_s) == CLOCK
        assert (str(fit['pair']), int(fit['fold'])) == (case['pair'], case['fold'])
        assert_equal_arrays(reference, fit, ('area', 'readout_indices', 'sim_conditions', 'sim_groups', 'sim_weights'))
        weights = burst.first.weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        area = fit['area']
        models, plans, fixed = {}, [], []
        profiles = tuple(key for key in reference.files if key.startswith('input_profile_'))
        for arm in ARMS:
            graphs = []
            with np.load(paths[arm], allow_pickle=False) as raw:
                assert str(raw['variant_name']) == arm
                assert_equal_arrays(raw, reference, (*HEADER_FIXED, *profiles))
                if arm in MODES:
                    assert str(raw['matched_selection_mode']) == MODES[arm]
                    assert str(raw['parent_resource_archive_path']) == case['resource_path']
                    assert str(raw['parent_resource_archive_sha256']) == case['resource_sha256']
                    assert str(raw['source_sha256']) == manifest['script_sha256']
                    assert str(raw['engine_sha256']) == manifest['engine_sha256']
                for index in (0, 1):
                    prefix = f'outer_graph{index}_'
                    network = {key for key in reference.files if key.startswith(prefix + 'network_')}
                    assert network == {key for key in raw.files if key.startswith(prefix + 'network_')}
                    assert_equal_arrays(raw, reference, sorted(network) + [prefix + k for k in GRAPH_FIXED])
                    assert int(raw[prefix + 'simulation_seed']) == int(fit['test_seeds'][index])
                    seed = int(raw[prefix + 'network_graph_seed'])
                    assert seed == int(fit['test_graph_seeds'][index])
                    events = event_data(raw, prefix, p, weights)
                    report = event_and_timing(raw, prefix, p, events, weights, area)
                    if arm == BASE:
                        recruit = verify_recruitment(reference, reference, prefix, p, events, False)
                        inputs = selector_inputs(reference, prefix, p, events, recruit, False)
                        plans.append(calibration_plan(inputs, seed))
                        selected = {}
                        for mode in MODES.values():
                            flags = expected_flags(inputs, plans[-1], mode)
                            selected[mode] = selection_budget(inputs, recruit, flags, p)
                            np.testing.assert_array_equal(selected[mode]['eligible_count'], plans[-1]['eligible_counts'])
                            np.testing.assert_array_equal(selected[mode]['selected_count'], plans[-1]['target_counts'])
                        fixed.append(selected)
                    elif arm in MODES:
                        shape = (verify_waveform(reference, reference, prefix, p, BASE),
                                 verify_waveform(earlier, reference, prefix, p, EARLIER))
                        report['routing'] = verified_candidate(raw, reference, prefix, p, events, shape, plans[index],
                                                               MODES[arm], case['fold'] == 0 and index == 0)
                    graphs.append(report)
                models[arm] = graphs
        result = dict(pair=case['pair'], fold=case['fold'], observed_area=area, real_timing=real_phase_density(fit),
                      real_antecedent=real_antecedent_density(fit), real_focal_density=recorded_focal(fit),
                      models=models, fixed_event_recruitment=fixed)
    return result, inventory


def metrics(cases):
    measured = np.asarray([c['real_timing'] for c in cases])
    focal_truth = np.asarray([[c['real_focal_density'][c['observed_area'] == a].mean() for a in range(2)] for c in cases])
    summaries = {}
    for name in ARMS:
        simulated = [c['models'][name] for c in cases]
        focal = np.asarray([[[g['focal_per_unit'][c['observed_area'] == a].mean() for a in range(2)]
                             for g in row] for c, row in zip(cases, simulated, strict=True)])
        phase = np.asarray([[g['regional_density'] for g in row] for row in simulated])
        summaries[name] = dict(focal_true=focal_truth.mean(axis=0), focal_sim=focal.mean(axis=(0, 1)),
                               focal_mae=abs(focal - focal_truth[:, None]).mean(axis=(0, 1)),
                               phase_mae=abs(phase - measured[:, None]).mean(axis=(0, 1, 3)))
    return summaries


def checked_budget(cases):
    def pooled(rows):
        combined = {key: np.sum([item[key] for item in rows], axis=0) for key in rows[0]}
        selected = combined['selected_count']
        eligible = combined['eligible_count']

        def ratio(n, d):
            values = np.divide(n, d, out=np.zeros_like(n, dtype=float), where=d > 0.)
            return np.where(d == 0., None, values)

        combined.update(share=ratio(selected, eligible), selected_time_centroid_ms=ratio(
            combined['selected_start_time_ms'], selected), selected_mean_drive_pa=ratio(
            combined['selected_synaptic_drive_pa'], selected), selected_dose_share=ratio(
            combined['selected_equivalent_base_jump_pa'], combined['eligible_equivalent_base_jump_pa']))
        combined['pooled_by_area'] = dict(share=ratio(selected.sum(axis=0), eligible.sum(axis=0)),
                                          selected_time_centroid_ms=ratio(combined['selected_start_time_ms'].sum(axis=0),
                                                                          selected.sum(axis=0)),
                                          selected_count=selected.sum(axis=0), eligible_count=eligible.sum(axis=0),
                                          selected_equivalent_base_jump_pa=combined['selected_equivalent_base_jump_pa'].sum(axis=0),
                                          eligible_equivalent_base_jump_pa=combined['eligible_equivalent_base_jump_pa'].sum(axis=0))
        return combined

    result = {}
    for label, mode in MODES.items():
        baseline = [part[mode] for case in cases for part in case['fixed_event_recruitment']]
        reruns = [g['routing']['actual_budget'] for case in cases for g in case['models'][label]]
        result[mode] = dict(fixed_archived_spike_history=pooled(baseline), new_autonomous_spike_history=pooled(reruns))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run = args.run.resolve()
    manifest_path, provenance_path = run / 'manifest.json', run / 'execution_provenance.json'
    parents = tuple(d / 'manifest.json' for d in (PARENT, RESOURCE, TIMING))
    manifest, provenance, *ancestors = map(read_json, (manifest_path, provenance_path, *parents))
    assert manifest['status'] == 'complete' and all(v['status'] == 'complete' for v in ancestors)
    assert tuple(manifest['variant_names']) == ARMS and all(manifest[key] == value for key, value in provenance.items())
    np.testing.assert_array_equal(manifest['phase_edges_s'], BIN_EDGES)
    source = Path(__file__).resolve()
    code = {ROOT / 'analysis' / f'mechanistic_aftercurrentmatchedgate_{part}.py': key for part, key in
            (('experiment', 'script_sha256'), ('state', 'state_sha256'), ('model', 'engine_sha256'),
             ('calibration', 'calibration_sha256'))}
    code[ROOT / 'analysis/mechanistic_aftercurrenttiming_waveform.py'] = 'waveform_sha256'
    for path, key in code.items():
        assert sha(path) == manifest[key]
    inputs = {str(p): sha(p) for p in (manifest_path, provenance_path, *parents)}
    inputs.update(manifest['input_sha256'])
    for path, checksum in inputs.items():
        verify_path(path, checksum)
    rows, inventory, replays = [], {}, []
    for filename, checksum in sorted(manifest['case_files_sha256'].items()):
        path = verify_path(run / filename, checksum)
        case = read_json(path)
        summary, products = audit_case(case, manifest, *ancestors, run)
        if case['resource_replay'] is not None:
            replays.append(case['resource_replay'])
        assert not inventory.keys() & products.keys()
        inventory.update(products)
        inputs.update({str(path): checksum, **{arm['raw_path']: arm['raw_sha256'] for arm in case['variants']}})
        rows.append(summary)
        print(json.dumps(dict(status='aftercurrentmatchedgate_case_pass', pair=case['pair'], fold=case['fold'])), flush=True)
    assert len(rows) == 16 and inventory == manifest['raw_output_sha256']
    assert len(replays) == 1 and replays[0] == manifest['exact_resource_replay']
    assert manifest['verification_runs'] == 2
    assert all(replays[0][mode]['identical_fields'] == 138 for mode in MODES.values())
    checked = [g['routing'] for case in rows for mode in MODES for g in case['models'][mode]]
    assert len(checked) == manifest['network_runs'] == 64 and manifest['reused_network_runs'] == 64
    totals = {key: sum(g[key] for g in checked) for key in ('trigger_total', 'selected_total',
              'waveform_states_checked', 'delivered_current_samples')}
    payload = dict(all_checks_passed=True, cases=rows, fits=16, paired_graphs=32, physical_runs=len(checked),
                   reused_graph_arms=manifest['reused_network_runs'], verification_runs=manifest['verification_runs'],
                   exact_resource_replay=replays[0], **totals,
                   max_synaptic_selector_error_pa=max(g['local_drive_residual_pa'] for g in checked),
                   max_waveform_error_pa=max(g['maximum_waveform_error_pa'] for g in checked),
                   max_total_current_error_pa=max(g['maximum_total_current_error_pa'] for g in checked),
                   timing=metrics(rows), recruitment_budget=checked_budget(rows),
                   phase_windows_s=PHASES, selector_edges_s=BIN_EDGES, feature_names=FEATURES,
                   scope=('Exact recruitment budgets on frozen synthetic reference spike histories. Actual reruns '
                          'are autonomous and may change both budgets and effective base-equivalent launch amplitude. '
                          'One matched launch has equal isolated post-refractory positive and negative areas.'),
                   input_sha256=inputs, source_sha256={str(path): sha(path) for path in (source, *code)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, default=finalize_values, allow_nan=False, indent=2) + '\n')
    temporary.replace(args.output)
    print(json.dumps(dict(all_checks_passed=True, physical_runs=len(checked), **totals)), flush=True)


if __name__ == '__main__':
    main()
