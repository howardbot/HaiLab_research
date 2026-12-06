"""Fixed two-arm arrival/rise pulse extension with immutable three-arm controls.

Consumes completed phase/rise fold-0 calibration without refitting or selection.
The second-pulse effect is paired minus first-only in the second input window.
There are no observed paired-pulse responses or empirical spike inputs here.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_lif_phase_rise as phase
import mechanistic_rise_pulses as controls
rise = phase.rise
latency = rise.latency
import mechanistic_combined_pulses as prior_pulses

combined = latency.combined
closure = latency.closure
recruitment = latency.recruitment


lif = recruitment.lif
FIT_DIR = phase.OUT
OUT = lif.ROOT / 'results/mechanistic_phase_rise_pulses'
PAIRS = (('CIP_1', 'V3A_3'), ('CIP_2', 'V3A_2'),
         ('CIP_3', 'V3A_1'), ('CIP_4', 'V3A_4'))
OBSERVED_COUNTS = ((9, 6), (10, 13), (8, 13), (7, 10))
ARCHITECTURE = 'local_only'
TRIALS = 24
ARRIVAL_S = .050
WIDTH_S = .100
GAPS_S = (.050, .150, .300)
INDICES = (3, 4)
ALL_RISE_TAU_S = np.array([0., .005, .010, .005, .010])
BIN_S = .010
PSTH_START_S, PSTH_END_S = -.250, .900


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pulse_cases(arrival_s=ARRIVAL_S, p=None):
    """Declared schedules, canonicalized to the intended integer half-open grid.

    The immutable engine compares floats. Literal arrival40 + width200 can
    accidentally retain the OFF step. Represent exact declared ON/OFF grid
    endpoints rather than changing the engine or moving any generated spike.
    """
    cases=[]
    for source in prior_pulses.pulse_cases():
        case=dict(source)
        declared=tuple((float(onset+arrival_s),float(width)) for onset,width in case['stimulus_pulses'])
        case['declared_input_pulses']=declared
        case['second_arrival_s']=None if case['gap_s'] is None else float(WIDTH_S+case['gap_s']+arrival_s)
        case['arrival_s']=float(arrival_s)
        steps=[];engine=[]
        for onset,width in declared:
            if p is None:
                engine.append((onset,width));continue
            first=round((onset-p.start_s)/p.dt_s);stop=first+round(width/p.dt_s)
            if not(np.isclose(p.start_s+first*p.dt_s,onset,atol=1e-12,rtol=0) and np.isclose((stop-first)*p.dt_s,width,atol=1e-12,rtol=0)):
                raise ValueError('Declared pulse does not align to the frozen clock')
            on=p.start_s+first*p.dt_s;off=p.start_s+stop*p.dt_s
            steps.append((first,stop));engine.append((on,off-on))
        case['input_pulses']=tuple(engine);case['input_step_bounds']=tuple(steps)
        if p is not None:
            times=p.start_s+np.arange(round((p.end_s-p.start_s)/p.dt_s)+1)*p.dt_s
            expected=np.zeros_like(times)
            for first,stop in steps:expected[first:stop]+=1.
            np.testing.assert_array_equal(lif.pulse_envelope(times,case['input_pulses']),expected)
        cases.append(case)
    return cases


def window_counts(result, p, nunit, start_s, end_s):
    """Integer-step, endpoint-stamped, half-open window counts per trial/unit."""
    first = round((start_s - p.start_s) / p.dt_s)
    stop = round((end_s - p.start_s) / p.dt_s)
    select = (result['spike_step'] >= first) & (result['spike_step'] < stop)
    counts = np.zeros((int(result['n_trials']), nunit), dtype=np.int32)
    np.add.at(counts, (result['spike_trial'][select], result['spike_unit'][select]), 1)
    return counts


def binned_counts(result, p, nunit):
    first = round((PSTH_START_S - p.start_s) / p.dt_s)
    stop = round((PSTH_END_S - p.start_s) / p.dt_s)
    width = round(BIN_S / p.dt_s)
    nbin = round((PSTH_END_S - PSTH_START_S) / BIN_S)
    if width * nbin != stop - first:
        raise ValueError('PSTH window must align to integration steps')
    select = (result['spike_step'] >= first) & (result['spike_step'] < stop)
    counts = np.zeros((int(result['n_trials']), nbin, nunit), dtype=np.int16)
    np.add.at(counts, (result['spike_trial'][select],
                      (result['spike_step'][select] - first) // width,
                      result['spike_unit'][select]), 1)
    return counts


def prefix_events(result, p, stop_s):
    stop = round((stop_s - p.start_s) / p.dt_s)
    take = result['spike_step'] < stop
    return np.column_stack([result[key][take] for key in
                            ('spike_step', 'spike_trial', 'spike_unit')])


def check_state_prefix(left,right,stop_s,p):
    """External resource/recruitment and physical states share the causal prefix."""
    np.testing.assert_array_equal(left['trace_times_s'], right['trace_times_s'])
    trace_steps=np.rint((left['trace_times_s']-p.start_s)/p.dt_s).astype(np.int64)
    take=trace_steps<round((stop_s-p.start_s)/p.dt_s)
    keys = ('q_exc_trace', 'q_inh_trace', 'recruitment_trace',
            'exc_drive_trace', 'inh_drive_trace', 'voltage_trace_mv',
            'g_exc_trace_ns', 'g_inh_trace_ns', 'current_trace_pa', 'adaptation_trace_pa', 'rise_trace')
    for key in keys:
        np.testing.assert_array_equal(left[key][take], right[key][take])


def read_flags(path):
    """Keep every fitted mechanism's eligibility, including failures."""
    with Path(path).open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream)
                if int(row['fold']) == 0 and row['family'] == ARCHITECTURE]
    result = {}
    for row in rows:
        key = (row['pair'], row['mechanism'])
        if key in result:
            raise ValueError('Duplicate fold0 mechanism flags')
        for name in ('rate_closure_pass', 'fano_valid', 'fano_guard_pass',
                     'base_eligible', 'peak_timing_guard_pass', 'eligible', 'selected'):
            if row.get(name) not in ('True', 'False'):
                raise ValueError(f'Missing Boolean fit flag {name}')
        # Preserve every scalar training field and every failure/selection flag,
        # including the separate legacy-coarse counterfactual. Never select a
        # pulse arm from these fields or discard an ineligible fixed candidate.
        result[key] = {f'fit_{name}': value for name, value in row.items()
                       if name not in ('pair', 'fold', 'family', 'mechanism')}
    if len(result) != 20:
        raise ValueError('Expected all four pairs and all five fixed phase/rise mechanisms')
    return result


def reconstruct(fitted, graph_index):
    p = lif.Parameters(**json.loads(fitted['parameters_json'].item()))
    if p.dt_s != .0002 or p.start_s != -1.25 or p.end_s != .5:
        raise AssertionError('Expected frozen .2ms / -1.25..+.5s combined fit')
    p = replace(p, end_s=PSTH_END_S)
    area = fitted['area']
    sizes = tuple(int((area == a).sum()) for a in (0, 1))
    seed = int(fitted['test_graph_seeds'][graph_index])
    if seed in fitted['train_graph_seeds']:
        raise AssertionError('Pulse demonstration must use a declared outer graph')
    network = lif.build_network(*sizes, p, seed=seed)
    np.testing.assert_array_equal(network['area'], area)
    np.testing.assert_array_equal(network['readout_indices'], fitted['readout_indices'])
    np.testing.assert_array_equal(network['inhibitory'], fitted['test_inhibitory'][graph_index])
    # Recruitment caches retain the full potential three-channel graph.
    # Compare like with like before separately checking the local-only mask.
    np.testing.assert_array_equal(network['weights_exc_ns'], fitted['test_weights_exc_ns'][graph_index])
    np.testing.assert_array_equal(network['weights_inh_ns'], fitted['test_weights_inh_ns'][graph_index])
    exc, inh = lif.active_weights(network, ARCHITECTURE)
    np.testing.assert_array_equal(exc[0], network['weights_exc_ns'][0])
    np.testing.assert_array_equal(inh[0], network['weights_inh_ns'][0])
    np.testing.assert_array_equal(exc[1:], np.zeros_like(exc[1:]))
    np.testing.assert_array_equal(inh[1:], np.zeros_like(inh[1:]))
    return p, network


def fit_fields(path, expected_sha):
    if sha(path) != expected_sha:
        raise AssertionError('Frozen fold0 fit changed')
    fields = ('pair', 'fold', 'family', 'area', 'parameters_json', 'mechanism_json',
              'mechanism_names', 'all_mechanism_parameters', 'selected_mechanism',
              'selected_mechanism_index', 'no_eligible_candidate', 'frozen_noise',
              'train_graph_seeds', 'test_graph_seeds', 'test_seeds',
              'test_inhibitory', 'test_weights_exc_ns', 'test_weights_inh_ns',
              'readout_indices', 'baseline_parameters', 'arrival_s', 'model_parameters_json', 'conditional_parent_index',
              'conditional_parent_name', 'conditional_parent_noise_gain', 'conditional_parent_noise_sd_pa', 'rise_tau_s')
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key].copy() for key in fields}


def validate_baselines(fitted):
    np.testing.assert_array_equal(fitted['rise_tau_s'],ALL_RISE_TAU_S)
    np.testing.assert_array_equal(fitted['all_mechanism_parameters'][:,:2],np.broadcast_to(fitted['baseline_parameters'],(5,2)))
    parameters=[json.loads(x) for x in fitted['model_parameters_json']]
    assert all(x==parameters[0] for x in parameters)
    assert parameters[0]==json.loads(fitted['parameters_json'].item())
    assert parameters[0]['noise_sd_pa']==float(fitted['conditional_parent_noise_sd_pa'])
    mechanisms=json.loads(fitted['mechanism_json'].item())
    assert len(mechanisms)==5 and all(x==mechanisms[0] for x in mechanisms)
    assert mechanisms[0]['adaptation_jump_pa']==25. and mechanisms[0]['adaptation_tau_s']==.2
    arrival=np.asarray(fitted['arrival_s'])
    assert arrival.shape==(5,)
    np.testing.assert_allclose(arrival,np.r_[np.repeat(arrival[0],3),arrival[0]-.005,arrival[0]-.010],rtol=0,atol=1e-12)
    assert float(arrival[0]) in latency.ARRIVALS_S


def check_cached_controls(fitted, filename):
    """The three reused pulse controls must be the exact cached physical arms."""
    manifest=json.loads((controls.FIT_DIR/'manifest.json').read_text())
    old=controls.fit_fields(controls.FIT_DIR/filename,manifest['output_fit_sha256'][filename])
    for key in ('area','baseline_parameters','parameters_json','conditional_parent_index',
                'conditional_parent_name','conditional_parent_noise_gain','conditional_parent_noise_sd_pa',
                'readout_indices','train_graph_seeds','test_graph_seeds','test_inhibitory',
                'test_weights_exc_ns','test_weights_inh_ns'):
        np.testing.assert_array_equal(fitted[key],old[key])
    for key in ('all_mechanism_parameters','model_parameters_json','mechanism_names','arrival_s','rise_tau_s'):
        np.testing.assert_array_equal(fitted[key][:3],old[key])
    assert json.loads(fitted['mechanism_json'].item())[:3]==json.loads(old['mechanism_json'].item())


def check_input_states(result,p,pulses,mechanism,tau):
    """Every recorded external state matches the autonomous input recurrence."""
    profile=rise.input_profiles(p,pulses,mechanism,tau)
    steps=np.rint((result['trace_times_s']-p.start_s)/p.dt_s).astype(np.int64)
    for key,profile_key in (('rise_trace','rise'),('q_exc_trace','q_exc'),('q_inh_trace','q_inh'),
                            ('recruitment_trace','recruitment'),('exc_drive_trace','exc_drive'),('inh_drive_trace','inh_drive')):
        np.testing.assert_allclose(result[key],profile[profile_key][steps],rtol=1e-6,atol=1e-7)
    for key,profile_key in (('final_rise','rise'),('final_q_exc','q_exc'),('final_q_inh','q_inh'),('final_recruitment','recruitment')):
        np.testing.assert_allclose(result[key],profile[profile_key][-1],rtol=0,atol=1e-12)


def input_integrals(p,pulses,mechanism,tau,network):
    """START-sampled integrals over the whole simulated horizon; never normalized."""
    profile=rise.input_profiles(p,pulses,mechanism,tau)
    values={f'input_integral_{key}_s':float(np.sum(profile[key][:-1])*p.dt_s)
            for key in ('stimulus','rise','exc_drive','inh_drive')}
    charge=np.where(network['inhibitory'],network['visual_current_inh_pa']*values['input_integral_inh_drive_s'],
                    network['visual_current_exc_pa']*values['input_integral_exc_drive_s'])
    return dict(**values,visual_current_integral_pa_s=charge)


def check_adaptation_from_spikes(result, p, mechanism):
    """Reconstruct trial-0 w directly from every generated spike, including burn-in."""
    times = result['trace_times_s']
    event_time = p.start_s + result['spike_step'] * p.dt_s
    trial0 = result['spike_trial'] == 0
    for unit in range(result['adaptation_trace_pa'].shape[1]):
        spikes = event_time[trial0 & (result['spike_unit'] == unit)]
        oracle = np.zeros_like(times)
        for spike_time in spikes:
            take = times >= spike_time - 1e-12
            oracle[take] += mechanism.adaptation_jump_pa * np.exp(
                -(times[take] - spike_time) / mechanism.adaptation_tau_s)
        np.testing.assert_allclose(result['adaptation_trace_pa'][:, unit], oracle,
                                   rtol=1e-6, atol=2e-5)


def response_rows(first_evoked, second_increment, area, labels, context):
    """Area ratios are ratios of evoked mean counts; no trial-ratio averaging."""
    first_mean = first_evoked.mean(0)
    second_mean = second_increment.mean(0)
    population_rows, unit_rows = [], []
    for u, label in enumerate(labels):
        defined = bool(first_mean[u] > 0.)
        unit_rows.append(dict(**context, area=('CIP', 'V3A')[area[u]],
                              synthetic_unit=str(label), first_evoked_mean_count=float(first_mean[u]),
                              second_increment_mean_count=float(second_mean[u]),
                              second_minus_first_evoked_mean_count=float(second_mean[u] - first_mean[u]),
                              second_over_first=float(second_mean[u] / first_mean[u]) if defined else '',
                              ratio_defined=defined))
    for a, name in enumerate(('CIP', 'V3A')):
        take = area == a
        # Sum integer-valued paired effects before dividing. Averaging already
        # rounded unit means can turn an exactly zero denominator slightly
        # positive and incorrectly define a huge ratio.
        first = float(first_evoked[:, take].sum() / (len(first_evoked) * take.sum()))
        second = float(second_increment[:, take].sum() / (len(second_increment) * take.sum()))
        defined = bool(first > 0.)
        population_rows.append(dict(**context, area=name, n_units=int(take.sum()),
                                    first_evoked_mean_count=first,
                                    second_increment_mean_count=second,
                                    second_minus_first_evoked_mean_count=second - first,
                                    second_over_first=second / first if defined else '',
                                    ratio_defined=defined))
    return population_rows, unit_rows


def process_pair(job):
    pair_index, fit_dir, out, expected_hash, flags = job
    names = PAIRS[pair_index]
    pair, tag = '/'.join(names), '_'.join(names)
    filename = f'{tag}_fold0_{ARCHITECTURE}_fit.npz'
    fitted = fit_fields(fit_dir / filename, expected_hash)
    if (fitted['pair'].item(), int(fitted['fold']), fitted['family'].item()) != (pair, 0, ARCHITECTURE):
        raise AssertionError('Incorrect fixed fold0 architecture identity')
    area = fitted['area']
    if tuple(int((area == a).sum()) for a in (0, 1)) != OBSERVED_COUNTS[pair_index]:
        raise AssertionError('Observation counts differ')
    mechanism_values = json.loads(fitted['mechanism_json'].item())
    if len(mechanism_values)!=5 or any(value!=mechanism_values[0] for value in mechanism_values):
        raise AssertionError('All rise models must share the frozen conditional physical mechanism')
    mechanisms = [combined.Mechanism(**values) for values in mechanism_values]
    np.testing.assert_array_equal(fitted['mechanism_names'], phase.MODEL_NAMES)
    parameters = fitted['all_mechanism_parameters']
    if parameters.shape != (5, 6):
        raise AssertionError('Expected five phase/rise forms with six current parameters')
    validate_baselines(fitted)
    area_rows, unit_rows, psth_rows, files, prefix_checks, integral_rows = [], [], [], [], [], []
    started = time.monotonic()
    for mechanism_index, mechanism in enumerate(mechanisms):
        if mechanism_index not in INDICES:continue
        currents = fitted['all_mechanism_parameters'][mechanism_index]
        model_name=phase.MODEL_NAMES[mechanism_index]
        arrival=float(fitted['arrival_s'][mechanism_index])
        rise_tau=float(fitted['rise_tau_s'][mechanism_index])
        for graph in range(2):
            p, network = reconstruct(fitted, graph)
            network = recruitment.current_network(network, currents)
            seed = int(p.seed) + 17000000 + 100 * pair_index + graph
            if seed in fitted['test_seeds']:
                raise AssertionError('Pulse noise stream must be new')
            context = dict(pair=pair, family=ARCHITECTURE, fold=0,
                           mechanism=model_name, physical_mechanism=mechanism.name, mechanism_index=mechanism_index,
                           arrival_s=arrival, rise_tau_s=rise_tau, conditional_parent=str(fitted['conditional_parent_name']),
                           noise_gain=float(fitted['conditional_parent_noise_gain']),noise_sd_pa=p.noise_sd_pa,
                           graph_index=graph, graph_seed=int(fitted['test_graph_seeds'][graph]),
                           simulation_seed=seed, n_trials=TRIALS,
                           **flags[pair,model_name])
            draws = {}
            for case in pulse_cases(arrival,p):
                result = rise.simulate(network, p, case['input_pulses'],
                                          TRIALS, seed, mechanism, rise_tau)
                check_input_states(result, p, case['input_pulses'], mechanism, rise_tau)
                check_adaptation_from_spikes(result, p, mechanism)
                draws[case['case']] = result
            blank, first = draws['blank'], draws['first_only_100ms']
            first_counts = window_counts(first,p,len(area),arrival,arrival+WIDTH_S)
            blank_counts = window_counts(blank,p,len(area),arrival,arrival+WIDTH_S)
            first_evoked = first_counts.astype(float) - blank_counts
            for case in pulse_cases(arrival,p):
                result = draws[case['case']]
                np.testing.assert_array_equal(prefix_events(result,p,arrival),prefix_events(blank,p,arrival))
                check_state_prefix(result,blank,arrival,p)
                if case['second_arrival_s'] is not None:
                    second_arrival = case['second_arrival_s']
                    np.testing.assert_array_equal(prefix_events(result,p,second_arrival),prefix_events(first,p,second_arrival))
                    check_state_prefix(result,first,second_arrival,p)
                    second_counts = window_counts(result,p,len(area),second_arrival,second_arrival+WIDTH_S)
                    first_late_counts = window_counts(first,p,len(area),second_arrival,second_arrival+WIDTH_S)
                    increment = second_counts.astype(float) - first_late_counts
                    identity = dict(context, case=case['case'], gap_s=case['gap_s'],
                                    first_window_start_s=arrival,first_window_end_s=arrival+WIDTH_S,
                                    second_window_start_s=second_arrival,second_window_end_s=second_arrival+WIDTH_S)
                    pop, units = response_rows(first_evoked, increment, area, network['labels'], identity)
                    area_rows.extend(pop)
                    unit_rows.extend(units)
                    prefix_checks.append(dict(pair=pair, mechanism=model_name, graph_index=graph,
                                              case=case['case'], pre_second_spikes_exact=True,
                                              pre_second_qe_qi_h_physical_states_exact=True,
                                              pre_second_adaptation_exact=True, pre_second_rise_exact=True))
                else:
                    second_counts = np.empty((0, len(area)), dtype=int)
                    first_late_counts = np.empty_like(second_counts)
                    increment = np.empty_like(second_counts, dtype=float)
                counts = binned_counts(result, p, len(area))
                unit_curve = counts.mean(0) / BIN_S
                centers = PSTH_START_S + (np.arange(counts.shape[1]) + .5) * BIN_S
                area_curve = np.column_stack([unit_curve[:, area == a].mean(1) for a in (0, 1)])
                for a, name in enumerate(('CIP', 'V3A')):
                    psth_rows.extend(dict(context, case=case['case'], area=name,
                                          time_s=float(t), rate_hz=float(rate))
                                     for t, rate in zip(centers, area_curve[:, a]))
                integrals=input_integrals(p,case['input_pulses'],mechanism,rise_tau,network)
                for a,name in enumerate(('CIP','V3A')):
                    take=area==a
                    integral_rows.append(dict(context,case=case['case'],area=name,n_units=int(take.sum()),
                        **{key:value for key,value in integrals.items() if np.ndim(value)==0},
                        mean_visual_current_integral_pa_s=float(integrals['visual_current_integral_pa_s'][take].mean()),
                        integration_start_s=p.start_s,integration_end_s=p.end_s,
                        integration_convention='START_rectangle_no_compensation'))
                output_name = f'{tag}_fold0_{model_name}_graph{graph}_{case["case"]}.npz'
                np.savez_compressed(out / output_name, **result, pair=pair, family=ARCHITECTURE, fold=0,
                                    mechanism=model_name,physical_mechanism=mechanism.name,mechanism_json=json.dumps(asdict(mechanism),sort_keys=True),
                                    mechanism_index=mechanism_index, selected_fit_mechanism=fitted['selected_mechanism'],
                                    selected_fit_mechanism_index=fitted['selected_mechanism_index'],
                                    graph_index=graph, graph_seed=int(fitted['test_graph_seeds'][graph]),
                                    case=case['case'], gap_s=np.nan if case['gap_s'] is None else case['gap_s'],
                                    stimulus_pulses=np.asarray(case['stimulus_pulses']).reshape(-1,2),
                                    declared_input_pulses=np.asarray(case['declared_input_pulses']).reshape(-1,2),
                                    input_step_bounds=np.asarray(case['input_step_bounds'],dtype=np.int32).reshape(-1,2),
                                    input_pulses=np.asarray(case['input_pulses']).reshape(-1, 2),
                                    common_arrival_s=arrival, rise_tau_s=rise_tau, total_on_s=case['total_on_s'],
                                    **integrals,
                                    parameters_json=json.dumps(asdict(p), sort_keys=True),
                                    parent_parameters_json=fitted['parameters_json'],
                                    parent_fit_sha256=expected_hash, parent_fit_file=filename,
                                    parent_baseline_parameters=fitted['baseline_parameters'],
                                    conditional_parent_index=fitted['conditional_parent_index'],
                                    conditional_parent_name=fitted['conditional_parent_name'],
                                    conditional_parent_noise_gain=fitted['conditional_parent_noise_gain'],
                                    conditional_parent_noise_sd_pa=fitted['conditional_parent_noise_sd_pa'],
                                    fitted_current_parameters=currents, parameter_names=np.asarray(recruitment.PARAMETER_NAMES),
                                    frozen_noise=fitted['frozen_noise'],
                                    fitting_flags_json=json.dumps(flags[pair,model_name], sort_keys=True),
                                    area=area, labels=network['labels'], inhibitory=network['inhibitory'],
                                    readout_indices=network['readout_indices'],
                                    weights_exc_ns=network['weights_exc_ns'], weights_inh_ns=network['weights_inh_ns'],
                                    baseline_current_pa=network['baseline_current_pa'], visual_current_pa=network['visual_current_pa'],
                                    visual_current_exc_pa=network['visual_current_exc_pa'], visual_current_inh_pa=network['visual_current_inh_pa'],
                                    first_only_window_counts=first_counts, blank_first_window_counts=blank_counts,
                                    first_evoked_counts=first_evoked, second_window_counts=second_counts,
                                    first_only_second_window_counts=first_late_counts, second_increment_counts=increment,
                                    counts10ms=counts, psth_centers_s=centers,
                                    unit_psth_hz=unit_curve, area_psth_hz=area_curve)
                files.append(dict(file=output_name, sha256=sha(out / output_name)))
        print(json.dumps(dict(pair=pair,mechanism=model_name,
                              elapsed_s=round(time.monotonic() - started, 2))), flush=True)
    return dict(area=area_rows, units=unit_rows, psth=psth_rows,
                files=files, prefix_checks=prefix_checks, integrals=integral_rows)


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checks():
    cases = pulse_cases()
    assert len(cases) == 6
    for case in cases:
        assert np.isclose(sum(width for onset, width in case['input_pulses']), case['total_on_s'])
        for stimulus, actual in zip(case['stimulus_pulses'], case['input_pulses']):
            np.testing.assert_allclose(actual, (stimulus[0] + ARRIVAL_S, stimulus[1]))
    # Closed-form memory between two pulses, with no reset at the second onset.
    q = recruitment.resource_step(1., 1., .1, .2, 4.)
    q_before_second = recruitment.resource_step(q, 0., .15, .2, 4.)
    np.testing.assert_allclose(q_before_second, 1. - (1. - q) * np.exp(-.15 / .2))
    assert q < q_before_second < 1.
    # Tiny paired-noise API fixture; first-only and paired histories must coincide before pulse2.
    p = replace(lif.Parameters(), dt_s=.001, start_s=-.02, end_s=.1,
                local_delay_s=.001, feedforward_delay_s=.002, feedback_delay_s=.003,
                baseline_current_pa=500., visual_current_pa=100., noise_sd_pa=20., record_every_n=1)
    network = lif.build_network(2, 2, p, seed=61)
    network = recruitment.current_network(network, np.array([500., 500., 100., 100., 100., 100.]))
    for tau in rise.RISE_TAU_S:
        mechanism=combined.MECHANISMS[3]
        first = rise.simulate(network,p,((0.,.02),),2,77,mechanism,float(tau))
        paired = rise.simulate(network,p,((0.,.02),(.05,.02)),2,77,mechanism,float(tau))
        np.testing.assert_array_equal(prefix_events(first,p,.05),prefix_events(paired,p,.05))
        check_state_prefix(first,paired,.05,p)
        for result,pulses in ((first,((0.,.02),)),(paired,((0.,.02),(.05,.02)))):
            check_input_states(result,p,pulses,mechanism,float(tau))
            check_adaptation_from_spikes(result,p,mechanism)
        if tau>0:
            profile=rise.input_profiles(p,((0.,.02),),mechanism,float(tau))
            off=round((.02-p.start_s)/p.dt_s)
            assert profile['stimulus'][off]==0 and profile['rise'][off]>0 and profile['rise'][off+1]<profile['rise'][off]
            assert profile['exc_drive'][off]>0 and profile['inh_drive'][off]>0
            times=profile['times'];on=np.maximum(times,0.)
            oracle=np.where(times<0.,0.,np.where(times<=.02,1.-np.exp(-on/tau),
                (1.-np.exp(-.02/tau))*np.exp(-np.maximum(times-.02,0.)/tau)))
            np.testing.assert_allclose(profile['rise'],oracle,rtol=0,atol=2e-15)
        else:
            parent=combined.simulate(network,p,((0.,.02),),2,77,mechanism)
            for key in parent:np.testing.assert_array_equal(first[key],parent[key])
    # A spike adds rather than replaces current, followed by decay even
    # through intervals with no spike (including the refractory period).
    w = combined.adaptation_step(np.array([10.]), np.array([True]), .01, .2, 25.)
    np.testing.assert_allclose(w, [10. * np.exp(-.01 / .2) + 25.])
    np.testing.assert_allclose(combined.adaptation_step(w, np.array([False]), .01, .2, 25.),
                               w * np.exp(-.01 / .2))
    # The I resource recovers during a blank gap, while recruitment decays;
    # neither is reset to its resting value at the next stimulus onset.
    qi, h = recruitment.cascade_step(1., 0., 1., .1, .2, 1., .025)
    qi_gap, h_gap = recruitment.cascade_step(qi, h, 0., .15, .2, 1., .025)
    np.testing.assert_allclose(qi_gap, 1. - (1. - qi) * np.exp(-.15 / .2))
    np.testing.assert_allclose(h_gap, h * np.exp(-.15 / .025))
    assert qi < qi_gap < 1. and 0. < h_gap < h
    # Positive denominator only; raw signed effects are always retained.
    a, u = response_rows(np.array([[0., 1., -1., 2.]]), np.array([[2., .5, 3., 1.]]),
                         np.array([0, 0, 1, 1]), np.array(['a', 'b', 'c', 'd']), dict(case='fixture'))
    assert u[0]['second_over_first'] == '' and not u[0]['ratio_defined']
    assert u[2]['second_over_first'] == '' and not u[2]['ratio_defined']
    assert a[0]['ratio_defined'] and a[1]['ratio_defined']
    cancellation = np.zeros((24, 8))
    cancellation[0, :6] = [-9., 1., 6., -6., 3., 5.]
    area = np.array([0, 0, 0, 0, 0, 0, 1, 1])
    population, _ = response_rows(cancellation, np.ones_like(cancellation), area,
                                  np.array(list('abcdefgh')), dict(case='zero_area_denominator'))
    assert population[0]['first_evoked_mean_count'] == 0.
    assert not population[0]['ratio_defined'] and population[0]['second_over_first'] == ''
    # Exact boundary fixture: endpoints at a window's start count, its end does not.
    pp = replace(lif.Parameters(), dt_s=.0002, start_s=-1.25, end_s=.9)
    first = round((ARRIVAL_S - pp.start_s) / pp.dt_s)
    stop = round((ARRIVAL_S + WIDTH_S - pp.start_s) / pp.dt_s)
    result = dict(n_trials=np.array(2), spike_step=np.array([first - 1, first, stop - 1, stop]),
                  spike_trial=np.zeros(4, int), spike_unit=np.zeros(4, int))
    assert window_counts(result, pp, 4, ARRIVAL_S, ARRIVAL_S + WIDTH_S)[0, 0] == 2
    # All 36 envelopes, including new 25/30ms arrivals and the 40+200ms OFF corner.
    for arrival in (.025,.030,.035,.040,.045,.050):
        for case in pulse_cases(arrival,pp):
            profile = recruitment.input_profiles(pp,case['input_pulses'],combined.MECHANISMS[3])
            expected=np.zeros_like(profile['stimulus'])
            for begin,finish in case['input_step_bounds']:
                expected[begin:finish]+=1.
            np.testing.assert_array_equal(profile['stimulus'],expected)
            for declared,engine in zip(case['declared_input_pulses'],case['input_pulses']):
                np.testing.assert_allclose(declared,engine,rtol=0,atol=1e-12)
            for begin,finish in case['input_step_bounds']:
                assert expected[begin]>0 and expected[finish-1]>0 and expected[finish]==0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-dir', type=Path, default=FIT_DIR)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    checks()
    if args.check_only:
        print('Closed-form memory, paired-prefix, ratio and step-boundary toy checks passed; no main inputs or pulse run read.')
        return
    manifest_path = args.fit_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise RuntimeError('Main phase/rise run is incomplete; completion manifest required')
    parent = json.loads(manifest_path.read_text())
    if parent['rows']['fits'] != 16 or len(parent['output_fit_sha256']) != 16:
        raise AssertionError('Expected completed all-pair/all-fold local-only phase/rise run')
    if parent['script_sha256'] != sha(phase.__file__):
        raise AssertionError('Phase/rise source differs from the completed run')
    expected_names = {f'{"_".join(names)}_fold{fold}_{ARCHITECTURE}_fit.npz'
                      for names in PAIRS for fold in range(4)}
    if set(parent['output_fit_sha256']) != expected_names:
        raise AssertionError('Completion manifest does not contain exactly the 16 declared fits')
    if parent['model_names']!=list(phase.MODEL_NAMES) or parent['rise_tau_s']!=ALL_RISE_TAU_S.tolist():
        raise AssertionError('Completed main mechanism definitions changed')
    selected_names = [f'{"_".join(names)}_fold0_{ARCHITECTURE}_fit.npz' for names in PAIRS]
    training_table = args.fit_dir / 'training_candidates.csv'
    paths = [Path(__file__),Path(phase.__file__),Path(rise.__file__),Path(controls.__file__),Path(latency.__file__),Path(combined.__file__), Path(closure.__file__), Path(recruitment.__file__), Path(lif.__file__),
             Path(recruitment.fit.__file__), manifest_path, training_table]
    paths.extend(Path(path) for path in parent['input_sha256'])
    paths.extend(args.fit_dir / name for name in sorted(expected_names))
    # These earlier demonstration artifacts are read only and kept immutable.
    paths.extend((lif.ROOT / 'analysis/mechanistic_adaptation_pulses.py',
                  lif.ROOT / 'results/mechanistic_adaptation_pulses/manifest.json',
                  lif.ROOT / 'analysis/mechanistic_recruitment_pulses.py',
                  lif.ROOT / 'results/mechanistic_recruitment_pulses/manifest.json',
                  lif.ROOT / 'analysis/mechanistic_closure_pulses.py',
                  lif.ROOT / 'results/mechanistic_closure_pulses/manifest.json',
                  Path(prior_pulses.__file__),prior_pulses.OUT/'manifest.json'))
    control_manifest_path=controls.OUT/'manifest.json'
    control_manifest=json.loads(control_manifest_path.read_text())
    assert control_manifest['script_sha256']==sha(controls.__file__)
    assert control_manifest['rows']['simulations']==144 and len(control_manifest['files'])==144
    assert json.loads((controls.OUT/'raw_validation.json').read_text())['status']=='PASS'
    paths.extend((control_manifest_path,controls.OUT/'raw_validation.json',controls.OUT/'audit_manifest.json'))
    paths.extend(Path(path) for path in control_manifest['input_sha256'])
    paths.extend(controls.OUT/entry['file'] for entry in control_manifest['files'])
    paths.extend(controls.OUT/name for name in control_manifest['output_csv_sha256'])
    paths = list(dict.fromkeys(paths))
    hashes = {str(path): sha(path) for path in paths}
    for path, digest in parent['input_sha256'].items():
        if hashes[path] != digest:
            raise AssertionError(f'Frozen main input changed: {Path(path).name}')
    for name, digest in parent['output_fit_sha256'].items():
        if hashes[str(args.fit_dir / name)] != digest:
            raise AssertionError(f'Frozen main fit changed: {name}')
    for path,digest in control_manifest['input_sha256'].items():
        assert hashes[path]==digest,path
    for entry in control_manifest['files']:
        assert hashes[str(controls.OUT/entry['file'])]==entry['sha256'],entry['file']
    for name,digest in control_manifest['output_csv_sha256'].items():
        assert hashes[str(controls.OUT/name)]==digest,name
    flags = read_flags(training_table)
    # Complete reconstruction checks precede any output creation or simulation.
    for name in selected_names:
        fitted = fit_fields(args.fit_dir / name, parent['output_fit_sha256'][name])
        parameters = fitted['all_mechanism_parameters']
        if parameters.shape != (5, 6):
            raise AssertionError('Expected five phase/rise forms and six fitted currents')
        validate_baselines(fitted)
        check_cached_controls(fitted,name)
        for graph in range(2):
            reconstruct(fitted, graph)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Choose an empty demonstration output directory')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    jobs = [(i, args.fit_dir, args.output_dir, parent['output_fit_sha256'][name], flags)
            for i, name in enumerate(selected_names)]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(process_pair, jobs))
    else:
        results = [process_pair(job) for job in jobs]
    write(args.output_dir / 'area_incremental_response.csv', [r for result in results for r in result['area']])
    write(args.output_dir / 'unit_incremental_response.csv', [r for result in results for r in result['units']])
    write(args.output_dir / 'area_psth.csv', [r for result in results for r in result['psth']])
    write(args.output_dir / 'prefix_checks.csv', [r for result in results for r in result['prefix_checks']])
    write(args.output_dir / 'input_integrals.csv', [r for result in results for r in result['integrals']])
    protocol_rows=[];case_metadata={}
    for name in selected_names:
        fitted=fit_fields(args.fit_dir/name,parent['output_fit_sha256'][name])
        p=lif.Parameters(**json.loads(fitted['parameters_json'].item()));p=replace(p,end_s=PSTH_END_S)
        case_metadata[str(fitted['pair'])]={}
        for index in INDICES:
            model=phase.MODEL_NAMES[index];tau=float(fitted['rise_tau_s'][index]);arrival=float(fitted['arrival_s'][index])
            case_metadata[str(fitted['pair'])][model]=pulse_cases(arrival,p)
            for case in pulse_cases(arrival,p):
                for j,(stimulus,declared,actual,bounds) in enumerate(zip(case['stimulus_pulses'],case['declared_input_pulses'],case['input_pulses'],case['input_step_bounds'])):
                    protocol_rows.append(dict(pair=str(fitted['pair']),mechanism=model,rise_tau_s=tau,arrival_s=arrival,case=case['case'],pulse_index=j,
                        stimulus_onset_s=stimulus[0],declared_input_onset_s=declared[0],declared_width_s=declared[1],engine_input_onset_s=actual[0],engine_width_s=actual[1],
                        first_active_step=bounds[0],first_inactive_step=bounds[1],total_on_s=case['total_on_s'],gap_s=case['gap_s']))
    write(args.output_dir / 'pulse_protocol.csv', protocol_rows)
    # Cached controls preserve every original scientific field and flag exactly.
    # Current five-pool selection/eligibility is attached under a distinct prefix.
    for suffix in ('area_incremental_response','unit_incremental_response','area_psth','input_integrals'):
        old=list(csv.DictReader((controls.OUT/f'{suffix}.csv').open()))
        new=list(csv.DictReader((args.output_dir/f'{suffix}.csv').open()))
        joined=[]
        for values,source,context in ((old,'frozen_rise_pulses','historical_three_arm_rise'),
                                      (new,'new_phase_rise_pulses','current_five_arm_phase_rise')):
            for row in values:
                current=flags[row['pair'],row['mechanism']]
                separate={f'current_five_pool_{key.removeprefix("fit_")}':value for key,value in current.items() if value in ('True','False')}
                joined.append(dict(row,source_result=source,source_selection_context=context,**separate))
        write(args.output_dir/f'five_model_{suffix}.csv',joined)
    for path in paths:
        if sha(path) != hashes[str(path)]:
            raise AssertionError(f'Frozen input changed: {path.name}')
    files = [r for result in results for r in result['files']]
    if len(files) != 96:
        raise AssertionError('Expected 4 pairs × 2 new forms × 2 graphs × 6 schedules')
    csv_hashes = {path.name: sha(path) for path in sorted(args.output_dir.glob('*.csv'))}
    manifest = dict(script_sha256=sha(__file__), input_sha256=hashes,
                    parent_manifest_sha256=hashes[str(manifest_path)], pairs=PAIRS,
                    observed_counts=OBSERVED_COUNTS, architecture=ARCHITECTURE, fold=0,
                    model_names=phase.MODEL_NAMES,rise_tau_s=ALL_RISE_TAU_S.tolist(),new_model_indices=INDICES,
                    control_result_dir=str(controls.OUT),control_npz_files=control_manifest['files'],
                    selection_context='Cached control fields keep historical three-pool selection flags unchanged. All joined CSV rows separately attach current_five_pool_* Boolean TRAIN flags from the completed phase/rise table. New NPZs contain only current-five-pool fitting flags. No overwritten historical selected flag.',
                    cases_by_pair=case_metadata,
                    trials=TRIALS, graphs_per_pair=2, files=files, output_csv_sha256=csv_hashes,
                    elapsed_s=time.monotonic() - started,
                    scope='Only96 new arrival/rise simulations. All144 frozen three-arm controls are referenced by exact hashes and retained by value in five-model CSVs without resimulation. Fixed local_only architecture and all candidates/failures retained; no empirical multipulse response is available.',
                    parameters='Reuse each form\'s six rise-fit currents, including common conditional-parent frozen area baselines, and parent frozen noise, exact outer graphs, types and active weights. dt=.2 ms, start=−1.25 s, end=.9 s. Only end time changes. No new fitting, selection, normalization, graph repair or mean compensation.',
                    pulse_clock='Declared stimulus+arrival pulses are recorded separately from engine pulses. Engine ON/OFF are canonical integer clock endpoints; duration=OFF−ON avoids a 40ms+200ms float OFF-step error in the unchanged helper. Entire half-open envelope is asserted for all36arrival×schedule toy cases and every actual pair schedule, with stepbounds saved. No output event repair.',
                    pairing='New seed = physical parameter seed + 17000000 + 100*pair_index + graph_index, paired across every schedule and form. Random draw consumption is independent of spikes. No graph or trial selection.',
                    memory='E/I resources start 1 and recruitment filter starts 0 only at whole-trial start −1.25 s. Positive-tau r starts zero only at the whole-trial start and continues through OFF tails; tau0 exactly reuses the parent rectangular command. Resources are driven by r and I recruitment by r*qI. No resource/recruitment/w reset at offsets, gaps or second onsets; no post-OFF S gating. Command/r/E/I START integrals and per-unit visual current integral in pA*s (numerically pC) are retained without compensation. w starts 0 only at the whole-trial start, decays through refractory periods and gaps, and jumps at every simulated cell spike.',
                    response='First evoked = first-only minus blank trial/unit counts in each model actual arrival..arrival+.1 window. Second increment = paired minus first-only counterfactual counts in the second input window. Shared pre-second spikes and states are checked exactly. Area ratio = area-average increment / area-average first evoked, defined only for positive denominator. Raw signed increments and increment-minus-first are always retained; trial ratios are not averaged.',
                    psth='Ten-ms half-open integer-step bins from −.25 to .9 s. All spikes including burn-in, physical traces, qE, qI, h, trial-0 w and all-trial final w are saved. Each artifact retains the first-only and blank counts defining its counterfactual effects.',
                    fitting_flags='Both new fold-0 local_only phase/rise models retain every Boolean baseline/post/rate closure, Fano validity, Fano guard, eligibility, selected and fallback flag from the frozen training table. Their common conditional-parent baseline currents and parent identity/noise provenance are saved in each NPZ; this round performs no baseline search and does not claim new stage-A bracket/nonmonotonic flags. No rows are dropped for fitting failure or nonpositive first evoked response.',
                    checks=dict(main_completion_manifest_required=True, exact_parent_graphs=True,
                                conditional_parent_frozen_baseline_currents=True,
                                physical_resource_memory=True, recruitment_memory=True, upstream_rise_memory=True, input_integrals_logged=True, paired_pre_second_spikes_exact=True,
                                adaptation_reconstructed_from_generated_spikes=True,
                                ratio_undefined_nonpositive_denominator=True, halfopen_step_windows=True,
                                frozen_inputs_unchanged=True), rows=dict(simulations=len(files),
                                    area_responses=sum(len(r['area']) for r in results),
                                    prefix_checks=sum(len(r['prefix_checks']) for r in results)))
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='complete', simulations=len(files), elapsed_s=manifest['elapsed_s'],
                          output=str(args.output_dir))), flush=True)


if __name__ == '__main__':
    main()
