"""Switch on the doublet aftercurrent at the previous model's exact DC levels.

Use the first outer fold of each recording pair and both saved graph draws.
An amplitude-zero replay verifies that the archived inputs reproduce the older
spikes for each comparison. No rate calibration or selection is performed.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

import mechanistic_sequenceburst_experiment as study
from mechanistic_coupledplateau_metrics import generated as joint_profile
from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_interneuron_experiment import typed_rates


OUTPUT = study.OUT / 'fixed_dc'
BRANCHES = ('off', 'on')
EVENT_FIELDS = ('spike_step', 'spike_trial', 'spike_unit', 'sequenceburst_step',
                'sequenceburst_trial', 'sequenceburst_unit')


def evaluate_case(tag):
    previous_fit, settings = study.read_latest(tag, 0)
    source, digest = settings['sources']['outer'][1]
    arrays = dict(source_archive_sha256=digest, source_archive_path=source)
    checkpoints = []
    with np.load(source, allow_pickle=False) as archived:
        p = study.engine.lif.Parameters(**json.loads(str(archived['parameters_json'])))
        mechanism = study.engine.combined.Mechanism(**json.loads(str(archived['mechanism_json'])))
        pulses = json.loads(str(archived['pulses_by_area_json']))
        conditions, groups, weights = (archived[k] for k in ('sim_conditions', 'sim_groups', 'sim_weights'))
        trial_weights = balanced_weights(conditions, groups, weights)
        arrays['dc_offsets_pa'] = archived['dc_offsets_pa']
        area = archived['area']
        for graph in range(2):
            prefix = f'outer_graph{graph}_'
            net_prefix = prefix + 'network_'
            network = {key.removeprefix(net_prefix): archived[key] for key in archived.files
                       if key.startswith(net_prefix)}
            network['n_observed'] = len(network['observed_area'])
            results = {}
            for branch, strength in zip(BRANCHES, (0., study.engine.CURRENT_JUMP_PA), strict=True):
                spikes = study.engine.simulate(network, p, pulses, len(conditions),
                    int(archived[prefix + 'simulation_seed']), mechanism, archived['rise_tau_s'],
                    condition_gain_by_trial_area=archived[prefix + 'condition_gains'],
                    state_fraction=float(archived[prefix + 'state_fraction']),
                    state_cross_fraction=float(archived[prefix + 'state_cross_fraction']),
                    state_tau_s=float(archived[prefix + 'state_tau_s']),
                    feedback_jump_pa=float(archived[prefix + 'feedback_jump_pa']), sequence_jump_pa=strength)
                if branch == 'off':
                    for field in ('spike_step', 'spike_trial', 'spike_unit', 'spike_pre_reset_mv'):
                        np.testing.assert_array_equal(spikes[field], archived[prefix + field])
                profile = study.sequence.generated(spikes, network, conditions, groups, weights, p)
                density = profile['pre_sequence_density']
                bands = profile['pre_sequence_band_density']
                rates = typed_rates(spikes, network, p, trial_weights)
                joint = joint_profile(spikes, network, conditions, groups, weights, p)['pre_joint_coverage']
                results[branch] = dict(rates_hz=rates.tolist(), joint_coverage=joint.tolist(),
                    sequence_density=[float(density[area == a].mean()) for a in (0, 1)],
                    interval_density=[bands[area == a].mean(0).tolist() for a in (0, 1)])
                arrays.update({f'{prefix}{branch}_{field}': spikes[field] for field in EVENT_FIELDS})
            shift = np.asarray(results['on']['rates_hz']) - np.asarray(results['off']['rates_hz'])
            checkpoints.append(dict(graph=graph, **results, mean_rate_difference_hz=shift.tolist(),
                                    within_one_hz=bool(np.all(np.abs(shift) <= 1. + 1e-10))))
    if study.fit.sha(source) != digest:
        raise RuntimeError('Exact phasic input archive changed')
    target = OUTPUT / f'{tag}_fold0_fixed_dc.npz'
    study.previous.atomic_savez(target, arrays)
    return dict(pair=tag, graphs=checkpoints, old_fit_sha256=study.fit.sha(previous_fit),
                old_archive_sha256=digest, spike_archive=target.name, spike_archive_sha256=study.fit.sha(target))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path(study.engine.__file__), Path(study.sequence.__file__),
               study.previous.OUT / 'delivery_manifest.json']
    fingerprints = {str(path): study.fit.sha(path) for path in sources}
    pairs = ['_'.join(names) for names in study.fit.coarse.PAIRS]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(evaluate_case, pairs))
    assert fingerprints == {str(path): study.fit.sha(path) for path in sources}
    graphs = [graph for result in results for graph in result['graphs']]
    summary = dict(status='complete', graphs=len(graphs), physical_runs=2 * len(graphs),
                   exact_zero_current_replays=len(graphs), graphs_matched=sum(g['within_one_hz'] for g in graphs),
                   mean_sequence_density={b: np.mean([g[b]['sequence_density'] for g in graphs], axis=0).tolist()
                                          for b in BRANCHES}, input_sha256=fingerprints, cases=results)
    study.previous.write_json(OUTPUT / 'summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('input_sha256', 'cases')}), flush=True)


if __name__ == '__main__':
    main()
