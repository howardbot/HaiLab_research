"""Score visual-window refractory shortening from native spike events."""

import argparse
import json
from pathlib import Path

import numpy as np

import mechanistic_refractoryphenotype_visual as phenotype
from mechanistic_clockrefine_experiment import digest, save_json


timing, archive = phenotype.timing, phenotype.archive
SOURCE = phenotype.SOURCE.with_name('mechanistic_refractorywindow')
DIAGNOSTICS = phenotype.DIAGNOSTICS.with_name('mechanistic_refractorywindow_diagnostics')
BASE, DISTRIBUTED, RECORDING = phenotype.BASE, phenotype.DISTRIBUTED, phenotype.RECORDING
WINDOW = 'refractory_visual_window_fast_e'
ARMS = (BASE, DISTRIBUTED, WINDOW)
ANCESTOR = 'parent_phenotype_case'
SUPPORT_WINDOWS_S = ((-.25, 0.), (0., .05), (.05, .10), (.10, .25), (.25, .50))


def validate_dynamic_floor(raw, graph, fit, parameters):
    """Independently verify visual gate timing and each next spike's actual floor."""
    prefix = f'outer_graph{graph}_'
    step, trial, unit = (raw[prefix + 'spike_' + field] for field in ('step', 'trial', 'unit'))
    actual = raw[prefix + 'spike_refractory_steps']
    plan = raw[prefix + phenotype.REFRACTORY_FIELD]
    area = raw[prefix + 'network_area']
    readout = fit['readout_indices']
    exc_drive = raw[prefix + 'aftercurrent_state_exc_drive']
    threshold = float(raw[prefix + 'phenotype_window_threshold'])
    assert actual.shape == step.shape and np.issubdtype(actual.dtype, np.integer)
    assert threshold == .5
    assert np.all((step > 0) & (step - 1 < len(exc_drive)))

    dt, origin = parameters['dt_s'], parameters['start_s']
    standard = int(timing.clock.integer_edges(parameters['refractory_s'], dt))
    capable = plan[unit] < standard
    expected = np.full(step.shape, standard, dtype=int)
    causal_amplitude = exc_drive[step[capable] - 1, area[unit[capable]]]
    reduce = causal_amplitude >= threshold
    eligible_index = np.flatnonzero(capable)[reduce]
    expected[eligible_index] = plan[unit[eligible_index]]
    np.testing.assert_array_equal(actual, expected)
    observed_e = np.isin(unit, readout) & ~raw[prefix + 'network_inhibitory'][unit]
    assert not np.any(capable & ~observed_e)

    train = trial.astype(np.int64) * len(area) + unit
    order = np.lexsort((step, train))
    same = np.diff(train[order]) == 0
    gap = np.diff(step[order])
    # The previous emitted spike determines the absolute guard for this pair.
    earlier_hold = actual[order][:-1]
    assert np.all(gap[same] >= earlier_hold[same] + 1)

    bounds = timing.clock.integer_edges(np.asarray(SUPPORT_WINDOWS_S) - origin, dt)
    occupancy = np.zeros((len(bounds), 2, 3), dtype=np.int64)
    for index, (low, high) in enumerate(bounds):
        in_window = (step - 1 >= low) & (step - 1 < high)
        for region in range(2):
            use = in_window & (area[unit] == region) & observed_e
            occupancy[index, region] = (use.sum(), (use & capable).sum(), (use & (actual < standard)).sum())
    active_ticks = []
    for region in range(2):
        starts, = np.nonzero(exc_drive[:, region] >= threshold)
        assert starts.size and np.all(np.diff(starts) == 1)
        active_ticks.append([int(starts[0]), int(starts[-1] + 1)])
    return dict(occupancy=occupancy.tolist(), checked_spikes=len(step), checked_gaps=int(np.count_nonzero(same)),
                active_window_ms=((np.asarray(active_ticks) * dt + origin) * 1_000.).tolist())


def score_case(case, sources, ancestry, parents):
    fit_path = archive.verified(case['parent_fit_path'], case['parent_fit_sha256'], sources)
    anchor = archive.verified(case[ANCESTOR + '_path'], case[ANCESTOR + '_sha256'], sources)
    assert ancestry[fit_path] == case['parent_fit_sha256']
    assert ancestry[anchor] == case[ANCESTOR + '_sha256']
    parent_case = archive.read(anchor, case[ANCESTOR + '_sha256'], sources)
    for field in ('pair', 'fold', 'parent_fit_path', 'parent_fit_sha256'):
        assert parent_case[field] == case[field]
    assert tuple(arm['name'] for arm in case['variants']) == ARMS
    inherited = {arm['name']: arm for arm in parent_case['variants']}
    paths = {}
    for arm in case['variants']:
        name = arm['name']
        path = archive.verified(arm['raw_path'], arm['raw_sha256'], sources)
        assert ancestry[path] == arm['raw_sha256']
        if name != WINDOW:
            archived = inherited[name]
            for field in ('raw_path', 'raw_sha256', 'treatment_parameters_json'):
                assert arm[field] == archived[field]
        paths[name] = path

    graphs = []
    with (np.load(fit_path, allow_pickle=False) as fit,
          np.load(paths[DISTRIBUTED], allow_pickle=False) as reference,
          np.load(paths[WINDOW], allow_pickle=False) as raw):
        assert (str(raw['pair']), int(raw['fold'])) == (case['pair'], case['fold'])
        for field in ('conditions', 'groups', 'weights'):
            np.testing.assert_array_equal(raw['sim_' + field], fit['sim_' + field])
        parameters = json.loads(str(raw['parameters_json']))
        weights = timing.clock.balanced_weights(*(fit['sim_' + field] for field in ('conditions', 'groups', 'weights')))
        for graph in range(2):
            prefix = f'outer_graph{graph}_'
            for field in (phenotype.REFRACTORY_FIELD, phenotype.RESET_FIELD, 'network_inhibitory',
                          'network_area', 'network_readout_indices', 'aftercurrent_state_exc_drive'):
                np.testing.assert_array_equal(raw[prefix + field], reference[prefix + field], err_msg=field)
            identity = (case['pair'], case['fold'], graph)
            archived = parents[identity]
            row = {key: archived[key] for key in ('pair', 'fold', 'graph', 'area_by_observed_unit', RECORDING, BASE, DISTRIBUTED)}
            row[WINDOW] = phenotype.score_candidate(raw, graph, fit, weights, parameters, True, None)
            row[WINDOW]['dynamic_gate'] = validate_dynamic_floor(raw, graph, fit, parameters)
            graphs.append(row)
    return graphs


def occupancy_summary(graphs):
    records = [row[WINDOW]['dynamic_gate'] for row in graphs]
    counts = np.asarray([row['occupancy'] for row in records], dtype=np.int64).sum(axis=0)
    observed, capable, shortened = np.moveaxis(counts, -1, 0)
    assert np.all(shortened <= capable) and np.all(capable <= observed)
    assert not np.any(shortened[[0, -1]])
    edges = np.asarray([row['active_window_ms'] for row in records])

    def fraction(denominator):
        shares = np.divide(shortened, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0.)
        return np.where(denominator > 0, shares, None).tolist()

    return dict(window_s=SUPPORT_WINDOWS_S, counts_order=('observed_e', 'capable_of_shortening', 'shortened'),
                counts=counts.tolist(), fraction_of_all_e=fraction(observed), fraction_of_capable=fraction(capable),
                across_graph_start_time_min_max_ms=np.stack((edges[..., 0].min(0), edges[..., 0].max(0)), axis=-1).tolist(),
                across_graph_stop_time_min_max_ms=np.stack((edges[..., 1].min(0), edges[..., 1].max(0)), axis=-1).tolist(),
                checked_spikes=sum(row['checked_spikes'] for row in records),
                checked_gaps=sum(row['checked_gaps'] for row in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=SOURCE)
    parser.add_argument('--output-dir', type=Path, default=DIAGNOSTICS)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output_dir.resolve()
    sources = {}
    manifest = archive.read(run / 'manifest.json', None, sources)
    assert manifest['status'] == 'complete' and tuple(manifest['variant_names']) == ARMS
    assert (manifest['network_runs'], manifest['reused_network_runs']) == (32, 64)
    ancestry = {Path(p).resolve(): checksum for p, checksum in manifest['input_sha256'].items()}
    lineage_path = phenotype.SOURCE / 'delivery_manifest.json'
    delivered = archive.read(lineage_path, ancestry[lineage_path], sources)
    assert delivered['validation'] == 'PASS'
    parent_path = phenotype.DIAGNOSTICS / 'manifest.json'
    parent_key = str(parent_path.relative_to(timing.clock.ROOT))
    parent_manifest = archive.read(parent_path, delivered['artifact_sha256'][parent_key], sources)
    assert parent_manifest['validation']['status'] == 'PASS'
    parent_score = phenotype.DIAGNOSTICS / 'summary.json'
    prior = archive.read(parent_score, parent_manifest['artifact_sha256']['summary.json'], sources)
    parents = {(g['pair'], g['fold'], g['graph']): g for g in prior['graphs']}
    ancestry.update({(run / p).resolve(): checksum for p, checksum in manifest['raw_output_sha256'].items()})
    graphs, fresh = [], {}
    for name, checksum in sorted(manifest['case_files_sha256'].items()):
        case = archive.read(run / name, checksum, sources)
        active = case['variants'][-1]
        fresh[str(Path(active['raw_path']).resolve().relative_to(run))] = active['raw_sha256']
        graphs.extend(score_case(case, sources, ancestry, parents))
        print(f'Scored {case["pair"]} fold {case["fold"] + 1}', flush=True)
    assert fresh == manifest['raw_output_sha256']
    assert len(graphs) == 32 and {(g['pair'], g['fold'], g['graph']) for g in graphs} == set(parents)
    scores = timing.summarize(graphs, ARMS)
    for unchanged in (RECORDING, BASE, DISTRIBUTED):
        np.testing.assert_equal(scores['arms'][unchanged], prior['all_graphs']['arms'][unchanged])
    groups = {pair: [g for g in graphs if g['pair'] == pair] for pair in sorted({g['pair'] for g in graphs})}
    summary = dict(
        status='complete', arms=(RECORDING, *ARMS), areas=timing.clock.AREAS,
        variant_labels={DISTRIBUTED: 'Distributed fast E', WINDOW: 'Visual-window fast E'},
        phases_s=timing.clock.WINDOWS_S, time_bin_edges_ms=prior['time_bin_edges_ms'],
        gap_bin_edges_ms=prior['gap_bin_edges_ms'], lag_ms=prior['lag_ms'], primary=prior['primary'],
        phase_metrics=prior['phase_metrics'], all_graphs=scores, late_2_4ms_contrasts=phenotype.late_comparisons(graphs, ARMS),
        by_pair={pair: timing.summarize(rows, ARMS) for pair, rows in groups.items()},
        phase_rates=phenotype.rate_summary(graphs, ARMS),
        phase_rates_by_pair={pair: phenotype.rate_summary(rows, ARMS) for pair, rows in groups.items()},
        native_isi=dict(edges_ms=phenotype.GAP_EDGES_MS, all_graphs=phenotype.interval_summary(graphs, ARMS),
                        by_pair={pair: phenotype.interval_summary(rows, ARMS) for pair, rows in groups.items()}),
        gate_support=occupancy_summary(graphs),
        gate_support_by_pair={pair: occupancy_summary(rows) for pair, rows in groups.items()},
        scope='Recorded and simulated spike times are scored on their native clocks. The intervention uses the '
              'visual drive from the START of the integration step that emitted each spike. Its absolute guard '
              'sets the minimum subsequent interval to the logged refractory step count plus one. Diagnostic '
              'occupancy counts are unweighted; density and rate estimates weight trials by condition and group.',
        graphs=graphs,
    )
    output.mkdir(parents=True, exist_ok=True)
    figure, table = output / 'refractorywindow_timing.png', output / 'summary.json'
    phenotype.render(summary, figure)
    save_json(table, summary)
    scripts = [__file__, phenotype.__file__, timing.__file__, timing.previous.__file__, timing.prior.__file__,
               timing.clock.__file__, timing.localization.__file__, archive.__file__, timing.population.__file__]
    save_json(output / 'manifest.json', dict(
        status='complete', validation=dict(status='PASS', fits=16, paired_graphs=32, simulated_profiles=96,
                                           new_profiles=32, inherited_profiles=64),
        input_sha256=sources, source_sha256={str(Path(p).resolve()): digest(p) for p in scripts},
        artifact_sha256={p.name: digest(p) for p in (figure, table)},
    ))


if __name__ == '__main__':
    main()
