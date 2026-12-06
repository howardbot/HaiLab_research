"""Score the short-gap mechanism after visual onset, outside its PRE objective."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from mechanistic_factorial_timing_report import balanced_weights
from mechanistic_lif_fit import sha
from mechanistic_marginalburst_experiment import OUT, VARIANTS
from mechanistic_marginalburst_metrics import count_intervals
from mechanistic_phasicinterneuron_experiment import write_json
from paired_area_followup import load


WINDOWS_S = ((-.25, 0.), (0., .25), (.25, .75))
FEATURES = ('fast_2_4', 'slow_5_10', 'fast_then_slow', 'shuffle_expected')


@lru_cache(maxsize=8)
def session(name, digest):
    recording = load(name)
    if recording['sha256'] != digest:
        raise ValueError('Recording changed')
    return recording


def windows(steps, trials, units, area, weights, dt, origin):
    result = []
    for low, high in WINDOWS_S:
        start, stop = np.rint((np.array([low, high]) - origin) / dt).astype(int)
        np.testing.assert_allclose(origin + np.array([start, stop]) * dt, [low, high], atol=1e-12, rtol=0)
        keep = (steps >= start) & (steps < stop) & (units >= 0)
        density = count_intervals(steps[keep], trials[keep], units[keep], weights, len(area), dt) / (high - low)
        result.append([density[area == region].mean(axis=0) for region in range(2)])
    return np.asarray(result)


def recording_windows(fit, area):
    names = str(fit['pair']).split('/')
    hashes = json.loads(str(fit['mat_sources_json']))
    weights = balanced_weights(*(fit['real_' + key] for key in ('conditions', 'groups', 'weights')))
    steps, trials, units = [], [], []
    for region, name in enumerate(names):
        raw = session(name, hashes[name])
        for trial, row in enumerate(fit['test_rows']):
            for unit, times in zip(np.flatnonzero(area == region), raw['spikes'][row], strict=True):
                clock = (times - raw['ev'][118][row]) * 30_000
                integer = np.rint(clock).astype(np.int64)
                np.testing.assert_allclose(clock, integer, atol=1e-4, rtol=0)
                steps.extend(integer)
                trials.extend([trial] * len(integer))
                units.extend([unit] * len(integer))
    return windows(np.asarray(steps, dtype=np.int64), np.asarray(trials, dtype=np.int64),
                   np.asarray(units, dtype=np.int64), area, weights, 1/30_000, 0.)


def model_windows(raw, graph, readout, area, weights, parameters):
    stem = f'outer_graph{graph}_'
    np.testing.assert_array_equal(raw[stem + 'network_readout_indices'], readout)
    lookup = np.full(len(raw[stem + 'network_area']), -1, dtype=int)
    lookup[readout] = np.arange(len(area))
    step, trial, unit = [raw[stem + f'spike_{key}'] for key in ('step', 'trial', 'unit')]
    return windows(step, trial, lookup[unit], area, weights, parameters['dt_s'], parameters['start_s'])


def main():
    manifest_path = OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'complete' and len(manifest['output_fit_sha256']) == 16
    cases = []
    for name, digest in sorted(manifest['output_fit_sha256'].items()):
        path = OUT / name
        assert sha(path) == digest
        with np.load(path, allow_pickle=False) as fit:
            area, readout = fit['area'], fit['readout_indices']
            reference = recording_windows(fit, area)
            parameters = json.loads(str(fit['parameters_json']))
            weights = balanced_weights(*(fit['sim_' + key] for key in ('conditions', 'groups', 'weights')))
            profiles = {}
            for raw, expected in set(zip(map(str, fit['archive_paths']), map(str, fit['archive_sha256']), strict=True)):
                assert sha(raw) == expected
                with np.load(raw, allow_pickle=False) as archive:
                    profiles[raw] = np.stack([model_windows(archive, graph, readout, area, weights, parameters)
                                              for graph in range(2)])
            simulated = np.stack([profiles[str(raw)] for raw in fit['archive_paths']])
            np.testing.assert_allclose(simulated[:, :, 0, :, :2], fit['all_outer_pre_sequence_area_band_density'], atol=1e-10, rtol=0)
            np.testing.assert_allclose(reference[0, :, :2], fit['real_outer_pre_sequence_area_band_density'], atol=1e-10, rtol=0)
            cases.append(dict(pair=str(fit['pair']), fold=int(fit['fold']), recording=reference, simulated=simulated))
    recording = np.stack([case['recording'] for case in cases])
    simulated = np.stack([case['simulated'] for case in cases])
    mae = abs(simulated - recording[:, None, None]).mean(axis=(0, 2, 4))
    payload = dict(status='complete', windows_s=WINDOWS_S, feature_names=FEATURES, model_names=VARIANTS,
                   recording_mean=recording.mean(0), simulated_mean=simulated.mean((0, 2)),
                   absolute_error=mae, cases=cases, manifest_sha256=sha(manifest_path), source_sha256=sha(Path(__file__)))
    write_json(OUT / 'phase_check.json', payload)
    print(np.round(mae[:, :, 0], 4))


if __name__ == '__main__':
    main()
