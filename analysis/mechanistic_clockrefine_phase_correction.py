"""Recompute the previous late-window results on their actually simulated horizon."""

import json
from pathlib import Path

import numpy as np

import mechanistic_marginalburst_phase_check as phase


PARENT = phase.OUT
OUT = PARENT.with_name('mechanistic_clockrefine')
WINDOWS_S = ((-.25, 0.), (0., .25), (.25, .5))


def main():
    """Use the original archived events and verify the two unaffected windows."""
    phase.WINDOWS_S = WINDOWS_S
    prior_path = PARENT / 'phase_check.json'
    prior = json.loads(prior_path.read_text())
    manifest_path = PARENT / 'manifest.json'
    assert prior['manifest_sha256'] == phase.sha(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'complete' and len(manifest['output_fit_sha256']) == 16
    cases = []
    prior_cases = {(case['pair'], case['fold']): case for case in prior['cases']}
    for name, digest in sorted(manifest['output_fit_sha256'].items()):
        path = PARENT / name
        assert phase.sha(path) == digest
        with np.load(path, allow_pickle=False) as fit:
            pair, fold = str(fit['pair']), int(fit['fold'])
            parameters = json.loads(str(fit['parameters_json']))
            assert parameters['start_s'] <= WINDOWS_S[0][0] and parameters['end_s'] == WINDOWS_S[-1][1]
            area, readout = fit['area'], fit['readout_indices']
            reference = phase.recording_windows(fit, area)
            weights = phase.balanced_weights(*(fit['sim_' + key] for key in ('conditions', 'groups', 'weights')))
            profiles = {}
            for raw, expected in set(zip(map(str, fit['archive_paths']), map(str, fit['archive_sha256']), strict=True)):
                assert phase.sha(raw) == expected
                with np.load(raw, allow_pickle=False) as archive:
                    profiles[raw] = np.stack([phase.model_windows(archive, graph, readout, area, weights, parameters)
                                              for graph in range(2)])
            simulated = np.stack([profiles[str(raw)] for raw in fit['archive_paths']])
            old = prior_cases[pair, fold]
            np.testing.assert_allclose(reference[:2], np.asarray(old['recording'])[:2], atol=1e-10, rtol=0)
            np.testing.assert_allclose(simulated[:, :, :2], np.asarray(old['simulated'])[:, :, :2], atol=1e-10, rtol=0)
            cases.append(dict(pair=pair, fold=fold, recording=reference, simulated=simulated))
    recording = np.stack([case['recording'] for case in cases])
    simulated = np.stack([case['simulated'] for case in cases])
    mae = abs(simulated - recording[:, None, None]).mean(axis=(0, 2, 4))
    phase.write_json(OUT / 'prior_phase_corrected.json', dict(status='complete', windows_s=WINDOWS_S,
        feature_names=phase.FEATURES, model_names=phase.VARIANTS, recording_mean=recording.mean(0),
        simulated_mean=simulated.mean((0, 2)), absolute_error=mae, cases=cases,
        parent_manifest_sha256=phase.sha(manifest_path), supersedes_phase_sha256=phase.sha(prior_path),
        source_sha256=phase.sha(Path(__file__))))
    print(np.round(mae[:, :, 0], 4))


if __name__ == '__main__':
    main()
