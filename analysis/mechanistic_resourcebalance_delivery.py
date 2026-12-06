"""Verify the resource experiment and record the delivered artifacts."""
import json
from pathlib import Path
import re

import numpy as np

from mechanistic_weakstate_delivery import ROOT, prior_chain, sha, verify_hashes


RUN = ROOT / 'results/simulation_network/mechanistic_resourcebalance'
PARENT = ROOT / 'results/simulation_network/mechanistic_weakstate'
AUDIT = ROOT / 'results/mechanistic_resourcebalance_audit'
TIMING = ROOT / 'results/mechanistic_resourcebalance_timing'
REPORT = ROOT / 'simulation_network/mechanistic_resourcebalance_report_zh.md'


def read_json(path):
    return json.loads(path.read_text())


def main():
    manifest = read_json(RUN / 'manifest.json')
    assert manifest['status'] == 'complete'
    assert manifest['script_sha256'] == sha(ROOT / 'analysis/mechanistic_resourcebalance_experiment.py')
    assert len(manifest['output_fit_sha256']) == 16
    assert len(manifest['inner_output_sha256']) == 64
    assert len(manifest['raw_output_sha256']) == 32
    assert len(manifest['balance_plan_sha256']) == 16
    verify_hashes(manifest['input_sha256'])
    for field in ('output_fit_sha256', 'inner_output_sha256', 'raw_output_sha256', 'balance_plan_sha256'):
        verify_hashes(manifest[field], RUN)
    for filename in manifest['output_fit_sha256']:
        with np.load(RUN / filename, allow_pickle=False) as new, np.load(PARENT / filename, allow_pickle=False) as parent:
            assert new['variant_names'].tolist() == ['weak_control', 'resource_selected']
            np.testing.assert_array_equal(new['readout_indices'], parent['readout_indices'])
            np.testing.assert_array_equal(new['all_sim_counts5ms'][0], parent['all_sim_counts5ms'][1])
            np.testing.assert_array_equal(new['all_train_counts'][0], parent['all_train_counts'][1])

    audit = read_json(AUDIT / 'final_audit.json')
    assert audit['all_checks_passed'] and audit['fits'] == 16
    assert audit['raw_archives'] == 96 and audit['physical_runs'] == 256
    assert audit['control_replays'] == 64
    for field in ('source_sha256', 'input_sha256', 'record_sha256'):
        verify_hashes(audit[field])

    timing = read_json(TIMING / 'manifest.json')
    assert timing['status'] == 'complete'
    verify_hashes(timing['input_sha256'])
    verify_hashes(timing['output_csv_sha256'], TIMING)
    for record in timing['files']:
        assert sha(TIMING / record['file']) == record['sha256']
    timing_audit = read_json(TIMING / 'audit_manifest.json')
    assert timing_audit['status'] == 'PASS'
    verify_hashes(timing_audit['input_sha256'])
    verify_hashes(timing_audit['artifact_sha256'], TIMING)

    validation = read_json(RUN / 'validation_manifest.json')
    assert validation['status'] == 'complete'
    verify_hashes(validation['input_sha256'])
    verify_hashes(validation['output_csv_sha256'], RUN)
    consistency = read_json(RUN / 'score_shape_consistency.json')
    assert consistency['status'] == 'PASS' and consistency['main_timing_rows'] == 64
    assert consistency['score_max_abs_difference'] < 1e-10
    assert consistency['shape_max_abs_difference'] < 1e-10
    visual = read_json(RUN / 'visual_manifest.json')
    assert visual['status'] == 'complete'
    verify_hashes(visual['input_sha256'])
    verify_hashes(visual['artifact_sha256'], RUN)
    links = re.findall(r'\]\((/[^)]+)\)', REPORT.read_text())
    assert links and all(Path(path).is_file() for path in links)

    parent_manifest = PARENT / 'delivery_manifest.json'
    chain = prior_chain(parent_manifest)
    checks = dict(status='PASS', fits=16, physical_runs=256, inner_archives=64,
                  final_archives=32, control_replays=64, report_links=len(links),
                  prior_delivery_chains_verified=len(chain), physical_audit=True,
                  timing_audit=True)
    (RUN / 'delivery_checks.json').write_text(json.dumps(checks, indent=2) + '\n')
    sources = sorted({*(ROOT / 'analysis').glob('*resourcebalance*.py'),
                      *(ROOT / 'simulation_network').glob('mechanistic_resourcebalance*.md')})
    artifacts = [parent_manifest]
    for folder in (RUN, AUDIT, TIMING):
        artifacts.extend(path for path in folder.rglob('*') if path.is_file()
                         and path.name != 'delivery_manifest.json')
    payload = dict(status='complete', validation=checks,
                   source_sha256={str(path.relative_to(ROOT)): sha(path) for path in sources},
                   artifact_sha256={str(path.relative_to(ROOT)): sha(path) for path in sorted(artifacts)})
    (RUN / 'delivery_manifest.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(dict(checks, sources=len(sources), artifacts=len(artifacts))))


if __name__ == '__main__':
    main()
