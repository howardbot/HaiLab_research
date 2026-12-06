"""Verify the completed burst feedback study and its frozen references."""

import json
from pathlib import Path
import re

from mechanistic_weakstate_delivery import ROOT, prior_chain, sha, verify_hashes


RUN = ROOT / 'results/simulation_network/mechanistic_burstfeedback'
AUDIT = ROOT / 'results/mechanistic_burstfeedback_audit'
DIAGNOSTICS = ROOT / 'results/mechanistic_burstfeedback_diagnostics'
PARENT = ROOT / 'results/simulation_network/mechanistic_firstlatency/delivery_manifest.json'
REPORT = ROOT / 'simulation_network/mechanistic_burstfeedback_report_zh.md'


def load(path):
    return json.loads(path.read_text())


def main():
    run = load(RUN / 'manifest.json')
    assert run['status'] == 'complete' and run['actual_network_runs'] == 192
    assert run['script_sha256'] == sha(ROOT / 'analysis/mechanistic_burstfeedback_experiment.py')
    verify_hashes(run['input_sha256'])
    raw_fields = (('output_fit_sha256', 16), ('inner_output_sha256', 64),
                  ('provisional_train_output_sha256', 16), ('raw_output_sha256', 16))
    for field, count in raw_fields:
        assert len(run[field]) == count
        verify_hashes(run[field], RUN)

    audit = load(AUDIT / 'final_audit.json')
    assert audit['all_checks_passed'] and audit['fits'] == 16
    assert audit['actual_network_runs'] == audit['feedback_reconstructions'] == 192
    assert audit['raw_archives'] == 96 and audit['cached_control_archives'] == 16
    for field in ('source_sha256', 'input_sha256', 'record_sha256'):
        verify_hashes(audit[field])

    diagnostics = load(DIAGNOSTICS / 'manifest.json')
    assert diagnostics['status'] == 'complete' and diagnostics['validation']['status'] == 'PASS'
    assert diagnostics['script_sha256'] == sha(ROOT / 'analysis/mechanistic_burstfeedback_report.py')
    verify_hashes(diagnostics['input_sha256'])
    verify_hashes(diagnostics['artifact_sha256'], DIAGNOSTICS)
    links = re.findall(r'\]\((/[^)]+)\)', REPORT.read_text())
    assert links and all(Path(path).is_file() for path in links)
    chain = prior_chain(PARENT)

    checks = dict(status='PASS', fits=16, actual_network_runs=192, inner_archives=64,
                  provisional_train_archives=16, selected_outer_archives=16,
                  independent_feedback_reconstructions=192,
                  cached_control_archives=16, prior_deliveries_verified=len(chain),
                  report_links=len(links))
    (RUN / 'delivery_checks.json').write_text(json.dumps(checks, indent=2) + '\n')
    sources = sorted({*(ROOT / 'analysis').glob('*burstfeedback*.py'),
                      *(ROOT / 'simulation_network').glob('mechanistic_burstfeedback*.md')})
    artifacts = [PARENT]
    for folder in (RUN, AUDIT, DIAGNOSTICS):
        artifacts.extend(path for path in folder.rglob('*')
                         if path.is_file() and path.name != 'delivery_manifest.json')
    delivery = dict(status='complete', validation=checks,
                    source_sha256={str(path.relative_to(ROOT)): sha(path) for path in sources},
                    artifact_sha256={str(path.relative_to(ROOT)): sha(path) for path in sorted(artifacts)})
    (RUN / 'delivery_manifest.json').write_text(json.dumps(delivery, indent=2) + '\n')
    print(json.dumps(checks))


if __name__ == '__main__':
    main()
