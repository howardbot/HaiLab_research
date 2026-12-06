"""Check the recorded simulation, independent audits, and report files."""

import json
from pathlib import Path
import re

from mechanistic_weakstate_delivery import ROOT, prior_chain, sha, verify_hashes


RUN = ROOT / 'results/simulation_network/mechanistic_firstlatency'
AUDIT = ROOT / 'results/mechanistic_firstlatency_audit'
DIAGNOSTICS = ROOT / 'results/mechanistic_firstlatency_diagnostics'
PRE_RUN = ROOT / 'results/mechanistic_firstlatency_diagnosis.json'
REPORT = ROOT / 'simulation_network/mechanistic_firstlatency_report_zh.md'
PARENT = ROOT / 'results/simulation_network/mechanistic_resourcebalance/delivery_manifest.json'


def load(path):
    return json.loads(path.read_text())


def main():
    run = load(RUN / 'manifest.json')
    assert run['status'] == 'complete' and run['actual_network_runs'] == 352
    assert run['script_sha256'] == sha(ROOT / 'analysis/mechanistic_firstlatency_experiment.py')
    verify_hashes(run['input_sha256'])
    for field, count in (('output_fit_sha256', 16), ('inner_output_sha256', 144), ('raw_output_sha256', 16)):
        assert len(run[field]) == count
        verify_hashes(run[field], RUN)
    audit = load(AUDIT / 'final_audit.json')
    assert audit['all_checks_passed'] and audit['fits'] == 16
    assert audit['actual_network_runs'] == 352 and audit['cached_control_archives'] == 16
    for field in ('source_sha256', 'input_sha256', 'record_sha256'):
        verify_hashes(audit[field])
    diagnostics = load(DIAGNOSTICS / 'manifest.json')
    assert diagnostics['validation']['status'] == 'PASS'
    assert diagnostics['validation']['raw_outer_graphs_recomputed'] == 64
    assert diagnostics['script_sha256'] == sha(ROOT / 'analysis/mechanistic_firstlatency_postanalysis.py')
    verify_hashes(diagnostics['input_sha256'])
    verify_hashes(diagnostics['artifact_sha256'], DIAGNOSTICS)
    diagnosis = load(PRE_RUN)
    assert diagnosis['script_sha256'] == sha(ROOT / 'analysis/mechanistic_firstlatency_diagnosis.py')
    verify_hashes(diagnosis['input_sha256'])

    links = re.findall(r'\]\((/[^)]+)\)', REPORT.read_text())
    assert links and all(Path(path).is_file() for path in links)
    chain = prior_chain(PARENT)
    checks = dict(status='PASS', fits=16, actual_network_runs=352, inner_archives=144,
                  selected_archives=16, cached_control_archives=16,
                  independent_raw_audit=True, independently_rescored_outer_draws=64,
                  prior_deliveries_verified=len(chain), report_links=len(links))
    (RUN / 'delivery_checks.json').write_text(json.dumps(checks, indent=2) + '\n')
    sources = sorted({*(ROOT / 'analysis').glob('*firstlatency*.py'),
                      *(ROOT / 'simulation_network').glob('mechanistic_firstlatency*.md')})
    files = [PARENT, PRE_RUN]
    for directory in (RUN, AUDIT, DIAGNOSTICS):
        files.extend(path for path in directory.rglob('*')
                     if path.is_file() and path.name != 'delivery_manifest.json')
    delivery = dict(status='complete', validation=checks,
                    source_sha256={str(path.relative_to(ROOT)): sha(path) for path in sources},
                    artifact_sha256={str(path.relative_to(ROOT)): sha(path) for path in sorted(files)})
    (RUN / 'delivery_manifest.json').write_text(json.dumps(delivery, indent=2) + '\n')
    print(json.dumps(checks))


if __name__ == '__main__':
    main()
