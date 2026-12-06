"""Verify and freeze the separately audited weak-state experiment delivery."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from paired_area_followup import ROOT

OUT=ROOT/'results/simulation_network/mechanistic_weakstate'
AUDIT=ROOT/'results/mechanistic_weakstate_audit'
TIMING=ROOT/'results/mechanistic_weakstate_timing'
PARENT=ROOT/'results/simulation_network/mechanistic_factorial'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_hashes(hashes,base=ROOT):
    for name,digest in hashes.items():
        path=Path(name) if Path(name).is_absolute() else base/name
        assert sha(path)==digest,str(path)


def prior_chain(path,visited=None):
    visited=set() if visited is None else visited;path=Path(path)
    if path in visited:return visited
    visited.add(path);manifest=json.loads(path.read_text())
    assert manifest['status']=='complete'
    for field in ('source_sha256','artifact_sha256'):
        verify_hashes(manifest[field])
        for name in manifest[field]:
            p=Path(name) if Path(name).is_absolute() else ROOT/name
            if p.name=='delivery_manifest.json':prior_chain(p,visited)
    return visited


def main():
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['rows']['fits']==16
    assert manifest['script_sha256']==sha(ROOT/'analysis/mechanistic_weakstate_experiment.py')
    execution=json.loads((OUT/'execution_provenance.json').read_text())
    assert execution['script_sha256']==manifest['script_sha256']
    assert execution['input_sha256']==manifest['input_sha256']
    verify_hashes(manifest['input_sha256'])
    for field in ('output_fit_sha256','raw_output_sha256','inner_output_sha256'):
        verify_hashes(manifest[field],OUT)
    assert len(manifest['output_fit_sha256'])==16
    assert len(manifest['raw_output_sha256'])==32
    assert len(manifest['inner_output_sha256'])==144
    for name in manifest['output_fit_sha256']:
        path=OUT/name;journal=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
        assert journal['output_sha256']==sha(path)
        verify_hashes(journal['archive_sha256'])
        with np.load(path,allow_pickle=False) as new,np.load(PARENT/name,allow_pickle=False) as old:
            assert list(new['variant_names'])==['condition','weak_selected']
            assert new['all_sim_counts5ms'].shape[:3]==(2,2,192)
            assert new['all_train_counts'].shape[:3]==(2,2,576)
            np.testing.assert_array_equal(new['all_sim_counts5ms'][0],old['all_sim_counts5ms'][1])
            np.testing.assert_array_equal(new['all_train_counts'][0],old['all_train_counts'][1])
            np.testing.assert_array_equal(new['readout_indices'],np.arange(len(new['area'])))
    audit=json.loads((AUDIT/'final_audit.json').read_text())
    assert audit['all_checks_passed'] and audit['fits']==16 and audit['physical_runs']==416
    assert audit['raw_archives']==176 and audit['control_replays']==64
    assert audit['script_sha256']==sha(ROOT/'analysis/audit_mechanistic_weakstate_cases.py')
    assert audit['raw_audit_script_sha256']==sha(ROOT/'analysis/audit_mechanistic_weakstate.py')
    verify_hashes(audit['source_sha256'])
    verify_hashes(audit['input_sha256'])
    verify_hashes(audit['record_sha256'])
    timing=json.loads((TIMING/'manifest.json').read_text())
    assert timing['status']=='complete';verify_hashes(timing['input_sha256'])
    assert timing['script_sha256']==sha(ROOT/'analysis/mechanistic_weakstate_timing_report.py')
    verify_hashes(timing['output_csv_sha256'],TIMING)
    for item in timing['files']:assert sha(TIMING/item['file'])==item['sha256']
    timing_audit=json.loads((TIMING/'audit_manifest.json').read_text())
    assert timing_audit['status']=='PASS'
    assert timing_audit['audit_source_sha256']==sha(ROOT/'analysis/audit_mechanistic_weakstate_timing.py')
    verify_hashes(timing_audit['input_sha256'])
    verify_hashes(timing_audit['artifact_sha256'],TIMING)
    validation=json.loads((OUT/'validation_manifest.json').read_text())
    assert validation['status']=='complete'
    assert validation['script_sha256']==sha(ROOT/'analysis/mechanistic_weakstate_validation.py')
    verify_hashes(validation['input_sha256'])
    verify_hashes(validation['output_csv_sha256'],OUT)
    visual=json.loads((OUT/'visual_manifest.json').read_text())
    assert visual['status']=='complete'
    verify_hashes(visual['input_sha256'])
    verify_hashes(visual['artifact_sha256'])
    consistency=json.loads((OUT/'score_table_consistency.json').read_text())
    assert consistency['status']=='PASS' and consistency['main_vs_independent_timing_rows']==64
    assert consistency['max_abs_difference']<1e-10
    chain=prior_chain(PARENT/'delivery_manifest.json')
    report=ROOT/'simulation_network/mechanistic_weakstate_report_zh.md'
    links=re.findall(r'\]\((/[^)]+)\)',report.read_text());assert links
    for name in links:assert Path(name).exists(),name
    checks=dict(status='PASS',fits=16,inner_archives=144,final_archives=32,physical_runs=416,
                condition_control_full_event_state_replays=64,inputs_verified=len(manifest['input_sha256']),
                independent_physics_selection_audit=True,independent_multiscale_timing_audit=True,
                prior_delivery_chains_verified=len(chain),all_frozen_ancestry_unchanged=True,
                report_links_verified=len(links),figures_visually_inspected=True,
                scope='Exploratory conditional mechanism comparison on previously explored recordings; inner guards do not guarantee outer generalization or identify unique brain structure.')
    (OUT/'delivery_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    sources=sorted(set(list((ROOT/'analysis').glob('*weakstate*.py'))+
                       list((ROOT/'analysis').glob('*weak_state*.py'))+
                       list((ROOT/'simulation_network').glob('mechanistic_weakstate*.md'))))
    artifacts=sorted(set([p for p in OUT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json']+
                         [p for p in AUDIT.rglob('*') if p.is_file()]+[p for p in TIMING.rglob('*') if p.is_file()]+
                         [PARENT/'delivery_manifest.json']))
    payload=dict(status='complete',source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
                 artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in artifacts},validation=checks)
    (OUT/'delivery_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(checks,sources=len(sources),artifacts=len(artifacts))))


if __name__=='__main__':main()
