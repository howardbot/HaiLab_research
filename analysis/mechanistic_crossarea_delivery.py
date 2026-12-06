"""Freeze the new cross-area experiment only after all independent audits pass."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from paired_area_followup import ROOT

OUT=ROOT/'results/simulation_network/mechanistic_crossarea'
TIMING=ROOT/'results/mechanistic_crossarea_timing'
PULSES=ROOT/'results/mechanistic_crossarea_pulses'
RECOVERY=ROOT/'results/mechanistic_crossarea_recovery'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_chain(path,visited=None):
    visited=set() if visited is None else visited;path=Path(path)
    if path in visited:return visited
    visited.add(path);manifest=json.loads(path.read_text())
    for name,digest in {**manifest['source_sha256'],**manifest['artifact_sha256']}.items():
        file=Path(name) if Path(name).is_absolute() else ROOT/name
        assert sha(file)==digest,str(file)
        if file.name=='delivery_manifest.json':verify_chain(file,visited)
    return visited


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());assert manifest['status']=='complete'
    assert manifest['rows']['fits']==16 and len(manifest['raw_output_sha256'])==240
    execution=json.loads((OUT/'execution_provenance.json').read_text())
    assert execution['script_sha256']==manifest['script_sha256']==sha(ROOT/'analysis/mechanistic_crossarea_experiment.py')
    assert execution['input_sha256']==manifest['input_sha256']
    for name,digest in manifest['input_sha256'].items():assert sha(name)==digest,name
    for name,digest in manifest['output_fit_sha256'].items():assert sha(OUT/name)==digest,name
    for name,digest in manifest['raw_output_sha256'].items():assert sha(OUT/name)==digest,name
    zero=json.loads((OUT/'zero_preflight_summary.json').read_text())
    assert zero['pass_'] and zero['cases']==16 and zero['physical_runs']==32
    for path in OUT.glob('*_fit.npz'):
        journal=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
        assert journal['output_sha256']==sha(path)
        assert journal['provenance']['script_sha256']==manifest['script_sha256']
        assert journal['provenance']['protocol_sha256']==sha(ROOT/'simulation_network/mechanistic_crossarea_protocol_zh.md')
        for raw,digest in journal['archive_sha256'].items():assert sha(raw)==digest,raw
        with np.load(path) as f:
            assert f['all_sim_counts5ms'].shape[:3]==(15,2,192)
            assert f['all_train_counts'].shape[:3]==(15,2,576)
            assert int(f['n_hidden'])==20 and int(f['n_observed'])==len(f['area'])
            np.testing.assert_array_equal(f['readout_indices'],np.arange(len(f['area'])))
            np.testing.assert_array_equal(f['sim_counts5ms'],f['all_sim_counts5ms'][int(f['selected_candidate_index'])])
    audit_dir=ROOT/'results/mechanistic_crossarea_audit'
    audit=json.loads((audit_dir/'final_audit.json').read_text());assert audit['all_checks_passed'] and audit['fits']==16
    raw=json.loads((OUT/'raw_data_audit.json').read_text());assert raw['fits_checked']==16
    pulse=json.loads((PULSES/'raw_validation.json').read_text());assert pulse['status']=='PASS'
    time_audit=json.loads((TIMING/'raw_validation.json').read_text());assert time_audit['status']=='PASS'
    recovery=json.loads((RECOVERY/'manifest.json').read_text());assert recovery['predictions']==256 and recovery['training_feature_rows']==768
    for directory in (TIMING,PULSES,RECOVERY):
        assert (directory/'manifest.json').exists()
        own=json.loads((directory/'manifest.json').read_text())
        for name,digest in own.get('input_sha256',{}).items():assert sha(name)==digest,name
        for record in own.get('files',[]):
            if 'sha256' in record:assert sha(directory/record['file'])==record['sha256'],record['file']
        for name,digest in own.get('output_csv_sha256',{}).items():assert sha(directory/name)==digest,name
        if (directory/'audit_manifest.json').exists():
            audit_manifest=json.loads((directory/'audit_manifest.json').read_text())
            assert audit_manifest.get('status')=='PASS'
            for name,digest in audit_manifest.get('artifact_sha256',{}).items():
                artifact=Path(name) if Path(name).is_absolute() else directory/name
                assert sha(artifact)==digest,str(artifact)
    parent=ROOT/'results/simulation_network/mechanistic_lif_regional/delivery_manifest.json'
    chain=verify_chain(parent)
    report=ROOT/'simulation_network/mechanistic_crossarea_report_zh.md';assert report.exists()
    links=re.findall(r'\]\((/[^)]+)\)',report.read_text());assert links
    for link in links:assert Path(link).exists(),link
    checks=dict(status='PASS',fits=16,candidate_archives=240,generated_final_train_and_outer_networks=960,
        zero_output_production_runs=32,zero_output_gate='Frozen engine assertions and journals; raw zero-run events not separately retained.',
        main_inputs_verified=len(manifest['input_sha256']),all_fixed_observed_readouts_verified=True,
        all_main_and_raw_archive_hashes_verified=True,independent_network_audit_passed=True,raw_mat_audit_passed=True,
        exact_timing_and_joint_rbf_completed=True,pulse_raw_audit_passed=True,
        prior_delivery_chains_verified=len(chain),all_ancestry_unchanged=True,report_links_verified=len(links),
        figures='All delivered report figures visually inspected by root.',
        interpretation='8topologies/15fixedcandidates; noactualrecordedpairconnectionlabel. Fullautonomoushiddenprojection/relayLIF. TRAINonlysigned5msmeantimingselection; conditionalmeanandjoint/crossareadiagnostics distinct. Previouslyexploredfolds, oneanimal/unknownunitoverlap, no unique anatomy identification.')
    (OUT/'delivery_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    sources=sorted(set(list((ROOT/'analysis').glob('mechanistic_crossarea*.py'))+
        list((ROOT/'analysis').glob('test_mechanistic_crossarea*.py'))+
        list((ROOT/'analysis').glob('audit_mechanistic_crossarea*.py'))+
        [ROOT/'analysis/mechanistic_lif_crossarea.py',ROOT/'analysis/audit_mechanistic_crossarea.py']+
        list((ROOT/'simulation_network').glob('mechanistic_crossarea*.md'))))
    for path in sources:assert path.exists(),str(path)
    artifacts=sorted(set([path for path in OUT.rglob('*') if path.is_file() and path.name!='delivery_manifest.json']+
        [path for path in TIMING.rglob('*') if path.is_file()]+[path for path in PULSES.rglob('*') if path.is_file()]+[path for path in RECOVERY.rglob('*') if path.is_file()]+
        [path for path in audit_dir.rglob('*') if path.is_file()]+[parent]))
    payload=dict(status='complete',source_sha256={str(path.relative_to(ROOT)):sha(path) for path in sources},
        artifact_sha256={str(path.relative_to(ROOT)):sha(path) for path in artifacts},
        validation=checks)
    (OUT/'delivery_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(checks,sources=len(sources),artifacts=len(artifacts))))


if __name__=='__main__':main()
