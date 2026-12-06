"""Freeze regional-input delivery after all reports, audits and pulses are ready.

Read-only verification of all scientific ancestors. Writes only this round's
new delivery_checks.json and delivery_manifest.json after every check passes.
"""
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from paired_area_followup import ROOT

OUT=ROOT/'results/simulation_network/mechanistic_lif_regional'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with Path(path).open(newline='') as handle:return list(csv.DictReader(handle))


def verify_prior_delivery(path,visited=None):
    """Follow anchored delivery manifests and verify each frozen artifact."""
    visited=set() if visited is None else visited
    path=Path(path)
    if path in visited:return visited
    visited.add(path);prior=json.loads(path.read_text())
    for name,digest in {**prior['source_sha256'],**prior['artifact_sha256']}.items():
        artifact=Path(name) if Path(name).is_absolute() else ROOT/name
        assert sha(artifact)==digest,str(artifact)
        if artifact.name=='delivery_manifest.json':verify_prior_delivery(artifact,visited)
    return visited


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());execution=json.loads((OUT/'execution_provenance.json').read_text())
    assert manifest['rows']['fits']==16
    assert execution['script_sha256']==manifest['script_sha256']==sha(ROOT/'analysis/mechanistic_lif_regional.py')
    assert execution['input_sha256']==manifest['input_sha256']
    for path,digest in manifest['input_sha256'].items():assert sha(path)==digest,path
    for name,digest in manifest['output_fit_sha256'].items():assert sha(OUT/name)==digest,name
    parent_dir=ROOT/'results/simulation_network/mechanistic_lif_phase_rise'
    for path in sorted(OUT.glob('*_fit.npz')):
        journal=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
        assert journal['script_sha256']==manifest['script_sha256']
        assert journal['protocol_sha256']==sha(ROOT/'simulation_network/mechanistic_regional_protocol_zh.md')
        assert journal['output_sha256']==sha(path) and journal['parent_sha256']==sha(parent_dir/path.name)
        with np.load(path) as current,np.load(parent_dir/path.name) as parent:
            reference=int(current['global_control_source_index']);area=current['area']
            np.testing.assert_array_equal(current['all_sim_counts5ms'][0],parent['sim_counts5ms'])
            np.testing.assert_array_equal(current['all_mechanism_parameters'][0],parent['all_mechanism_parameters'][reference])
            for a,source in enumerate(current['regional_source_indices']):
                take=area==a
                np.testing.assert_array_equal(current['all_sim_counts5ms'][1][:,:,:,take],parent['all_sim_counts5ms'][source][:,:,:,take])
                np.testing.assert_array_equal(current['regional_train_counts'][:,:,:,take],parent['all_mechanism_train_counts'][source][:,:,:,take])
            assert bool(current['TRAIN_counts_exact_source_area']) and bool(current['OUTER_full_events_states_exact_source_area'])
    audit_dir=ROOT/'results/mechanistic_regional_audit';audit=json.loads((audit_dir/'final_audit.json').read_text())
    assert audit['all_checks_passed'] and audit['fits']==16
    pulse_out=ROOT/'results/mechanistic_regional_pulses';pulse=json.loads((pulse_out/'raw_validation.json').read_text())
    assert pulse['status']=='PASS'
    pulse_manifest=json.loads((pulse_out/'manifest.json').read_text())
    for path,digest in pulse_manifest['input_sha256'].items():assert sha(path)==digest,path
    assert len(pulse_manifest['files'])==48
    for record in pulse_manifest['files']:assert sha(pulse_out/record['file'])==record['sha256'],record['file']
    for name,digest in pulse_manifest['output_csv_sha256'].items():assert sha(pulse_out/name)==digest,name
    pulse_audit=json.loads((pulse_out/'audit_manifest.json').read_text());assert pulse_audit['status']=='PASS'
    for name,digest in pulse_audit['artifact_sha256'].items():assert sha(pulse_out/name)==digest,name
    prior_path=parent_dir/'delivery_manifest.json';prior_chain=verify_prior_delivery(prior_path)
    report=ROOT/'simulation_network/mechanistic_regional_report_zh.md'
    assert report.exists()
    links=re.findall(r'\]\((/[^)]+)\)',report.read_text())
    assert links,'Report has no local artifact links'
    for path in links:assert Path(path).exists(),path
    direct={(row['pair'],row['model']):float(row['area_psth_rmse_hz']) for row in read(OUT/'summary.csv')}
    independent={(row['pair'],row['model']):float(row['area_psth_rmse_hz']) for row in read(OUT/'independent_validation_summary.csv')}
    maxerr=max(abs(value-independent[key]) for key,value in direct.items());assert maxerr<1e-10
    assert len(read(OUT/'area_training_candidates.csv'))==160 and len(read(OUT/'selection.csv'))==16
    assert len(read(OUT/'outer_metrics.csv'))==96
    checks=dict(status='PASS',main_inputs_verified=len(manifest['input_sha256']),fits_verified=16,main_execution_provenance_matches=True,
        independent_psth_max_abs_difference=maxerr,prior_delivery_manifests_verified=len(prior_chain),all_prior_delivery_ancestry_unchanged=True,
        report_local_links_verified=len(links),all16_global_controls_exact=True,all_regional_TRAIN_and_OUTER_counts_replay_source_areas=True,
        physical_full_event_state_audit_passed=True,pulse_files_verified=48,pulse_inputs_and_csv_and_raw_audit_verified=True,
        figures='Regional report figures visually inspected by root before final delivery freeze.',
        interpretation='Actualvector-inputLIF,NEWperareaTRAINreferences/5sources/25implicitcombinations,zeroextraamplitudefits. Exactcompositiononlylocal_onlycontract. Previouslyexploredfolds;notrealbrainuncouplingorstructurerecovery.')
    (OUT/'delivery_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    sources=sorted(set(list((ROOT/'analysis').glob('mechanistic_regional_*.py'))+[ROOT/'analysis/mechanistic_lif_regional.py',ROOT/'analysis/audit_mechanistic_regional.py',ROOT/'analysis/test_mechanistic_lif_regional.py']+list((ROOT/'simulation_network').glob('mechanistic_regional*.md'))))
    for path in sources:assert path.exists(),str(path)
    artifacts=sorted(set([path for path in OUT.iterdir() if path.is_file() and path.name!='delivery_manifest.json']+list(audit_dir.glob('*.json'))+[path for path in pulse_out.iterdir() if path.is_file()]+[prior_path]))
    payload=dict(status='complete',source_sha256={str(path.relative_to(ROOT)):sha(path) for path in sources},artifact_sha256={str(path.relative_to(ROOT)):sha(path) for path in artifacts},
        validation='162physical/selector/contracts tests; independent16-case/160-area-candidate/64-physical-run audit; exactcachedglobalcontrol/TRAINareacounts/OUTERfullareaeventstateproof;rawMAT/independentPSTH/transient/stablewidepeak/history/timing;48regionalpulseauditwithcachedsourceareaevents;rootvisuallyinspectedfigures. Allmainexecutioninputs/journals/artifactsandrecursiveprior delivery ancestry verifiedunchanged.')
    (OUT/'delivery_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(checks,sources=len(sources),artifacts=len(artifacts))))


if __name__=='__main__':main()
