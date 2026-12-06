"""Freeze four-variant results after independent physics and score audits."""
import hashlib,json,re
from pathlib import Path
import numpy as np
from paired_area_followup import ROOT

OUT=ROOT/'results/simulation_network/mechanistic_factorial'
TIMING=ROOT/'results/mechanistic_factorial_timing'
AUDIT=ROOT/'results/mechanistic_factorial_audit'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prior_chain(path,visited=None):
    path=Path(path);visited=set() if visited is None else visited
    if path in visited:return visited
    visited.add(path);m=json.loads(path.read_text())
    for name,digest in {**m['source_sha256'],**m['artifact_sha256']}.items():
        p=Path(name) if Path(name).is_absolute() else ROOT/name
        assert sha(p)==digest,str(p)
        if p.name=='delivery_manifest.json':prior_chain(p,visited)
    return visited


def main():
    m=json.loads((OUT/'manifest.json').read_text());assert m['status']=='complete' and m['rows']['fits']==16
    assert len(m['raw_output_sha256'])==64 and len(m['inner_output_sha256'])==128
    execution=json.loads((OUT/'execution_provenance.json').read_text());assert execution['script_sha256']==m['script_sha256']==sha(ROOT/'analysis/mechanistic_factorial_experiment.py')
    assert execution['input_sha256']==m['input_sha256']
    for name,digest in m['input_sha256'].items():assert sha(name)==digest,name
    for field in ('output_fit_sha256','raw_output_sha256','inner_output_sha256'):
        for name,digest in m[field].items():assert sha(OUT/name)==digest,name
    for path in OUT.glob('*_fit.npz'):
        journal=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
        assert journal['output_sha256']==sha(path)
        assert journal['provenance']['driver_sha256']==m['script_sha256']
        assert journal['provenance']['protocol_sha256']==sha(ROOT/'simulation_network/mechanistic_factorial_protocol_zh.md')
        for name,digest in journal['archive_sha256'].items():assert sha(name)==digest,name
        with np.load(path) as f:
            assert tuple(f['variant_names'])==('current','condition','state','both')
            assert f['all_sim_counts5ms'].shape[:3]==(4,2,192)
            assert f['all_train_counts'].shape[:3]==(4,2,576)
            np.testing.assert_array_equal(f['readout_indices'],np.arange(len(f['area'])))
            np.testing.assert_array_equal(f['sim_counts5ms'],f['all_sim_counts5ms'][int(f['selected_variant_index'])])
            parent=ROOT/'results/simulation_network/mechanistic_crossarea'/path.name
            assert sha(parent)==str(f['parent_crossarea_fit_sha256'])
            with np.load(parent) as previous:np.testing.assert_array_equal(f['all_sim_counts5ms'][0],previous['sim_counts5ms'])
    audit=json.loads((AUDIT/'final_audit.json').read_text());assert audit['all_checks_passed'] and audit['fits']==16 and audit['physical_runs']==512
    assert audit['script_sha256']==sha(ROOT/'analysis/audit_mechanistic_factorial_cases.py')
    assert audit['raw_audit_script_sha256']==sha(ROOT/'analysis/audit_mechanistic_factorial.py')
    for name,digest in audit['record_sha256'].items():assert sha(name)==digest,name
    raw=json.loads((OUT/'raw_data_audit.json').read_text());assert raw['fits_checked']==16
    timing_audit=json.loads((TIMING/'raw_validation.json').read_text());assert timing_audit['status']=='PASS'
    tm=json.loads((TIMING/'manifest.json').read_text());assert tm['status']=='complete'
    for name,digest in tm['input_sha256'].items():assert sha(name)==digest,name
    for record in tm['files']:assert sha(TIMING/record['file'])==record['sha256'],record['file']
    for name,digest in tm['output_csv_sha256'].items():assert sha(TIMING/name)==digest,name
    am=json.loads((TIMING/'audit_manifest.json').read_text());assert am['status']=='PASS'
    for name,digest in am['artifact_sha256'].items():
        p=Path(name) if Path(name).is_absolute() else TIMING/name
        assert sha(p)==digest,str(p)
    parent_manifest=ROOT/'results/simulation_network/mechanistic_crossarea/delivery_manifest.json'
    chain=prior_chain(parent_manifest)
    report=ROOT/'simulation_network/mechanistic_factorial_report_zh.md';links=re.findall(r'\]\((/[^)]+)\)',report.read_text())
    assert links
    for path in links:assert Path(path).exists(),path
    checks=dict(status='PASS',fits=16,inner_archives=128,final_archives=64,physical_runs=512,
        current_parent_full_event_state_replays=64,inputs_verified=len(m['input_sha256']),
        raw_physics_and_inner_selection_audit_passed=True,raw_mat_audit_passed=True,
        independent_raw_trial_kernel_and_first_spike_audit_passed=True,
        observed_readout_and_parent_counts_exact=True,prior_delivery_chains_verified=len(chain),all_frozen_ancestry_unchanged=True,
        report_links_verified=len(links),figures='Threefinalreportfiguresvisuallyinspectedbyroot.',
        interpretation='Fourconditionalfactorialvariants; noempiricalspike/PSTH/realtrialstateinput. ParentnuisancesusedfullsixTRAIN; inner4/2newcomponentsconditionalvalidation. SharedOUinstantVarfixednotfullspectrum. Primaryrawtrialdistributionimprovesbutcrossareacovariancesynchronizationworsens;notglobalmodelupgradeorstructurerecovery.')
    (OUT/'delivery_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    sources=sorted(set(list((ROOT/'analysis').glob('mechanistic_factorial*.py'))+list((ROOT/'analysis').glob('audit_mechanistic_factorial*.py'))+
        list((ROOT/'analysis').glob('test_mechanistic_factorial*.py'))+[ROOT/'analysis/mechanistic_lif_factorial.py']+
        list((ROOT/'simulation_network').glob('mechanistic_factorial*.md'))+[ROOT/'simulation_network/mechanistic_iteration_strategy_zh.md']))
    artifacts=sorted(set([p for p in OUT.rglob('*') if p.is_file() and p.name!='delivery_manifest.json']+
        [p for p in TIMING.rglob('*') if p.is_file()]+[p for p in AUDIT.rglob('*') if p.is_file()]+[parent_manifest]))
    payload=dict(status='complete',source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in artifacts},validation=checks)
    (OUT/'delivery_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(checks,sources=len(sources),artifacts=len(artifacts))))


if __name__=='__main__':main()
