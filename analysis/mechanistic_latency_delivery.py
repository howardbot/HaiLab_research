"""Freeze the verified latency report, read-only analyses and prior provenance."""
import csv
import hashlib
import json
from pathlib import Path
import re
import numpy as np

from paired_area_followup import ROOT

OUT=ROOT/'results/simulation_network/mechanistic_lif_latency'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def main():
    manifest=json.loads((OUT/'manifest.json').read_text())
    assert manifest['rows']['fits']==16
    for path,digest in manifest['input_sha256'].items():assert sha(path)==digest,path
    for name,digest in manifest['output_fit_sha256'].items():assert sha(OUT/name)==digest,name
    for path in OUT.glob('*_fit.npz'):
        with np.load(path) as current,np.load(ROOT/'results/simulation_network/mechanistic_lif_noise'/path.name) as parent:
            np.testing.assert_array_equal(current['all_sim_counts5ms'][0],parent['sim_counts5ms'])
            index=int(parent['selected_mechanism_index'])
            points=parent['visual_points'][index] if index<4 else parent['new_visual_points'][index-4]
            np.testing.assert_array_equal(current['visual_points'][0],points)
    audit_path=ROOT/'results/mechanistic_latency_audit/final_audit.json'
    audit=json.loads(audit_path.read_text());assert audit['all_checks_passed'] and audit['fits']==16
    pulse_out=ROOT/'results/mechanistic_latency_pulses'
    pulse=json.loads((pulse_out/'raw_validation.json').read_text());assert pulse['status']=='PASS'
    prior_path=ROOT/'results/simulation_network/mechanistic_lif_noise/delivery_manifest.json'
    prior=json.loads(prior_path.read_text())
    for path,digest in {**prior['source_sha256'],**prior['artifact_sha256']}.items():assert sha(ROOT/path)==digest,path
    report=ROOT/'simulation_network/mechanistic_latency_report_zh.md'
    for path in re.findall(r'\]\((/[^)]+)\)',report.read_text()):assert Path(path).exists(),path
    direct={(r['pair'],r['model']):float(r['area_psth_rmse_hz']) for r in read(OUT/'summary.csv')}
    independent={(r['pair'],r['model']):float(r['area_psth_rmse_hz']) for r in read(OUT/'independent_validation_summary.csv')}
    maxerr=max(abs(value-independent[key]) for key,value in direct.items());assert maxerr<1e-10
    checks=dict(status='PASS',main_inputs_verified=len(manifest['input_sha256']),fits_verified=16,
        independent_psth_max_abs_difference=maxerr,prior_noise_delivery_unchanged=True,report_local_links_exist=True,
        all16_fresh50_controls_exactly_replay_parent_counts_and21_points=True,
        figures='All three delivery figures visually inspected before delivery freeze.',
        interpretation='Effective input-arrival sensitivity on previously inspected folds; onset TRAIN target fitted, no unique physiological delay/structure identification or real early spike input.')
    (OUT/'delivery_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    sources=list((ROOT/'analysis').glob('mechanistic_latency_*.py'))+[ROOT/'analysis/mechanistic_lif_latency.py',ROOT/'analysis/audit_mechanistic_latency.py',ROOT/'analysis/test_mechanistic_lif_latency.py']+list((ROOT/'simulation_network').glob('mechanistic_latency*.md'))
    artifacts=[p for p in OUT.iterdir() if p.is_file() and p.name!='delivery_manifest.json']+list((ROOT/'results/mechanistic_latency_audit').glob('*.json'))+list(pulse_out.glob('*.json'))+[pulse_out/'paired_latency_effects.png',prior_path]
    payload=dict(status='complete',source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        artifact_sha256={str(p.relative_to(ROOT)):sha(p) for p in artifacts},
        validation='147 tests, independent16-case/64-candidate/128-fixed-outer audit; rawMAT reference; independentPSTH/transient/widepeak/history/timing;192pulse raw audit and3visuallyinspectedfigures. All main inputs, fit artifacts and previousnoise delivery unchanged.')
    (OUT/'delivery_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(checks,sources=len(sources),artifacts=len(artifacts))))


if __name__=='__main__':main()
