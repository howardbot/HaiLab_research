"""Decompose held-out error by fixed time windows, without refitting latency."""
import json
from pathlib import Path

import numpy as np

from mechanistic_lif_validation import ROOT, sha
from two_area_spiking import write_table

OUT=ROOT/'results/simulation_network/mechanistic_lif_phase_rise'
PHASES=(('0_30ms',25,28),('30_40ms',28,29),('40_50ms',29,30),('50_100ms',30,35),('100_500ms',35,75))


def curve(counts,weights,area):
    unit=np.average(counts,axis=0,weights=weights).reshape(75,2,len(area)).sum(1)/.01
    return np.stack([unit[:,area==a].mean(1) for a in (0,1)],axis=1)


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());paths=sorted(OUT.glob('*_fit.npz'));assert len(paths)==16
    rows=[];hashes={}
    for path in paths:
        digest=sha(path);assert digest==manifest['output_fit_sha256'][path.name]
        hashes[str(path.relative_to(ROOT))]=digest
        with np.load(path) as s:
            actual=curve(s['real_counts5ms'],s['real_weights'],s['area'])
            names=list(map(str,s['mechanism_names']))
            cases=list(zip(names,s['all_sim_counts5ms']))+[('selected',s['sim_counts5ms']),('legacy_coarse',s['legacy_sim_counts5ms'])]
            for name,draws in cases:
                for graph,draw in enumerate(draws):
                    generated=curve(draw,s['sim_weights'],s['area']);squared=(generated-actual)**2
                    total=float(squared[25:].sum());check=0.
                    for phase,left,right in PHASES:
                        value=float(squared[left:right].sum());check+=value
                        rows.append(dict(pair=str(s['pair']),fold=int(s['fold']),model=name,graph=graph,phase=phase,
                            squared_error_sum=value,total_squared_error_sum=total,mse_contribution_hz2=value/100.,
                            fraction=value/total if total>0 else '',n_time_area_entries=(right-left)*2))
                    np.testing.assert_allclose(check,total,atol=1e-9)
    write_table(OUT/'timing_error_decomposition.csv',rows)
    summary=[]
    for pair in [*sorted({r['pair'] for r in rows}),'all']:
        for name in [*names,'selected','legacy_coarse']:
            for phase,_,_ in PHASES:
                take=[r for r in rows if (pair=='all' or r['pair']==pair) and r['model']==name and r['phase']==phase]
                numerator=sum(r['squared_error_sum'] for r in take);denominator=sum(r['total_squared_error_sum'] for r in take)
                summary.append(dict(pair=pair,model=name,phase=phase,pooled_squared_error_fraction=numerator/denominator if denominator>0 else '',
                                    mean_mse_contribution_hz2=float(np.mean([r['mse_contribution_hz2'] for r in take])),graph_cases=len(take)))
    write_table(OUT/'timing_error_summary.csv',summary)
    hashes[str((OUT/'manifest.json').relative_to(ROOT))]=sha(OUT/'manifest.json')
    payload=dict(script_sha256=sha(__file__),input_sha256=hashes,
        interpretation='Frozen-output descriptive error decomposition; no further latency optimization or selection. Eachfold physicalarrival and rise state are explicitly model-specific; fixedpaired a−tau5/10 plus cached3 controls; phases are absolute times from recordedEvent118. Fraction is pooled squared-error contribution, not a fraction of meanRMSE or a guaranteed attainable gain. All reported peak times elsewhere are10ms-bin centers; sub-bin averaged errors do not establish sub-ms accuracy.')
    (OUT/'timing_error_manifest.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(status='complete',rows=len(rows),summary_rows=len(summary))))


if __name__=='__main__':main()
