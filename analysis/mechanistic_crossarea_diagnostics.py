"""Describe actual hidden firing and arriving route increments, all candidates."""
import json

import numpy as np

from paired_area_followup import ROOT
from mechanistic_lif_crossarea import CHANNEL_NAMES,POOL_NAMES
from mechanistic_lif_fit import sha,write

OUT=ROOT/'results/simulation_network/mechanistic_crossarea'


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());assert manifest['status']=='complete'
    routes=[];pools=[];hashes={};margins=[]
    for path in sorted(OUT.glob('*_fit.npz')):
        assert sha(path)==manifest['output_fit_sha256'][path.name];hashes[str(path)]=sha(path)
        with np.load(path) as f:
            nobs=len(f['area'])
            valid=np.flatnonzero(f['candidate_eligible']);scores=f['candidate_training_timing_score']
            order=sorted(valid,key=lambda index:float(scores[index]))
            margins.append(dict(pair=str(f['pair']),fold=int(f['fold']),eligible=len(valid),
                first=str(f['candidate_names'][order[0]]) if order else '',
                second=str(f['candidate_names'][order[1]]) if len(order)>1 else '',
                first_score=float(scores[order[0]]) if order else '',
                second_score=float(scores[order[1]]) if len(order)>1 else '',
                score_gap=float(scores[order[1]]-scores[order[0]]) if len(order)>1 else ''))
            for split,prefix,trials in (('train','all_training',576),('outer','all_outer',192)):
                rates=f[prefix+'_pool_rate_hz'];delivered=f[prefix+'_delivered_conductance_ns']
                for index,name in enumerate(f['candidate_names']):
                    for graph in range(2):
                        context=dict(pair=str(f['pair']),fold=int(f['fold']),split=split,candidate=str(name),
                            family=str(f['candidate_families'][index]),strength_ns=float(f['candidate_strength_ns'][index]),
                            candidate_eligible=bool(f['candidate_eligible'][index]),selected=index==int(f['selected_candidate_index']),graph=graph,n_trials=trials)
                        for pool,pool_name in enumerate(POOL_NAMES):
                            pools.append(dict(context,pool=pool_name,pool_rate_hz=float(rates[index,graph,pool])))
                        for channel,channel_name in enumerate(CHANNEL_NAMES):
                            values=delivered[index,graph,channel]
                            routes.append(dict(context,channel=channel_name,delivered_increment_sum_ns=float(values.sum()),
                                delivered_to_observed_ns=float(values[:nobs].sum()),delivered_to_hidden_ns=float(values[nobs:].sum()),
                                increment_sum_per_trial_ns=float(values.sum()/trials),
                                observed_targets_with_positive_arrivals=int((values[:nobs]>0).sum()),
                                hidden_targets_with_positive_arrivals=int((values[nobs:]>0).sum()),
                                diagnostic_excludes_observed_local=channel==0))
    assert len(pools)==4800 and len(routes)==9600
    write(OUT/'hidden_pool_rates.csv',pools);write(OUT/'route_delivered_increments.csv',routes)
    write(OUT/'selection_margins.csv',margins)
    (OUT/'route_diagnostics_manifest.json').write_text(json.dumps(dict(status='complete',script_sha256=sha(__file__),input_sha256=hashes,
        pool_rows=len(pools),route_rows=len(routes),
        units='PoolHz perhiddenmodelcell/post0..500ms; arrivalincrementsnS summedalltrials/fullburn-in..500ms,notconductance-timeintegral/current/charge. Observedlocalchannel0notaccumulatedandsavedzero. No realhiddenactivityorcellidentityclaim.'),indent=2)+'\n')
    print(json.dumps(dict(status='complete',pool_rows=len(pools),route_rows=len(routes))))


if __name__=='__main__':main()
