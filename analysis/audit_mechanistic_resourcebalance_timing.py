"""Independent four-scale raw-event score and first-spike audit for resource balance.

The oracle imports frozen independent math, never the scoring helper internals.
It recomputes weights, distances, bandwidths, RR/SS/RS and raw first-spike CDFs.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

import audit_mechanistic_factorial_timing as oracle
import mechanistic_resourcebalance_timing_report as report

OUT=report.OUT
sha=oracle.sha
read=oracle.read
close=oracle.close


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());assert manifest['status']=='complete'
    assert manifest['script_sha256']==sha(report.__file__)
    for name,digest in manifest['input_sha256'].items():assert sha(name)==digest,name
    for record in manifest['files']:assert sha(OUT/record['file'])==record['sha256']
    for name,digest in manifest['output_csv_sha256'].items():assert sha(OUT/name)==digest,name
    summary=read(OUT/'summary.csv');first=read(OUT/'first_spike_summary.csv');bands=read(OUT/'bandwidths.csv')
    assert len(summary)==512 and len(first)==256 and len(bands)==16
    summaryindex={(r['pair'],int(r['fold']),r['model'],int(r['graph_index']),float(r['tau_s'])):r for r in summary}
    firstindex={(r['pair'],int(r['fold']),r['model'],int(r['graph_index']),r['area']):r for r in first}
    assert len(summaryindex)==512 and len(firstindex)==256
    science=('rr','ss','rs','kernel_score','mmd');conditions_checked=0;graphs_checked=0;band_pairs=[]
    main_manifest=json.loads((report.FIT_DIR/'manifest.json').read_text())
    for names in report.fit.coarse.PAIRS:
        tag='_'.join(names);pair='/'.join(names);raw=oracle.timing.real_population_events(names)
        design=report.fit.real_data(names);rfirst,rcount=oracle.unit_first_real(names,design)
        np.testing.assert_array_equal(rcount,design['binned_counts'][:,25:].sum(1))
        for fold in range(4):
            f=report.load_metadata(report.FIT_DIR/f'{tag}_fold{fold}_fit.npz',main_manifest['output_fit_sha256'][f'{tag}_fold{fold}_fit.npz'])
            test=np.isin(raw['group'],report.fit.coarse.FOLDS[fold]);train=~test
            # Independent TRAIN median, fixed before opening an OUTER raw archive.
            band,pairs=oracle.bandwidth(raw,train);band_pairs.append(pairs);br=next(row for row in bands if row['pair']==pair and int(row['fold'])==fold)
            close(band,json.loads(br['bandwidth_squared']));assert int(br['training_raw_cross_group_pairs'])==pairs
            actual=oracle.population(raw,test);condition_rows=read(OUT/f'{tag}_fold{fold}_condition_kernel.csv')
            rw=oracle.row_weights(raw['condition'][test],raw['group'][test],raw['weights'][test]);real_first=oracle.unit_stats(rfirst[test],rcount[test],f['area'],rw)
            cdf_rows=read(OUT/f'{tag}_fold{fold}_first_spike_cdf.csv')
            cdfindex={(r['model'],int(r['graph_index']),r['area'],float(r['threshold_s'])):r for r in cdf_rows}
            index={(r['model'],int(r['graph_index']),int(r['condition']),float(r['tau_s'])):r for r in condition_rows}
            assert len(index)==4*2*96*4 and len(cdfindex)==4*2*2*8
            p=report.lif.Parameters(**json.loads(f['parameters_json'].item()))
            for model,path,digest,_ in report.cases(f):
                assert sha(path)==digest
                with np.load(path,allow_pickle=False) as archive:
                    for graph in range(2):
                        prefix=f'outer_graph{graph}_';unit=archive[prefix+'spike_unit'];trial=archive[prefix+'spike_trial'];times=p.start_s+archive[prefix+'spike_step']*p.dt_s
                        readout=archive[prefix+'network_readout_indices'];area=archive[prefix+'network_area']
                        np.testing.assert_array_equal(readout,f['readout_indices']);np.testing.assert_array_equal(area[readout],f['area'])
                        measures=oracle.timing.population_measures_from_events(times,trial,unit,192,area,readout,tuple(np.bincount(f['area'],minlength=2)))
                        sim=oracle.population(dict(measures=measures,condition=f['sim_conditions'],group=f['sim_groups'],weights=f['sim_weights']))
                        values=oracle.kernel_rows(actual,sim,band);graphs_checked+=1
                        for row in values:
                            persisted=index[model,graph,row['condition'],row['tau_s']]
                            for key in science:close(row[key],float(persisted[key]))
                            conditions_checked+=1
                        for tau in oracle.TAUS:
                            persisted=summaryindex[pair,fold,model,graph,float(tau)]
                            for key in science:close(np.mean([r[key] for r in values if r['tau_s']==tau]),float(persisted[key]))
                        nobs=len(f['area']);post=(unit<nobs)&(times>=0)&(times<.5)
                        first_events=np.full((192,nobs),np.inf);unit_counts=np.zeros((192,nobs),int)
                        np.minimum.at(first_events,(trial[post],unit[post]),times[post]);np.add.at(unit_counts,(trial[post],unit[post]),1)
                        sw=oracle.row_weights(f['sim_conditions'],f['sim_groups'],f['sim_weights']);sim_first=oracle.unit_stats(first_events,unit_counts,f['area'],sw)
                        for a in ('CIP','V3A'):
                            r=real_first[a];s=sim_first[a];persisted=firstindex[pair,fold,model,graph,a]
                            expected=dict(first_spike_cdf_mae=np.mean(abs(r['cdf']-s['cdf'])),real_no_spike_probability=r['no_spike'],sim_no_spike_probability=s['no_spike'],
                                no_spike_abs_error=abs(r['no_spike']-s['no_spike']),unit_mean_count_w1=wasserstein_distance(r['unit_mean_count'],s['unit_mean_count']))
                            for key,value in expected.items():close(value,float(persisted[key]))
                            for threshold,rcdf,scdf in zip(report.FIRST_THRESHOLDS_S,r['cdf'],s['cdf']):
                                persisted=cdfindex[model,graph,a,float(threshold)];close(rcdf,float(persisted['real_cdf']));close(scdf,float(persisted['sim_cdf']))
            print(json.dumps(dict(status='resourcebalance_timing_audit_case',pair=pair,fold=fold)),flush=True)
    assert graphs_checked==128 and conditions_checked==49152
    result=dict(status='PASS',raw_graphs_recomputed=graphs_checked,condition_tau_scores_independently_recomputed=conditions_checked,
        train_bandwidths_recomputed=16,bandwidth_raw_cross_group_pairs_min=min(band_pairs),bandwidth_raw_cross_group_pairs_max=max(band_pairs),
        all_input_and_output_hashes_pass=True,rawtrial_no_pre_kernel_Hilbert_averaging=True,
        independent_weights_distances_weightedmedian_and_forecast_score=True,first_spike_raw_checked=True,
        scope='Frozen independent oracle uses exact exponential primitive, not scoring helper internals. First spike/no spike/count distributions reconstructed from raw MAT and raw simulated events; no network reruns or selection.',
        audit_source_sha256=sha(__file__),report_source_sha256=sha(report.__file__),independent_oracle_sha256=sha(oracle.__file__))
    (OUT/'raw_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    dependencies=[Path(__file__),Path(report.__file__),Path(oracle.__file__),Path(oracle.timing.__file__),Path(oracle.report.__file__)]
    artifacts={name:sha(OUT/name) for name in ('raw_validation.json','manifest.json','summary.csv','first_spike_summary.csv','bandwidths.csv')}
    (OUT/'audit_manifest.json').write_text(json.dumps(dict(status='PASS',audit_source=str(Path(__file__).resolve()),audit_source_sha256=sha(__file__),
        input_sha256={str(p):sha(p) for p in dependencies},artifact_sha256=artifacts),indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
