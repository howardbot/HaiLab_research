"""Independent raw-trial kernel/count/first-spike audit of the new report.

Uses only the frozen exponential spike inner-product primitive, not the new
score helper's preparation, weighting, distance, bandwidth or score methods.
"""
from collections import defaultdict
from itertools import combinations
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

import mechanistic_factorial_timing_report as report
import mechanistic_crossarea_timing as timing
from paired_area_followup import load

ROOT=report.lif.ROOT
OUT=report.OUT
TAUS=np.asarray(report.TAUS_S)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-10)


def population(raw,mask=None):
    if mask is None:mask=np.ones(len(raw['measures']),bool)
    bycondition={}
    for condition in sorted(set(raw['condition'][mask])):
        take=np.flatnonzero(mask&(raw['condition']==condition));groups=raw['group'][take];weights=np.zeros(len(take))
        for group in np.unique(groups):
            indices=np.flatnonzero(groups==group);weights[indices]=raw['weights'][take[indices]]/sum(raw['weights'][take[indices]])/len(np.unique(groups))
        cells=[raw['measures'][i] for i in take]
        norm=np.array([sum(timing.measure_inner(cell[a],cell[a],TAUS) for a in (0,1))*.5 for cell in cells])
        bycondition[int(condition)]=dict(cells=cells,groups=groups,weights=weights,norm=norm)
    assert set(bycondition)==set(range(96))
    return bycondition


def distances(left,right):
    values=np.empty((len(TAUS),len(left['cells']),len(right['cells'])))
    for i,x in enumerate(left['cells']):
        for j,y in enumerate(right['cells']):
            cross=sum(timing.measure_inner(x[a],y[a],TAUS) for a in (0,1))*.5
            d=left['norm'][i]+right['norm'][j]-2*cross
            assert d.min()>-1e-8
            values[:,i,j]=np.maximum(d,0.)
    return values


def bandwidth(raw,train):
    p=population(raw,train);values=[];weights=[];pairs=0
    for c in range(96):
        item=p[c];d=distances(item,item);entries=[(i,j) for i,j in combinations(range(len(item['cells'])),2) if item['groups'][i]!=item['groups'][j]]
        w=np.array([item['weights'][i]*item['weights'][j] for i,j in entries]);w/=w.sum()*96
        values.append(np.column_stack([d[:,i,j] for i,j in entries]));weights.extend(w);pairs+=len(entries)
    values=np.concatenate(values,axis=1);weights=np.asarray(weights);answer=[]
    for row in values:
        order=np.argsort(row,kind='stable');x=row[order];w=weights[order];cum=w.cumsum();half=w.sum()/2.;index=np.searchsorted(cum,half)
        value=(x[index]+x[index+1])/2. if index+1<len(x) and np.isclose(cum[index],half,rtol=1e-12,atol=1e-15) else x[index]
        answer.append(value)
    return np.asarray(answer),pairs


def kernel_rows(real,sim,band):
    answer=[]
    for condition in range(96):
        r=real[condition];s=sim[condition]
        dk=(distances(r,r),distances(s,s),distances(r,s));kernels=[]
        for matrix in dk:
            kernels.append(np.array([np.exp(-matrix[k]/(2*b)) if b>0 else np.full_like(matrix[k],np.nan) for k,b in enumerate(band)]))
        rrw=r['weights'][:,None]*r['weights'][None,:]*(r['groups'][:,None]!=r['groups'][None,:]);rrw/=rrw.sum()
        ssw=s['weights'][:,None]*s['weights'][None,:]*(s['groups'][:,None]!=s['groups'][None,:]);ssw/=ssw.sum()
        rr=np.einsum('ij,kij->k',rrw,kernels[0]);ss=np.einsum('ij,kij->k',ssw,kernels[1]);rs=np.einsum('i,j,kij->k',r['weights'],s['weights'],kernels[2])
        for k,tau in enumerate(TAUS):answer.append(dict(condition=condition,tau_s=float(tau),rr=rr[k],ss=ss[k],rs=rs[k],kernel_score=ss[k]-2*rs[k],mmd=rr[k]+ss[k]-2*rs[k]))
    return answer


def unit_first_real(names,design):
    n=len(design['source_rows']);units=len(design['area']);first=np.full((n,units),np.inf);counts=np.zeros((n,units),int);offset=0
    for name in names:
        session=load(name)
        for i,source in enumerate(design['source_rows']):
            anchor=session['ev'][118][source]
            for u,times in enumerate(session['spikes'][source]):
                ticks=np.rint(30000*(times-anchor)).astype(np.int64);post=ticks[(ticks>=0)&(ticks<15000)]
                counts[i,offset+u]=len(post)
                if len(post):first[i,offset+u]=np.min(post)/30000.
        offset+=len(session['labels'])
    return first,counts


def row_weights(condition,group,weights):
    answer=np.zeros(len(condition))
    for c in np.unique(condition):
        unique=np.unique(group[condition==c])
        for g in unique:
            take=(condition==c)&(group==g);answer[take]=weights[take]/sum(weights[take])/len(unique)/len(np.unique(condition))
    return answer


def unit_stats(first,counts,area,weights):
    answer={}
    for a,name in enumerate(('CIP','V3A')):
        values=first[:,area==a];n=values.shape[1]
        cdf=np.array([sum(weights[i]*np.count_nonzero(values[i]<=threshold+1e-12)/n for i in range(len(weights))) for threshold in report.FIRST_THRESHOLDS_S])
        silent=sum(weights[i]*np.count_nonzero(~np.isfinite(values[i]))/n for i in range(len(weights)))
        answer[name]=dict(cdf=cdf,no_spike=float(silent),unit_mean_count=weights@counts[:,area==a])
    return answer


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());assert manifest['status']=='complete'
    assert manifest['script_sha256']==sha(report.__file__)
    for name,digest in manifest['input_sha256'].items():assert sha(name)==digest,name
    for record in manifest['files']:assert sha(OUT/record['file'])==record['sha256']
    for name,digest in manifest['output_csv_sha256'].items():assert sha(OUT/name)==digest,name
    summary=read(OUT/'summary.csv');first=read(OUT/'first_spike_summary.csv');bands=read(OUT/'bandwidths.csv')
    assert len(summary)==768 and len(first)==384 and len(bands)==16
    fixed={(r['pair'],int(r['fold']),r['model'],int(r['graph_index']),float(r['tau_s'])):r for r in summary if r['model']!='selected'}
    assert len(fixed)==640
    summaryindex={(r['pair'],int(r['fold']),r['model'],int(r['graph_index']),float(r['tau_s'])):r for r in summary}
    firstindex={(r['pair'],int(r['fold']),r['model'],int(r['graph_index']),r['area']):r for r in first}
    science=('rr','ss','rs','kernel_score','mmd');conditions_checked=0;graphs_checked=0;aliases=0;band_pairs=[]
    for names in report.fit.coarse.PAIRS:
        tag='_'.join(names);pair='/'.join(names);raw=timing.real_population_events(names)
        design=report.fit.real_data(names);rfirst,rcount=unit_first_real(names,design)
        np.testing.assert_array_equal(rcount,design['binned_counts'][:,25:].sum(1))
        for fold in range(4):
            f=report.load_metadata(report.experiment.OUT/f'{tag}_fold{fold}_fit.npz',json.loads((report.experiment.OUT/'manifest.json').read_text())['output_fit_sha256'][f'{tag}_fold{fold}_fit.npz'])
            test=np.isin(raw['group'],report.fit.coarse.FOLDS[fold]);train=~test
            band,pairs=bandwidth(raw,train);band_pairs.append(pairs);br=next(row for row in bands if row['pair']==pair and int(row['fold'])==fold)
            close(band,json.loads(br['bandwidth_squared']));assert int(br['training_raw_cross_group_pairs'])==pairs
            actual=population(raw,test);condition_rows=read(OUT/f'{tag}_fold{fold}_condition_kernel.csv')
            real_weight=row_weights(raw['condition'][test],raw['group'][test],raw['weights'][test]);real_first=unit_stats(rfirst[test],rcount[test],f['area'],real_weight)
            cdf_rows=read(OUT/f'{tag}_fold{fold}_first_spike_cdf.csv')
            cdfindex={(r['model'],int(r['graph_index']),r['area'],float(r['threshold_s'])):r for r in cdf_rows}
            index={(r['model'],int(r['graph_index']),int(r['condition']),float(r['tau_s'])):r for r in condition_rows}
            assert len(index)==6*2*96*4
            p=report.lif.Parameters(**json.loads(f['parameters_json'].item()))
            variants=[(str(name),Path(str(path)),str(digest)) for name,path,digest in zip(f['variant_names'],f['archive_paths'],f['archive_sha256'])]
            variants.append(('historical_crossarea',Path(str(f['parent_raw_archive_path'])),str(f['parent_raw_archive_sha256'])))
            for model,path,digest in variants:
                assert sha(path)==digest
                with np.load(path,allow_pickle=False) as archive:
                    for graph in range(2):
                        prefix=f'outer_graph{graph}_';unit=archive[prefix+'spike_unit'];trial=archive[prefix+'spike_trial'];times=p.start_s+archive[prefix+'spike_step']*p.dt_s
                        measures=timing.population_measures_from_events(times,trial,unit,192,archive[prefix+'network_area'],archive[prefix+'network_readout_indices'],tuple(np.bincount(f['area'],minlength=2)))
                        sim=population(dict(measures=measures,condition=f['sim_conditions'],group=f['sim_groups'],weights=f['sim_weights']))
                        values=kernel_rows(actual,sim,band);graphs_checked+=1
                        for row in values:
                            persisted=index[model,graph,row['condition'],row['tau_s']]
                            for key in science:close(row[key],float(persisted[key]))
                            conditions_checked+=1
                        for tau in TAUS:
                            persisted=summaryindex[pair,fold,model,graph,float(tau)]
                            for key in science:close(np.mean([r[key] for r in values if r['tau_s']==tau]),float(persisted[key]))
                        nobs=len(f['area']);post=(unit<nobs)&(times>=0)&(times<.5)
                        first_events=np.full((192,nobs),np.inf);unit_counts=np.zeros((192,nobs),int)
                        np.minimum.at(first_events,(trial[post],unit[post]),times[post]);np.add.at(unit_counts,(trial[post],unit[post]),1)
                        sim_weight=row_weights(f['sim_conditions'],f['sim_groups'],f['sim_weights']);sim_first=unit_stats(first_events,unit_counts,f['area'],sim_weight)
                        for area in ('CIP','V3A'):
                            r=real_first[area];s=sim_first[area];persisted=firstindex[pair,fold,model,graph,area]
                            expected=dict(first_spike_cdf_mae=np.mean(abs(r['cdf']-s['cdf'])),real_no_spike_probability=r['no_spike'],sim_no_spike_probability=s['no_spike'],
                                no_spike_abs_error=abs(r['no_spike']-s['no_spike']),unit_mean_count_w1=wasserstein_distance(r['unit_mean_count'],s['unit_mean_count']))
                            for key,value in expected.items():close(value,float(persisted[key]))
                            for threshold,rcdf,scdf in zip(report.FIRST_THRESHOLDS_S,r['cdf'],s['cdf']):
                                persisted=cdfindex[model,graph,area,float(threshold)];close(rcdf,float(persisted['real_cdf']));close(scdf,float(persisted['sim_cdf']))
            selected=str(f['variant_names'][int(f['selected_variant_index'])])
            for graph in range(2):
                for tau in TAUS:
                    a=summaryindex[pair,fold,'selected',graph,float(tau)];b=summaryindex[pair,fold,selected,graph,float(tau)]
                    for key in science:close(float(a[key]),float(b[key]))
                    aliases+=1
                for area in ('CIP','V3A'):
                    a=firstindex[pair,fold,'selected',graph,area];b=firstindex[pair,fold,selected,graph,area]
                    for key in ('first_spike_cdf_mae','real_no_spike_probability','sim_no_spike_probability','no_spike_abs_error','unit_mean_count_w1'):close(float(a[key]),float(b[key]))
            print(json.dumps(dict(status='factorial_timing_audit_case',pair=pair,fold=fold)),flush=True)
    assert graphs_checked==160 and conditions_checked==61440 and aliases==128
    result=dict(status='PASS',raw_graphs_recomputed=graphs_checked,condition_tau_scores_independently_recomputed=conditions_checked,
        train_bandwidths_recomputed=16,bandwidth_raw_cross_group_pairs_min=min(band_pairs),bandwidth_raw_cross_group_pairs_max=max(band_pairs),
        selected_score_aliases_exact=aliases,all_input_and_output_hashes_pass=True,
        rawtrial_no_pre_kernel_Hilbert_averaging=True,independent_weights_distances_weightedmedian_and_forecast_score=True,
        first_spike_raw_and_aliases_checked=True,scope='Kernel recomputation uses frozen exact exponential inner primitive; no newscore helper internals. Firstspike/nospike/countdistributions from rawMAT and rawsimulatedevents independently. Singletrial means rawtrialmixture within equalcondition/group targets; no calibrated iid test or realcellidentity/causality claim.',
        audit_source_sha256=sha(__file__),report_source_sha256=sha(report.__file__))
    output=OUT/'raw_validation.json';output.write_text(json.dumps(result,indent=2)+'\n')
    artifacts={name:sha(OUT/name) for name in ('raw_validation.json','manifest.json','summary.csv','first_spike_summary.csv','bandwidths.csv')}
    (OUT/'audit_manifest.json').write_text(json.dumps(dict(status='PASS',audit_source=str(Path(__file__).resolve()),audit_source_sha256=sha(__file__),artifact_sha256=artifacts),indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
