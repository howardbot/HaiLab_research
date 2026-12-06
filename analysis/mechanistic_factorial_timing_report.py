"""Frozen-output raw-trial timing and first-spike diagnostics for four variants.

This script never fits or selects a mechanism. Full-six REAL TRAIN bandwidths
are fixed before opening any OUTER archive. Raw trials remain separate before
the nonlinear kernel; historical/current scores use this SAME new definition.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import wasserstein_distance

import mechanistic_factorial_experiment as experiment
import mechanistic_factorial_score as scoring
from paired_area_followup import load

fit=experiment.fit
lif=experiment.lif
OUT=lif.ROOT/'results/mechanistic_factorial_timing'
TAUS_S=scoring.TAUS_S
FIRST_THRESHOLDS_S=np.array([.025,.05,.075,.1,.15,.2,.3,.5])


def balanced_weights(condition,groups,weights):
    condition=np.asarray(condition);groups=np.asarray(groups);weights=np.asarray(weights,float);result=np.zeros(len(weights))
    conditions=np.unique(condition)
    for cond in conditions:
        group_values=np.unique(groups[condition==cond])
        for group in group_values:
            take=(condition==cond)&(groups==group)
            result[take]=weights[take]/weights[take].sum()/len(group_values)/len(conditions)
    np.testing.assert_allclose(result.sum(),1.,rtol=0,atol=1e-12)
    return result


def first_and_counts(result,n_trials,n_observed):
    take=(result['spike_unit']<n_observed)&(result['spike_time_s']>=0)&(result['spike_time_s']<.5)
    trial=result['spike_trial'][take];unit=result['spike_unit'][take];times=result['spike_time_s'][take]
    first=np.full((n_trials,n_observed),np.inf);np.minimum.at(first,(trial,unit),times)
    counts=np.zeros((n_trials,n_observed),int);np.add.at(counts,(trial,unit),1)
    return first,counts


def real_first_and_counts(names,design):
    rows=design['source_rows'];n=len(rows);nunit=len(design['area']);first=np.full((n,nunit),np.inf);counts=np.zeros((n,nunit),int);offset=0
    for name in names:
        session=load(name)
        if session['sha256']!=design['sources'][name]:raise AssertionError('Raw recording changed')
        for index,row in enumerate(rows):
            onset=session['ev'][118][row]
            for unit,times in enumerate(session['spikes'][row]):
                ticks=np.rint((times-onset)*30000.).astype(np.int64);ticks=ticks[(ticks>=0)&(ticks<15000)]
                counts[index,offset+unit]=len(ticks)
                if len(ticks):first[index,offset+unit]=float(ticks.min())/30000.
        offset+=len(session['labels'])
    return first,counts


def first_statistics(first,counts,area,weights):
    answer=[]
    for a,name in enumerate(('CIP','V3A')):
        values=first[:,area==a];unit_counts=counts[:,area==a]
        cdf=np.array([np.sum(weights[:,None]*(values<=threshold+1e-12))/values.shape[1] for threshold in FIRST_THRESHOLDS_S])
        silent=float(np.sum(weights[:,None]*~np.isfinite(values))/values.shape[1])
        unit_mean=weights@unit_counts
        answer.append(dict(area=name,cdf=cdf,no_spike=silent,unit_mean_count=unit_mean))
    return answer


def load_metadata(path,digest):
    if fit.sha(path)!=digest:raise AssertionError('Completed fit changed')
    keys=('pair','fold','area','parameters_json','variant_names','archive_paths','archive_sha256','selected_variant_index',
        'parent_raw_archive_path','parent_raw_archive_sha256','parent_crossarea_fit_sha256','mat_sources_json','readout_indices',
        'train_rows','test_rows','sim_conditions','sim_groups','sim_weights','real_conditions','real_groups','real_weights',
        'inner_variant_eligible','final_train_relative_eligible','final_train_absolute_rate_closure_pass')
    with np.load(path,allow_pickle=False) as z:return {key:z[key].copy() for key in keys}


def process(job):
    pair_index,fold,fit_dir,out,digest=job;names=fit.coarse.PAIRS[pair_index];tag='_'.join(names);path=fit_dir/f'{tag}_fold{fold}_fit.npz';f=load_metadata(path,digest)
    raw=scoring.real_population_events(names);test=np.isin(raw['group'],fit.coarse.FOLDS[fold]);train=~test
    np.testing.assert_array_equal(raw['source_rows'][test],f['test_rows']);np.testing.assert_array_equal(raw['source_rows'][train],f['train_rows'])
    assert raw['sources']==json.loads(f['mat_sources_json'].item())
    real_train=scoring.subset_recordings(raw,train);real_test=scoring.subset_recordings(raw,test)
    # Required ordering: fit all bandwidths from TRAIN before OUTER is opened.
    bandwidth=scoring.prepare_bandwidth(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],taus_s=TAUS_S,required_conditions=np.arange(96))
    reference=scoring.prepare_reference(real_test['measures'],real_test['condition'],real_test['group'],real_test['weights'],bandwidth,np.arange(96))
    design=fit.real_data(names);first,counts=real_first_and_counts(names,design)
    actual_first=first_statistics(first[test],counts[test],f['area'],balanced_weights(real_test['condition'],real_test['group'],real_test['weights']))
    simweights=balanced_weights(f['sim_conditions'],f['sim_groups'],f['sim_weights'])
    p=lif.Parameters(**json.loads(f['parameters_json'].item()));summary=[];condition_rows=[];first_rows=[];comparison=[]
    cases=[(str(name),Path(str(archive)),str(digest),index) for index,(name,archive,digest) in enumerate(zip(f['variant_names'],f['archive_paths'],f['archive_sha256']))]
    cases.append(('historical_crossarea',Path(str(f['parent_raw_archive_path'])),str(f['parent_raw_archive_sha256']),-1))
    for model,archive_path,archive_sha,index in cases:
        if fit.sha(archive_path)!=archive_sha:raise AssertionError('Raw archive changed')
        with np.load(archive_path,allow_pickle=False) as archive:
            for graph in range(2):
                prefix=f'outer_graph{graph}_';result=experiment.restore_result(archive,p,prefix)
                network_area=archive[prefix+'network_area'];readout=archive[prefix+'network_readout_indices']
                np.testing.assert_array_equal(readout,f['readout_indices']);np.testing.assert_array_equal(network_area[readout],f['area'])
                measures=scoring.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],192,network_area,readout,tuple(np.bincount(f['area'],minlength=2)))
                report=scoring.score(reference,measures,f['sim_conditions'],f['sim_groups'],f['sim_weights'])
                context=dict(pair='/'.join(names),fold=fold,model=model,variant_index=index,graph_index=graph,
                    inner_eligible=bool(f['inner_variant_eligible'][index]) if index>=0 else '',
                    final_train_relative_eligible=bool(f['final_train_relative_eligible'][index]) if index>=0 else '',
                    final_train_absolute_rate_closed=bool(f['final_train_absolute_rate_closure_pass'][index]) if index>=0 else '')
                summary.extend(dict(context,**row) for row in report['summary_rows']);condition_rows.extend(dict(context,**row) for row in report['condition_rows'])
                simfirst,simcounts=first_and_counts(result,192,len(f['area']));generated=first_statistics(simfirst,simcounts,f['area'],simweights)
                for r,s in zip(actual_first,generated):
                    comparison.append(dict(context,area=r['area'],first_spike_cdf_mae=float(np.mean(abs(r['cdf']-s['cdf']))),
                        real_no_spike_probability=r['no_spike'],sim_no_spike_probability=s['no_spike'],no_spike_abs_error=abs(r['no_spike']-s['no_spike']),
                        unit_mean_count_w1=float(wasserstein_distance(r['unit_mean_count'],s['unit_mean_count']))))
                    for threshold,rcdf,scdf in zip(FIRST_THRESHOLDS_S,r['cdf'],s['cdf']):
                        first_rows.append(dict(context,area=r['area'],threshold_s=float(threshold),real_cdf=float(rcdf),sim_cdf=float(scdf)))
    selected=str(f['variant_names'][int(f['selected_variant_index'])])
    for rows in (summary,condition_rows,first_rows,comparison):rows.extend(dict(row,model='selected') for row in list(rows) if row['model']==selected)
    files=[]
    for suffix,rows in (('condition_kernel',condition_rows),('first_spike_cdf',first_rows)):
        output=out/f'{tag}_fold{fold}_{suffix}.csv';fit.write(output,rows);files.append(dict(file=output.name,sha256=fit.sha(output)))
    print(json.dumps(dict(status='factorial_timing_complete',pair='/'.join(names),fold=fold)),flush=True)
    return dict(summary=summary,first=comparison,bandwidth=dict(pair='/'.join(names),fold=fold,**bandwidth),files=files)


def checks():
    empty=dict(spike_time_s=np.array([]),spike_trial=np.array([],int),spike_unit=np.array([],int))
    first,counts=first_and_counts(empty,2,2);assert np.isinf(first).all() and not counts.any()
    result=dict(spike_time_s=np.array([0.,.05,.5,.04]),spike_trial=np.array([0,0,1,1]),spike_unit=np.array([0,0,1,2]))
    first,counts=first_and_counts(result,2,2);assert first[0,0]==0. and counts[0,0]==2 and np.isinf(first[1,1])
    np.testing.assert_allclose(balanced_weights([0,0,0,1,1],[0,0,1,0,1],[.5,.5,1,1,1]),[.125,.125,.25,.25,.25])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fit-dir',type=Path,default=experiment.OUT);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();checks()
    if args.check_only:print('Rawtrial weighting, fixed readout and first-spike boundary checksPASS; no main outputs read.');return
    mp=args.fit_dir/'manifest.json';m=json.loads(mp.read_text());assert m['status']=='complete' and m['rows']['fits']==16
    expected={f'{"_".join(names)}_fold{fold}_fit.npz' for names in fit.coarse.PAIRS for fold in range(4)}
    assert set(m['output_fit_sha256'])==expected and len(m['raw_output_sha256'])==64
    paths=[Path(__file__),Path(scoring.__file__),Path(experiment.__file__),mp];paths.extend(Path(name) for name in m['input_sha256']);paths.extend(args.fit_dir/name for name in expected)
    archives={};new_archives={}
    for name in expected:
        f=load_metadata(args.fit_dir/name,m['output_fit_sha256'][name]);new_archives.update({str(path):str(digest) for path,digest in zip(f['archive_paths'],f['archive_sha256'])})
        archives.update({str(path):str(digest) for path,digest in zip(f['archive_paths'],f['archive_sha256'])})
        archives[str(f['parent_raw_archive_path'])]=str(f['parent_raw_archive_sha256'])
    assert len(new_archives)==64
    expected_archives={str((args.fit_dir/name).resolve()):digest for name,digest in m['raw_output_sha256'].items()}
    assert {str(Path(path).resolve()):digest for path,digest in new_archives.items()}==expected_archives
    assert len(archives)==80;paths.extend(Path(path) for path in archives);paths=list(dict.fromkeys(paths));hashes={str(path):fit.sha(path) for path in paths}
    for path,digest in m['input_sha256'].items():assert hashes[path]==digest
    for name,digest in m['output_fit_sha256'].items():assert hashes[str(args.fit_dir/name)]==digest
    for path,digest in archives.items():assert hashes[path]==digest
    if args.output_dir.exists() and any(args.output_dir.iterdir()):raise ValueError('New empty timing outputdirectory required')
    args.output_dir.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    jobs=[(pair,fold,args.fit_dir,args.output_dir,m['output_fit_sha256'][f'{"_".join(names)}_fold{fold}_fit.npz']) for pair,names in enumerate(fit.coarse.PAIRS) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process,jobs))
    else:results=[process(job) for job in jobs]
    fit.write(args.output_dir/'summary.csv',[row for result in results for row in result['summary']]);fit.write(args.output_dir/'first_spike_summary.csv',[row for result in results for row in result['first']]);fit.write(args.output_dir/'bandwidths.csv',[result['bandwidth'] for result in results])
    for path,digest in hashes.items():assert fit.sha(path)==digest,path
    files=[value for result in results for value in result['files']]
    manifest=dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,files=files,output_csv_sha256={p.name:fit.sha(p) for p in args.output_dir.glob('*.csv')},elapsed_s=time.monotonic()-start,
        tau_s=TAUS_S,primary='5ms rawtrialjoint kernel forecast SS-2RS; RRaddedasMMD. Equalconditions/groups/within-groupinverseweights. RBF BEFORE averaging rawtrials;differentgroupsonlyRR/SS. Signedscoresretained, notms/accuracy/noisefloor.',
        bandwidth='All4time-scaleweightedmediansusingALLsixREALTRAINgroups BEFOREanyOUTERarchive. Currentandhistoricalrawparent re-evaluatedwithSAMEnewkerneldefinition; oldcollapsed-meanRBFnotmixed.',
        first_spike='FirstPOST-eventspikeCDF acrossobservedunit×trial, including nospike as+infinity. SpontaneousspikesmakeitNOTvisualresponseonsetlatency. 0<=t<500ms; eightfixedCDFthresholds with1e-12snumericaltie tolerance; no arbitraryreal/simunitmatching.',
        scope='All16cases/4finalvariants2graphs+32cachedhistoricalgraphs; selectedaliasesonlyinnerchoice. No extra network/refit/OUTERselection. Previouslyexploredfolds/parentusedallsixTRAIN/repeatedgraphs/unknowncellidentity limitmechanismclaims.',
        rows=dict(cases=16,final_new_graphs=128,historical_graphs=32,summary=sum(len(r['summary']) for r in results),first_summary=sum(len(r['first']) for r in results)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',elapsed_s=manifest['elapsed_s'])),flush=True)


if __name__=='__main__':main()
