"""Raw-trial timing diagnostics for the frozen charge-balanced resource round.

No model runs or selection. All four REAL TRAIN bandwidths are prepared before
opening OUTER raw events. Historical controls use the identical score definition.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import wasserstein_distance

import mechanistic_factorial_experiment as experiment
import mechanistic_factorial_score as scoring
import mechanistic_factorial_timing_report as helpers

fit=experiment.fit
lif=experiment.lif
FIT_DIR=lif.ROOT/'results/simulation_network/mechanistic_resourcebalance'
OUT=lif.ROOT/'results/mechanistic_resourcebalance_timing'
TAUS_S=scoring.TAUS_S
FIRST_THRESHOLDS_S=helpers.FIRST_THRESHOLDS_S
MODELS=('historical_current','historical_condition','weak_control','resource_selected')


def load_metadata(path,digest):
    if fit.sha(path)!=digest:raise AssertionError('Completed fit changed')
    keys=('pair','fold','area','parameters_json','variant_names','archive_paths','archive_sha256',
        'selected_variant_index','selected_candidate_index','mat_sources_json','readout_indices',
        'train_rows','test_rows','sim_conditions','sim_groups','sim_weights','real_conditions','real_groups','real_weights',
        'historical_current_archive_path','historical_current_archive_sha256',
        'historical_condition_archive_path','historical_condition_archive_sha256',
        'weak_control_parent_archive_path','weak_control_parent_archive_sha256',
        'final_train_relative_eligible','final_train_absolute_rate_closure_pass')
    with np.load(path,allow_pickle=False) as z:return {key:z[key].copy() for key in keys}


def cases(metadata):
    f=metadata
    new=[(str(name),Path(str(path)),str(digest),index) for index,(name,path,digest) in enumerate(zip(f['variant_names'],f['archive_paths'],f['archive_sha256']))]
    assert tuple(str(x) for x in f['variant_names'])==('weak_control','resource_selected')
    assert int(f['selected_variant_index'])==1
    return [('historical_current',Path(str(f['historical_current_archive_path'])),str(f['historical_current_archive_sha256']),-1),*new,
        ('historical_condition',Path(str(f['historical_condition_archive_path'])),str(f['historical_condition_archive_sha256']),-1)]


def process(job):
    pair_index,fold,fit_dir,out,digest=job;names=fit.coarse.PAIRS[pair_index];tag='_'.join(names)
    f=load_metadata(fit_dir/f'{tag}_fold{fold}_fit.npz',digest)
    raw=scoring.real_population_events(names);test=np.isin(raw['group'],fit.coarse.FOLDS[fold]);train=~test
    np.testing.assert_array_equal(raw['source_rows'][test],f['test_rows']);np.testing.assert_array_equal(raw['source_rows'][train],f['train_rows'])
    assert raw['sources']==json.loads(f['mat_sources_json'].item())
    real_train=scoring.subset_recordings(raw,train);real_test=scoring.subset_recordings(raw,test)
    # Freeze all bandwidths before reading any simulated OUTER event archive.
    bandwidth=scoring.prepare_bandwidth(real_train['measures'],real_train['condition'],real_train['group'],real_train['weights'],taus_s=TAUS_S,required_conditions=np.arange(96))
    reference=scoring.prepare_reference(real_test['measures'],real_test['condition'],real_test['group'],real_test['weights'],bandwidth,np.arange(96))
    design=fit.real_data(names);first,counts=helpers.real_first_and_counts(names,design)
    actual=helpers.first_statistics(first[test],counts[test],f['area'],helpers.balanced_weights(real_test['condition'],real_test['group'],real_test['weights']))
    simweights=helpers.balanced_weights(f['sim_conditions'],f['sim_groups'],f['sim_weights'])
    p=lif.Parameters(**json.loads(f['parameters_json'].item()));summary=[];condition_rows=[];first_rows=[];comparison=[]
    for model,archive_path,archive_sha,index in cases(f):
        if fit.sha(archive_path)!=archive_sha:raise AssertionError('Raw archive changed')
        with np.load(archive_path,allow_pickle=False) as archive:
            for graph in range(2):
                prefix=f'outer_graph{graph}_';result=experiment.restore_result(archive,p,prefix)
                network_area=archive[prefix+'network_area'];readout=archive[prefix+'network_readout_indices']
                np.testing.assert_array_equal(readout,f['readout_indices']);np.testing.assert_array_equal(network_area[readout],f['area'])
                measures=scoring.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],192,network_area,readout,tuple(np.bincount(f['area'],minlength=2)))
                report=scoring.score(reference,measures,f['sim_conditions'],f['sim_groups'],f['sim_weights'])
                context=dict(pair='/'.join(names),fold=fold,model=model,variant_index=index,graph_index=graph,
                    selected_candidate_index=int(f['selected_candidate_index']),
                    final_train_relative_eligible=bool(f['final_train_relative_eligible'][index]) if index>=0 else '',
                    final_train_absolute_rate_closed=bool(f['final_train_absolute_rate_closure_pass'][index]) if index>=0 else '')
                summary.extend(dict(context,**row) for row in report['summary_rows']);condition_rows.extend(dict(context,**row) for row in report['condition_rows'])
                sf,sc=helpers.first_and_counts(result,192,len(f['area']));generated=helpers.first_statistics(sf,sc,f['area'],simweights)
                for r,s in zip(actual,generated):
                    comparison.append(dict(context,area=r['area'],first_spike_cdf_mae=float(np.mean(abs(r['cdf']-s['cdf']))),
                        real_no_spike_probability=r['no_spike'],sim_no_spike_probability=s['no_spike'],no_spike_abs_error=abs(r['no_spike']-s['no_spike']),
                        unit_mean_count_w1=float(wasserstein_distance(r['unit_mean_count'],s['unit_mean_count']))))
                    for threshold,rcdf,scdf in zip(FIRST_THRESHOLDS_S,r['cdf'],s['cdf']):
                        first_rows.append(dict(context,area=r['area'],threshold_s=float(threshold),real_cdf=float(rcdf),sim_cdf=float(scdf)))
    files=[]
    for suffix,rows in (('condition_kernel',condition_rows),('first_spike_cdf',first_rows)):
        output=out/f'{tag}_fold{fold}_{suffix}.csv';fit.write(output,rows);files.append(dict(file=output.name,sha256=fit.sha(output)))
    print(json.dumps(dict(status='resourcebalance_timing_complete',pair='/'.join(names),fold=fold)),flush=True)
    return dict(summary=summary,first=comparison,bandwidth=dict(pair='/'.join(names),fold=fold,**bandwidth),files=files)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--fit-dir',type=Path,default=FIT_DIR);parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2);parser.add_argument('--check-only',action='store_true');args=parser.parse_args();helpers.checks()
    if args.check_only:print('Rawtrial weighting/readout/first-spike checks PASS; no final outputs read.');return
    mp=args.fit_dir/'manifest.json';m=json.loads(mp.read_text());assert m['status']=='complete' and m['rows']['fits']==16
    expected={f'{"_".join(names)}_fold{fold}_fit.npz' for names in fit.coarse.PAIRS for fold in range(4)}
    assert set(m['output_fit_sha256'])==expected and len(m['raw_output_sha256'])==32 and len(m['inner_output_sha256'])==64
    paths=[Path(__file__),Path(scoring.__file__),Path(experiment.__file__),Path(helpers.__file__),mp]
    paths.extend(Path(name) for name in m['input_sha256']);paths.extend(args.fit_dir/name for name in expected)
    archives={};new_archives={}
    for name in expected:
        f=load_metadata(args.fit_dir/name,m['output_fit_sha256'][name]);new_archives.update({str(path):str(digest) for path,digest in zip(f['archive_paths'],f['archive_sha256'])})
        for _,path,digest,_ in cases(f):archives[str(path)]=digest
        archives[str(f['weak_control_parent_archive_path'])]=str(f['weak_control_parent_archive_sha256'])
    assert len(new_archives)==32
    expected_archives={str((args.fit_dir/name).resolve()):digest for name,digest in m['raw_output_sha256'].items()}
    assert {str(Path(path).resolve()):digest for path,digest in new_archives.items()}==expected_archives
    # Some historical selections equal current/condition: unique archive count varies.
    paths.extend(Path(path) for path in archives);paths=list(dict.fromkeys(paths));hashes={str(path):fit.sha(path) for path in paths}
    for path,digest in m['input_sha256'].items():assert hashes[path]==digest
    for name,digest in m['output_fit_sha256'].items():assert hashes[str(args.fit_dir/name)]==digest
    for path,digest in archives.items():assert hashes[path]==digest
    if args.output_dir.exists() and any(args.output_dir.iterdir()):raise ValueError('New empty timing output directory required')
    args.output_dir.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    jobs=[(pair,fold,args.fit_dir,args.output_dir,m['output_fit_sha256'][f'{"_".join(names)}_fold{fold}_fit.npz']) for pair,names in enumerate(fit.coarse.PAIRS) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:results=list(pool.map(process,jobs))
    else:results=[process(job) for job in jobs]
    fit.write(args.output_dir/'summary.csv',[row for result in results for row in result['summary']]);fit.write(args.output_dir/'first_spike_summary.csv',[row for result in results for row in result['first']]);fit.write(args.output_dir/'bandwidths.csv',[result['bandwidth'] for result in results])
    for path,digest in hashes.items():assert fit.sha(path)==digest,path
    files=[value for result in results for value in result['files']]
    manifest=dict(status='complete',script_sha256=fit.sha(__file__),input_sha256=hashes,files=files,output_csv_sha256={p.name:fit.sha(p) for p in args.output_dir.glob('*.csv')},elapsed_s=time.monotonic()-start,
        tau_s=TAUS_S,models=MODELS,
        primary='5ms raw-trial joint RBF forecast SS-2RS; RR added as signed descriptive MMD. Equal condition/group mass and inverse-row within-group weights. RBF before averaging; RR/SS different groups only. Not ms, accuracy or a noise floor.',
        bandwidth='All four weighted medians from six REAL TRAIN groups, before simulated OUTER archives. Historical controls rescored identically. No evaluation bandwidth fitting.',
        first_spike='Observed unit x trial first POST-event spike, no spike=infinity. Eight fixed CDF thresholds with 1e-12s numerical tie tolerance, 0<=t<500ms. Includes spontaneous firing; not visual response latency or paired real/synthetic-cell accuracy.',
        scope='Two physically new variants and two explicit frozen historical controls. No additional simulation/refit/OUTER choice. Condition/state/circuit choices inherited; resource u selected inside TRAIN with frozen profile-only charge gains. Previously explored folds: conditional exploratory comparison.',
        rows=dict(cases=16,final_new_graphs=64,historical_graphs=64,summary=sum(len(r['summary']) for r in results),first_summary=sum(len(r['first']) for r in results)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',elapsed_s=manifest['elapsed_s'])),flush=True)


if __name__=='__main__':main()
