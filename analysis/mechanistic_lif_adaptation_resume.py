"""Resume interrupted frozen adaptation experiment without replacing completed fits.

The original experiment source and protocol remain unchanged. Missing families
are dispatched through its original process_job with only the family loop
restricted in memory; every seed, simulation budget, target and selector stays
identical. Final tables are reconstructed from the complete saved raw arrays.
"""
import argparse
import csv
from dataclasses import asdict
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import mechanistic_lif_adaptation as original

OUT=original.OUT


def expected_cases():
    for pair_index,names in enumerate(original.fit.coarse.PAIRS):
        for fold in range(4):
            for family in original.fit.FAMILIES:
                filename=f'{"_".join(names)}_fold{fold}_{family}_fit.npz'
                yield pair_index,fold,family,filename


def read_fit(path):
    with np.load(path) as source:
        return {key:source[key].copy() for key in source.files}


def validate_fit(d,pair_index,fold,family):
    names=original.fit.coarse.PAIRS[pair_index]
    if d['pair'].item()!='/'.join(names) or int(d['fold'])!=fold or d['family'].item()!=family:
        raise AssertionError('Case identity differs')
    if d['all_sim_counts5ms'].shape[:4]!=(5,2,192,150) or d['all_mechanism_train_counts'].shape[:4]!=(5,2,576,75):
        raise AssertionError('Incomplete saved arrays')
    parent=original.fit.OUT/f'{"_".join(names)}_fold{fold}_{family}_fit.npz'
    if d['parent_fit_sha256'].item()!=original.fit.sha(parent):raise AssertionError('Parent fit differs')
    selected=int(d['selected_mechanism_index'])
    np.testing.assert_array_equal(d['sim_counts5ms'],d['all_sim_counts5ms'][selected])
    np.testing.assert_array_equal(d['parent_counts5ms'],d['all_sim_counts5ms'][0])
    if json.loads(d['mechanism_json'].item())!=[asdict(m) for m in original.MECHANISMS]:
        raise AssertionError('Mechanism definitions differ')


def fast_simulated_isi(result,area):
    """Exact original interval counts with grouped sorting instead of mask scans."""
    keep=(result['spike_time_s']>=0)&(result['spike_time_s']<.5)
    times=result['spike_time_s'][keep]
    keys=result['spike_trial'][keep].astype(np.int64)*len(area)+result['spike_unit'][keep]
    order=np.argsort(keys,kind='stable');times=times[order];keys=keys[order]
    gap=np.diff(times);same=keys[1:]==keys[:-1];source_area=area[keys[1:]%len(area)]
    counts=np.zeros((2,5));denominator=np.zeros(2)
    for a in (0,1):
        selected=gap[same&(source_area==a)];denominator[a]=len(selected)
        counts[a]=[(selected<threshold-1e-12).sum() for threshold in (.001,.002,.005,.010,.020)]
    return counts,denominator


def reconstruct_fit(d,data,include_outer=True):
    """Mirror original aggregation using raw saved TRAIN and OUTER arrays only."""
    m=original;f=m.fit
    pair=d['pair'].item();fold=int(d['fold']);family=d['family'].item();area=d['area'];noise=d['frozen_noise'].item()
    target=d['target_training_rates'];contrast=d['target_training_contrast'];normalizer=d['contrast_normalization_post_hz']
    actual_stats=f.dispersion(d['real_train_counts'],d['real_train_conditions'],d['real_train_groups'],d['real_train_weights'],area)
    np.testing.assert_allclose(actual_stats['fano'],d['real_training_fano'],atol=1e-12,rtol=1e-12)
    rows=[]
    for index,mechanism in enumerate(m.MECHANISMS):
        counts=d['all_mechanism_train_counts'][index]
        stats=[f.dispersion(x,d['sim_train_conditions'],d['sim_train_groups'],d['sim_train_weights'],area) for x in counts]
        rates=np.array([f.area_rates(x,area,d['sim_train_weights']) for x in counts])
        contrasts=np.array([m.simulated_contrast(x,area,normalizer) for x in counts])
        np.testing.assert_allclose(rates,d['all_mechanism_rates'][index],atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(contrasts,d['all_mechanism_contrasts'][index],atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(np.array([s['fano'] for s in stats]),d['all_mechanism_fano'][index],atol=1e-12,rtol=1e-12,equal_nan=True)
        measured=rates.mean(0);error=abs(measured-target);currents=d['all_mechanism_currents'][index]
        row=dict(pair=pair,fold=fold,family=family,mechanism=mechanism.name,frozen_noise=noise,
                 rate_closure_pass=bool(np.all(error<=np.maximum(1.,.1*target))),
                 fano_valid=bool(all(np.all(np.isfinite(s['fano'])) for s in stats)),
                 training_fano_distance=float(np.mean([f.fano_distance(actual_stats,s,area) for s in stats])),
                 contrast_rmse=float(np.sqrt(np.mean((contrasts.mean(0)-contrast)**2))),
                 mean_relative_rate_error=float(np.mean(error/np.maximum(target,1.))),
                 target_contrast_cip=float(contrast[0]),target_contrast_v3a=float(contrast[1]),
                 fit_contrast_cip=float(contrasts.mean(0)[0]),fit_contrast_v3a=float(contrasts.mean(0)[1]))
        for k,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):
            row[f'target_{label}_hz']=float(target[k]);row[f'fit_{label}_hz']=float(measured[k])
        for k,label in enumerate(('baseline_cip','baseline_v3a','visual_cip','visual_v3a')):row[f'current_{label}_pa']=float(currents[k])
        rows.append(row)
    winner,failed=m.choose_mechanism(rows);selected=rows.index(winner)
    if selected!=int(d['selected_mechanism_index']) or failed!=bool(d['no_eligible_candidate']):
        raise AssertionError('Reconstructed selection differs')
    candidates=[dict(**row,selected=index==selected,no_eligible_candidate=failed) for index,row in enumerate(rows)]
    choice=dict(pair=pair,fold=fold,family=family,selected_mechanism=winner['mechanism'],frozen_noise=noise,
                no_eligible_candidate=failed,rate_closure_pass=winner['rate_closure_pass'],fano_valid=winner['fano_valid'],
                fano_guard_pass=winner['fano_guard_pass'],training_fano_distance=winner['training_fano_distance'],
                training_contrast_rmse=winner['contrast_rmse'],mean_relative_rate_error=winner['mean_relative_rate_error'])
    if not include_outer:return candidates,[],choice
    test=np.isin(data['source_rows'],d['test_rows'])
    np.testing.assert_array_equal(data['source_rows'][test],d['test_rows'])
    np.testing.assert_array_equal(data['fine_counts5ms'][test],d['real_counts5ms'])
    actual_isi=f.real_isi(data,test);actual_counts=d['real_counts5ms'].reshape(len(d['real_counts5ms']),75,2,len(area)).sum(2)
    real_c=m.contrast_target(data,test)
    heldout_real=(real_c['early_hz']-real_c['late_hz'])/np.maximum(normalizer,5.)
    outer=[]
    for index,mechanism in enumerate(m.MECHANISMS):
        for graph in range(2):
            counts=d['all_sim_counts5ms'][index,graph].reshape(192,75,2,len(area)).sum(2)
            result=dict(n_trials=np.asarray(192),spike_time_s=d[f'mechanism{index}_graph{graph}_spike_time_s'],
                        spike_trial=d[f'mechanism{index}_graph{graph}_spike_trial'],spike_unit=d[f'mechanism{index}_graph{graph}_spike_unit'])
            metric,_,_,_,_=f.evaluation(actual_counts,counts,area,d['real_conditions'],d['real_groups'],d['real_weights'],
                d['sim_conditions'],d['sim_groups'],d['sim_weights'],actual_isi,fast_simulated_isi(result,area))
            simulated_c=m.simulated_contrast(counts,area,normalizer)
            metric.update(heldout_contrast_rmse=float(np.sqrt(np.mean((simulated_c-heldout_real)**2))),
                          heldout_contrast_real_cip=float(heldout_real[0]),heldout_contrast_real_v3a=float(heldout_real[1]),
                          heldout_contrast_sim_cip=float(simulated_c[0]),heldout_contrast_sim_v3a=float(simulated_c[1]))
            row=dict(pair=pair,fold=fold,family=family,mechanism=mechanism.name,model=mechanism.name,selected=index==selected,
                     graph_index=graph,graph_seed=int(d['test_graph_seeds'][graph]),frozen_noise=noise,no_eligible_candidate=failed,**metric)
            outer.append(row)
            if index==selected:outer.append(dict(pair=pair,fold=fold,family=family,mechanism=mechanism.name,model='selected',selected=True,
                    graph_index=graph,graph_seed=int(d['test_graph_seeds'][graph]),frozen_noise=noise,no_eligible_candidate=failed,**metric))
    return candidates,outer,choice


def resume_job(job):
    pair_index,fold,out,missing=job
    expected=original.fit.FAMILIES
    original.fit.FAMILIES=tuple(missing)
    try:
        # Simulation seeds and all code inside each family are independent of
        # loop position. Restriction changes only which completed cases skip.
        result=original.process_job((pair_index,fold,out))
    finally:original.fit.FAMILIES=expected
    # A journal provides direct original-process aggregation to compare later.
    journal=out/'resume_recovery'/f'new_pair{pair_index}_fold{fold}.json'
    journal.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return len(missing)


def logged_choices(path):
    values={}
    if not path.exists():return values
    for line in path.read_text().splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        if all(k in r for k in ('pair','fold','family','selected_mechanism')):values[r['pair'],int(r['fold']),r['family']]=r
    return values


def compare_dict(actual,expected):
    if actual.keys()!=expected.keys():raise AssertionError('Aggregation field mismatch')
    for k in actual:
        if isinstance(actual[k],(int,float)) and not isinstance(actual[k],bool):
            if not np.isclose(actual[k],expected[k],atol=1e-12,rtol=1e-12):raise AssertionError('Aggregation mismatch:'+k)
        elif actual[k]!=expected[k]:raise AssertionError('Aggregation mismatch:'+k)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--output-dir',type=Path,default=OUT);args=parser.parse_args()
    out=args.output_dir;recovery=out/'resume_recovery';recovery.mkdir(parents=True,exist_ok=True)
    protocol=original.lif.ROOT/'simulation_network/mechanistic_adaptation_protocol_zh.md'
    paths=[Path(original.__file__),Path(original.lif.__file__),Path(original.fit.__file__),protocol,original.fit.OUT/'manifest.json']
    paths += [original.fit.OUT/filename for _,_,_,filename in expected_cases()]
    hashes={str(p):original.fit.sha(p) for p in paths};resume_hash=original.fit.sha(__file__)
    ancestor=json.loads((original.fit.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=original.fit.sha(original.fit.__file__):raise AssertionError('Parent source changed')
    for path,digest in ancestor['input_sha256'].items():
        if original.fit.sha(path)!=digest:raise AssertionError('Parent dependency changed')
    for filename,digest in ancestor['output_fit_sha256'].items():
        if hashes[str(original.fit.OUT/filename)]!=digest:raise AssertionError('Parent artifact changed')
    original.checks()
    initial={};jobs=[];data_cache={};old_choices=logged_choices(Path('/private/tmp/hailab_mechanistic_lif_adaptation.log'))
    for pair_index,names in enumerate(original.fit.coarse.PAIRS):
        data=original.fit.real_data(names);data_cache['/'.join(names)]=data
        if any(ancestor['mat_sha256'][k]!=v for k,v in data['sources'].items()):raise AssertionError('Recording changed')
        for fold in range(4):
            missing=[]
            for family in original.fit.FAMILIES:
                filename=f'{"_".join(names)}_fold{fold}_{family}_fit.npz';path=out/filename
                if path.exists():
                    d=read_fit(path);validate_fit(d,pair_index,fold,family)
                    _,_,choice=reconstruct_fit(d,data,include_outer=False)
                    if (choice['pair'],fold,family) in old_choices:compare_dict(choice,old_choices[choice['pair'],fold,family])
                    initial[filename]=original.fit.sha(path)
                else:missing.append(family)
            if missing:jobs.append((pair_index,fold,out,tuple(missing)))
    provenance=dict(status='resume_missing_only',original_script_sha256=hashes[str(Path(original.__file__))],
        protocol_sha256=hashes[str(protocol)],resume_source_sha256=resume_hash,input_sha256=hashes,
        initial_completed_fit_sha256=initial,initial_completed_count=len(initial),missing_count=sum(len(j[3]) for j in jobs),
        missing_jobs=[dict(pair_index=j[0],fold=j[1],families=j[3]) for j in jobs],
        semantics='Only original in-memory family loop restricted; original main/core/protocol files unchanged; completed NPZs not rewritten.')
    (out/'resume_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(dict(status='validated_resume',completed=len(initial),missing=provenance['missing_count'])),flush=True)
    if jobs:
        if args.workers>1:
            with ProcessPoolExecutor(max_workers=min(args.workers,3)) as pool:list(pool.map(resume_job,jobs))
        else:
            for job in jobs:resume_job(job)
    for filename,digest in initial.items():
        if original.fit.sha(out/filename)!=digest:raise AssertionError('Completed fit was overwritten')
    candidates=[];outer=[];choices=[]
    for pair_index,fold,family,filename in expected_cases():
        d=read_fit(out/filename);validate_fit(d,pair_index,fold,family)
        c,o,choice=reconstruct_fit(d,data_cache[d['pair'].item()]);candidates.extend(c);outer.extend(o);choices.append(choice)
    # Direct outputs of each newly executed original process_job must equal the
    # reconstructed rows, in order, to verify the recovery aggregation itself.
    compared=0
    for journal in recovery.glob('new_pair*_fold*.json'):
        direct=json.loads(journal.read_text())
        for key,rows in (('candidates',candidates),('outer',outer),('choices',choices)):
            by_case={}
            for row in rows:by_case.setdefault((row['pair'],row['fold'],row['family']),[]).append(row)
            grouped={}
            for row in direct[key]:grouped.setdefault((row['pair'],row['fold'],row['family']),[]).append(row)
            for identity,expected in grouped.items():
                actual=by_case[identity]
                if len(actual)!=len(expected):raise AssertionError('Direct original row count differs')
                for a,b in zip(actual,expected):compare_dict(a,b);compared+=1
    original.fit.write(out/'training_candidates.csv',candidates);original.fit.write(out/'outer_metrics.csv',outer);original.fit.write(out/'selection.csv',choices)
    excluded={'pair','fold','family','mechanism','model','selected','graph_index','graph_seed','frozen_noise','no_eligible_candidate'}
    keys=[k for k in outer[0] if k not in excluded];summary=[]
    for pair in [*('/'.join(n) for n in original.fit.coarse.PAIRS),'all']:
        for family in original.fit.FAMILIES:
            for model in [m.name for m in original.MECHANISMS]+['selected']:
                rows=[r for r in outer if (pair=='all' or r['pair']==pair) and r['family']==family and r['model']==model]
                summary.append(dict(pair=pair,family=family,model=model,no_eligible_fit_fraction=float(np.mean([r['no_eligible_candidate'] for r in rows])),
                                    **{k:float(np.mean([r[k] for r in rows])) for k in keys}))
    original.fit.write(out/'summary.csv',summary)
    for path in paths:
        if hashes[str(path)]!=original.fit.sha(path):raise AssertionError('Frozen source/protocol/input changed')
    if original.fit.sha(__file__)!=resume_hash:raise AssertionError('Resume source changed')
    # Evaluate the original manifest expression without executing its original
    # simulation/aggregation path, preserving all original scientific metadata.
    import ast
    tree=ast.parse(Path(original.__file__).read_text())
    main_function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    manifest_assignment=next(n for n in main_function.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='manifest' for t in n.targets))
    results=[dict(sources=d['sources']) for d in data_cache.values()]
    output_hashes={p.name:original.fit.sha(p) for p in sorted(out.glob('*_fit.npz'))}
    scope=dict(original.__dict__);scope.update(__file__=str(Path(original.__file__)),hashes=hashes,output_hashes=output_hashes,
                                               results=results,candidates=candidates,outer=outer,choices=choices)
    manifest=eval(compile(ast.Expression(manifest_assignment.value),str(Path(original.__file__)),'eval'),scope)
    manifest.update(resume_source_sha256=resume_hash,resume_entrypoint=str(Path(__file__).resolve()),
                    initial_completed_fit_sha256=initial,resume_provenance_sha256=original.fit.sha(out/'resume_provenance.json'),
                    resume_details=dict(initial_completed=len(initial),new_fits=provenance['missing_count'],
                                        initial_log_choices_checked=len(initial),direct_original_rows_compared=compared,
                                        completed_fit_hashes_preserved=True,scientific_protocol_unchanged=True,
                                        reconstructed_tables_from_all_raw_arrays=True))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',fits=len(output_hashes),new_fits=provenance['missing_count'],direct_rows_compared=compared)),flush=True)


if __name__=='__main__':main()
