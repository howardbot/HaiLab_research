"""Independent first-spike selection, cached-reference and endpoint linkage."""
import csv
import json
from pathlib import Path

import numpy as np

import audit_mechanistic_firstlatency as raw
from audit_mechanistic_adaptation import sha,close,exact
from audit_mechanistic_crossarea import read_result,rebin

ROOT=raw.ROOT
OUT=raw.OUT


def record_for(path):
    path=Path(path);cache=OUT/(path.parent.name+'_'+path.stem+'_audit.json');record=json.loads(cache.read_text())
    assert record['all_checks_passed'] and record['sha256']==sha(path) and record['audit_script_sha256']==sha(raw.__file__)
    assert record['journal_sha256']==sha(path.with_name(path.name.replace('_raw.npz','_journal.json')))
    return record,cache


def csv_check(path,expected):
    with path.open(newline='') as stream:actual=list(csv.DictReader(stream))
    assert len(actual)==len(expected),(path.name,len(actual),len(expected))
    for got,want in zip(actual,expected):
        for key,value in want.items():
            assert key in got,(path.name,key)
            if isinstance(value,list):
                # Fresh process returns hold NumPy guard arrays, whereas the
                # immutable JSON case journal stores lists. Both exact Python
                # serializations are accepted; metric values were checked above.
                assert got[key] in (str(value),str(np.asarray(value))),(path.name,key)
            elif isinstance(value,(dict,bool,str)):assert got[key]==str(value),(path.name,key)
            else:close(float(got[key]),value,path.name+'/'+key)


def cached_control(ctx):
    saved=ctx['saved'];p=ctx['p'];area=saved['area'];nu=len(area);answer={}
    with np.load(ctx['parent_archive'],allow_pickle=False) as z:
        for split in ('train','outer'):
            conditions=saved['sim_train_conditions' if split=='train' else 'sim_conditions']
            groups=saved['sim_train_groups' if split=='train' else 'sim_groups'];w=saved['sim_train_weights' if split=='train' else 'sim_weights']
            firsts=[];numbers=[];counts=[];fine=[];cdfs=[];reports=[]
            for graph in (0,1):
                result=read_result(z,p,f'{split}_graph{graph}_')
                first,number=raw.event_first(result,nu);firsts.append(first);numbers.append(number)
                counts.append(rebin(result,p,nu,.01));fine.append(rebin(result,p,nu,.005))
                cdfs.append(raw.cdf(first,area,raw.weights(conditions,groups,w)))
                network,_=raw.network_for(ctx['nets'][split][graph],ctx['balance'],0.)
                measures=raw.timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],len(conditions),network['area'],network['readout_indices'],tuple(network['observed_counts']))
                reports.append(raw.scoring.score(ctx['refs'][split],measures,conditions,groups,w))
            row,_,_=raw.summarize(counts,cdfs,reports,ctx,split,conditions,groups,w)
            answer[split]=dict(row=row,counts10ms=np.asarray(counts),counts5ms=np.asarray(fine),first_times_s=np.asarray(firsts),
                               first_unit_counts=np.asarray(numbers),first_cdf=np.asarray(cdfs),real_first_cdf=ctx['real_cdf'][split],
                               baseline_unit_rates_hz=np.array([c[:,:25].sum((0,1))/len(c)/.25 for c in counts]),reports=reports)
    return answer


def main():
    import mechanistic_firstlatency_experiment as experiment
    folder=experiment.OUT;manifest=json.loads((folder/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['actual_network_runs']==352
    assert manifest['script_sha256']==sha(experiment.__file__)
    records=[];record_paths=[];cases=[];cached_paths=[];tables={key:[] for key in ('inner_candidates','final_training','outer_metrics','selection')}
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            path=folder/f'{"_".join(names)}_fold{fold}_fit.npz';assert sha(path)==manifest['output_fit_sha256'][path.name]
            journal_path=path.with_name(path.name.replace('_fit.npz','_journal.json'));journal=json.loads(journal_path.read_text())
            assert journal['output_sha256']==sha(path)
            ctx=raw.context(pair,fold,experiment);assert journal['provenance']==experiment.checkpoint_provenance(ctx['prior_path'])
            control=cached_control(ctx);defs=raw.definitions()
            with np.load(path,allow_pickle=False) as f,np.load(ctx['prior_path'],allow_pickle=False) as parent:
                assert str(f['parent_resourcebalance_fit_path'])==str(ctx['prior_path']) and str(f['parent_resourcebalance_fit_sha256'])==sha(ctx['prior_path'])
                assert str(f['resource_control_parent_archive_path'])==str(ctx['parent_archive']) and str(f['resource_control_parent_archive_sha256'])==sha(ctx['parent_archive'])
                for key in ('area','readout_indices','train_rows','test_rows','inner_fit_rows','inner_val_rows','inner_fit_groups','inner_val_groups',
                            'real_counts5ms','real_conditions','real_groups','real_weights','sim_conditions','sim_groups','sim_weights',
                            'real_train_counts','real_train_conditions','real_train_groups','real_train_weights','sim_train_conditions','sim_train_groups','sim_train_weights'):
                    exact(f[key],parent[key],'frozen parent '+key)
                exact(f['archive_is_cached'],[True,False],'explicit cached/fresh status')
                exact(f['variant_names'],['resource_control','latency_selected'],'reference and actual offspring')
                exact(f['inner_simulation_seeds'],ctx['saved']['training_seeds']+88000001,'fresh paired inner seeds')
                exact(f['first_thresholds_s'],raw.THRESHOLDS,'fixed absolute CDF thresholds')
                assert json.loads(f['inner_settings_json'].item())==defs
                inner=[]
                for index,(name,digest) in enumerate(zip(f['inner_archive_paths'],f['inner_archive_sha256'])):
                    assert sha(str(name))==str(digest);record,cache=record_for(str(name));assert record['inner'] and record['setting']==defs[index]
                    inner.append(record);records.append(record);record_paths.append(cache)
                assert len(inner)==9
                rows,winner,failed=raw.choose([dict(r['rows']['inner'],setting=d['name'],**{k:v for k,v in d.items() if k!='name'}) for r,d in zip(inner,defs)],ctx['targets']['inner']['rates'])
                for actual,expected in zip(json.loads(f['inner_statistics_json'].item()),rows):raw.compare(actual,expected,'independent guard/choice')
                assert int(f['selected_candidate_index'])==winner and str(f['selected_candidate'])==defs[winner]['name'] and bool(f['no_eligible_candidate'])==failed
                exact(f['inner_candidate_eligible'],[row['eligible'] for row in rows],'all eligibility flags')
                close(f['inner_candidate_first_early_mae'],[row['first_early_mae'] for row in rows],'primary first objective')
                settings=[defs[0],defs[winner]];assert json.loads(f['variant_settings_json'].item())==settings
                exact(f['candidate_arrival_shift_s'],[d['arrival_shift_s'] for d in defs],'four separate lag arms')
                close(f['candidate_baseline_sd_pa'],[d['baseline_sd_pa'] for d in defs],'four spread arms')
                exact(f['arrival_shift_s'],[d['arrival_shift_s'] for d in settings],'selected shifts')
                close(f['baseline_sd_pa'],[d['baseline_sd_pa'] for d in settings],'selected spread')
                assert str(f['archive_paths'][0])==str(ctx['parent_archive']) and str(f['archive_sha256'][0])==sha(ctx['parent_archive'])
                cached_paths.append(ctx['parent_archive'])
                newpath=Path(str(f['archive_paths'][1]));assert str(f['archive_sha256'][1])==sha(newpath)
                final,cache=record_for(newpath);assert not final['inner'] and final['setting']==defs[winner]
                records.append(final);record_paths.append(cache)
                train_rows,_,_=raw.choose([control['train']['row'],final['rows']['train']],ctx['targets']['full']['rates'])
                for got,want in zip(json.loads(f['final_training_statistics_json'].item()),train_rows):raw.compare(got,want,'report-only final flags')
                for field in ('eligible','absolute_rate_closure_pass','relative_rate_guard_pass','fano_valid','fano_guard_pass','dependency_valid','shape_valid'):
                    exact(f['final_train_'+('relative_eligible' if field=='eligible' else field)],[r[field] for r in train_rows],'final report flag '+field)
                with np.load(newpath,allow_pickle=False) as z:
                    for split,public in (('train','training'),('outer','outer')):
                        exact(f['all_train_counts' if split=='train' else 'all_sim_counts5ms'][0],control[split]['counts10ms' if split=='train' else 'counts5ms'],'cached count linkage')
                        exact(f['all_train_counts' if split=='train' else 'all_sim_counts5ms'][1],z['train_counts10ms' if split=='train' else 'outer_counts5ms'],'fresh count linkage')
                        for key in ('first_times_s','first_unit_counts','first_cdf','real_first_cdf','baseline_unit_rates_hz'):
                            close(f['all_'+public+'_'+key][0],control[split][key],'cached first linkage '+key)
                            close(f['all_'+public+'_'+key][1],z[public+'_'+key],'fresh first linkage '+key)
                    exact(f['sim_counts5ms'],f['all_sim_counts5ms'][1],'selected alias')
                    outer=[]
                    new_outer=json.loads(z['outer_metrics_json'].item())
                    # Per-graph first/shape/score rows are checked after raw CDFs,
                    # not inferred from a graph-averaged summary.
                    for model_index,model in enumerate(('resource_control','latency_selected')):
                        for graph in (0,1):
                            cdfs=f['all_outer_first_cdf'][model_index,graph][None]
                            expected={key:value for key,value in raw.first_metrics(cdfs,ctx['real_cdf']['outer']).items() if not key.startswith('graph_')}
                            fine=f['all_sim_counts5ms'][model_index,graph];counts=fine.reshape(192,75,2,len(f['area'])).sum(2)
                            shape=raw.physics.independent_shape(counts[None],ctx['data']['binned_counts'][ctx['test']],f['area'],ctx['saved']['sim_weights'],ctx['data']['weights'][ctx['test']])
                            expected.update({k:shape[k] for k in ('shape_valid','peak_amplitude_error','peak_time_error_ms','postpeak_error')})
                            if model_index==0:report=control['outer']['reports'][graph]
                            else:report=json.loads(z['outer_kernel_reports_json'].item())[graph]
                            expected.update(kernel_score=report['score'],mmd=report['mmd'])
                            expected.update(pair='/'.join(names),fold=fold,graph_index=graph,graph_seed=int(ctx['saved']['test_graph_seeds'][graph]))
                            # Journal outer order is control graph0/1, selected graph0/1.
                            actual=journal['result']['outer'][model_index*2+graph];raw.compare(actual,expected,'per-graph OUTER metrics')
                            if model_index==1:raw.compare(new_outer[graph],expected,'new raw per-graph metrics')
                            assert actual['archive_is_cached']==(model_index==0) and actual['model']==model and actual['inner_choice_fixed']
                            assert actual['final_train_relative_eligible']==train_rows[model_index]['eligible']
                            outer.append(actual)
                choice=dict(pair='/'.join(names),fold=fold,selected_candidate=defs[winner]['name'],selected_candidate_index=winner,no_eligible_candidate=failed,
                            arrival_shift_cip_ms=1000*defs[winner]['arrival_shift_s'][0],arrival_shift_v3a_ms=1000*defs[winner]['arrival_shift_s'][1],baseline_sd_pa=defs[winner]['baseline_sd_pa'],
                            inner_first_early_mae=rows[winner]['first_early_mae'],inner_control_first_early_mae=rows[0]['first_early_mae'],final_selected_relative_eligible=train_rows[1]['eligible'])
                result=journal['result'];raw.compare(result['choice'],choice,'choice linkage')
                for got,want in zip(result['inner_candidates'],rows):raw.compare(got,dict(want,pair='/'.join(names),fold=fold),'INNER CSV source')
                for index,(got,want) in enumerate(zip(result['final_training'],train_rows)):raw.compare(got,dict(want,pair='/'.join(names),fold=fold,variant=('resource_control','latency_selected')[index]),'TRAIN CSV source')
                for field,target in (('inner_candidates','inner_candidates'),('final_training','final_training'),('outer','outer_metrics')):tables[target].extend(result[field])
                tables['selection'].append(result['choice'])
                cases.append(dict(pair='/'.join(names),fold=fold,selected_candidate=defs[winner]['name'],final_selected_relative_eligible=train_rows[1]['eligible'],no_eligible_candidate=failed))
    assert len(records)==160 and sum(r['inner'] for r in records)==144 and len(cached_paths)==16
    assert sum(r['physical_sample_runs'] for r in records)==82
    assert sum(r['shifted_first25_equalities'] for r in records)>=128
    for name,rows in tables.items():csv_check(folder/f'{name}.csv',rows)
    inputs=dict(manifest['input_sha256']);inputs[str(folder/'manifest.json')]=sha(folder/'manifest.json')
    for field in ('output_fit_sha256','inner_output_sha256','raw_output_sha256'):
        for name,digest in manifest[field].items():
            path=folder/name;assert sha(path)==digest;inputs[str(path)]=digest
            journal=path.with_name(path.name.replace('_raw.npz','_journal.json').replace('_fit.npz','_journal.json'));inputs[str(journal)]=sha(journal)
    for name,digest in inputs.items():assert sha(name)==digest,name
    sources={str(Path(__file__)):sha(__file__),str(Path(raw.__file__)):sha(raw.__file__)}
    for name in inputs:
        if Path(name).suffix=='.py':sources[name]=sha(name)
    result=dict(all_checks_passed=True,fits=16,inner_archives=144,final_archives=16,raw_archives=160,actual_network_runs=352,
                cached_control_archives=16,physical_sample_runs=82,noop_replay_runs=sum(r['noop_replay_runs'] for r in records),
                shifted_first25_equalities=sum(r['shifted_first25_equalities'] for r in records),script_sha256=sha(__file__),raw_audit_script_sha256=sha(raw.__file__),
                source_sha256=sources,input_sha256=inputs,record_sha256={str(p):sha(p) for p in record_paths},cases=cases,
                csv_rows={k:len(v) for k,v in tables.items()},scope='All raw first times/counts/CDFs, independent MAT clock, rank offsets/input profiles, endpoint statistics, margin guards/choices, cached reference linkage and sampled82 physical runs; no model reruns. All lag arms retain first25 and OFF finals replay full parent.')
    (OUT/'final_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','input_sha256','record_sha256','cases')}),flush=True)


if __name__=='__main__':main()
