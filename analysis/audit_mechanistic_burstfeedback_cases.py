"""Independent burst-feedback INNER choice, TRAIN gate and final linkage."""
import json
from pathlib import Path

import numpy as np

import audit_mechanistic_burstfeedback as raw
from audit_mechanistic_firstlatency_cases import csv_check
from audit_mechanistic_adaptation import sha,close,exact
from audit_mechanistic_crossarea import read_result,rebin,curve

ROOT=raw.ROOT
OUT=raw.OUT


def record_for(path):
    path=Path(path);cache=OUT/(path.parent.name+'_'+path.stem+'_audit.json');r=json.loads(cache.read_text())
    assert r['all_checks_passed'] and r['sha256']==sha(path) and r['audit_script_sha256']==sha(raw.__file__)
    assert r['journal_sha256']==sha(path.with_name(path.name.replace('_raw.npz','_journal.json')))
    return r,cache


def cached_control(ctx,stage):
    p=ctx['p'];area=ctx['saved']['area'];nobs=len(area)
    mask,conditions,groups,weights,stem,ntrials=raw.stage_data(ctx,stage)
    counts=[];fine=[];firsts=[];cdfs=[];windows=[];clusters=[];reports=[]
    with np.load(ctx['parent_archive'],allow_pickle=False) as z:
        for graph in (0,1):
            r=read_result(z,p,f'{stem}{graph}_');count=rebin(r,p,nobs,.01);counts.append(count);fine.append(rebin(r,p,nobs,.005))
            sf,_=raw.first.event_first(r,nobs);firsts.append(sf);balanced=raw.first.weights(conditions,groups,weights)
            cdfs.append(raw.first.cdf(sf,area,balanced));short=raw.event_windows(r,p,nobs);windows.append(short)
            clusters.append(raw.cluster_profile(short,area,balanced));network=raw.network_for(ctx,stage,graph)
            measure=raw.first.timing.population_measures_from_events(r['spike_time_s'],r['spike_trial'],r['spike_unit'],ntrials,network['area'],network['readout_indices'],tuple(network['observed_counts']))
            reports.append(raw.first.scoring.score(ctx['refs'][stage],measure,conditions,groups,weights))
    row,_,_=raw.summarize(counts,cdfs,clusters,reports,ctx,stage,conditions,groups,weights)
    return dict(row=row,counts10ms=np.asarray(counts),counts5ms=np.asarray(fine),first_times_s=np.asarray(firsts),first_cdf=np.asarray(cdfs),
                baseline_unit_rates_hz=np.asarray([c[:,:25].sum((0,1))/len(c)/.25 for c in counts]),short_window_counts=np.asarray(windows),
                cluster_profile=np.asarray(clusters),reports=reports)


def outer_check(actual,count,cdf,cluster,report,ctx,graph):
    data=ctx['data'];mask=ctx['test'];area=data['area'];weights=ctx['saved']['sim_weights']
    expected={k:v for k,v in raw.first.first_metrics(cdf[None],ctx['real_cdf']['outer']).items() if not k.startswith('graph_')}
    shape=raw.first.physics.independent_shape(count[None],data['binned_counts'][mask],area,weights,data['weights'][mask])
    expected.update({k:shape[k] for k in ('shape_valid','peak_amplitude_error','peak_time_error_ms','postpeak_error')})
    expected.update({k:v for k,v in raw.cluster_metrics(cluster[None],ctx['real_cluster']['outer']).items() if not k.startswith('graph_')})
    stats=raw.dispersion(count,ctx['saved']['sim_conditions'],ctx['saved']['sim_groups'],weights,area)
    truth=raw.dispersion(data['binned_counts'][mask],data['condition'][mask],data['group'][mask],data['weights'][mask],area)
    dep=raw.first.weak_audit.covariance_metrics(stats['covariance'],truth['covariance'])
    expected.update(pair='/'.join(ctx['names']),fold=ctx['fold'],graph_index=graph,graph_seed=int(ctx['saved']['test_graph_seeds'][graph]),
                    kernel_score=report['score'],mmd=report['mmd'],covariance_error=dep['covariance_error'],real_cross_r=dep['real_cross_r'],sim_cross_r=dep['cross_r'],
                    fano_distribution_w1=raw.fano_w1(truth['fano'],stats['fano'],area),
                    cross_covariance_real=truth['covariance'][0,1],cross_covariance_sim=stats['covariance'][0,1])
    actualcurve=curve(data['binned_counts'][mask],area,data['weights'][mask]);simcurve=curve(count,area,weights)
    expected['area_psth_rmse_hz']=float(np.sqrt(np.mean((actualcurve[25:]-simcurve[25:])**2)))
    raw.first.compare(actual,expected,'independent per-graph OUTER row')


def main():
    import mechanistic_burstfeedback_experiment as experiment
    folder=experiment.OUT;manifest=json.loads((folder/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['actual_network_runs']==192 and manifest['script_sha256']==sha(experiment.__file__)
    records=[];record_paths=[];cases=[];control_paths=[]
    tables={k:[] for k in ('inner_candidates','provisional_training','final_training','outer_metrics','selection')}
    defs=[dict(name=f'b{jump:g}',feedback_jump_pa=jump) for jump in (0.,50.,100.,150.)]
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            path=folder/f'{"_".join(names)}_fold{fold}_fit.npz';assert sha(path)==manifest['output_fit_sha256'][path.name]
            jp=path.with_name(path.name.replace('_fit.npz','_journal.json'));journal=json.loads(jp.read_text());assert journal['output_sha256']==sha(path)
            ctx=raw.context(pair,fold,experiment);assert journal['provenance']==experiment.checkpoint_provenance(ctx['prior_path'])
            control_train=cached_control(ctx,'train');control_outer=cached_control(ctx,'outer');control_paths.append(ctx['parent_archive'])
            with np.load(path,allow_pickle=False) as f,np.load(ctx['prior_path'],allow_pickle=False) as parent:
                for key in ('area','readout_indices','train_rows','test_rows','inner_fit_rows','inner_val_rows','inner_fit_groups','inner_val_groups',
                            'real_counts5ms','real_conditions','real_groups','real_weights','sim_conditions','sim_groups','sim_weights',
                            'real_train_counts','real_train_conditions','real_train_groups','real_train_weights','sim_train_conditions','sim_train_groups','sim_train_weights',
                            'parameters_json','mechanism_json','pulses_by_area_json','arrival_s','rise_tau_s','parent_currents','parent_regional_parameters'):
                    exact(f[key],parent[key],'frozen firstlatency parent '+key)
                assert str(f['parent_firstlatency_fit_path'])==str(ctx['prior_path']) and str(f['parent_firstlatency_fit_sha256'])==sha(ctx['prior_path'])
                assert str(f['control_parent_archive_path'])==str(ctx['parent_archive']) and str(f['control_parent_archive_sha256'])==sha(ctx['parent_archive'])
                exact(f['archive_is_cached'],[True,False],'cached/fresh OUTER identity')
                exact(f['variant_names'],['firstlatency_control','burst_selected'],'reference/final variants')
                exact(f['inner_simulation_seeds'],ctx['saved']['training_seeds']+89000001,'new paired INNER RNG streams')
                assert json.loads(f['inner_settings_json'].item())==defs
                inner=[]
                for i,(name,digest) in enumerate(zip(f['inner_archive_paths'],f['inner_archive_sha256'])):
                    assert sha(str(name))==str(digest);record,cache=record_for(str(name))
                    assert record['stage']=='inner' and record['setting']==defs[i]
                    inner.append(record);records.append(record);record_paths.append(cache)
                assert len(inner)==4
                rows,pi,failed=raw.choose([dict(r['row'],setting=d['name'],feedback_jump_pa=d['feedback_jump_pa']) for r,d in zip(inner,defs)],ctx['targets']['inner']['rates'])
                for got,want in zip(json.loads(f['inner_statistics_json'].item()),rows):raw.first.compare(got,want,'independent INNER selection')
                assert int(f['provisional_candidate_index'])==pi and str(f['provisional_candidate'])==defs[pi]['name'] and bool(f['no_eligible_candidate'])==failed
                exact(f['inner_candidate_eligible'],[r['eligible'] for r in rows],'INNER flags')
                close(f['inner_candidate_first_early_mae'],[r['first_early_mae'] for r in rows],'INNER primary values')
                trainpath=Path(str(f['provisional_train_archive_path']));assert str(f['provisional_train_archive_sha256'])==sha(trainpath)
                train,cache=record_for(trainpath);assert train['stage']=='train' and train['setting']==defs[pi]
                records.append(train);record_paths.append(cache)
                gate,gi,gf=raw.choose([control_train['row'],dict(train['row'],setting=defs[pi]['name'],feedback_jump_pa=defs[pi]['feedback_jump_pa'])],ctx['targets']['full']['rates'])
                required=pi!=0;delta=gate[0]['first_early_mae']-gate[1]['first_early_mae'];improved=delta>1e-10
                promoted=bool(required and gi==1 and improved);fi=pi if promoted else 0
                assert bool(f['promotion_required'])==required and bool(f['promotion_pass'])==promoted and bool(f['promotion_failed'])==bool(required and not promoted)
                assert bool(f['promotion_primary_improved'])==improved and bool(f['promotion_gate_no_eligible'])==gf
                close(f['promotion_primary_delta'],delta,'full TRAIN strict improvement threshold')
                for got,want in zip(json.loads(f['promotion_statistics_json'].item()),gate):raw.first.compare(got,want,'full TRAIN promotion guards')
                raw.first.compare(json.loads(f['provisional_training_statistics_json'].item()),gate[1],'provisional TRAIN stats')
                assert int(f['selected_candidate_index'])==fi and str(f['selected_candidate'])==defs[fi]['name']
                close(f['feedback_jump_pa'],[0.,defs[fi]['feedback_jump_pa']],'final selected feedback')
                outerpath=Path(str(f['final_outer_archive_path']));assert str(f['final_outer_archive_sha256'])==sha(outerpath)
                outer,cache=record_for(outerpath);assert outer['stage']=='outer' and outer['setting']==defs[fi]
                records.append(outer);record_paths.append(cache)
                expected_train_path=trainpath if promoted or not required else ctx['parent_archive']
                source='provisional_promoted' if promoted else ('provisional_off_replay' if not required else 'cached_parent_gate_fallback')
                assert str(f['final_train_archive_path'])==str(expected_train_path) and str(f['final_train_archive_sha256'])==sha(expected_train_path)
                assert str(f['final_train_source'])==source and bool(f['final_train_is_cached'])==(required and not promoted)
                exact(f['final_train_archive_prefixes'],['train_graph0_','train_graph1_'],'TRAIN source prefixes')
                selected_train_row=gate[1] if promoted or not required else gate[0]
                final_train=[gate[0],selected_train_row]
                for got,want in zip(json.loads(f['final_training_statistics_json'].item()),final_train):raw.first.compare(got,want,'effective final TRAIN metrics')
                exact(f['final_train_relative_eligible'],[r['eligible'] for r in final_train],'effective final TRAIN eligibility')
                exact(f['final_train_absolute_rate_closure_pass'],[r['absolute_rate_closure_pass'] for r in final_train],'effective absolute rate closure')
                assert str(f['archive_paths'][0])==str(ctx['parent_archive']) and str(f['archive_paths'][1])==str(outerpath)
                with np.load(trainpath,allow_pickle=False) as provisional,np.load(outerpath,allow_pickle=False) as selected:
                    exact(f['provisional_train_counts'],provisional['counts10ms'],'provisional separately retained')
                    selected_arrays={key:provisional[key] for key in ('counts10ms','first_times_s','first_cdf','baseline_unit_rates_hz','short_window_counts','cluster_profile')} if promoted or not required else control_train
                    exact(f['all_train_counts'][0],control_train['counts10ms'],'cached TRAIN counts')
                    exact(f['all_train_counts'][1],selected_arrays['counts10ms'],'effective final TRAIN counts')
                    exact(f['all_sim_counts5ms'][0],control_outer['counts5ms'],'cached OUTER counts')
                    exact(f['all_sim_counts5ms'][1],selected['counts5ms'],'actual OUTER counts')
                    exact(f['sim_counts5ms'],f['all_sim_counts5ms'][1],'selected OUTER alias')
                    for key in ('first_times_s','first_cdf','baseline_unit_rates_hz','short_window_counts','cluster_profile'):
                        close(f['all_training_'+key][0],control_train[key],'cached TRAIN '+key)
                        close(f['all_training_'+key][1],selected_arrays[key],'effective TRAIN '+key)
                        close(f['all_outer_'+key][0],control_outer[key],'cached OUTER '+key)
                        close(f['all_outer_'+key][1],selected[key],'selected OUTER '+key)
                    close(f['outer_real_first_cdf'],ctx['real_cdf']['outer'],'OUTER MAT first reference')
                    close(f['outer_real_cluster_profile'],ctx['real_cluster']['outer'],'OUTER MAT cluster reference')
                    new_rows=json.loads(selected['outer_metrics_json'].item())
                    for index in (0,1):
                        for graph in (0,1):
                            actual=journal['result']['outer'][2*index+graph]
                            fine=f['all_sim_counts5ms'][index,graph];count=fine.reshape(192,75,2,len(f['area'])).sum(2)
                            report=control_outer['reports'][graph] if index==0 else json.loads(selected['kernel_reports_json'].item())[graph]
                            outer_check(actual,count,f['all_outer_first_cdf'][index,graph],f['all_outer_cluster_profile'][index,graph],report,ctx,graph)
                            if index==1:outer_check(new_rows[graph],count,f['all_outer_first_cdf'][index,graph],f['all_outer_cluster_profile'][index,graph],report,ctx,graph)
                            assert actual['archive_is_cached']==(index==0) and actual['promotion_pass']==promoted
                            close(actual['provisional_feedback_jump_pa'],defs[pi]['feedback_jump_pa'],'outer provisional label')
                            close(actual['final_feedback_jump_pa'],defs[fi]['feedback_jump_pa'],'outer actual label')
                choice=dict(pair='/'.join(names),fold=fold,provisional_candidate=defs[pi]['name'],provisional_candidate_index=pi,selected_candidate=defs[fi]['name'],selected_candidate_index=fi,
                            provisional_feedback_jump_pa=defs[pi]['feedback_jump_pa'],final_feedback_jump_pa=defs[fi]['feedback_jump_pa'],promotion_required=required,promotion_pass=promoted,
                            promotion_primary_delta=delta,promotion_primary_improved=improved,final_train_source=source,no_eligible_candidate=failed,
                            inner_first_early_mae=rows[pi]['first_early_mae'],inner_control_first_early_mae=rows[0]['first_early_mae'],final_train_relative_eligible=selected_train_row['eligible'])
                result=journal['result'];raw.first.compare(result['choice'],choice,'choice CSV source')
                for got,want in zip(result['inner_candidates'],rows):raw.first.compare(got,want,'INNER CSV source')
                raw.first.compare(result['provisional_training'][0],gate[1],'provisional CSV source')
                for got,want in zip(result['final_training'],final_train):raw.first.compare(got,want,'effective final TRAIN CSV source')
                for key,csvname in (('inner_candidates','inner_candidates'),('provisional_training','provisional_training'),('final_training','final_training'),('outer','outer_metrics')):tables[csvname].extend(result[key])
                tables['selection'].append(result['choice']);cases.append(choice)
    assert len(records)==96 and len(control_paths)==16 and sum(r['physical_runs'] for r in records)==192
    for name,rows in tables.items():csv_check(folder/f'{name}.csv',rows)
    inputs=dict(manifest['input_sha256']);inputs[str(folder/'manifest.json')]=sha(folder/'manifest.json')
    for field in ('output_fit_sha256','inner_output_sha256','provisional_train_output_sha256','raw_output_sha256'):
        for name,digest in manifest[field].items():
            path=folder/name;assert sha(path)==digest;inputs[str(path)]=digest
            jp=path.with_name(path.name.replace('_raw.npz','_journal.json').replace('_fit.npz','_journal.json'));inputs[str(jp)]=sha(jp)
    for name,digest in inputs.items():assert sha(name)==digest,name
    sources={str(Path(__file__)):sha(__file__),str(Path(raw.__file__)):sha(raw.__file__)}
    for name in inputs:
        if Path(name).suffix=='.py':sources[name]=sha(name)
    result=dict(all_checks_passed=True,fits=16,inner_archives=64,provisional_train_archives=16,selected_outer_archives=16,raw_archives=96,actual_network_runs=192,
                cached_control_archives=16,physical_runs=192,feedback_reconstructions=192,noop_replay_runs=sum(r['noop_replay_runs'] for r in records),
                paired_stream_equalities=sum(r['paired_stream_equalities'] for r in records),events=sum(r['events'] for r in records),
                script_sha256=sha(__file__),raw_audit_script_sha256=sha(raw.__file__),source_sha256=sources,input_sha256=inputs,record_sha256={str(p):sha(p) for p in record_paths},
                cases=cases,csv_rows={k:len(v) for k,v in tables.items()},scope='All192 event-derived physical/feedback/current states and endpoints, original MAT first/window counts, frozen source/input network, exact OFF replay, all INNER/TRAIN guards and strict promotion/fallback before OUTER, effective cached/actual TRAIN provenance and five CSVs. No simulator calls.')
    (OUT/'final_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','input_sha256','record_sha256','cases')}),flush=True)


if __name__=='__main__':main()
