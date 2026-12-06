"""Independent fast-burst calibration, matching, selection and source maps."""
import json
from pathlib import Path

import numpy as np

import audit_mechanistic_fastburst as raw
from audit_mechanistic_burstfeedback_cases import outer_check
from audit_mechanistic_firstlatency_cases import csv_check
from audit_mechanistic_adaptation import sha,close,exact
from audit_mechanistic_crossarea import read_result,rebin

ROOT=raw.ROOT
OUT=raw.OUT


def record_for(path):
    path=Path(path);cache=OUT/(path.parent.name+'_'+path.stem+'_audit.json');r=json.loads(cache.read_text())
    assert r['all_checks_passed'] and r['sha256']==sha(path) and r['audit_script_sha256']==sha(raw.__file__)
    assert r['journal_sha256']==sha(path.with_name(path.name.replace('_raw.npz','_journal.json')))
    return r,cache


def cached(ctx,stage):
    saved=ctx['saved'];p=ctx['p'];area=saved['area'];nu=len(area)
    _,condition,groups,weights,stem,n=raw.burst.stage_data(ctx,stage)
    path=ctx['parent_train_path' if stage=='train' else 'parent_outer_path']
    counts=[];fine=[];cdfs=[];clusters=[];reports=[];directs=[]
    with np.load(path,allow_pickle=False) as z:
        for graph in (0,1):
            result=read_result(z,p,f'{stem}{graph}_');net=raw.burst.network_for(ctx,stage,graph)
            counts.append(rebin(result,p,nu,.01));fine.append(rebin(result,p,nu,.005))
            first,_=raw.burst.first.event_first(result,nu);balanced=raw.burst.first.weights(condition,groups,weights)
            cdfs.append(raw.burst.first.cdf(first,area,balanced));clusters.append(raw.burst.cluster_profile(raw.burst.event_windows(result,p,nu),area,balanced))
            directs.append(raw.independent_report(result,net,condition,groups,weights,p))
            measure=raw.burst.first.timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],n,net['area'],net['readout_indices'],tuple(net['observed_counts']))
            reports.append(raw.burst.first.scoring.score(ctx['refs'][stage],measure,condition,groups,weights))
    row,_,_=raw.burst.summarize(counts,cdfs,clusters,reports,ctx,stage,condition,groups,weights);row.update(raw.metric_summary(directs,ctx['fast_real'][stage]))
    return dict(row=row,counts10ms=np.array(counts),counts5ms=np.array(fine),first_cdf=np.array(cdfs),cluster_profile=np.array(clusters),directs=directs,reports=reports)


def main():
    import mechanistic_fastburst_experiment as experiment
    audit_source_sha=sha(__file__)
    folder=experiment.OUT;m=json.loads((folder/'manifest.json').read_text());assert m['status']=='complete' and m['script_sha256']==sha(experiment.__file__)
    execution=json.loads((folder/'execution_provenance.json').read_text())
    assert execution['script_sha256']==m['script_sha256'] and execution['input_sha256']==m['input_sha256']
    cases=[];records={};record_paths={};tables={k:[] for k in ('inner_candidates','matching_probes','final_training','outer_metrics','selection')}
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            path=folder/f'{"_".join(names)}_fold{fold}_fit.npz';assert sha(path)==m['output_fit_sha256'][path.name]
            journal_path=path.with_name(path.name.replace('_fit.npz','_journal.json'));journal=json.loads(journal_path.read_text());assert journal['output_sha256']==sha(path)
            ctx=raw.context(pair,fold,experiment);assert journal['provenance']==experiment.checkpoint_provenance(ctx['prior_path'])
            control_train=cached(ctx,'train');control_outer=cached(ctx,'outer')
            with np.load(path,allow_pickle=False) as f,np.load(ctx['prior_path'],allow_pickle=False) as parent:
                for key in ('area','readout_indices','train_rows','test_rows','inner_fit_rows','inner_val_rows','inner_fit_groups','inner_val_groups',
                            'real_counts5ms','real_conditions','real_groups','real_weights','sim_conditions','sim_groups','sim_weights',
                            'real_train_counts','real_train_conditions','real_train_groups','real_train_weights','sim_train_conditions','sim_train_groups','sim_train_weights',
                            'parameters_json','mechanism_json','pulses_by_area_json','arrival_s','rise_tau_s'):
                    exact(f[key],parent[key],'frozen burst parent '+key)
                assert str(f['parent_burstfeedback_fit_path'])==str(ctx['prior_path']) and str(f['parent_burstfeedback_fit_sha256'])==sha(ctx['prior_path'])
                for split in ('train','outer'):
                    cp=ctx['parent_'+split+'_path'];assert str(f['control_'+split+'_archive_path'])==str(cp) and str(f['control_'+split+'_archive_sha256'])==sha(cp)
                close(f['inherited_feedback_jump_pa'],ctx['parent_feedback_jump_pa'],'actual inherited b')
                close(f['rate_tolerance_hz'],1.,'fixed matching tolerance');close(f['dc_bound_pa'],120.,'fixed DC bound');close(f['slope_floor_hz_per_pa'],.025,'fixed slope floor')
                assert json.loads(f['guard_margins_json'].item())==raw.MARGINS
                exact(f['inner_simulation_seeds'],ctx['saved']['training_seeds']+90000001,'new paired INNER seeds')
                inner={}
                for name,digest in zip(f['inner_archive_paths'],f['inner_archive_sha256']):
                    assert sha(str(name))==str(digest);r,cache=record_for(str(name));assert r['stage']=='inner'
                    inner[str(name)]=r;records[str(name)]=r;record_paths[str(name)]=cache
                controls=[r for r in inner.values() if r['setting']['name']=='inherited_control'];plusrows=[r for r in inner.values() if r['setting']['name']=='control_plus30']
                assert len(controls)==len(plusrows)==1;control=controls[0];plus=plusrows[0]
                exact(control['setting']['dc_offsets_pa'],[0.,0.],'control DC');exact(plus['setting']['dc_offsets_pa'],[30.,30.],'paired slope probe DC')
                close(control['setting']['feedback_jump_pa'],ctx['parent_feedback_jump_pa'],'inherited control feedback');close(plus['setting']['feedback_jump_pa'],ctx['parent_feedback_jump_pa'],'probe inherited feedback')
                control_rates=np.asarray(control['row']['observed_e_pre_rates_hz']);target=control_rates.mean(0)
                raw_slope=(np.asarray(plus['row']['observed_e_pre_rates_hz']).mean(0)-target)/30
                slope=np.where(np.isfinite(raw_slope),np.maximum(raw_slope,.025),.025)
                close(f['matching_control_target_e_pre_rates_hz'],target,'control mean-E target');close(f['matching_control_raw_slope_hz_per_pa'],raw_slope,'paired finite difference')
                close(f['matching_control_slope_hz_per_pa'],slope,'prespecified slope floor')
                doses=json.loads(f['matching_trajectories_json'].item());assert len(doses)==3
                selected_dose_rows=[];used={control['path'],plus['path']};matching_rows=[]
                for dose,expected_b in zip(doses,(300.,450.,600.)):
                    assert dose['feedback_jump_pa']==expected_b and 1<=len(dose['results'])<=3
                    assert len(dose['trajectory'])==len(dose['results'])
                    close(dose['target_e_pre_rates_hz'],target,'matching target frozen');close(dose['initial_slope_hz_per_pa'],slope,'matching initial slope')
                    offset=np.zeros(2);previous=None;evaluated=[]
                    for index,(value,trajectory) in enumerate(zip(dose['results'],dose['trajectory'])):
                        name=value['archive_path'];r=inner[name];used.add(name);assert value['archive_sha256']==r['sha256']
                        assert r['setting']==dict(name=f'b{expected_b:g}_probe{index}',feedback_jump_pa=expected_b,dc_offsets_pa=r['setting']['dc_offsets_pa'],probe_index=index)
                        close(r['setting']['dc_offsets_pa'],offset,'deterministic correction offset',atol=1e-9)
                        rates=np.asarray(r['row']['observed_e_pre_rates_hz']);mean=rates.mean(0);residual=mean-target
                        enriched=dict(r['row'],e_pre_rate_residual_hz=residual.tolist(),graph_e_pre_rate_residual_hz=(rates-control_rates).tolist())
                        raw.burst.first.compare(value['row'],enriched,'matching raw outcome + residual')
                        if previous is None:secant=np.full(2,np.nan);reliable=np.zeros(2,bool);used_slope=slope
                        else:
                            delta_offset=offset-previous[0];delta_rate=mean-previous[1]
                            secant=np.divide(delta_rate,delta_offset,out=np.full(2,np.nan),where=abs(delta_offset)>=1.)
                            reliable=np.isfinite(secant)&(secant>=.025)&(abs(delta_offset)>=1.)
                            used_slope=np.where(reliable,secant,slope)
                        proposal=raw.correction(offset,mean,target,used_slope);match=raw.matched(mean,target)
                        expected=dict(probe_index=index,dc_offsets_pa=offset,mean_e_pre_rates_hz=mean,residual_hz=residual,
                                      slope_hz_per_pa=used_slope,secant_reliable=reliable,proposed_dc_offsets_pa=proposal,matched=match)
                        raw.burst.first.compare(trajectory,expected,'calibration trajectory')
                        for a in (0,1):
                            if np.isfinite(secant[a]):close(trajectory['secant_hz_per_pa'][a],secant[a],'secant value')
                            else:assert trajectory['secant_hz_per_pa'][a] is None
                        evaluated.append(enriched);matching_rows.append(dict(pair='/'.join(names),fold=fold,dose_pa=expected_b,**enriched))
                        if index+1<len(dose['results']):assert not match and index<2 and not np.array_equal(proposal,offset),'matching stopped only by declared conditions'
                        else:assert match or index==2 or np.array_equal(proposal,offset),'matching did not terminate early'
                        previous=(offset.copy(),mean.copy());offset=proposal
                    selected=min(range(len(evaluated)),key=lambda i:raw.calibration_key(np.asarray(evaluated[i]['observed_e_pre_rates_hz']).mean(0),target,evaluated[i]['dc_offsets_pa'],i))
                    assert dose['selected_probe_index']==selected and dose['selected']['archive_path']==dose['results'][selected]['archive_path']
                    raw.burst.first.compare(dose['selected']['row'],evaluated[selected],'rate-only selected evaluated point')
                    selected_dose_rows.append(evaluated[selected])
                assert used==set(inner),'every actual probe belongs to declared calibration'
                base=dict(control['row'],e_pre_rate_residual_hz=[0.,0.],graph_e_pre_rate_residual_hz=np.zeros((2,2)).tolist())
                rows,chosen,selection_source=raw.choose([base,*selected_dose_rows],ctx['targets']['inner']['rates'])
                for got,want in zip(json.loads(f['inner_statistics_json'].item()),rows):raw.burst.first.compare(got,want,'independent diagnostic/eligible INNER choice')
                assert int(f['selected_candidate_index'])==chosen and str(f['selection_source'])==selection_source
                selected=rows[chosen];close(f['selected_dose_pa'],selected['feedback_jump_pa'],'fixed chosen dose');close(f['selected_dc_offsets_pa'],selected['dc_offsets_pa'],'frozen chosen INNER DC')
                finals={}
                for stage in ('train','outer'):
                    fp=Path(str(f['candidate_'+stage+'_archive_path']));assert str(f['candidate_'+stage+'_archive_sha256'])==sha(fp)
                    r,cache=record_for(fp);assert r['stage']==stage
                    close(r['setting']['feedback_jump_pa'],selected['feedback_jump_pa'],'same diagnostic dose at '+stage)
                    close(r['setting']['dc_offsets_pa'],selected['dc_offsets_pa'],'same frozen DC at '+stage)
                    records[str(fp)]=r;record_paths[str(fp)]=cache;finals[stage]=r
                control_rate=np.asarray(control_train['row']['observed_e_pre_rates_hz']);candidate_rate=np.asarray(finals['train']['row']['observed_e_pre_rates_hz'])
                control_train_row=dict(control_train['row'],e_pre_rate_residual_hz=[0.,0.])
                candidate_train_row=dict(finals['train']['row'],e_pre_rate_residual_hz=(candidate_rate.mean(0)-control_rate.mean(0)).tolist(),graph_e_pre_rate_residual_hz=(candidate_rate-control_rate).tolist())
                train_rows=raw.guarded([control_train_row,candidate_train_row],ctx['targets']['full']['rates'])
                for got,want in zip(json.loads(f['final_training_statistics_json'].item()),train_rows):raw.burst.first.compare(got,want,'full TRAIN qualification')
                promoted=bool(rows[chosen]['eligible'] and train_rows[1]['eligible'])
                assert bool(f['promotion_pass'])==promoted and bool(f['diagnostic_only'])==(not promoted)
                assert bool(f['inner_eligible'])==rows[chosen]['eligible'] and bool(f['train_eligible'])==train_rows[1]['eligible']
                for stage in ('train','outer'):
                    expected_path=Path(finals[stage]['path']) if promoted else ctx['parent_'+stage+'_path']
                    assert str(f['effective_'+stage+'_archive_path'])==str(expected_path) and str(f['effective_'+stage+'_archive_sha256'])==sha(expected_path)
                exact(f['archive_is_cached'],[True,False,not promoted],'three branches status')
                exact(f['variant_names'],['inherited_control','fast_candidate','effective_selected'],'explicit physical/diagnostic/effective branches')
                for stage,public,control_data in (('train','all_train_counts',control_train),('outer','all_sim_counts5ms',control_outer)):
                    with np.load(finals[stage]['path'],allow_pickle=False) as z:
                        key='counts10ms' if stage=='train' else 'counts5ms';exact(f[public][0],control_data[key],'inherited source count')
                        exact(f[public][1],z[key],'physical candidate count');exact(f[public][2],z[key] if promoted else control_data[key],'effective source count')
                result=journal['result']
                with np.load(finals['outer']['path'],allow_pickle=False) as z:
                    candidate_cdf=z['first_cdf'];candidate_cluster=z['cluster_profile'];candidate_reports=json.loads(z['kernel_reports_json'].item())
                    stage_journal=Path(finals['outer']['path']).with_name(Path(finals['outer']['path']).name.replace('_raw.npz','_journal.json'))
                    candidate_outer_rows=json.loads(stage_journal.read_text())['result']['outer']
                    for model_index,label in enumerate(('inherited_control','fast_candidate','effective_selected')):
                        physical_candidate=(model_index==1) or (model_index==2 and promoted)
                        for graph in (0,1):
                            actual=result['outer'][2*model_index+graph]
                            fine=f['all_sim_counts5ms'][model_index,graph];count=fine.reshape(192,75,2,len(f['area'])).sum(2)
                            cdf=candidate_cdf[graph] if physical_candidate else control_outer['first_cdf'][graph]
                            cluster=candidate_cluster[graph] if physical_candidate else control_outer['cluster_profile'][graph]
                            report=candidate_reports[graph] if physical_candidate else control_outer['reports'][graph]
                            outer_check(actual,count,cdf,cluster,report,ctx,graph)
                            source_row=finals['outer']['row'] if physical_candidate else control_outer['row']
                            raw.burst.first.compare(actual,dict(pre_isi10_mae=source_row['graph_pre_isi10_mae'][graph],direct_timing_valid=source_row['direct_timing_valid']),label+' direct timing')
                            assert actual['model']==label and actual['promotion_pass']==promoted and actual['diagnostic_only']==bool(model_index==1 and not promoted)
                            if model_index==1:
                                outer_check(candidate_outer_rows[graph],count,cdf,cluster,report,ctx,graph)
                choice=dict(pair='/'.join(names),fold=fold,selected_dose_pa=selected['feedback_jump_pa'],dc_offsets_pa=selected['dc_offsets_pa'],selection_source=selection_source,
                            inner_eligible=rows[chosen]['eligible'],train_eligible=train_rows[1]['eligible'],promotion_pass=promoted,
                            inner_pre_isi10_mae=selected['pre_isi10_mae'],inner_control_pre_isi10_mae=rows[0]['pre_isi10_mae'],max_e_pre_rate_residual_hz=float(np.max(abs(np.asarray(selected['e_pre_rate_residual_hz'])))))
                raw.burst.first.compare(result['choice'],choice,'choice table')
                for got,want in zip(result['inner_candidates'],rows):raw.burst.first.compare(got,want,'INNER CSV source')
                assert len(result['matching_probes'])==len(matching_rows)
                for got,want in zip(result['matching_probes'],matching_rows):raw.burst.first.compare(got,want,'all-probe CSV source')
                for got,want in zip(result['final_training'],train_rows):raw.burst.first.compare(got,want,'TRAIN CSV source')
                for field,name in (('inner_candidates','inner_candidates'),('matching_probes','matching_probes'),('final_training','final_training'),('outer','outer_metrics')):tables[name].extend(result[field])
                tables['selection'].append(result['choice']);cases.append(choice)
    assert len(cases)==16 and sum(r['raw_runs'] for r in records.values())==m['actual_network_runs']
    for name,rows in tables.items():csv_check(folder/f'{name}.csv',rows)
    assert len(records)==sum(len(m[field]) for field in ('inner_output_sha256','train_output_sha256','raw_output_sha256'))
    assert sum(r['raw_runs'] for r in records.values())==m['actual_network_runs']
    inputs=dict(m['input_sha256']);inputs[str(folder/'manifest.json')]=sha(folder/'manifest.json')
    inputs[str(folder/'execution_provenance.json')]=sha(folder/'execution_provenance.json')
    for name in tables:inputs[str(folder/f'{name}.csv')]=sha(folder/f'{name}.csv')
    for field in ('output_fit_sha256','inner_output_sha256','train_output_sha256','raw_output_sha256'):
        for name,digest in m[field].items():
            p=folder/name;assert sha(p)==digest;inputs[str(p)]=digest;j=p.with_name(p.name.replace('_raw.npz','_journal.json').replace('_fit.npz','_journal.json'));inputs[str(j)]=sha(j)
    for name,digest in inputs.items():assert sha(name)==digest,name
    sources={str(Path(__file__)):sha(__file__),str(Path(raw.__file__)):sha(raw.__file__)}
    for name in inputs:
        if Path(name).suffix=='.py':sources[name]=sha(name)
    output=dict(all_checks_passed=True,fits=16,raw_archives=len(records),actual_network_runs=m['actual_network_runs'],
                inner_archives=sum(r['stage']=='inner' for r in records.values()),train_archives=16,outer_archives=16,
                physical_sample_runs=sum(r['physical_sample_runs'] for r in records.values()),promoted=sum(c['promotion_pass'] for c in cases),
                script_sha256=sha(__file__),raw_audit_script_sha256=sha(raw.__file__),source_sha256=sources,input_sha256=inputs,record_sha256={str(p):sha(p) for p in record_paths.values()},
                cases=cases,csv_rows={k:len(v) for k,v in tables.items()},provenance_note='Raw source_sha256 names the inherited burst header constructor; exact stage journal pins the executing fastburst driver, direct metric module and full source chain.',
                scope='Every raw probe interval numerator/denominator/rate/endpoint, calibration slope/correction/stop/evaluated-point choice, INNER/TRAIN guards, diagnostic-only/effective cached mappings, CSV/hash linkage; representative feedback/current reconstruction. No network simulations.')
    assert sha(__file__)==audit_source_sha,'Independent case auditor changed while executing'
    (OUT/'final_audit.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ('source_sha256','input_sha256','record_sha256','cases')}),flush=True)


if __name__=='__main__':main()
