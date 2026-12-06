"""Independent fixed matching, double-comparator gates and effective maps."""
import json
from pathlib import Path
import shutil

import numpy as np

import audit_mechanistic_dendritic as raw
from audit_mechanistic_adaptation import sha,close,exact
from audit_mechanistic_crossarea import read_result,rebin
from audit_mechanistic_firstlatency_cases import csv_check

OUT=raw.OUT


def guards(rows,target):
    rows=raw.old.guarded(rows,target);control,passive,active=rows
    for row in rows:
        row['pre_isi10_within_margin']=bool(np.isfinite([row['pre_isi10_mae'],control['pre_isi10_mae']]).all() and row['pre_isi10_mae']<=control['pre_isi10_mae']+.01+1e-10)
        delta=control['pre_band25_mae']-row['pre_band25_mae'];row['band25_improvement_vs_inherited']=delta;row['band25_improved_vs_inherited']=bool(delta>1e-10)
        row['eligible']=bool(row['rate_matched'] and row['relative_rate_guard_pass'] and row['fano_valid'] and row['fano_guard_pass'] and row['dependency_valid'] and row['shape_valid'] and row['direct_timing_valid'] and row['pre_isi10_within_margin'] and row['band25_improved_vs_inherited'] and all(row[k+'_within_margin'] for k in raw.old.MARGINS))
    delta=passive['pre_band25_mae']-active['pre_band25_mae'];active['band25_improvement_vs_passive']=delta;active['band25_improved_vs_passive']=bool(delta>1e-10)
    active['passive_comparator_valid']=bool(passive['rate_matched'] and passive['direct_timing_valid'])
    active['eligible']=bool(active['eligible'] and active['band25_improved_vs_passive'] and active['passive_comparator_valid'])
    return rows


def enriched(row,control_rates):
    answer=dict(row);rates=np.array(row['observed_e_pre_rates_hz']);control=np.asarray(control_rates)
    answer.update(e_pre_rate_residual_hz=(rates.mean(0)-control.mean(0)).tolist(),graph_e_pre_rate_residual_hz=(rates-control).tolist());return answer


def cached_control(f,parent,stage,parameters,core):
    path=Path(str(f['control_'+stage+'_archive_path']));prefix='train_graph' if stage=='train' else 'outer_graph'
    ckey='sim_train_' if stage=='train' else 'sim_';condition=f[ckey+'conditions'];groups=f[ckey+'groups'];weights=f[ckey+'weights'];area=f['area'];nu=len(area)
    reports=[];counts=[]
    with np.load(path,allow_pickle=False) as z:
        for graph in (0,1):
            stem=f'{prefix}{graph}_';result=read_result(z,parameters,stem)
            net=dict(n_observed=nu,observed_area=area,inhibitory=z[stem+'network_inhibitory'])
            reports.append(raw.old.independent_report(result,net,condition,groups,weights,parameters));counts.append(rebin(result,parameters,nu,.01 if stage=='train' else .005))
    # All collateral statistics of the immutable effective parent were already
    # independently audited. Bind them to that exact TRAIN arm, then recompute
    # every direct endpoint and the new primary from the actual cached events.
    reference=json.loads(f['real_training_fastburst_json' if stage=='train' else 'real_outer_fastburst_json'].item())
    converted=dict(reference,isi_probability=np.array(reference['isi_probability']),band_probability=np.array(reference['band_probability']),isi_density=np.array(reference['isi_density']))
    direct=raw.direct_summary(reports,converted)
    if stage=='train':
        index=1 if bool(parent['promotion_pass']) else 0
        previous=json.loads(parent['final_training_statistics_json'].item())[index]
        row={k:v for k,v in previous.items() if k in core};row.update(raw.serial(direct))
    else:row=raw.serial(direct)
    return dict(path=str(path),row=row,counts=np.array(counts),direct=direct)


def main(records=None,record_paths=None):
    import mechanistic_dendritic_experiment as experiment
    source_start=sha(__file__);folder=experiment.OUT;m=json.loads((folder/'manifest.json').read_text());execution=json.loads((folder/'execution_provenance.json').read_text())
    assert m['status']=='complete' and m['script_sha256']==sha(experiment.__file__) and execution==dict(script_sha256=m['script_sha256'],input_sha256=m['input_sha256'])
    if records is None:
        records={};record_paths={}
        for file in sorted(OUT.glob('*_raw_audit.json')):
            r=json.loads(file.read_text());assert r['all_checks_passed'] and r['script_sha256']==sha(raw.__file__) and r['sha256']==sha(r['path'])
            records[r['path']]=r;record_paths[str(file)]=sha(file)
    tables={k:[] for k in ('inner_candidates','matching_probes','final_training','outer_metrics','selection')};cases=[];used=set();control_inputs={}
    for names in experiment.fit.coarse.PAIRS:
        for fold in range(4):
            path=folder/f'{"_".join(names)}_fold{fold}_fit.npz';assert sha(path)==m['output_fit_sha256'][path.name]
            jp=path.with_name(path.name.replace('_fit.npz','_journal.json'));j=json.loads(jp.read_text());assert j['output_sha256']==sha(path)
            with np.load(path,allow_pickle=False) as f,np.load(str(f['parent_fastburst_fit_path']),allow_pickle=False) as parent:
                parent_path=Path(str(f['parent_fastburst_fit_path']));assert str(f['parent_fastburst_fit_sha256'])==sha(parent_path) and j['provenance']==experiment.checkpoint_provenance(parent_path)
                for key in ('area','readout_indices','train_rows','test_rows','inner_fit_rows','inner_val_rows','inner_fit_groups','inner_val_groups','parameters_json','mechanism_json','pulses_by_area_json','arrival_s','rise_tau_s','real_counts5ms','real_train_counts','sim_conditions','sim_train_conditions','sim_groups','sim_train_groups','sim_weights','sim_train_weights'):
                    exact(f[key],parent[key],'frozen effective parent '+key)
                exact(f['inner_simulation_seeds'],f['training_seeds']+91000001,'paired fresh INNER seeds')
                assert json.loads(f['guard_margins_json'].item())==raw.old.MARGINS and float(f['pre_isi10_margin'])==.01
                for stage in ('train','outer'):
                    assert str(f['control_'+stage+'_archive_path'])==str(parent['effective_'+stage+'_archive_path']) and str(f['control_'+stage+'_archive_sha256'])==str(parent['effective_'+stage+'_archive_sha256'])
                    cp=Path(str(f['control_'+stage+'_archive_path']));control_inputs[str(cp)]=sha(cp)
                    assert sha(cp)==str(f['control_'+stage+'_archive_sha256'])
                oldpromoted=bool(parent['promotion_pass']);close(f['inherited_feedback_jump_pa'],float(parent['selected_dose_pa']) if oldpromoted else float(parent['inherited_feedback_jump_pa']),'actual inherited feedback')
                close(f['inherited_dc_offsets_pa'],parent['selected_dc_offsets_pa'] if oldpromoted else np.zeros(2),'actual inherited DC')
                inner={str(p):records[str(p)] for p in f['inner_archive_paths']}
                for p,d in zip(f['inner_archive_paths'],f['inner_archive_sha256']):assert inner[str(p)]['sha256']==str(d);used.add(str(p))
                control=next(r for r in inner.values() if r['setting']['name']=='inherited_control');plus=next(r for r in inner.values() if r['setting']['name']=='inherited_plus30')
                exact(control['setting']['dc_offsets_pa'],[0.,0.],'control DC');exact(plus['setting']['dc_offsets_pa'],[30.,30.],'slope DC')
                control_rates=np.array(control['row']['observed_e_pre_rates_hz']);target=control_rates.mean(0);slope_raw=(np.array(plus['row']['observed_e_pre_rates_hz']).mean(0)-target)/30.
                slope=np.where(np.isfinite(slope_raw),np.maximum(slope_raw,.025),.025)
                close(f['matching_control_target_e_pre_rates_hz'],target,'fixed mean-graph target');close(f['matching_control_raw_slope_hz_per_pa'],slope_raw,'paired finite difference');close(f['matching_control_slope_hz_per_pa'],slope,'floor')
                arms=json.loads(f['matching_trajectories_json'].item());selected=[];matching=[]
                for arm,mode in zip(arms,('passive','active')):
                    assert arm['mode']==mode and 1<=len(arm['results'])<=3 and len(arm['trajectory'])==len(arm['results'])
                    offset=np.zeros(2);previous=None;evaluated=[]
                    for index,(value,tr) in enumerate(zip(arm['results'],arm['trajectory'])):
                        r=inner[value['archive_path']];assert r['sha256']==value['archive_sha256'] and r['setting']['name']==f'{mode}_probe{index}' and r['setting']['dendritic_mode']==mode
                        close(r['setting']['dc_offsets_pa'],offset,'fixed correction trajectory',atol=1e-9)
                        row=enriched(r['row'],control_rates);raw.burst.first.compare(value['row'],row,'probe outcome binding');mean=np.array(row['observed_e_pre_rates_hz']).mean(0);residual=mean-target
                        if previous is None:secant=np.full(2,np.nan);reliable=np.zeros(2,bool);used_slope=slope
                        else:
                            delta=offset-previous[0];secant=np.divide(mean-previous[1],delta,out=np.full(2,np.nan),where=abs(delta)>=1.)
                            reliable=np.isfinite(secant)&(secant>=.025)&(abs(delta)>=1.);used_slope=np.where(reliable,secant,slope)
                        proposal=np.clip(offset-residual/used_slope,-120.,120.);matched=raw.old.matched(mean,target)
                        expected=dict(probe_index=index,dc_offsets_pa=offset,mean_e_pre_rates_hz=mean,residual_hz=residual,slope_hz_per_pa=used_slope,secant_reliable=reliable,proposed_dc_offsets_pa=proposal,matched=matched)
                        raw.burst.first.compare(tr,expected,'rate-only matching arithmetic')
                        for a in (0,1):
                            if np.isfinite(secant[a]):close(tr['secant_hz_per_pa'][a],secant[a],'validated secant')
                            else:assert tr['secant_hz_per_pa'][a] is None
                        if index+1<len(arm['results']):assert not matched and index<2 and not np.array_equal(proposal,offset)
                        else:assert matched or index==2 or np.array_equal(proposal,offset)
                        evaluated.append(row);matching.append(dict(pair='/'.join(names),fold=fold,mode=mode,**row));previous=(offset.copy(),mean.copy());offset=proposal
                    idx=min(range(len(evaluated)),key=lambda i:raw.old.calibration_key(np.array(evaluated[i]['observed_e_pre_rates_hz']).mean(0),target,evaluated[i]['dc_offsets_pa'],i))
                    assert arm['selected_probe_index']==idx and arm['selected']['archive_path']==arm['results'][idx]['archive_path'];selected.append(evaluated[idx])
                realtrain=f['real_train_counts'];area=f['area'];realweights=f['real_train_weights'];subset=np.isin(f['real_train_groups'],f['inner_val_groups'])
                inner_rows=guards([enriched(control['row'],control_rates),*selected],raw.burst.rates(realtrain[subset],area,realweights[subset]))
                for got,want in zip(json.loads(f['inner_statistics_json'].item()),inner_rows):raw.burst.first.compare(got,want,'independent INNER guards')
                from dataclasses import fields
                parameters=experiment.lif.Parameters(**json.loads(f['parameters_json'].item()))
                core=set(control['row'])-set(control['setting'])
                inherited_train=cached_control(f,parent,'train',parameters,core);inherited_outer=cached_control(f,parent,'outer',parameters,core)
                final={}
                for stage in ('train','outer'):
                    ap=f['train_archive_paths'] if stage=='train' else f['archive_paths'];digests=f['train_archive_sha256'] if stage=='train' else f['archive_sha256']
                    final[stage]=[]
                    for i,mode in enumerate(('passive','active'),1):
                        r=records[str(ap[i])];assert r['sha256']==str(digests[i]) and r['stage']==stage and r['setting']['dendritic_mode']==mode
                        close(r['setting']['dc_offsets_pa'],selected[i-1]['dc_offsets_pa'],'INNER-fixed DC reused at '+stage);used.add(str(ap[i]));final[stage].append(r)
                rates=np.array(inherited_train['row']['observed_e_pre_rates_hz']);train_rows=guards([enriched(inherited_train['row'],rates),*[enriched(r['row'],rates) for r in final['train']]],raw.burst.rates(realtrain,area,realweights))
                for got,want in zip(json.loads(f['final_training_statistics_json'].item()),train_rows):raw.burst.first.compare(got,want,'independent TRAIN double-comparator gate')
                promoted=bool(inner_rows[2]['eligible'] and train_rows[2]['eligible']);assert bool(f['promotion_pass'])==promoted and bool(f['diagnostic_only'])==(not promoted)
                assert bool(f['inner_active_eligible'])==inner_rows[2]['eligible'] and bool(f['train_active_eligible'])==train_rows[2]['eligible']
                exact(f['variant_names'],experiment.VARIANTS,'explicit four arms');exact(f['archive_is_cached'],[True,False,False,not promoted],'cached/physical flags')
                for stage,control_data,public in (('train',inherited_train,'all_train_counts'),('outer',inherited_outer,'all_sim_counts5ms')):
                    paths=f['train_archive_paths'] if stage=='train' else f['archive_paths'];expected_path=final[stage][1]['path'] if promoted else control_data['path']
                    assert str(f['effective_'+stage+'_archive_path'])==expected_path and str(f['effective_'+stage+'_archive_sha256'])==sha(expected_path) and str(paths[3])==expected_path
                    exact(f[public][0],control_data['counts'],'actual cached control readout')
                    for i,r in enumerate(final[stage],1):
                        with np.load(r['path'],allow_pickle=False) as z:exact(f[public][i],z['counts10ms' if stage=='train' else 'counts5ms'],'physical arm readout')
                    exact(f[public][3],f[public][2 if promoted else 0],'effective source mapping')
                    scope='training' if stage=='train' else 'outer'
                    for key,pub in (('graph_band_probability','band_probability'),('graph_isi_probability','isi_probability'),('observed_e_pre_rates_hz','observed_e_pre_rates_hz')):
                        close(f['all_'+scope+'_'+pub][0],control_data['row'][key],'independent cached direct '+key)
                        for i,r in enumerate(final[stage],1):close(f['all_'+scope+'_'+pub][i],r['row'][key],'physical direct '+key)
                        exact(f['all_'+scope+'_'+pub][3],f['all_'+scope+'_'+pub][2 if promoted else 0],'effective direct map')
                result=j['result'];raw.burst.first.compare(result['choice'],dict(promotion_pass=promoted,inner_active_eligible=inner_rows[2]['eligible'],train_active_eligible=train_rows[2]['eligible']),'choice')
                for actual,want in zip(result['inner_candidates'],inner_rows):raw.burst.first.compare(actual,want,'INNER table')
                for actual,want in zip(result['final_training'],train_rows):raw.burst.first.compare(actual,want,'TRAIN table')
                assert len(result['matching_probes'])==len(matching)
                for actual,want in zip(result['matching_probes'],matching):raw.burst.first.compare(actual,want,'probe table')
                for i,label in enumerate(experiment.VARIANTS):
                    source=final['outer'][i-1] if i in (1,2) else (final['outer'][1] if i==3 and promoted else inherited_outer)
                    for graph in (0,1):
                        row=result['outer'][2*i+graph];assert row['model']==label and row['promotion_pass']==promoted and row['diagnostic_only']==bool(i in (1,2) and not promoted)
                        close(row['pre_band25_mae'],source['row']['graph_pre_band25_mae'][graph],'OUTER direct primary')
                        close(row['pre_isi10_mae'],source['row']['graph_pre_isi10_mae'][graph],'OUTER direct secondary')
                        if i in (1,2):
                            sj=Path(source['path']).with_name(Path(source['path']).name.replace('_raw.npz','_journal.json'));raw.burst.first.compare(row,json.loads(sj.read_text())['result']['outer'][graph],'stage-to-public OUTER linkage')
                for key,name in (('inner_candidates','inner_candidates'),('matching_probes','matching_probes'),('final_training','final_training'),('outer','outer_metrics')):tables[name].extend(result[key])
                tables['selection'].append(result['choice']);cases.append(dict(pair='/'.join(names),fold=fold,promotion_pass=promoted,inner_active_eligible=inner_rows[2]['eligible'],train_active_eligible=train_rows[2]['eligible'],inner_pre_band25_mae=[r['pre_band25_mae'] for r in inner_rows],train_pre_band25_mae=[r['pre_band25_mae'] for r in train_rows]))
                print(json.dumps(dict(status='dendritic_case_pass',pair='/'.join(names),fold=fold,promotion_pass=promoted)),flush=True)
    assert used==set(records) and len(cases)==16 and 2*len(records)==m['actual_network_runs']
    inputs=dict(m['input_sha256']);inputs.update(control_inputs)
    for field in ('output_fit_sha256','inner_output_sha256','train_output_sha256','raw_output_sha256'):
        for name,digest in m[field].items():
            p=folder/name;assert sha(p)==digest;inputs[str(p)]=digest;jp=p.with_name(p.name.replace('_raw.npz','_journal.json').replace('_fit.npz','_journal.json'));inputs[str(jp)]=sha(jp)
    for name,values in tables.items():csv_check(folder/f'{name}.csv',values);inputs[str(folder/f'{name}.csv')]=sha(folder/f'{name}.csv')
    for p in (folder/'manifest.json',folder/'execution_provenance.json'):inputs[str(p)]=sha(p)
    for name,digest in inputs.items():assert sha(name)==digest,name
    fixture=OUT/'synthetic_fixture.json';shutil.copyfile('/private/tmp/hailab_dendritic_independent_fixture.json',fixture);test=Path(__file__).with_name('test_mechanistic_dendritic_independent.py')
    fixture_data=json.loads(fixture.read_text());assert fixture_data['all_checks_passed']
    sources={str(Path(__file__)):source_start,str(Path(raw.__file__)):sha(raw.__file__),str(test):sha(test)}
    sources.update({name:sha(name) for name in inputs if Path(name).suffix=='.py'})
    record_paths[str(fixture)]=sha(fixture)
    output=dict(all_checks_passed=True,fits=16,raw_archives=len(records),physical_runs=2*len(records),actual_network_runs=m['actual_network_runs'],stage_counts={stage:sum(r['stage']==stage for r in records.values()) for stage in ('inner','train','outer')},representative_physics_runs=sum(r['representative_replays'] for r in records.values()),state_reconstructions=2*len(records),promotion_count=sum(c['promotion_pass'] for c in cases),inner_eligible=sum(c['inner_active_eligible'] for c in cases),train_eligible=sum(c['train_active_eligible'] for c in cases),script_sha256=source_start,source_sha256=sources,input_sha256=inputs,record_sha256=record_paths,synthetic_fixture_path=str(fixture),synthetic_fixture_sha256=sha(fixture),cases=cases,csv_rows={k:len(v) for k,v in tables.items()},scope='All saved events/counts/direct timing/E rates, all matching arithmetic and INNER/TRAIN gates, passive comparator and inherited effective TRAIN/OUTER maps; every saved bAP/NaP/axial/feedback/current identity except terminal repeated START current. Three exact representative real-network replays and independent synthetic recurrence/dt fixtures. Kernel recalculation is representative; other kernel values and inherited collateral controls are linked to immutable prior audited artifacts. Previously explored folds remain exploratory.',provenance_note='Raw source/engine/metrics hashes identify the inherited burst header constructor; stage journals and execution input hashes pin the actual dendritic driver, engine and direct scorer.')
    assert sha(__file__)==source_start;raw.write(OUT/'final_audit.json',output);print(json.dumps({k:v for k,v in output.items() if k not in ('source_sha256','input_sha256','record_sha256','cases')}),flush=True)


if __name__=='__main__':main()
