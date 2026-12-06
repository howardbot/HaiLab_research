"""Independent resource-balance choices, raw mappings, CSV and frozen provenance."""
import argparse
import csv
from dataclasses import asdict,replace
import json
from pathlib import Path

import numpy as np

import audit_mechanistic_resourcebalance as raw_audit
import audit_mechanistic_factorial as frozen_audit
import audit_mechanistic_adaptation as adaptation_audit
import audit_mechanistic_crossarea as crossarea_audit
import audit_mechanistic_rise as rise_audit
from audit_mechanistic_adaptation import sha, close, exact

ROOT=raw_audit.ROOT
OUT=raw_audit.OUT


def compare(actual, expected, label):
    for key,value in expected.items():
        assert key in actual,(label,key)
        if isinstance(value,(list,tuple,np.ndarray)):
            close(np.asarray(actual[key]),np.asarray(value),label+'/'+key)
        elif isinstance(value,(bool,np.bool_,str)):
            assert actual[key]==value,(label,key,actual[key],value)
        else:close(actual[key],value,label+'/'+key)


def record_for(path, folder):
    path=Path(path);cache=folder/(path.parent.name+'_'+path.stem+'_audit.json')
    record=json.loads(cache.read_text())
    assert record['all_checks_passed'] and record['sha256']==sha(path)
    assert record['audit_script_sha256']==sha(raw_audit.__file__)
    assert record['frozen_audit_script_sha256']==sha(frozen_audit.__file__)
    assert record['model_audit_script_sha256']==sha(raw_audit.model_audit.__file__)
    journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    assert record['journal_sha256']==sha(journal)
    return record,cache


def verify_csv(path,expected):
    with path.open(newline='') as stream:actual=list(csv.DictReader(stream))
    assert len(actual)==len(expected),(path.name,len(actual),len(expected))
    for got,want in zip(actual,expected):
        for key,value in want.items():
            assert key in got,(path.name,key)
            if isinstance(value,(list,dict,bool)):
                assert got[key]==str(value),(path.name,key,got[key],str(value))
            elif isinstance(value,str):assert got[key]==value,(path.name,key)
            else:close(float(got[key]),value,path.name+'/'+key)


def final_result(manifest,case_rows,records,record_paths,input_dir,output_dir,experiment,csv_counts):
    assert len(case_rows)==16 and len(records)==96
    assert len({record['path'] for record in records})==96
    assert sum(row['physical_runs'] for row in records)==256
    assert sum(row['control_replays'] for row in records)==64
    assert sum(row['prefix_identities'] for row in records)==160
    sources={Path(__file__),Path(raw_audit.__file__),Path(frozen_audit.__file__),
             Path(adaptation_audit.__file__),Path(crossarea_audit.__file__),Path(rise_audit.__file__)}
    sources.add(Path(raw_audit.model_audit.__file__))
    sources.add(ROOT/'analysis/audit_mechanistic_resourcebalance_numerics.py')
    sources.update(Path(name) for name in manifest['input_sha256'] if Path(name).suffix=='.py')
    inputs=dict(manifest['input_sha256'])
    inputs[str(input_dir/'manifest.json')]=sha(input_dir/'manifest.json')
    numerics=output_dir/'input_numerics.json';numeric=json.loads(numerics.read_text())
    assert numeric['all_checks_passed'] and numeric['profiles']==128 and numeric['configurations']==64
    for field in ('source_sha256','input_sha256'):
        for name,digest in numeric[field].items():assert sha(name)==digest,name
    inputs[str(numerics)]=sha(numerics)
    for key in ('output_fit_sha256','raw_output_sha256','inner_output_sha256','balance_plan_sha256'):
        for name,digest in manifest[key].items():
            path=input_dir/name;assert sha(path)==digest,(key,name)
            inputs[str(path)]=digest
            journal=path.with_suffix('.json') if key=='balance_plan_sha256' else path.with_name(path.name.replace('_raw.npz','_journal.json').replace('_fit.npz','_journal.json'))
            assert journal.exists()
            inputs[str(journal)]=sha(journal)
    for name,digest in manifest['mat_sha256'].items():
        path=ROOT/'data'/f'{name}.mat';assert sha(path)==digest
        inputs[str(path)]=digest
    for name,digest in inputs.items():assert sha(name)==digest,name
    result=dict(all_checks_passed=True,fits=16,raw_archives=96,inner_archives=64,final_archives=32,
                physical_runs=256,control_replays=64,
                events=sum(row['events'] for row in records),
                prefix_identities=sum(row['prefix_identities'] for row in records),
                observed_events=sum(row['observed_events'] for row in records),
                hidden_events=sum(row['hidden_events'] for row in records),
                script_sha256=sha(__file__),raw_audit_script_sha256=sha(raw_audit.__file__),
                frozen_audit_script_sha256=sha(frozen_audit.__file__),model_audit_script_sha256=sha(raw_audit.model_audit.__file__),
                source_sha256={str(path):sha(path) for path in sorted(sources)},
                input_sha256=inputs,record_sha256={str(path):sha(path) for path in record_paths},
                cases=case_rows,csv_rows=csv_counts,
                scope='Independent raw physical/new-resource profile/input charge/noise/condition/kernel/covariance/r/shape audit, frozen weak-state control replay, TRAIN-only strict guards/choices, final report-only flags, raw mappings, CSV and input/source provenance. No simulator calls or OUTER selection.')
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/'final_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:result[key] for key in ('all_checks_passed','fits','physical_runs','raw_archives','control_replays','events')}),flush=True)
    return result


def main():
    import mechanistic_resourcebalance_experiment as experiment
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=experiment.OUT)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args()
    manifest=json.loads((args.input_dir/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['actual_network_runs']==256
    assert manifest['script_sha256']==sha(experiment.__file__)
    expected_cases={f'{"_".join(names)}_fold{fold}_fit.npz' for names in experiment.fit.coarse.PAIRS for fold in range(4)}
    assert set(manifest['output_fit_sha256'])==expected_cases
    cases=[];records=[];record_paths=[]
    csv_expected={name:[] for name in ('inner_candidates','final_training','outer_metrics','selection')}
    dependency_fields=('real_cross_r','graph_cross_r','graph_cross_r_error','graph_covariance_errors',
                       'cross_r_error','covariance_error','dependency_valid')
    shape_fields=('shape_valid','graph_peak_amplitude_error','graph_peak_time_error_ms','graph_postpeak_error',
                  'peak_amplitude_error','peak_time_error_ms','postpeak_error','real_peak_hz','graph_peak_hz',
                  'real_peak_time_ms','graph_peak_time_ms','real_baseline_hz','graph_baseline_hz',
                  'real_postcontrasts_hz','graph_postcontrasts_hz','peak_height_scale_hz','postcontrast_scale_hz')
    inherited_fields=('area','readout_indices','real_counts5ms','real_conditions','real_groups','real_weights',
                      'real_train_counts','real_train_conditions','real_train_groups','real_train_weights',
                      'sim_conditions','sim_groups','sim_weights','sim_train_conditions','sim_train_groups',
                      'sim_train_weights','train_graph_seeds','test_graph_seeds','training_seeds','test_seeds',
                      'train_rows','test_rows','unit_labels','parent_currents','parent_regional_parameters',
                      'arrival_s','rise_tau_s')
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            path=args.input_dir/f'{"_".join(names)}_fold{fold}_fit.npz'
            assert sha(path)==manifest['output_fit_sha256'][path.name]
            journal_path=path.with_name(path.name.replace('_fit.npz','_journal.json'))
            journal=json.loads(journal_path.read_text());assert journal['output_sha256']==sha(path)
            ctx=raw_audit.context(pair,fold,experiment)
            shrink=ctx['condition_shrink']
            definitions=[dict(name=f'u{u:g}',shrink=shrink,exc_u=u,**ctx['state_setting']) for u in (4.,6.,8.,12.)]
            with np.load(path,allow_pickle=False) as f,np.load(ctx['prior_path'],allow_pickle=False) as prior:
                plan_path=Path(str(f['balance_plan_path']));assert str(f['balance_plan_sha256'])==sha(plan_path)
                assert journal['provenance']==experiment.checkpoint_provenance(ctx['prior_path'],plan_path)
                plan_journal=json.loads(plan_path.with_suffix('.json').read_text())
                assert plan_journal['output_sha256']==sha(plan_path)
                assert plan_journal['provenance']==experiment.checkpoint_provenance(ctx['prior_path'])
                balances=[raw_audit.model_audit.independent_balance(ctx['p'],ctx['pulses'],ctx['mechanism'],ctx['saved']['rise_tau_s'],u) for u in (4.,6.,8.,12.)]
                with np.load(plan_path,allow_pickle=False) as plan:
                    exact(plan['candidate_exc_u'],[4.,6.,8.,12.],'four known input hypotheses')
                    for index,balance in enumerate(balances):
                        raw_audit.check_balance_archive(plan,balance,f'candidate{index}_')
                        close(plan[f'candidate{index}_resource_exc_u'],(4.,6.,8.,12.)[index],'plan u')
                    exact(plan['pulses_by_area_json'],f['pulses_by_area_json'],'fixed reference schedule')
                    assert str(plan['parent_fit_sha256'])==sha(ctx['prior_path'])
                    assert json.loads(plan['reference_mechanism_json'].item())==asdict(ctx['mechanism'])
                    for index,u in enumerate((4.,6.,8.,12.)):
                        assert json.loads(str(plan['candidate_mechanism_json'][index]))==asdict(replace(ctx['mechanism'],exc_u=u))
                for key in inherited_fields:exact(f[key],prior[key],'inherited '+key)
                assert str(f['parent_weakstate_fit_path'])==str(ctx['prior_path'])
                assert str(f['parent_weakstate_fit_sha256'])==sha(ctx['prior_path'])
                for label,index in (('weak_control_parent',1),):
                    assert str(f[label+'_archive_path'])==str(prior['archive_paths'][index])
                    assert str(f[label+'_archive_sha256'])==str(prior['archive_sha256'][index])
                exact(f['variant_names'],['weak_control','resource_selected'],'two actual final variants')
                exact(f['readout_indices'],np.arange(len(f['area'])),'fixed observed readout')
                exact(f['inner_fit_rows'],ctx['data']['source_rows'][ctx['inner']],'four FIT row isolation')
                exact(f['inner_val_rows'],ctx['data']['source_rows'][ctx['val']],'two VAL row isolation')
                exact(f['inner_fit_groups'],np.unique(ctx['data']['group'][ctx['inner']]),'four FIT groups')
                exact(f['inner_val_groups'],np.unique(ctx['data']['group'][ctx['val']]),'two VAL groups')
                exact(f['inner_simulation_seeds'],ctx['saved']['training_seeds']+87000001,'new paired INNER seeds')
                exact(f['inner_sim_conditions'],np.tile(np.arange(96),2),'balanced INNER conditions')
                exact(f['inner_sim_groups'],np.repeat(np.unique(ctx['data']['group'][ctx['val']]),96),'balanced INNER groups')
                exact(f['inner_sim_weights'],np.ones(192),'balanced INNER weights')
                assert json.loads(f['inner_bandwidth_json'].item())==ctx['bandwidths']['inner']
                assert json.loads(f['final_bandwidth_json'].item())==ctx['bandwidths']['train']
                assert json.loads(f['inner_settings_json'].item())==definitions
                for prefix,key in (('inner_condition_','inner'),('full_condition_','full')):
                    frozen_audit.condition_archive(f,prefix,ctx['fitted'][key])
                    for field in ctx['fitted'][key]:exact(f[prefix+field],prior[prefix+field],'frozen condition '+prefix+field)
                inner=[]
                for index,(name,digest) in enumerate(zip(f['inner_archive_paths'],f['inner_archive_sha256'])):
                    assert sha(str(name))==str(digest)
                    record,cache=record_for(str(name),args.output_dir)
                    assert record['inner'] and record['setting']==definitions[index]
                    records.append(record);record_paths.append(cache);inner.append(record)
                assert len(inner)==4
                rows=raw_audit.model_audit.guards([record['row'] for record in inner],ctx['targets']['inner']['rates'])
                winner,failed=raw_audit.weak_audit.choose(rows)
                for actual,expected in zip(json.loads(f['inner_statistics_json'].item()),rows):compare(actual,expected,'INNER reconstructed guard')
                assert int(f['selected_candidate_index'])==winner
                assert str(f['selected_candidate'])==definitions[winner]['name']
                assert bool(f['no_eligible_candidate'])==failed
                exact(f['inner_candidate_eligible'],[row['eligible'] for row in rows],'eligible candidate flags')
                close(f['inner_candidate_kernel_score'],[row['kernel_score'] for row in rows],'signed candidate scores')
                for key in (*dependency_fields,*shape_fields):close(f['inner_'+key],[row[key] for row in rows],'INNER dependency/shape '+key)
                settings=[dict(definitions[index],name=name) for index,name in zip((0,winner),('weak_control','resource_selected'))]
                assert json.loads(f['variant_settings_json'].item())==settings
                for label,key in (('candidate_resource_area_gains','gain_by_area'),('candidate_resource_common_gain','common_gain')):
                    close(f[label],[value[key] for value in balances],'all candidate deterministic gains')
                for label,key in (('resource_area_gains','gain_by_area'),('resource_common_gain','common_gain'),('resource_new_integrals_s','candidate_integrals_s')):
                    close(f[label],[balances[index][key] for index in (0,winner)],'final deterministic balance '+label)
                close(f['resource_reference_integrals_s'],balances[0]['reference_integrals_s'],'reference integral')
                close(f['resource_normalization_start_s'],0.,'fixed normalization start')
                close(f['resource_normalization_end_s'],.5,'fixed normalization end')
                assert json.loads(f['reference_mechanism_json'].item())==asdict(ctx['mechanism'])
                assert json.loads(f['mechanism_json'].item())==asdict(replace(ctx['mechanism'],exc_u=definitions[winner]['exc_u']))
                for index,u in enumerate((4.,definitions[winner]['exc_u'])):
                    assert json.loads(str(f['all_mechanism_json'][index]))==asdict(replace(ctx['mechanism'],exc_u=u))
                assert int(f['selected_variant_index'])==1 and str(f['selected_variant'])=='resource_selected'
                for key in ('shrink','exc_u','state_fraction','state_cross_fraction','state_tau_s'):
                    close(f['condition_shrink' if key=='shrink' else key],[row[key] for row in settings],'final frozen setting '+key)
                finals=[];raw_outer=[]
                for index,(name,digest) in enumerate(zip(f['archive_paths'],f['archive_sha256'])):
                    assert sha(str(name))==str(digest)
                    record,cache=record_for(str(name),args.output_dir)
                    assert not record['inner'] and record['setting']==settings[index]
                    records.append(record);record_paths.append(cache);finals.append(record)
                    with np.load(str(name),allow_pickle=False) as z:
                        for public,key in dict(all_train_counts='train_counts10ms',all_sim_counts5ms='outer_counts5ms',
                                               all_training_rates='training_rates',all_training_fano='training_fano',
                                               all_training_covariance='training_covariance',all_training_pool_rate_hz='training_pool_rate_hz',
                                               all_outer_pool_rate_hz='outer_pool_rate_hz',all_training_delivered_conductance_ns='training_delivered_conductance_ns',
                                               all_outer_delivered_conductance_ns='outer_delivered_conductance_ns').items():
                            exact(f[public][index],z[key],'case/raw mapping '+public)
                        exact(z['condition_fit_fit_groups'],np.unique(ctx['data']['group'][ctx['train']]),'frozen full6 final model')
                        assert str(z['variant'])==('weak_control','resource_selected')[index]
                        raw_outer.append(json.loads(z['outer_metrics_json'].item()))
                assert len(finals)==2
                final_rows=raw_audit.model_audit.guards([record['row'] for record in finals],ctx['targets']['full']['rates'])
                for actual,expected in zip(json.loads(f['final_training_statistics_json'].item()),final_rows):compare(actual,expected,'report-only final TRAIN guard')
                for key in ('absolute_rate_closure_pass','relative_rate_guard_pass','fano_valid','fano_guard_pass','dependency_valid','cross_r_guard_pass','covariance_guard_pass','shape_valid','peak_amplitude_error_guard_pass','peak_time_error_ms_guard_pass','postpeak_error_guard_pass','eligible'):
                    exact(f['final_train_'+key],[row[key] for row in final_rows],'report-only flag '+key)
                exact(f['final_train_relative_eligible'],[row['eligible'] for row in final_rows],'relative eligibility alias')
                exact(f['sim_counts5ms'],f['all_sim_counts5ms'][1],'fixed INNER selected output')
                exact(f['all_mechanism_train_counts'],f['all_train_counts'],'TRAIN count alias')
                exact(f['sim_area_psth_hz'],f['all_sim_area_psth_hz'][1],'selected curve alias')
                for index in (0,1):
                    for graph in (0,1):
                        counts=f['all_sim_counts5ms'][index,graph].reshape(192,75,2,len(f['area'])).sum(2)
                        close(f['all_sim_area_psth_hz'][index,graph],crossarea_audit.curve(counts,f['area'],f['sim_weights']),'independent final curve')
                truth=f['real_counts5ms'].reshape(len(f['real_counts5ms']),75,2,len(f['area'])).sum(2)
                close(f['real_area_psth_hz'],crossarea_audit.curve(truth,f['area'],f['real_weights']),'independent real curve')
                outer=[dict(row,final_train_absolute_rate_closed=final_rows[index]['absolute_rate_closure_pass'],
                            final_train_relative_eligible=final_rows[index]['eligible'],inner_choice_fixed=True)
                       for index,values in enumerate(raw_outer) for row in values]
                choice=dict(pair='/'.join(names),fold=fold,selected_candidate_index=winner,selected_candidate=definitions[winner]['name'],exc_u=definitions[winner]['exc_u'],
                            no_eligible_candidate=failed,inner_kernel_score=rows[winner]['kernel_score'],inner_control_kernel_score=rows[0]['kernel_score'],
                            final_selected_absolute_rate_closed=final_rows[1]['absolute_rate_closure_pass'],final_selected_relative_eligible=final_rows[1]['eligible'])
                for key in ('cross_r_error','covariance_error','peak_amplitude_error','peak_time_error_ms','postpeak_error'):
                    choice.update({'inner_'+key:rows[winner][key],'inner_control_'+key:rows[0][key]})
                result=journal['result'];compare(result['choice'],choice,'choice journal')
                expected_inner=[dict(pair='/'.join(names),fold=fold,**row) for row in rows]
                expected_final=[dict(pair='/'.join(names),fold=fold,**row) for row in final_rows]
                for key,expected in (('inner_candidates',expected_inner),('final_training',expected_final),('outer',outer)):
                    assert len(result[key])==len(expected)
                    for got,want in zip(result[key],expected):compare(got,want,'case journal '+key)
                # Journal scalars/lists have now been tied to independent raw
                # calculations; retain their exact CSV serialization as well.
                csv_expected['inner_candidates'].extend(result['inner_candidates'])
                csv_expected['final_training'].extend(result['final_training'])
                csv_expected['outer_metrics'].extend(result['outer'])
                csv_expected['selection'].append(result['choice'])
                cases.append(dict(pair='/'.join(names),fold=fold,selected_candidate=definitions[winner]['name'],
                                  selected_candidate_index=winner,no_eligible_candidate=failed,
                                  final_selected_relative_eligible=final_rows[1]['eligible'],inner_configurations=4,final_variants=2))
    for name,expected in csv_expected.items():verify_csv(args.input_dir/f'{name}.csv',expected)
    excluded={'pair','fold','model','variant','graph_index','graph_seed','inner_choice_fixed','final_train_absolute_rate_closed','final_train_relative_eligible'}
    outer=csv_expected['outer_metrics'];keys=[key for key in outer[0] if key not in excluded];summary=[]
    for pair in [*('/'.join(names) for names in experiment.fit.coarse.PAIRS),'all']:
        for model in ('weak_control','resource_selected'):
            take=[row for row in outer if row['model']==model and (pair=='all' or row['pair']==pair)]
            summary.append(dict(pair=pair,model=model,**{key:float(np.mean([row[key] for row in take])) for key in keys}))
    verify_csv(args.input_dir/'summary.csv',summary)
    final_result(manifest,cases,records,record_paths,args.input_dir,args.output_dir,experiment,
                 {**{name:len(rows) for name,rows in csv_expected.items()},'summary':len(summary)})


if __name__=='__main__':main()
