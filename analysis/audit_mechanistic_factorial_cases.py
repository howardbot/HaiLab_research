"""Combine immutable raw-physics audits with independent factorial choices."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import audit_mechanistic_factorial as raw_audit
from audit_mechanistic_adaptation import sha,close,exact,dispersion,fano_w1
from audit_mechanistic_crossarea import curve,isi
import mechanistic_factorial_experiment as experiment

ROOT=experiment.ROOT
INPUT=experiment.OUT
OUT=ROOT/'results/mechanistic_factorial_audit'


def guards(rows,target):
    answer=[];target=np.asarray(target);current=np.asarray(rows[0]['mean_rates']);absolute=np.maximum(1.,.1*target)
    relative=np.maximum(absolute,abs(current-target)+.25);reference=float(rows[0]['fano_distance']);limit=reference+max(.2,.25*reference)
    for row in rows:
        error=abs(np.asarray(row['mean_rates'])-target)
        added=dict(absolute_rate_closure_pass=bool(np.all(error<=absolute)),relative_rate_guard_pass=bool(np.all(error<=relative)),
            max_rate_violation=float(np.maximum(error/relative-1.,0.).max()),mean_relative_rate_error=float(np.mean(error/np.maximum(target,1.))),
            fano_guard_pass=bool(row['fano_distance']<=limit),kernel_score_finite=bool(np.isfinite(row['kernel_score'])),
            relative_rate_band=relative.tolist(),absolute_rate_band=absolute.tolist(),reference_current_mean_rates=current.tolist(),reference_current_fano_distance=reference)
        added['eligible']=bool(added['relative_rate_guard_pass'] and row['fano_valid'] and added['fano_guard_pass'] and added['kernel_score_finite'])
        answer.append(dict(row,**added))
    return answer


def choose(rows):
    valid=[index for index,row in enumerate(rows) if row['eligible']]
    return (min(valid,key=lambda index:rows[index]['kernel_score']),False) if valid else (0,True)


def compare(row,expected,label):
    for key,value in expected.items():
        assert key in row,(label,key)
        if isinstance(value,(list,tuple,np.ndarray)):close(np.asarray(row[key]),np.asarray(value),label+'/'+key)
        elif isinstance(value,(bool,str)):assert row[key]==value,(label,key,row[key],value)
        else:close(row[key],value,label+'/'+key)


def record_for(path,folder):
    path=Path(path);cache=folder/(path.parent.name+'_'+path.stem+'_audit.json');record=json.loads(cache.read_text())
    assert record['all_checks_passed'] and record['sha256']==sha(path)
    assert record['audit_script_sha256']==sha(raw_audit.__file__)
    journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    assert record['journal_sha256']==sha(journal)
    return record,cache


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-dir',type=Path,default=INPUT);parser.add_argument('--output-dir',type=Path,default=OUT);args=parser.parse_args()
    manifest=json.loads((args.input_dir/'manifest.json').read_text());assert manifest['status']=='complete'
    available=json.loads((args.output_dir/'available_audit.json').read_text())
    assert available['all_checks_passed'] and available['raw_archives']==192 and available['physical_runs']==512
    expected_cases={f'{"_".join(names)}_fold{fold}_fit.npz' for names in experiment.fit.coarse.PAIRS for fold in range(4)}
    assert set(manifest['output_fit_sha256'])==expected_cases
    case_rows=[];records=[];record_paths=[];csv_expected={key:[] for key in ('inner_candidates','inner_variants','final_training','selection','outer_metrics')}
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            path=args.input_dir/f'{"_".join(names)}_fold{fold}_fit.npz';assert sha(path)==manifest['output_fit_sha256'][path.name]
            journal_path=path.with_name(path.name.replace('_fit.npz','_journal.json'));journal=json.loads(journal_path.read_text())
            assert journal['output_sha256']==sha(path)
            context=raw_audit.context(pair,fold)
            with np.load(path,allow_pickle=False) as f:
                exact(f['area'],context['saved']['area'],'fixed observed area')
                exact(f['readout_indices'],np.arange(len(f['area'])),'fixed observed readout')
                exact(f['inner_fit_rows'],context['data']['source_rows'][context['inner']],'inner coefficient fit isolation')
                exact(f['inner_val_rows'],context['data']['source_rows'][context['val']],'inner validation isolation')
                exact(f['inner_fit_groups'],np.unique(context['data']['group'][context['inner']]),'four fit groups')
                exact(f['inner_val_groups'],np.unique(context['data']['group'][context['val']]),'two val groups')
                assert json.loads(f['inner_bandwidth_json'].item())==context['bandwidths']['inner']
                assert json.loads(f['final_bandwidth_json'].item())==context['bandwidths']['train']
                for prefix,key in (('inner_condition_','inner'),('full_condition_','full')):
                    for field,value in context['fitted'][key].items():close(f[prefix+field],value,'independent case condition fit '+prefix+field)
                inner=[]
                for name,digest in zip(f['inner_archive_paths'],f['inner_archive_sha256']):
                    assert sha(str(name))==str(digest);record,cache=record_for(str(name),args.output_dir);records.append(record);record_paths.append(cache);inner.append(record)
                assert len(inner)==8
                rows=guards([record['row'] for record in inner],context['targets']['inner']['rates'])
                stored=json.loads(f['inner_statistics_json'].item())
                for actual,expected in zip(stored,rows):compare(actual,expected,'inner guard')
                ci,condition_failed=choose(rows[:3]);state_lookup=[0,3,4,5,6];si,state_failed=choose([rows[index] for index in state_lookup]);si=state_lookup[si]
                assert int(f['component_condition_index'])==ci and int(f['component_state_index'])==si
                assert bool(f['component_condition_failed'])==condition_failed and bool(f['component_state_failed'])==state_failed
                both=inner[7]['setting'];assert both['name']=='both'
                close(both['shrink'],inner[ci]['setting']['shrink'],'separately selected condition level')
                for key in ('state_fraction','state_cross_fraction','state_tau_s'):close(both[key],inner[si]['setting'][key],'separately selected state level')
                source=(0,ci,si,7);variants=[dict(rows[index],variant=name,source_inner_index=index) for name,index in zip(experiment.VARIANTS,source)]
                winner,failed=choose(variants)
                assert int(f['selected_variant_index'])==winner and str(f['selected_variant'])==experiment.VARIANTS[winner]
                assert bool(f['no_eligible_candidate'])==failed
                for actual,expected in zip(json.loads(f['inner_variant_statistics_json'].item()),variants):compare(actual,expected,'global inner selection')
                finals=[]
                for index,(name,digest) in enumerate(zip(f['archive_paths'],f['archive_sha256'])):
                    assert sha(str(name))==str(digest);record,cache=record_for(str(name),args.output_dir);records.append(record);record_paths.append(cache);finals.append(record)
                    with np.load(str(name),allow_pickle=False) as z:
                        exact(f['all_train_counts'][index],z['train_counts10ms'],'case/raw TRAIN count map')
                        exact(f['all_sim_counts5ms'][index],z['outer_counts5ms'],'case/raw OUTER count map')
                        exact(z['condition_fit_fit_groups'],np.unique(context['data']['group'][context['train']]),'full6 refit groups')
                        expected_setting=dict(inner[source[index]]['setting'],name=experiment.VARIANTS[index])
                        assert record['setting']==expected_setting
                        area=f['area'];truth_counts=f['real_counts5ms'].reshape(len(f['real_counts5ms']),75,2,len(area)).sum(2)
                        truth=dispersion(truth_counts,f['real_conditions'],f['real_groups'],f['real_weights'],area)
                        actual_curve=curve(truth_counts,area,f['real_weights']);sd=np.sqrt(np.maximum(np.diag(truth['covariance']),.05))
                        real_data=context['data'];mask=context['test'];real_weight=real_data['weights'][mask]
                        real_num=np.einsum('r,ruk->uk',real_weight,real_data['isi_numerators'][mask]);real_den=np.einsum('r,ru->u',real_weight,real_data['isi_denominators'][mask])
                        real_isi=(np.array([real_num[area==a].sum(0) for a in (0,1)]),np.array([real_den[area==a].sum() for a in (0,1)]))
                        for graph in (0,1):
                            fine=z['outer_counts5ms'][graph];counts=fine.reshape(len(fine),75,2,len(area)).sum(2)
                            stats=dispersion(counts,f['sim_conditions'],f['sim_groups'],f['sim_weights'],area)
                            sim_curve=curve(counts,area,f['sim_weights']);row=json.loads(z['outer_metrics_json'].item())[graph]
                            checks=dict(area_psth_rmse_hz=np.sqrt(np.mean((actual_curve[25:]-sim_curve[25:])**2)),
                                covariance_error=np.linalg.norm((stats['covariance']-truth['covariance'])/(sd[:,None]*sd[None,:])),
                                fano_distribution_w1=fano_w1(truth['fano'],stats['fano'],area),cross_covariance_sim=stats['covariance'][0,1])
                            result=experiment.restore_result(z,context['p'],f'outer_graph{graph}_')
                            generated_isi=isi(result,area)
                            actual_cdf=np.divide(real_isi[0],real_isi[1][:,None],out=np.zeros((2,5)),where=real_isi[1][:,None]>0)
                            generated_cdf=np.divide(generated_isi[0],generated_isi[1][:,None],out=np.zeros((2,5)),where=generated_isi[1][:,None]>0)
                            checks['isi_cdf_mae']=np.mean(abs(actual_cdf-generated_cdf))
                            for key,value in checks.items():close(row[key],value,'independent OUTER metric/'+key)
                final_rows=guards([record['row'] for record in finals],context['targets']['full']['rates'])
                for actual,expected in zip(json.loads(f['final_training_statistics_json'].item()),final_rows):compare(actual,expected,'report-only final TRAIN guards')
                exact(f['final_train_relative_eligible'],[row['eligible'] for row in final_rows],'final flags not reselection')
                exact(f['sim_counts5ms'],f['all_sim_counts5ms'][winner],'fixed inner winner output')
                case_rows.append(dict(pair='/'.join(names),fold=fold,selected_variant=experiment.VARIANTS[winner],no_eligible_candidate=failed,
                    inner_configurations=8,final_variants=4,inner_fit_rows=len(f['inner_fit_rows']),inner_val_rows=len(f['inner_val_rows'])))
            result=journal['result']
            for csv_key,json_key in (('inner_candidates','inner_candidates'),('inner_variants','inner_variants'),('final_training','final_training'),('outer_metrics','outer')):
                csv_expected[csv_key].extend(result[json_key])
            csv_expected['selection'].append(result['choice'])
    assert len(case_rows)==16 and len(records)==192 and len(set(row['path'] for row in records))==192
    # CSV records must be exact serializations of the frozen independently
    # checked case journals; list-valued guard columns are parsed with JSON-
    # compatible normalization only when already numeric scalar comparisons.
    for name,expected in csv_expected.items():
        with (args.input_dir/f'{name}.csv').open(newline='') as stream:actual=list(csv.DictReader(stream))
        assert len(actual)==len(expected),(name,len(actual),len(expected))
        for got,want in zip(actual,expected):
            for key,value in want.items():
                assert key in got,(name,key)
                if isinstance(value,(list,dict)):assert got[key]==str(value),(name,key)
                elif isinstance(value,bool):assert got[key]==str(value),(name,key)
                elif isinstance(value,str):assert got[key]==value,(name,key)
                else:close(float(got[key]),value,name+'/'+key)
    for key in ('input_sha256','output_fit_sha256','raw_output_sha256','inner_output_sha256'):
        for name,digest in manifest[key].items():assert sha(name if key=='input_sha256' else args.input_dir/name)==digest,name
    for name,digest in manifest['mat_sha256'].items():assert sha(ROOT/'data'/f'{name}.mat')==digest,name
    for cache in record_paths:assert json.loads(cache.read_text())['audit_script_sha256']==sha(raw_audit.__file__)
    result=dict(all_checks_passed=True,fits=16,raw_archives=192,final_archives=64,inner_archives=128,
        physical_runs=sum(row['physical_runs'] for row in records),events=sum(row['events'] for row in records),observed_events=sum(row['observed_events'] for row in records),hidden_events=sum(row['hidden_events'] for row in records),
        script_sha256=sha(__file__),raw_audit_script_sha256=sha(raw_audit.__file__),frozen_inputs=len(manifest['input_sha256']),
        inner_rows=len(csv_expected['inner_candidates']),inner_variant_rows=len(csv_expected['inner_variants']),final_train_rows=len(csv_expected['final_training']),outer_rows=len(csv_expected['outer_metrics']),selection_rows=16,
        record_sha256={str(cache):sha(cache) for cache in record_paths},cases=case_rows,
        scope='Independent raw endpoint/state/noise/current/condition coefficient/kernel audit plus inner guards/component/global choices/final report-only flags/rawcache mappings/CSV/input hashes. No simulator/model fitting or outer-selected winner.')
    (args.output_dir/'case_selection_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (args.output_dir/'final_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:result[key] for key in ('all_checks_passed','fits','physical_runs','raw_archives','events')}),flush=True)


if __name__=='__main__':main()
