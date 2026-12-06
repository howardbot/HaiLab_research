"""Independent resource-balance raw event/state/input audit; no LIF runs."""
import argparse
from dataclasses import asdict,replace
import json
from pathlib import Path

import numpy as np

import audit_mechanistic_factorial as frozen_audit
import audit_mechanistic_weakstate as weak_audit
import audit_mechanistic_resourcebalance_model as model_audit
from audit_mechanistic_adaptation import sha,close,exact,rates,dispersion,fano_w1
from audit_mechanistic_crossarea import rebin,read_result,physical
import mechanistic_factorial_score as scoring
import mechanistic_crossarea_timing as timing

ROOT=frozen_audit.ROOT
OUT=ROOT/'results/mechanistic_resourcebalance_audit'


def context(pair,fold,experiment):
    ctx=frozen_audit.context(pair,fold)
    path=ROOT/'results/simulation_network/mechanistic_weakstate'/f'{ctx["tag"]}_fold{fold}_fit.npz'
    manifest=json.loads((path.parent/'manifest.json').read_text())
    assert sha(path)==manifest['output_fit_sha256'][path.name]
    with np.load(path,allow_pickle=False) as z:
        exact(z['variant_names'],['condition','weak_selected'],'weak parent order')
        settings=json.loads(z['variant_settings_json'].item());setting=settings[1]
        for prefix,key in (('inner_condition_','inner'),('full_condition_','full')):
            frozen_audit.condition_archive(z,prefix,ctx['fitted'][key])
        parent_archive=Path(str(z['archive_paths'][1]));assert sha(parent_archive)==str(z['archive_sha256'][1])
        pulses=tuple(tuple(tuple(value) for value in area) for area in json.loads(z['pulses_by_area_json'].item()))
    ctx.update(prior_path=path,parent_archive=parent_archive,condition_shrink=float(setting['shrink']),
               state_setting={key:setting[key] for key in ('state_fraction','state_cross_fraction','state_tau_s')},pulses=pulses,experiment=experiment)
    return ctx


def check_network(z,prefix,expected,balance):
    network,gain=model_audit.expected_network(expected,balance)
    for key in ('area','observed_area','inhibitory','readout_indices','observed_counts','hidden_pool_indices',
                'hidden_currents','labels','graph_seed','weights_exc_ns','weights_inh_ns',
                'active_weights_exc_ns','active_weights_inh_ns','channel_delays_s','channel_names',
                'baseline_current_pa','visual_current_exc_pa','visual_current_inh_pa','observed_currents'):
        if key=='visual_current_exc_pa':close(z[prefix+key],network[key],'independent compensated network '+key,atol=1e-10)
        elif key in ('observed_currents','hidden_currents'):
            close(z[prefix+key][2:4],network[key][2:4],'compensated current metadata '+key,atol=1e-10)
            exact(z[prefix+key][[0,1,4,5]],network[key][[0,1,4,5]],'frozen current metadata '+key)
        else:exact(z[prefix+key],network[key],'independent compensated network '+key)
    area=network['observed_area'];nobs=network['n_observed'];inh=network['inhibitory']
    exc=network['active_weights_exc_ns'];inhibition=network['active_weights_inh_ns']
    assert np.all(exc>=0) and np.all(inhibition>=0) and not exc[:,:,inh].any() and not inhibition[:,:,~inh].any()
    cross=area[:,None]!=area[None,:]
    assert not exc[:,:nobs,:nobs][:,cross].any() and not inhibition[:,:nobs,:nobs][:,cross].any()
    exact(network['readout_indices'],np.arange(nobs),'fixed observed readout')
    for pool in network['hidden_pool_indices']:exact(inh[pool],[False,False,False,True],'hidden3E1I')
    return network,gain


def compare_values(row,expected,label):
    for key,value in expected.items():
        assert key in row,(label,key)
        if isinstance(value,(bool,np.bool_)):assert bool(row[key])==bool(value),(label,key)
        else:close(row[key],value,label+'/'+key)


def check_prefix_and_private(result,control,prefix,p,first_onset):
    before=result['trace_times_s']<first_onset-1e-12
    for key in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','adaptation_trace_pa',
                'visual_current_trace_pa','current_trace_pa'):
        exact(result[key][before],control[key][before],'PREstim physical identity '+key)
    take=result['spike_time_s']<first_onset-1e-12;original=control['spike_time_s']<first_onset-1e-12
    for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
        exact(result[key][take],control[key][original],'PREstim event identity '+key)
    for key in ('noise_trace','private_noise_trace','state_global_trace','state_regional_trace',
                'final_noise','final_state_global','final_state_regional','final_observed_private',
                'final_hidden_private','condition_gains'):
        exact(result[key],control[key],'paired whole-run stochastic/input identity '+key)


def check_balance_archive(z,balance,prefix=''):
    expected=dict(reference_exc_u=4.,area_gains=balance['gain_by_area'],common_gain=balance['common_gain'],
                  reference_integrals_s=balance['reference_integrals_s'],new_integrals_s=balance['candidate_integrals_s'],
                  normalization_start_s=0.,normalization_end_s=.5)
    for key,value in expected.items():close(z[prefix+'resource_'+key],value,'independent resource '+key,atol=1e-12)
    exact(z[prefix+'resource_profile_times_s'],balance['times'],'resource START grid')
    for field in ('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive'):
        for label,profiles in (('profile',balance['profiles']),('reference_profile',balance['reference_profiles'])):
            close(z[prefix+'resource_'+label+'_'+field],np.column_stack([row[field] for row in profiles]),'independent '+label+' '+field,atol=2e-13)


def audit_raw(path,ctx):
    experiment=ctx['experiment'];path=Path(path);isinner=path.parent.name=='inner_raw'
    journal_path=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    journal=json.loads(journal_path.read_text());digest=sha(path)
    assert journal['output_sha256']==digest
    p=ctx['p'];saved=ctx['saved'];area=saved['area'];nu=len(area)
    runs=[];counts_all=[];stats_all=[];reports=[];rate_rows=[];control_replays=0;prefix_identities=0
    with np.load(path,allow_pickle=False) as z:
        setting=json.loads(z['setting_json'].item());u=float(setting['exc_u'])
        assert u in (4.,6.,8.,12.)
        close(setting['shrink'],ctx['condition_shrink'],'frozen condition shrink')
        for key,value in ctx['state_setting'].items():close(setting[key],value,'frozen shared state '+key)
        balance=model_audit.independent_balance(p,ctx['pulses'],ctx['mechanism'],saved['rise_tau_s'],u)
        mechanism=replace(ctx['mechanism'],exc_u=u)
        balance_path=Path(str(z['balance_plan_path']))
        assert str(z['balance_plan_sha256'])==sha(balance_path)
        assert journal['provenance']==experiment.checkpoint_provenance(ctx['prior_path'],balance_path)
        assert json.loads(z['mechanism_json'].item())==asdict(mechanism)
        assert json.loads(z['reference_mechanism_json'].item())==asdict(ctx['mechanism'])
        close(z['resource_exc_u'],u,'actual resource mechanism')
        check_balance_archive(z,balance)
        fitted=ctx['fitted']['inner' if isinner else 'full'];frozen_audit.condition_archive(z,'condition_fit_',fitted)
        assert str(z['source_sha256'])==sha(experiment.__file__)
        assert str(z['engine_sha256'])==sha(experiment.engine.__file__)
        assert str(z['parent_fit_sha256'])==sha(ctx['prior_path'])
        assert json.loads(z['bandwidth_json'].item())==ctx['bandwidths']['inner' if isinner else 'outer']
        loops=[('inner',g,f'graph{g}_',192) for g in (0,1)] if isinner else [(split,g,f'{split}_graph{g}_',nr) for split,nr in (('train',576),('outer',192)) for g in (0,1)]
        for split,g,prefix,nr in loops:
            unscaled=ctx['nets']['train' if split=='inner' else split][g]
            network,unit_scale=check_network(z,prefix+'network_',unscaled,balance)
            close(z[prefix+'resource_gain_by_unit'],unit_scale,'actual applied compensation vector',atol=1e-12)
            exact(z[prefix+'parent_visual_current_exc_pa'],unscaled['visual_current_exc_pa'],'frozen visual amplitudes')
            result=read_result(z,p,prefix);result.update({key:z[prefix+key] for key in weak_audit.EXTRA})
            assert int(result['n_trials'])==nr
            if split=='inner':
                condition=z['sim_conditions'];groups=z['sim_groups'];weights=z['sim_weights']
                seed=int(saved['training_seeds'][g])+87000001
            else:
                condition=saved['sim_train_conditions' if split=='train' else 'sim_conditions']
                groups=saved['sim_train_groups' if split=='train' else 'sim_groups']
                weights=saved['sim_train_weights' if split=='train' else 'sim_weights']
                seed=int(saved['training_seeds' if split=='train' else 'test_seeds'][g])
            assert int(result['simulation_seed'])==seed
            gains=1+ctx['condition_shrink']*fitted['modulation'];close(result['condition_gains'],gains[condition],'known condition gains')
            first_gain=np.r_[gains[condition[0]][area],np.repeat(gains[condition[0]],4),np.ones(8),np.repeat(gains[condition[0]].mean(),4)]
            adjusted=dict(network)
            for key in ('visual_current_exc_pa','visual_current_inh_pa'):adjusted[key]=network[key]*first_gain
            diagnostic=physical(result,adjusted,p,mechanism,balance['profiles'])
            frozen_audit.noise_and_current(result,network,p,setting)
            if split!='inner':
                pre='training' if split=='train' else 'outer'
                for key in ('pool_rate_hz','pool_e_rate_hz','pool_i_rate_hz','delivered_conductance_ns'):
                    close(z[pre+'_'+key][g],diagnostic[key],'event-derived hidden '+key,atol=1e-7)
            runs.append({key:diagnostic[key] for key in ('events','observed_events','hidden_events')})
            counts=rebin(result,p,nu,.01)
            expected=z['counts10ms'][g] if isinner else z['train_counts10ms' if split=='train' else 'outer_counts5ms'][g]
            exact(expected,counts if split!='outer' else rebin(result,p,nu,.005),'raw observed counts')
            stats=dispersion(counts,condition,groups,weights,area)
            if split!='outer':
                pre='' if isinner else 'training_'
                close(z[pre+'rates'][g],rates(counts,area,weights),'raw rates')
                close(z[pre+'fano'][g],stats['fano'],'raw Fano')
                close(z[pre+'covariance'][g],stats['covariance'],'raw covariance')
            measures=timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],nr,network['area'],network['readout_indices'],tuple(network['observed_counts']))
            report=scoring.score(ctx['refs'][split],measures,condition,groups,weights)
            key='kernel_reports_json' if isinner else ('training_kernel_reports_json' if split=='train' else 'outer_kernel_reports_json')
            persisted=json.loads(z[key].item())[g]
            frozen_audit.compare_values(persisted['summary_rows'][0],report['summary_rows'][0],'raw kernel score')
            if split!='outer':
                counts_all.append(counts);stats_all.append(stats);reports.append(report);rate_rows.append(rates(counts,area,weights))
            if split=='outer':
                weak_audit.check_outer_metrics(z,g,result,counts,ctx,report,stats,condition,groups,weights)
                shape=model_audit.independent_shape(counts[None],ctx['data']['binned_counts'][ctx['test']],area,weights,ctx['data']['weights'][ctx['test']])
                compare_values(json.loads(z['outer_metrics_json'].item())[g],{key:shape[key] for key in ('shape_valid','peak_amplitude_error','peak_time_error_ms','postpeak_error')},'OUTER independent shape')
            if not isinner and u==4.:
                with np.load(ctx['parent_archive'],allow_pickle=False) as parent:weak_audit.check_replay(result,parent,prefix,p)
                with np.load(ctx['parent_archive'],allow_pickle=False) as parent:exact(result['state_cross_fraction'],parent[prefix+'state_cross_fraction'],'frozen c replay metadata')
                if str(z['variant'])=='weak_control':control_replays+=1
            baseline_path=path.with_name(f'{ctx["tag"]}_fold{int(z["fold"])}_u4_raw.npz') if isinner else path.with_name(f'{ctx["tag"]}_fold{int(z["fold"])}_weak_control_raw.npz')
            if baseline_path!=path:
                with np.load(baseline_path,allow_pickle=False) as baseline:
                    control=read_result(baseline,p,prefix)
                    control.update({key:baseline[prefix+key] for key in weak_audit.EXTRA})
                    first=min(onset for area_pulses in ctx['pulses'] for onset,duration in area_pulses)
                    check_prefix_and_private(result,control,prefix,p,first)
                prefix_identities+=1
        target=ctx['targets']['inner' if isinner else 'full']
        mask=ctx['val' if isinner else 'train'];data=ctx['data']
        expected=dict(mean_rates=np.asarray(rate_rows).mean(0),fano_valid=bool(all(np.isfinite(value['fano']).all() for value in stats_all)),
                      fano_distance=float(np.mean([fano_w1(target['stats']['fano'],value['fano'],area) for value in stats_all])),
                      kernel_score=float(np.mean([value['score'] for value in reports])),mmd=float(np.mean([value['mmd'] for value in reports])))
        dependency=weak_audit.summarize_covariance([value['covariance'] for value in stats_all],target['stats']['covariance'])
        summary_weights=z['sim_weights'] if isinner else saved['sim_train_weights']
        shape=model_audit.independent_shape(np.asarray(counts_all),data['binned_counts'][mask],area,summary_weights,data['weights'][mask])
        expected.update(dependency);expected.update(shape)
        row=json.loads(z['row_json' if isinner else 'training_row_json'].item());compare_values(row,expected,'raw summary')
        pre='' if isinner else 'training_'
        for key,value in {**dependency,**shape}.items():close(z[pre+key],value,'raw dependency/shape array '+key)
    return dict(all_checks_passed=True,path=str(path),sha256=digest,journal_sha256=sha(journal_path),
                audit_script_sha256=sha(__file__),model_audit_script_sha256=sha(model_audit.__file__),
                frozen_audit_script_sha256=sha(frozen_audit.__file__),weak_audit_script_sha256=sha(weak_audit.__file__),
                inner=isinner,setting=setting,row=row,control_replays=control_replays,prefix_identities=prefix_identities,physical_runs=len(runs),
                events=sum(row['events'] for row in runs),observed_events=sum(row['observed_events'] for row in runs),
                hidden_events=sum(row['hidden_events'] for row in runs))


def main():
    import mechanistic_resourcebalance_experiment as experiment
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-dir',type=Path,default=experiment.OUT)
    parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--available',action='store_true');args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True);records=[];record_paths=[];audit_sha=sha(__file__)
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            tag='_'.join(names);ctx=None
            paths=sorted([*(args.input_dir/'inner_raw').glob(f'{tag}_fold{fold}_*_raw.npz'),*(args.input_dir/'raw').glob(f'{tag}_fold{fold}_*_raw.npz')])
            for path in paths:
                journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
                if not journal.exists():continue
                cache=args.output_dir/(path.parent.name+'_'+path.stem+'_audit.json')
                row=json.loads(cache.read_text()) if cache.exists() else None
                if row is None or row['sha256']!=sha(path) or row['audit_script_sha256']!=audit_sha or row['model_audit_script_sha256']!=sha(model_audit.__file__) or row['journal_sha256']!=sha(journal):
                    if ctx is None:ctx=context(pair,fold,experiment)
                    row=audit_raw(path,ctx);cache.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
                    print(json.dumps(dict(status='raw_audit_pass',pair='/'.join(names),fold=fold,file=path.name)),flush=True)
                assert row['all_checks_passed'];records.append(row);record_paths.append(cache)
    if not args.available:
        manifest=json.loads((args.input_dir/'manifest.json').read_text());assert manifest['status']=='complete'
        assert len(records)==96 and sum(row['inner'] for row in records)==64
        assert sum(row['physical_runs'] for row in records)==256 and sum(row['control_replays'] for row in records)==64
    result=dict(all_checks_passed=True,raw_archives=len(records),inner_archives=sum(row['inner'] for row in records),
                final_archives=sum(not row['inner'] for row in records),physical_runs=sum(row['physical_runs'] for row in records),
                control_replays=sum(row['control_replays'] for row in records),events=sum(row['events'] for row in records),
                prefix_identities=sum(row['prefix_identities'] for row in records),
                observed_events=sum(row['observed_events'] for row in records),hidden_events=sum(row['hidden_events'] for row in records),
                script_sha256=audit_sha,model_audit_script_sha256=sha(model_audit.__file__),
                record_sha256={str(path):sha(path) for path in record_paths},
                scope='Independent physical/new-u input/current/noise/charge/condition/raw kernel/shape/dependency audit and u4 weak-parent replay; no simulator calls.')
    (args.output_dir/('available_audit.json' if args.available else 'raw_audit.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key!='record_sha256'}),flush=True)


if __name__=='__main__':main()
