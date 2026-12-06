"""Independent weak-state endpoint/physics audit; never calls a simulator.

The frozen factorial audit supplies already-reviewed physical identities and
the raw-MAT condition/reference reconstruction.  This file owns all new weak
state provenance, integrated residual covariance, replay, and selection checks.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

import audit_mechanistic_factorial as prior_audit
from audit_mechanistic_adaptation import sha, close, exact, rates, dispersion, fano_w1
from audit_mechanistic_crossarea import rebin, read_result, physical, audit_network, curve, isi
import mechanistic_factorial_score as scoring
import mechanistic_crossarea_timing as timing

ROOT = prior_audit.ROOT
OUT = ROOT / 'results/mechanistic_weakstate_audit'
EXTRA = prior_audit.EXTRA
REPLAY_FIELDS = (
    'spike_time_s', 'spike_step', 'spike_trial', 'spike_unit',
    'spike_pre_reset_mv', 'voltage_trace_mv', 'g_exc_trace_ns',
    'g_inh_trace_ns', 'current_trace_pa', 'visual_current_trace_pa',
    'adaptation_trace_pa', 'final_voltage_mv', 'final_g_exc_ns',
    'final_g_inh_ns', 'final_adaptation_pa', 'delivered_conductance_ns',
    *EXTRA,
)


def covariance_metrics(simulated, real):
    """Integrated 0..500 ms count residual metrics, graph before averaging."""
    simulated = np.asarray(simulated, dtype=float)
    real = np.asarray(real, dtype=float)
    if simulated.shape != (2, 2) or real.shape != (2, 2):
        raise ValueError('Two regional count covariances required')
    if not np.isfinite(simulated).all() or not np.isfinite(real).all():
        return dict(covariance_error=np.nan, cross_r=np.nan,
                    real_cross_r=np.nan, cross_r_error=np.nan, covariance_valid=False)
    scale = np.sqrt(np.maximum(np.diag(real), .05))
    error = float(np.linalg.norm((simulated-real) / np.outer(scale, scale)))
    denominator = np.sqrt(simulated[0, 0] * simulated[1, 1])
    real_denominator = np.sqrt(real[0, 0] * real[1, 1])
    r = float(simulated[0, 1]/denominator) if denominator > 0 else np.nan
    real_r = float(real[0, 1]/real_denominator) if real_denominator > 0 else np.nan
    valid = bool(np.isfinite([error, r, real_r]).all()
                 and np.all(np.diag(simulated) > 0) and np.all(np.diag(real) > 0)
                 and abs(r) <= 1+1e-12 and abs(real_r) <= 1+1e-12)
    return dict(covariance_error=error, cross_r=r, real_cross_r=real_r,
                cross_r_error=float(abs(r-real_r)), covariance_valid=valid)


def summarize_covariance(covariances, real):
    rows = [covariance_metrics(value, real) for value in covariances]
    return dict(graph_covariance_errors=np.array([row['covariance_error'] for row in rows]),
                graph_cross_r=np.array([row['cross_r'] for row in rows]),
                graph_cross_r_error=np.array([row['cross_r_error'] for row in rows]),
                real_cross_r=rows[0]['real_cross_r'],
                covariance_error=float(np.mean([row['covariance_error'] for row in rows])),
                cross_r_error=float(np.mean([row['cross_r_error'] for row in rows])),
                dependency_valid=bool(all(row['covariance_valid'] for row in rows)))


def independent_guards(rows, target_rates):
    """Baseline-relative rate/Fano and strict covariance/r nonworsening."""
    target = np.asarray(target_rates, dtype=float)
    baseline = rows[0]
    baseline_rates = np.asarray(baseline['mean_rates'], dtype=float)
    absolute = np.maximum(1., .1*target)
    relative = np.maximum(absolute, abs(baseline_rates-target)+.25)
    fano_limit = baseline['fano_distance'] + max(.2, .25*baseline['fano_distance'])
    answer = []
    for row in rows:
        rate_error = abs(np.asarray(row['mean_rates'])-target)
        added = dict(
            absolute_rate_closure_pass=bool(np.all(rate_error <= absolute)),
            relative_rate_guard_pass=bool(np.all(rate_error <= relative)),
            fano_guard_pass=bool(row['fano_distance'] <= fano_limit),
            kernel_score_finite=bool(np.isfinite(row['kernel_score'])),
            covariance_guard_pass=bool(row['dependency_valid']
                                      and row['covariance_error'] <= baseline['covariance_error']+1e-10),
            cross_r_guard_pass=bool(row['dependency_valid']
                                   and row['cross_r_error'] <= baseline['cross_r_error']+1e-10),
            relative_rate_band=relative,
            absolute_rate_band=absolute,
            max_rate_violation=float(np.maximum(rate_error/relative-1.,0.).max()),
            mean_relative_rate_error=float(np.mean(rate_error/np.maximum(target,1.))),
            reference_condition_mean_rates=baseline_rates,
            reference_condition_fano_distance=baseline['fano_distance'],
            reference_condition_cross_r_error=baseline['cross_r_error'],
            reference_condition_covariance_error=baseline['covariance_error'],
        )
        added['eligible'] = bool(added['relative_rate_guard_pass'] and row['fano_valid']
                                and added['fano_guard_pass'] and added['kernel_score_finite']
                                and added['covariance_guard_pass'] and added['cross_r_guard_pass'])
        answer.append(dict(row, **added))
    return answer


def choose(rows):
    valid = [index for index, row in enumerate(rows) if row['eligible']]
    return (min(valid, key=lambda index: rows[index]['kernel_score']), False) if valid else (0, True)


def context(pair, fold, experiment):
    ctx = prior_audit.context(pair, fold)
    prior_path = prior_audit.INPUT / f'{ctx["tag"]}_fold{fold}_fit.npz'
    prior_manifest = json.loads((prior_audit.INPUT/'manifest.json').read_text())
    assert sha(prior_path) == prior_manifest['output_fit_sha256'][prior_path.name]
    with np.load(prior_path, allow_pickle=False) as z:
        exact(z['variant_names'], ['current', 'condition', 'state', 'both'], 'prior variant order')
        definitions = json.loads(z['variant_settings_json'].item())
        condition = definitions[1]
        assert condition['name'] == 'condition' and condition['state_fraction'] == 0
        shrink = float(condition['shrink'])
        for prefix, key in (('inner_condition_', 'inner'), ('full_condition_', 'full')):
            prior_audit.condition_archive(z, prefix, ctx['fitted'][key])
        replay_path = Path(str(z['archive_paths'][1]))
        assert sha(replay_path) == str(z['archive_sha256'][1])
    ctx.update(prior_path=prior_path, prior_condition_archive=replay_path,
               condition_shrink=shrink, experiment=experiment)
    return ctx


def check_replay(result, parent, prefix, p):
    # Times are deliberately stored as integer steps and reconstructed from p;
    # compare the independently restored parent result, not a nonexistent
    # serialized spike_time_s array.
    restored=read_result(parent,p,prefix)
    restored.update({key:parent[prefix+key] for key in EXTRA})
    keys=set(REPLAY_FIELDS)|set(result).intersection(restored)
    for key in keys:
        # Canonical OFF c=0 differs only in an inactive metadata constant from
        # the frozen c=.5 OFF control. Its physical/private/unused state draws
        # and gain arrays must still replay exactly.
        if key == 'state_cross_fraction':
            continue
        exact(result[key], restored[key], 'full CONDITION replay '+key)


def check_outer_metrics(z, graph, result, counts, ctx, report, stats, conditions, groups, weights):
    saved=ctx['saved']; area=saved['area']; data=ctx['data']; mask=ctx['test']
    actual=saved['real_counts5ms'].reshape(len(saved['real_counts5ms']),75,2,len(area)).sum(2)
    truth=dispersion(actual,saved['real_conditions'],saved['real_groups'],saved['real_weights'],area)
    cov=covariance_metrics(stats['covariance'],truth['covariance'])
    actual_curve=curve(actual,area,saved['real_weights']);sim_curve=curve(counts,area,weights)
    real_weight=data['weights'][mask]
    num=np.einsum('r,ruk->uk',real_weight,data['isi_numerators'][mask]);den=np.einsum('r,ru->u',real_weight,data['isi_denominators'][mask])
    real_num=np.array([num[area==a].sum(0) for a in (0,1)]);real_den=np.array([den[area==a].sum() for a in (0,1)])
    sim_num,sim_den=isi(result,area)
    real_cdf=np.divide(real_num,real_den[:,None],out=np.zeros((2,5)),where=real_den[:,None]>0)
    sim_cdf=np.divide(sim_num,sim_den[:,None],out=np.zeros((2,5)),where=sim_den[:,None]>0)
    expected=dict(area_psth_rmse_hz=float(np.sqrt(np.mean((actual_curve[25:]-sim_curve[25:])**2))),
                  kernel_score=report['score'],mmd=report['mmd'],covariance_error=cov['covariance_error'],
                  fano_distribution_w1=fano_w1(truth['fano'],stats['fano'],area),
                  cross_covariance_sim=stats['covariance'][0,1],cross_covariance_real=truth['covariance'][0,1],
                  real_cross_r=cov['real_cross_r'],sim_cross_r=cov['cross_r'],
                  simulated_fano_valid_units=int(np.isfinite(stats['fano']).sum()),
                  real_fano_valid_units=int(np.isfinite(truth['fano']).sum()),
                  kernel_rr=report['summary_rows'][0]['rr'],kernel_ss=report['summary_rows'][0]['ss'],
                  kernel_rs=report['summary_rows'][0]['rs'],isi_cdf_mae=float(np.mean(abs(real_cdf-sim_cdf))))
    real_rates=rates(actual,area,saved['real_weights']);sim_rates=rates(counts,area,weights)
    for a,name in enumerate(('cip','v3a')):
        expected.update({f'{name}_psth_rmse_hz':float(np.sqrt(np.mean((actual_curve[25:,a]-sim_curve[25:,a])**2))),
                         f'{name}_baseline_rate_real':float(real_rates[a]),f'{name}_baseline_rate_sim':float(sim_rates[a]),
                         f'{name}_post_rate_real':float(real_rates[a+2]),f'{name}_post_rate_sim':float(sim_rates[a+2]),
                         f'{name}_fano_real_median':float(np.nanmedian(truth['fano'][area==a])),
                         f'{name}_fano_sim_median':float(np.nanmedian(stats['fano'][area==a])),
                         f'{name}_unit_mean_rate_w1':float(wasserstein_distance(truth['mean'][area==a]/.5,stats['mean'][area==a]/.5)),
                         f'{name}_population_variance_real':float(truth['covariance'][a,a]),
                         f'{name}_population_variance_sim':float(stats['covariance'][a,a])})
    row=json.loads(z['outer_metrics_json'].item())[graph]
    for key,value in expected.items():
        close(row[key],value,'raw OUTER '+key)
    return cov


def audit_raw(path, ctx):
    experiment=ctx['experiment']; path=Path(path)
    journal_path=path.with_name(path.name.replace('_raw.npz','_journal.json'))
    journal=json.loads(journal_path.read_text());digest=sha(path)
    assert journal['output_sha256']==digest
    assert journal['provenance']==experiment.checkpoint_provenance(ctx['prior_path'])
    isinner=path.parent.name=='inner_raw';saved=ctx['saved'];p=ctx['p'];area=saved['area'];nu=len(area)
    runs=[];train_rates=[];train_stats=[];reports=[];control_replays=0
    with np.load(path,allow_pickle=False) as z:
        setting=json.loads(z['setting_json'].item())
        assert float(setting['shrink'])==ctx['condition_shrink']
        fitted=ctx['fitted']['inner' if isinner else 'full']
        prior_audit.condition_archive(z,'condition_fit_',fitted)
        assert str(z['source_sha256'])==sha(experiment.__file__)
        assert str(z['engine_sha256'])==sha(experiment.engine.__file__)
        assert str(z['parent_fit_sha256'])==sha(ctx['prior_path'])
        assert json.loads(z['bandwidth_json'].item())==ctx['bandwidths']['inner' if isinner else 'outer']
        loops=[('inner',g,f'graph{g}_',192) for g in (0,1)] if isinner else [(split,g,f'{split}_graph{g}_',nr) for split,nr in (('train',576),('outer',192)) for g in (0,1)]
        for split,g,prefix,nr in loops:
            unconfigured=ctx['nets']['train' if split=='inner' else split][g]
            network=audit_network(z,prefix+'network_',unconfigured,p,saved['parent_currents'],saved['parent_family'],saved['parent_strength_ns'])
            result=read_result(z,p,prefix);result.update({key:z[prefix+key] for key in EXTRA})
            assert int(result['n_trials'])==nr
            if split=='inner':
                cond=z['sim_conditions'];groups=z['sim_groups'];weights=z['sim_weights']
                seed=int(saved['training_seeds'][g])+86000001
            else:
                cond=saved['sim_train_conditions' if split=='train' else 'sim_conditions']
                groups=saved['sim_train_groups' if split=='train' else 'sim_groups']
                weights=saved['sim_train_weights' if split=='train' else 'sim_weights']
                seed=int(saved['training_seeds' if split=='train' else 'test_seeds'][g])
            assert int(result['simulation_seed'])==seed
            gains=1+float(setting['shrink'])*fitted['modulation']
            close(result['condition_gains'],gains[cond],'known-condition trial gains')
            close(gains.mean(0),[1,1],'mean1 condition gains',atol=1e-13)
            assert np.all(gains>=.5-1e-12) and np.all(gains<=1.5+1e-12)
            first_gain=np.r_[gains[cond[0]][area],np.repeat(gains[cond[0]],4),np.ones(8),np.repeat(gains[cond[0]].mean(),4)]
            adjusted=dict(network)
            for key in ('visual_current_exc_pa','visual_current_inh_pa'):
                adjusted[key]=network[key]*first_gain
            diagnostic=physical(result,adjusted,p,ctx['mechanism'],ctx['profiles'])
            prior_audit.noise_and_current(result,network,p,setting)
            if not isinner:
                pre='training' if split=='train' else 'outer'
                for key in ('pool_rate_hz','pool_e_rate_hz','pool_i_rate_hz','delivered_conductance_ns'):
                    close(z[pre+'_'+key][g],diagnostic[key],'raw hidden diagnostic '+key,atol=1e-7)
            runs.append({key:diagnostic[key] for key in ('events','observed_events','hidden_events')})
            counts=rebin(result,p,nu,.01)
            expected=z['counts10ms'][g] if isinner else z['train_counts10ms' if split=='train' else 'outer_counts5ms'][g]
            exact(expected,counts if split!='outer' else rebin(result,p,nu,.005),'raw observed counts')
            stats=dispersion(counts,cond,groups,weights,area)
            if split!='outer':
                pre='' if isinner else 'training_'
                close(z[pre+'rates'][g],rates(counts,area,weights),'raw rates')
                close(z[pre+'fano'][g],stats['fano'],'raw Fano')
                close(z[pre+'covariance'][g],stats['covariance'],'raw covariance')
            measures=timing.population_measures_from_events(result['spike_time_s'],result['spike_trial'],result['spike_unit'],nr,network['area'],network['readout_indices'],tuple(network['observed_counts']))
            report=scoring.score(ctx['refs'][split],measures,cond,groups,weights)
            key='kernel_reports_json' if isinner else ('training_kernel_reports_json' if split=='train' else 'outer_kernel_reports_json')
            persisted=json.loads(z[key].item())[g]
            prior_audit.compare_values(persisted['summary_rows'][0],report['summary_rows'][0],'rawtrial kernel')
            if split in ('inner','train'):
                train_rates.append(rates(counts,area,weights));train_stats.append(stats);reports.append(report)
            if not isinner and float(setting['state_fraction'])==0:
                with np.load(ctx['prior_condition_archive'],allow_pickle=False) as parent:
                    check_replay(result,parent,prefix,p)
                if str(z['variant'])=='condition':control_replays+=1
            if split=='outer':
                check_outer_metrics(z,g,result,counts,ctx,report,stats,cond,groups,weights)
        target=ctx['targets']['inner' if isinner else 'full']
        covariance=summarize_covariance([value['covariance'] for value in train_stats],target['stats']['covariance'])
        row=json.loads(z['row_json' if isinner else 'training_row_json'].item())
        expected=dict(mean_rates=np.asarray(train_rates).mean(0),fano_valid=bool(all(np.isfinite(value['fano']).all() for value in train_stats)),
                      fano_distance=float(np.mean([fano_w1(target['stats']['fano'],value['fano'],area) for value in train_stats])),
                      kernel_score=float(np.mean([value['score'] for value in reports])),mmd=float(np.mean([value['mmd'] for value in reports])))
        expected.update(covariance)
        for key in expected:
            assert key in row, ('Missing independently checked raw summary',key)
        prior_audit.compare_values(row,expected,'raw summary')
        pre='' if isinner else 'training_'
        for key,value in covariance.items():
            close(z[pre+key],value,'raw dependency array '+key)
    return dict(all_checks_passed=True,path=str(path),sha256=digest,journal_sha256=sha(journal_path),
                audit_script_sha256=sha(__file__),prior_audit_script_sha256=sha(prior_audit.__file__),
                inner=isinner,setting=setting,row={key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in row.items()},
                control_replays=control_replays,
                physical_runs=len(runs),events=sum(value['events'] for value in runs),
                observed_events=sum(value['observed_events'] for value in runs),hidden_events=sum(value['hidden_events'] for value in runs))


def main():
    import mechanistic_weakstate_experiment as experiment
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=experiment.OUT)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--available',action='store_true')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    records=[];record_paths=[];audit_sha=sha(__file__)
    for pair,names in enumerate(experiment.fit.coarse.PAIRS):
        for fold in range(4):
            tag='_'.join(names);ctx=None
            paths=sorted([*(args.input_dir/'inner_raw').glob(f'{tag}_fold{fold}_*_raw.npz'),*(args.input_dir/'raw').glob(f'{tag}_fold{fold}_*_raw.npz')])
            for path in paths:
                journal=path.with_name(path.name.replace('_raw.npz','_journal.json'))
                if not journal.exists():continue
                cache=args.output_dir/(path.parent.name+'_'+path.stem+'_audit.json')
                record=json.loads(cache.read_text()) if cache.exists() else None
                if record is None or record['sha256']!=sha(path) or record['audit_script_sha256']!=audit_sha or record['journal_sha256']!=sha(journal):
                    if ctx is None:ctx=context(pair,fold,experiment)
                    record=audit_raw(path,ctx);cache.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
                    print(json.dumps(dict(status='raw_audit_pass',pair='/'.join(names),fold=fold,file=path.name)),flush=True)
                assert record['all_checks_passed'];records.append(record);record_paths.append(cache)
    if not args.available:
        manifest=json.loads((args.input_dir/'manifest.json').read_text());assert manifest['status']=='complete'
        assert len(records)==176 and sum(row['inner'] for row in records)==144
        assert sum(row['physical_runs'] for row in records)==416
        assert sum(row['control_replays'] for row in records)==64
    result=dict(all_checks_passed=True,raw_archives=len(records),inner_archives=sum(row['inner'] for row in records),
                final_archives=sum(not row['inner'] for row in records),physical_runs=sum(row['physical_runs'] for row in records),
                events=sum(row['events'] for row in records),observed_events=sum(row['observed_events'] for row in records),
                hidden_events=sum(row['hidden_events'] for row in records),script_sha256=audit_sha,
                control_replays=sum(row['control_replays'] for row in records),
                prior_audit_script_sha256=sha(prior_audit.__file__),
                record_sha256={str(path):sha(path) for path in record_paths},
                scope='Independent raw endpoint/physical/current/noise/condition/kernel checks plus integrated covariance/r reconstruction. No simulator calls.')
    (args.output_dir/('available_audit.json' if args.available else 'raw_audit.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
