"""Closure-first calibration of the frozen six-current recruitment LIF engine."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import mechanistic_lif_recruitment as recruitment
fit=recruitment.fit
lif=recruitment.lif
OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_closure'
PROTOCOL=lif.ROOT/'simulation_network/mechanistic_closure_protocol_zh.md'


def rate_band(target):return np.maximum(1.,.1*np.asarray(target))


def normalized_excess(rates,target):
    return float(np.max(np.maximum(abs(np.asarray(rates)-target)-rate_band(target),0.)/rate_band(target)))


def score_key(rates,target,shape_error):
    return (normalized_excess(rates,target),float(np.mean(abs(np.asarray(rates)-target)/np.maximum(target,1.))),float(shape_error))


def lex_accept(current,proposal):
    """Keys=(max normalized postmean excess, mean relative error, shape MSE)."""
    if current[0]<=1e-12:return proposal[0]<=1e-12 and proposal[2]<current[2]-1e-12
    for old,new,tolerance in zip(current,proposal,(1e-9,1e-9,1e-12)):
        if new<old-tolerance:return True
        if new>old+tolerance:return False
    return False


def baseline_calibration(networks,p,target,seeds):
    """Eleven full576 points: bounds then nine common-seed area bisections."""
    points=[];values=[]
    baseline_p=replace(p,end_s=0.)
    def evaluate(currents):
        rates=[]
        for network,seed in zip(networks,seeds):
            model=recruitment.current_network(network,np.r_[currents,np.zeros(4)])
            result=lif.simulate(model,baseline_p,'local_only',(),576,int(seed))
            rates.append(fit.area_rates(fit.simulated_counts(result,baseline_p,len(network['area'])),network['area'])[:2])
        points.append(np.asarray(currents).copy());values.append(np.asarray(rates));return np.mean(rates,axis=0)
    lo=np.zeros(2);hi=np.full(2,500.);rlo=evaluate(lo);rhi=evaluate(hi)
    bracket=(target>=np.minimum(rlo,rhi))&(target<=np.maximum(rlo,rhi))
    for _ in range(9):
        middle=(lo+hi)/2.;rates=evaluate(middle)
        lower=rates<target;lo=np.where(lower,middle,lo);hi=np.where(lower,hi,middle)
    points=np.asarray(points);values=np.asarray(values);mean=values.mean(1)
    closest=np.argmin(abs(mean-target),axis=0);chosen=points[closest,np.arange(2)];chosen_rates=mean[closest,np.arange(2)]
    monotonic_violation=[]
    for a in (0,1):
        order=np.argsort(points[:,a],kind='stable');monotonic_violation.append(float(np.max(np.maximum(-np.diff(mean[order,a]),0.),initial=0.)))
    return chosen,dict(points=points,rates=values,bracketed=bracket,closest_indices=closest,selected_rates=chosen_rates,
                       monotonic_violation_hz=np.asarray(monotonic_violation),nonmonotonic=np.asarray(monotonic_violation)>.25,
                       rate_closure_pass=np.all(abs(chosen_rates-target)<=rate_band(target)))


def constrained_step(parameters,J,mean_J,residual,current_mean,target_mean,damping):
    """One fixed SLSQP QP; postmean ridge fallback adds no simulated calls."""
    gram=J.T@J;D=np.diag(np.maximum(np.diag(gram),1e-6))
    low=np.maximum(-100.,-np.asarray(parameters));high=np.minimum(100.,700.-np.asarray(parameters))
    constraint_low=target_mean-.5*rate_band(target_mean)-current_mean
    constraint_high=target_mean+.5*rate_band(target_mean)-current_mean
    objective=lambda delta:.5*np.sum((J@delta-residual)**2)+.5*damping*delta@D@delta
    gradient=lambda delta:J.T@(J@delta-residual)+damping*D@delta
    constraints=[dict(type='ineq',fun=lambda delta:mean_J@delta-constraint_low,jac=lambda delta:mean_J),
                 dict(type='ineq',fun=lambda delta:constraint_high-mean_J@delta,jac=lambda delta:-mean_J)]
    answer=minimize(objective,np.zeros(4),jac=gradient,bounds=list(zip(low,high)),constraints=constraints,
                    method='SLSQP',options=dict(maxiter=100,ftol=1e-10))
    linear=mean_J@answer.x
    valid=bool(answer.success and np.all(linear>=constraint_low-1e-7) and np.all(linear<=constraint_high+1e-7)
               and np.all(answer.x>=low-1e-7) and np.all(answer.x<=high+1e-7))
    if valid:delta=answer.x
    else:
        A=mean_J/rate_band(target_mean)[:,None];b=(target_mean-current_mean)/rate_band(target_mean)
        G=A.T@A;regularizer=np.diag(np.maximum(np.diag(G),1e-6))
        delta=np.linalg.solve(G+damping*regularizer,A.T@b);delta=np.clip(delta,low,high)
    return delta,dict(qp_success=valid,qp_status=int(answer.status),qp_iterations=int(answer.nit),qp_message=str(answer.message),
                      linear_constraint_low=constraint_low,linear_constraint_high=constraint_high,proposed_linear_means=current_mean+mean_J@delta)


def visual_calibration(networks,p,target_windows,target_mean,seeds,mechanism,baseline,initial_visual):
    normalizer=np.maximum(target_windows[2:],5.);visual=np.clip(np.asarray(initial_visual),0.,700.)
    points=[];moments_log=[];rates_log=[];roles=[];keys_log=[];jacobians=[];mean_jacobians=[];singular=[];accepted=[];damping_log=[];qp=[]
    damping=1.
    def evaluate(value,role):
        counts=[];moments=[];rates=[]
        for network,seed in zip(networks,seeds):
            result=recruitment.simulate(recruitment.current_network(network,np.r_[baseline,value]),p,fit.VISUAL_PULSES,576,int(seed),mechanism)
            generated=fit.simulated_counts(result,p,len(network['area']));counts.append(generated)
            moments.append(recruitment.window_moments(generated,network['area']));rates.append(fit.area_rates(generated,network['area']))
        points.append(value.copy());moments_log.append(np.asarray(moments));rates_log.append(np.asarray(rates));roles.append(role)
        averaged=np.mean(moments,axis=0);averaged_rates=np.mean(rates,axis=0)
        shape=float(np.mean(((averaged[2:]-target_windows[2:])/normalizer)**2))
        key=score_key(averaged_rates[2:],target_mean,shape);keys_log.append(key)
        return dict(counts=np.asarray(counts),moments=np.asarray(moments),rates=np.asarray(rates),mean_moments=averaged,
                    mean_rates=averaged_rates,key=key,point_index=len(points)-1)
    current=evaluate(visual,'initial')
    for iteration in range(4):
        J=np.empty((6,4));mean_J=np.empty((2,4))
        for k in range(4):
            step=20. if visual[k]+20.<=700. else -20.
            value=visual.copy();value[k]=np.clip(value[k]+step,0.,700.);actual_step=value[k]-visual[k]
            evaluated=evaluate(value,f'iteration{iteration}_parameter{k}')
            J[:,k]=(evaluated['mean_moments'][2:]-current['mean_moments'][2:])/(normalizer*actual_step)
            mean_J[:,k]=(evaluated['mean_rates'][2:]-current['mean_rates'][2:])/actual_step
        residual=(target_windows[2:]-current['mean_moments'][2:])/normalizer
        delta,qp_result=constrained_step(visual,J,mean_J,residual,current['mean_rates'][2:],target_mean,damping)
        proposal=np.clip(visual+delta,0.,700.);value=evaluate(proposal,f'iteration{iteration}_proposal')
        better=lex_accept(current['key'],value['key'])
        jacobians.append(J);mean_jacobians.append(mean_J);singular.append(np.linalg.svd(J,compute_uv=False));accepted.append(better);damping_log.append(damping);qp.append(qp_result)
        if better:visual=proposal;current=value;damping*=.5
        else:damping*=2.
    assert len(points)==21
    return np.r_[baseline,visual],current,dict(points=np.asarray(points),moments=np.asarray(moments_log),rates=np.asarray(rates_log),roles=np.asarray(roles),
        jacobians=np.asarray(jacobians),mean_jacobians=np.asarray(mean_jacobians),singular_values=np.asarray(singular),
        jacobian_ranks=np.asarray([np.linalg.matrix_rank(x) for x in jacobians]),accepted=np.asarray(accepted),damping=np.asarray(damping_log),
        qp_success=np.array([r['qp_success'] for r in qp]),qp_status=np.array([r['qp_status'] for r in qp]),qp_iterations=np.array([r['qp_iterations'] for r in qp]),
        qp_messages=np.array([r['qp_message'] for r in qp]),linear_constraint_low=np.array([r['linear_constraint_low'] for r in qp]),
        linear_constraint_high=np.array([r['linear_constraint_high'] for r in qp]),proposed_linear_means=np.array([r['proposed_linear_means'] for r in qp]),
        point_keys=np.asarray(keys_log),final_point_index=current['point_index'],final_key=np.asarray(current['key']),
        final_active_bounds=(np.isclose(visual,0.)|np.isclose(visual,700.)))


def choose(rows):
    eligible=[r for r in rows if r['eligible']]
    if eligible:return min(eligible,key=lambda r:r['training_window_rmse']),False
    return min(rows,key=lambda r:(r['postmean_violation'],r['mean_relative_rate_error'],r['training_window_rmse'])),True


def checks():
    assert lex_accept((.1,.1,.5),(.05,.2,.7))
    assert not lex_accept((0.,.1,.5),(.001,.01,.1))
    assert lex_accept((0.,.1,.5),(0.,.2,.4))
    assert not lex_accept((0.,.1,.5),(0.,.01,.5))
    J=np.eye(6,4)*.01;A=np.array([[.1,0.,0.,0.],[0.,.1,0.,0.]])
    delta,result=constrained_step(np.ones(4)*100,J,A,np.ones(6)*.1,np.array([10.,10.]),np.array([10.,10.]),1.)
    assert np.all(abs(delta)<=100.) and np.all(np.isfinite(delta))


def process_job(job):
    pair_index,fold,out=job;names=fit.coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    data=fit.real_data(names);area=data['area'];sizes=tuple(int((area==a).sum()) for a in (0,1))
    test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    parent_path=recruitment.OUT/f'{tag}_fold{fold}_local_only_fit.npz'
    parent_manifest=json.loads((recruitment.OUT/'manifest.json').read_text())
    if any(parent_manifest['mat_sha256'][k]!=v for k,v in data['sources'].items()):raise AssertionError('Recording changed')
    if fit.sha(parent_path)!=parent_manifest['output_fit_sha256'][parent_path.name]:raise AssertionError('Parent artifact changed')
    filename=parent_path.name;output_path=out/filename;journal_path=out/filename.replace('_fit.npz','_journal.json')
    if output_path.exists() or journal_path.exists():
        if not(output_path.exists() and journal_path.exists()):raise AssertionError('Partial case preserved; explicit recovery required')
        cached=json.loads(journal_path.read_text())
        if cached['script_sha256']!=fit.sha(__file__) or cached['protocol_sha256']!=fit.sha(PROTOCOL) or cached['parent_sha256']!=fit.sha(parent_path) or cached['output_sha256']!=fit.sha(output_path):
            raise AssertionError('Existing output provenance differs')
        print(json.dumps(dict(status='reused_complete_case',pair=pair,fold=fold)),flush=True);return cached['result']
    with np.load(parent_path) as parent:
        p=lif.Parameters(**json.loads(parent['parameters_json'].item()));warmstarts=parent['all_mechanism_parameters'][:,2:].copy()
        graph_seeds=parent['train_graph_seeds'].copy();outer_graph_seeds=parent['test_graph_seeds'].copy()
        training_seeds=parent['training_seeds'].copy();test_seeds=parent['test_seeds'].copy();frozen_noise=parent['frozen_noise'].item()
        np.testing.assert_array_equal(parent['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(parent['test_rows'],data['source_rows'][test])
    networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in graph_seeds]
    outer_networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in outer_graph_seeds]
    target=recruitment.window_moments(data['binned_counts'][train],area,data['weights'][train]);target_full=fit.target_statistics(data,train)
    baseline,stage_a=baseline_calibration(networks,p,target[:2],training_seeds)
    train_condition=np.tile(np.arange(96),6);train_group=np.repeat(np.unique(data['group'][train]),96);train_weights=np.ones(576)
    test_condition=np.tile(np.arange(96),2);test_group=np.repeat(np.unique(data['group'][test]),96);test_weights=np.ones(192)
    fits=[];rows=[]
    for index,mechanism in enumerate(recruitment.MECHANISMS):
        parameters,current,history=visual_calibration(networks,p,target,target_full['rates'][2:],training_seeds,mechanism,baseline,warmstarts[index])
        np.testing.assert_allclose(current['mean_rates'][:2],stage_a['selected_rates'],rtol=0,atol=1e-12)
        stats=[fit.dispersion(counts,train_condition,train_group,train_weights,area) for counts in current['counts']]
        w1=float(np.mean([fit.fano_distance(target_full['dispersion'],s,area) for s in stats]));error=abs(current['mean_rates']-target_full['rates'])
        row=dict(pair=pair,fold=fold,family='local_only',mechanism=mechanism.name,frozen_noise=frozen_noise,
                 baseline_closure_pass=bool(np.all(error[:2]<=rate_band(target_full['rates'][:2]))),
                 postmean_closure_pass=bool(np.all(error[2:]<=rate_band(target_full['rates'][2:]))),
                 rate_closure_pass=bool(np.all(error<=rate_band(target_full['rates']))),fano_valid=bool(all(np.isfinite(s['fano']).all() for s in stats)),
                 training_fano_distance=w1,training_window_rmse=float(np.sqrt(current['key'][2])),
                 training_eight_window_rmse=float(np.sqrt(np.mean(((current['mean_moments']-target)/np.maximum(target,5.))**2))),
                 postmean_violation=float(current['key'][0]),mean_relative_rate_error=float(np.mean(error/np.maximum(target_full['rates'],1.))))
        for k,label in enumerate(recruitment.PARAMETER_NAMES):row[f'current_{label}_pa']=float(parameters[k])
        for k,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):
            row[f'target_{label}_hz']=float(target_full['rates'][k]);row[f'fit_{label}_hz']=float(current['mean_rates'][k])
        rows.append(row);fits.append(dict(parameters=parameters,current=current,history=history,fano=np.array([s['fano'] for s in stats]),covariance=np.array([s['covariance'] for s in stats])))
    parent_w1=rows[0]['training_fano_distance'];allowance=max(.2,.25*parent_w1)
    for row in rows:
        row['fano_guard_pass']=row['training_fano_distance']<=parent_w1+allowance
        row['eligible']=row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass']
    winner,failed=choose(rows);selected=rows.index(winner)
    candidate_rows=[dict(**row,selected=i==selected,no_eligible_candidate=failed) for i,row in enumerate(rows)]
    actual_isi=fit.real_isi(data,test);actual_moments=recruitment.window_moments(data['binned_counts'][test],area,data['weights'][test])
    normalizer=np.maximum(target[2:],5.);all_results=[];all_fine=[];all_curves=[];all_fano=[];all_covariance=[];outer_rows=[]
    for index,mechanism in enumerate(recruitment.MECHANISMS):
        results=[];fine=[];curves=[];fanos=[];covariances=[]
        for graph,(network,seed) in enumerate(zip(outer_networks,test_seeds)):
            result=recruitment.simulate(recruitment.current_network(network,fits[index]['parameters']),p,fit.VISUAL_PULSES,192,int(seed),mechanism)
            counts=fit.simulated_counts(result,p,len(area));results.append(result);fine.append(fit.simulated_counts(result,p,len(area),.005))
            metric,real_stats,sim_stats,real_curve,sim_curve=fit.evaluation(data['binned_counts'][test],counts,area,data['condition'][test],data['group'][test],data['weights'][test],
                test_condition,test_group,test_weights,actual_isi,fit.simulated_isi(result,area))
            generated_moments=recruitment.window_moments(counts,area,test_weights)
            metric['heldout_window_rmse']=float(np.sqrt(np.mean(((generated_moments-actual_moments)/np.maximum(target,5.))**2)))
            metric['heldout_postwindow_rmse']=float(np.sqrt(np.mean(((generated_moments[2:]-actual_moments[2:])/normalizer)**2)))
            postnorm=np.maximum(target_full['rates'][2:],5.)
            real_contrast=(actual_moments[2:4]-actual_moments[6:8])/postnorm;sim_contrast=(generated_moments[2:4]-generated_moments[6:8])/postnorm
            metric['heldout_early_late_contrast_rmse']=float(np.sqrt(np.mean((sim_contrast-real_contrast)**2)))
            context=dict(pair=pair,fold=fold,family='local_only',mechanism=mechanism.name,graph_index=graph,
                         graph_seed=int(outer_graph_seeds[graph]),no_eligible_candidate=failed)
            outer_rows.append(dict(**context,model=mechanism.name,**metric))
            if index==selected:outer_rows.append(dict(**context,model='selected',**metric))
            curves.append(sim_curve);fanos.append(sim_stats['fano']);covariances.append(sim_stats['covariance'])
        all_results.append(results);all_fine.append(fine);all_curves.append(curves);all_fano.append(fanos);all_covariance.append(covariances)
    coverage=[]
    for network in networks+outer_networks:
        wi=network['weights_inh_ns'][0];E=~network['inhibitory']
        coverage.append([float(np.mean(wi[E&(network['area']==a)].sum(1)==0.)) for a in (0,1)])
    spike_arrays={};trace_arrays={}
    for index,results in enumerate(all_results):
        for graph,result in enumerate(results):
            keep=(result['spike_time_s']>=-.25)&(result['spike_time_s']<.5)
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):spike_arrays[f'mechanism{index}_graph{graph}_{key}']=result[key][keep]
            for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace'):
                trace_arrays[f'mechanism{index}_graph{graph}_{key}']=result[key]
    np.savez_compressed(output_path,pair=pair,fold=fold,family='local_only',area=area,unit_labels=data['unit_labels'],
        mechanism_names=np.array([m.name for m in recruitment.MECHANISMS]),mechanism_json=json.dumps([asdict(m) for m in recruitment.MECHANISMS]),
        parameter_names=np.array(recruitment.PARAMETER_NAMES),parameter_bounds=recruitment.BOUNDS,
        all_mechanism_parameters=np.array([f['parameters'] for f in fits]),selected_mechanism=winner['mechanism'],selected_mechanism_index=selected,
        no_eligible_candidate=failed,frozen_noise=frozen_noise,all_sim_counts5ms=np.asarray(all_fine),sim_counts5ms=np.asarray(all_fine[selected]),parent_counts5ms=np.asarray(all_fine[0]),
        real_counts5ms=data['fine_counts5ms'][test],real_conditions=data['condition'][test],real_groups=data['group'][test],real_weights=data['weights'][test],
        sim_conditions=test_condition,sim_groups=test_group,sim_weights=test_weights,
        all_mechanism_train_counts=np.array([f['current']['counts'] for f in fits]),real_train_counts=data['binned_counts'][train],
        real_train_conditions=data['condition'][train],real_train_groups=data['group'][train],real_train_weights=data['weights'][train],
        sim_train_conditions=train_condition,sim_train_groups=train_group,sim_train_weights=train_weights,
        target_training_windows=target,target_training_moments=target,target_training_rates=target_full['rates'],moment_normalizer=np.maximum(target,5.),
        baseline_parameters=baseline,baseline_points=stage_a['points'],baseline_rates=stage_a['rates'],baseline_bracketed=stage_a['bracketed'],
        baseline_closest_indices=stage_a['closest_indices'],baseline_selected_rates=stage_a['selected_rates'],baseline_monotonic_violation_hz=stage_a['monotonic_violation_hz'],
        baseline_nonmonotonic=stage_a['nonmonotonic'],baseline_rate_closure_pass=stage_a['rate_closure_pass'],
        visual_warmstarts=warmstarts,visual_points=np.array([f['history']['points'] for f in fits]),
        visual_moments=np.array([f['history']['moments'] for f in fits]),visual_rates=np.array([f['history']['rates'] for f in fits]),
        visual_roles=fits[0]['history']['roles'],visual_point_keys=np.array([f['history']['point_keys'] for f in fits]),
        visual_final_point_index=np.array([f['history']['final_point_index'] for f in fits]),
        visual_jacobians=np.array([f['history']['jacobians'] for f in fits]),visual_mean_jacobians=np.array([f['history']['mean_jacobians'] for f in fits]),
        visual_singular_values=np.array([f['history']['singular_values'] for f in fits]),visual_ranks=np.array([f['history']['jacobian_ranks'] for f in fits]),
        visual_accepted=np.array([f['history']['accepted'] for f in fits]),visual_damping=np.array([f['history']['damping'] for f in fits]),
        qp_success=np.array([f['history']['qp_success'] for f in fits]),qp_status=np.array([f['history']['qp_status'] for f in fits]),
        qp_iterations=np.array([f['history']['qp_iterations'] for f in fits]),qp_messages=np.array([f['history']['qp_messages'] for f in fits]),
        qp_linear_low=np.array([f['history']['linear_constraint_low'] for f in fits]),qp_linear_high=np.array([f['history']['linear_constraint_high'] for f in fits]),
        qp_predicted_means=np.array([f['history']['proposed_linear_means'] for f in fits]),final_active_bounds=np.array([f['history']['final_active_bounds'] for f in fits]),
        all_mechanism_rates=np.array([f['current']['rates'] for f in fits]),all_mechanism_moments=np.array([f['current']['moments'] for f in fits]),
        all_mechanism_fano=np.array([f['fano'] for f in fits]),all_mechanism_covariance=np.array([f['covariance'] for f in fits]),
        real_training_fano=target_full['dispersion']['fano'],real_test_fano=real_stats['fano'],all_sim_test_fano=np.array(all_fano),
        real_test_covariance=real_stats['covariance'],all_sim_test_covariance=np.array(all_covariance),real_area_psth_hz=real_curve,
        all_sim_area_psth_hz=np.asarray(all_curves),sim_area_psth_hz=np.asarray(all_curves[selected]),psth_centers_s=-.25+(np.arange(75)+.5)*.01,
        zero_inhibitory_afferent_fraction=np.array(coverage),train_graph_seeds=graph_seeds,test_graph_seeds=outer_graph_seeds,
        training_seeds=training_seeds,test_seeds=test_seeds,baseline_seeds=training_seeds,
        train_inhibitory=np.array([n['inhibitory'] for n in networks]),test_inhibitory=np.array([n['inhibitory'] for n in outer_networks]),
        train_weights_exc_ns=np.array([n['weights_exc_ns'] for n in networks]),train_weights_inh_ns=np.array([n['weights_inh_ns'] for n in networks]),
        test_weights_exc_ns=np.array([n['weights_exc_ns'] for n in outer_networks]),test_weights_inh_ns=np.array([n['weights_inh_ns'] for n in outer_networks]),
        train_rows=data['source_rows'][train],test_rows=data['source_rows'][test],readout_indices=np.arange(len(area)),score_start_s=-.25,bin_s=.005,train_bin_s=.01,
        parameters_json=json.dumps(asdict(p),sort_keys=True),parent_fit_sha256=fit.sha(parent_path),mat_sources_json=json.dumps(data['sources'],sort_keys=True),**spike_arrays,**trace_arrays)
    choice=dict(pair=pair,fold=fold,family='local_only',selected_mechanism=winner['mechanism'],frozen_noise=frozen_noise,no_eligible_candidate=failed,
                baseline_closure_pass=winner['baseline_closure_pass'],postmean_closure_pass=winner['postmean_closure_pass'],
                rate_closure_pass=winner['rate_closure_pass'],fano_guard_pass=winner['fano_guard_pass'],fano_valid=winner['fano_valid'],
                training_window_rmse=winner['training_window_rmse'],postmean_violation=winner['postmean_violation'],mean_relative_rate_error=winner['mean_relative_rate_error'])
    result=dict(candidates=candidate_rows,outer=outer_rows,choice=choice,sources=data['sources'])
    journal_path.write_text(json.dumps(dict(script_sha256=fit.sha(__file__),protocol_sha256=fit.sha(PROTOCOL),parent_sha256=fit.sha(parent_path),output_sha256=fit.sha(output_path),result=result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(choice),flush=True);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args();checks()
    paths=[Path(__file__),Path(recruitment.__file__),Path(lif.__file__),Path(fit.__file__),PROTOCOL,recruitment.OUT/'manifest.json']
    paths += [recruitment.OUT/f'{"_".join(names)}_fold{fold}_local_only_fit.npz' for names in fit.coarse.PAIRS for fold in range(4)]
    hashes={str(p):fit.sha(p) for p in paths};ancestor=json.loads((recruitment.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(recruitment.__file__):raise AssertionError('Recruitment source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Ancestor dependency changed')
    for filename,digest in ancestor['output_fit_sha256'].items():
        if hashes[str(recruitment.OUT/filename)]!=digest:raise AssertionError('Recruitment output changed')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'execution_provenance.json').write_text(json.dumps(dict(script_sha256=fit.sha(__file__),input_sha256=hashes),indent=2)+'\n')
    jobs=[(pair,fold,args.output_dir) for pair in range(4) for fold in range(4)]
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,3)) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[r for x in results for r in x['candidates']];outer=[r for x in results for r in x['outer']];choices=[x['choice'] for x in results]
    fit.write(args.output_dir/'training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    summary=[];excluded={'pair','fold','family','mechanism','model','graph_index','graph_seed','no_eligible_candidate'}
    keys=[k for k in outer[0] if k not in excluded]
    for pair in [*('/'.join(n) for n in fit.coarse.PAIRS),'all']:
        for model in [m.name for m in recruitment.MECHANISMS]+['selected']:
            rows=[r for r in outer if (pair=='all' or r['pair']==pair) and r['model']==model]
            summary.append(dict(pair=pair,model=model,no_eligible_fit_fraction=float(np.mean([r['no_eligible_candidate'] for r in rows])),**{k:float(np.mean([r[k] for r in rows])) for k in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for path in paths:
        if hashes[str(path)]!=fit.sha(path):raise AssertionError('Frozen source/protocol/ancestor changed')
    output_hashes={p.name:fit.sha(p) for p in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=output_hashes,
        mat_sha256={k:v for x in results for k,v in x['sources'].items()},mechanisms=[asdict(m) for m in recruitment.MECHANISMS],
        physical='EXACTfrozenrecruitmentLIFengine/localgraphs/noise/6inputparams/threeforms. ONLYcalibrationprocedurechanged; nonewbiophysicalstate,graphrepair,empiricalPSTH/prefix/gaininputs.',
        stage_a='Perpair/foldsharedtwoareaDCbaseline,zero visual,truncatedsimulationend0. Full576TRAINtrials×2fixedgraphs,exactSAMEseedstreamsusedALL21Bpoints/finalcounts. Twoendpoints0/500then9simultaneousareabisections=11points;chooseclosestobservedcurrentperarea. Bracketflagsandmaxsortedratebackstep>0.25Hzflagsretained. Baselinefixedallthreeforms;independentlocalareasallowcombiningclosestobservedarea currents.',
        stage_b='Warmstart4visualampsfromEACHform priorTRAINfit (allhadmatchedprior29pointbudget). Baselinefrozen. Full576trials×2SAMEgraphs/noiseseedsatALL21points:initialthen4iterations each4FD20pA(inwardupperbound)+oneproposal. Sixpostwindowresidualsnormalizedmax(TRAINrate,5); no24trialJacobianorproposalmismatch.',
        optimization='QPmin.5||Jshape delta−residual||²+.5lambda deltaT diag(max(diagJshapeTJshape,1e−6))delta. SLSQPanalyticgradientandlinearconstraints,currentpostmean+Jmean delta withinhalfexistingrateband,target±.5max(1Hz,.1target). Trust±100pA andvisual0..700;initialdelta0,maxiter100,ftol1e−10. Solverfailure/constraintviolation1e−7→mean-rate-ridgeLMfallback,noextra simulatedcalls. lambda1,halveaccept/doublereject.',
        acceptance='Fullsimulationlexkey(maxnormalizedpostmeanexcessoutsideFULLband,meanrelativepostrateerror,normalizedsixwindowMSE). Whileinfeasibleacceptfirststrictimprovement usingtol1e−9/1e−9/1e−12. Oncefeasible(<=1e−12),proposal muststayfeasibleandstrictshapeMSEimprove1e−12. All21params/graphmoments/rates/keys/J/QPstatus/acceptance saved. Finalacceptedcounts reusedwithoutnewdraw.',
        selection='ActualfourTRAINbaseline/postmeans mustcloseoriginalmax(1Hz,.1target),SIMFanoallfinite,andW1<=NEWrectEIW1+max(.2,.25rectW1). Choose6postwindowRMSE;tieparentorder. Noneeligiblefallbacklexpostviolation→meanrelativefourrateerror→shape andflag. Baselineandpostclosure/Fanoflagsseparate.',
        evaluation='Allthreefixedforms+selectedonunchanged2newoutergraphs×192trials. Fullfourpairsfourfolds,conditionpooled,nosynthetic/realunitidentitypairing. BaselineTRAINclosuredoesnotguaranteeoutergraphbaselineclosure. Allcoarsepostwindowmoments fitted;finePSTH/cov/lag/ISIremainoutcomes. GraphIcoverageunchangedandreported.',
        caveats='Exploratorypreviouslyexploredfolds. Closure-firstoptimizerimprovementisnotnewmechanisticdiscovery. Ifconstraintsimproveonlycalibrationbutnotheldoutshape,thephysicalrestrictionsremain;nonmonotoneflagsavoidclaimingglobalmonotonicity.',
        rows=dict(candidates=len(candidates),outer=len(outer),choices=len(choices),fits=len(output_hashes)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(status='complete',fits=len(output_hashes))),flush=True)


if __name__=='__main__':main()
