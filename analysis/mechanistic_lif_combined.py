"""Autonomous recruitment/resource dynamics plus spike-triggered adaptation.

A new immutable-ancestor experiment. All currents are physical pA, every output
spike is an END-step LIF threshold event, and w uses only simulated spikes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,dataclass,replace
import json
from pathlib import Path
import time

import numpy as np

import mechanistic_lif_closure as closure
recruitment=closure.recruitment
fit=closure.fit
lif=closure.lif
OUT=lif.ROOT/'results/simulation_network/mechanistic_lif_combined'
PROTOCOL=lif.ROOT/'simulation_network/mechanistic_combined_protocol_zh.md'


@dataclass(frozen=True)
class Mechanism(recruitment.Mechanism):
    adaptation_tau_s: float=.2
    adaptation_jump_pa: float=0.


MECHANISMS=(Mechanism(),
    Mechanism('recruitment_EI',exc_u=4.,inh_u=1.,filtered_inhibition=True),
    Mechanism('recruitment_b10',exc_u=4.,inh_u=1.,filtered_inhibition=True,adaptation_jump_pa=10.),
    Mechanism('recruitment_b25',exc_u=4.,inh_u=1.,filtered_inhibition=True,adaptation_jump_pa=25.))


def adaptation_step(current_pa,fired,dt_s,tau_s,jump_pa):
    """w decays across the interval, then jumps at simulated END-step spikes."""
    if dt_s<=0 or tau_s<=0 or jump_pa<0:raise ValueError('Invalid adaptation parameters')
    return np.asarray(current_pa)*np.exp(-dt_s/tau_s)+jump_pa*np.asarray(fired)


def simulate(network,p,pulses=fit.VISUAL_PULSES,n_trials=24,seed=None,mechanism=MECHANISMS[0]):
    """Physical local LIF; membrane freezes START-step w and exact q/h drives."""
    if mechanism.adaptation_tau_s<=0 or mechanism.adaptation_jump_pa<0:raise ValueError('Invalid adaptation parameters')
    if mechanism.adaptation_jump_pa==0.:
        result=recruitment.simulate(network,p,pulses,n_trials,seed,mechanism)
        result['adaptation_trace_pa']=np.zeros_like(result['voltage_trace_mv'])
        result['final_adaptation_pa']=np.zeros_like(result['final_voltage_mv'])
        return result
    lif.validate(p)
    if n_trials<1:raise ValueError('Positive trial count required')
    pulses=tuple(tuple(x) for x in pulses);profile=recruitment.input_profiles(p,pulses,mechanism)
    nunit=len(network['area']);rng=np.random.default_rng(p.seed if seed is None else seed)
    nsteps=len(profile['times'])-1;weights_exc,weights_inh=lif.active_weights(network,'local_only')
    if weights_exc.shape!=(3,nunit,nunit) or weights_inh.shape!=weights_exc.shape:raise ValueError('Invalid conductance dimensions')
    if np.any(weights_exc<0) or np.any(weights_inh<0):raise ValueError('Conductances must be nonnegative')
    if np.any(weights_exc[:,:,network['inhibitory']]) or np.any(weights_inh[:,:,~network['inhibitory']]):raise ValueError('Dale constraint')
    delays=np.rint(np.array([p.local_delay_s,p.feedforward_delay_s,p.feedback_delay_s])/p.dt_s).astype(int)
    ring_size=int(delays.max())+2;emitted=np.zeros((ring_size,n_trials,nunit),bool)
    voltage=np.full((n_trials,nunit),p.initial_voltage_mv);ge=np.zeros_like(voltage);gi=np.zeros_like(voltage);adaptation=np.zeros_like(voltage)
    ref_until=np.full((n_trials,nunit),-1,dtype=int);ref_steps=int(np.ceil(p.refractory_s/p.dt_s-1e-12))
    private=rng.normal(size=voltage.shape);common=rng.normal(size=(n_trials,1))
    rho=np.exp(-p.dt_s/p.noise_tau_s);innovation=np.sqrt(1.-rho**2)
    ge_decay=np.exp(-p.dt_s/p.exc_tau_s);gi_decay=np.exp(-p.dt_s/p.inh_tau_s)
    trial_out=[];unit_out=[];step_out=[];pre_reset=[]
    trace_time=[];trace_v=[];trace_ge=[];trace_gi=[];trace_current=[];trace_visual=[];trace_w=[]
    exc=network['visual_current_exc_pa'];inh=network['visual_current_inh_pa'];is_inh=network['inhibitory']
    for k in range(nsteps):
        for channel,delay in enumerate(delays):
            source=emitted[(k-delay)%ring_size]
            if np.any(weights_exc[channel]):ge+=source@weights_exc[channel].T
            if np.any(weights_inh[channel]):gi+=source@weights_inh[channel].T
        private=rho*private+innovation*rng.normal(size=private.shape)
        common=rho*common+innovation*rng.normal(size=common.shape)
        visual=np.where(is_inh,inh*profile['inh_drive'][k],exc*profile['exc_drive'][k])
        current=network['baseline_current_pa']+visual+p.noise_sd_pa*private-adaptation
        if k%p.record_every_n==0:
            trace_time.append(profile['times'][k]);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
            trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_w.append(adaptation[0].copy())
        candidate=lif.voltage_step(voltage,ge,gi,current,p);held=k<ref_until;candidate[held]=p.reset_mv
        fired=(candidate>=p.threshold_mv)&~held
        if np.any(fired):
            tr,un=np.nonzero(fired);trial_out.append(tr.astype(np.int32));unit_out.append(un.astype(np.int16));step_out.append(np.full(len(tr),k+1,dtype=np.int32));pre_reset.append(candidate[fired].copy())
        candidate[fired]=p.reset_mv;ref_until[fired]=k+1+ref_steps;voltage=candidate
        emitted[(k+1)%ring_size]=fired;ge*=ge_decay;gi*=gi_decay
        adaptation=adaptation_step(adaptation,fired,p.dt_s,mechanism.adaptation_tau_s,mechanism.adaptation_jump_pa)
        if not(np.all(np.isfinite(voltage)) and np.all(np.isfinite(adaptation))):raise FloatingPointError('Nonfinite physical state')
    trace_time.append(p.end_s);trace_v.append(voltage[0].copy());trace_ge.append(ge[0].copy());trace_gi.append(gi[0].copy())
    trace_current.append(current[0].copy());trace_visual.append(visual.copy());trace_w.append(adaptation[0].copy())
    concatenate=lambda x,dtype:np.concatenate(x).astype(dtype) if x else np.array([],dtype=dtype)
    st=concatenate(step_out,np.int32);take=np.r_[np.arange(0,nsteps,p.record_every_n),nsteps]
    return dict(spike_time_s=p.start_s+st*p.dt_s,spike_step=st,spike_trial=concatenate(trial_out,np.int32),spike_unit=concatenate(unit_out,np.int16),spike_pre_reset_mv=concatenate(pre_reset,float),
        trace_times_s=np.asarray(trace_time),voltage_trace_mv=np.asarray(trace_v,dtype=np.float32),g_exc_trace_ns=np.asarray(trace_ge,dtype=np.float32),g_inh_trace_ns=np.asarray(trace_gi,dtype=np.float32),
        current_trace_pa=np.asarray(trace_current,dtype=np.float32),visual_current_trace_pa=np.asarray(trace_visual,dtype=np.float32),adaptation_trace_pa=np.asarray(trace_w,dtype=np.float32),
        q_exc_trace=profile['q_exc'][take].astype(np.float32),q_inh_trace=profile['q_inh'][take].astype(np.float32),recruitment_trace=profile['recruitment'][take].astype(np.float32),
        exc_drive_trace=profile['exc_drive'][take].astype(np.float32),inh_drive_trace=profile['inh_drive'][take].astype(np.float32),
        final_voltage_mv=voltage,final_g_exc_ns=ge,final_g_inh_ns=gi,final_adaptation_pa=adaptation,
        active_weights_exc_ns=weights_exc,active_weights_inh_ns=weights_inh,n_trials=np.asarray(n_trials),simulation_seed=np.asarray(p.seed if seed is None else seed))


rate_band=closure.rate_band
normalized_excess=closure.normalized_excess
score_key=closure.score_key
lex_accept=closure.lex_accept
constrained_step=closure.constrained_step
choose=closure.choose


def baseline_calibration(networks,p,target,seeds,mechanism):
    """Eleven full576 points: bounds then nine common-seed area bisections."""
    points=[];values=[]
    baseline_p=replace(p,end_s=0.)
    def evaluate(currents):
        rates=[]
        for network,seed in zip(networks,seeds):
            model=recruitment.current_network(network,np.r_[currents,np.zeros(4)])
            result=simulate(model,baseline_p,(),576,int(seed),mechanism)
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



def visual_calibration(networks,p,target_windows,target_mean,seeds,mechanism,baseline,initial_visual):
    normalizer=np.maximum(target_windows[2:],5.);visual=np.clip(np.asarray(initial_visual),0.,700.)
    points=[];moments_log=[];rates_log=[];roles=[];keys_log=[];jacobians=[];mean_jacobians=[];singular=[];accepted=[];damping_log=[];qp=[]
    damping=1.
    def evaluate(value,role):
        counts=[];moments=[];rates=[]
        for network,seed in zip(networks,seeds):
            result=simulate(recruitment.current_network(network,np.r_[baseline,value]),p,fit.VISUAL_PULSES,576,int(seed),mechanism)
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




def process_job(job):
    pair_index,fold,out=job;names=fit.coarse.PAIRS[pair_index];pair='/'.join(names);tag='_'.join(names)
    data=fit.real_data(names);area=data['area'];sizes=tuple(int((area==a).sum()) for a in (0,1))
    test=np.isin(data['group'],fit.coarse.FOLDS[fold]);train=~test
    parent_path=closure.OUT/f'{tag}_fold{fold}_local_only_fit.npz'
    parent_manifest=json.loads((closure.OUT/'manifest.json').read_text())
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
        p=replace(lif.Parameters(**json.loads(parent['parameters_json'].item())),start_s=-1.25)
        warmstarts=parent['all_mechanism_parameters'][[0,1,1,1],2:].copy()
        graph_seeds=parent['train_graph_seeds'].copy();outer_graph_seeds=parent['test_graph_seeds'].copy()
        training_seeds=parent['training_seeds'].copy();test_seeds=parent['test_seeds'].copy();frozen_noise=parent['frozen_noise'].item()
        np.testing.assert_array_equal(parent['train_rows'],data['source_rows'][train]);np.testing.assert_array_equal(parent['test_rows'],data['source_rows'][test])
    networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in graph_seeds]
    outer_networks=[lif.build_network(*sizes,p,seed=int(seed)) for seed in outer_graph_seeds]
    target=recruitment.window_moments(data['binned_counts'][train],area,data['weights'][train]);target_full=fit.target_statistics(data,train)
    baseline_models=(MECHANISMS[0],MECHANISMS[2],MECHANISMS[3])
    baseline_fits=[baseline_calibration(networks,p,target[:2],training_seeds,m) for m in baseline_models]
    baselines=np.array([x[0] for x in baseline_fits]);stage_a=[x[1] for x in baseline_fits]
    baseline_mapping=np.array([0,0,1,2])
    train_condition=np.tile(np.arange(96),6);train_group=np.repeat(np.unique(data['group'][train]),96);train_weights=np.ones(576)
    test_condition=np.tile(np.arange(96),2);test_group=np.repeat(np.unique(data['group'][test]),96);test_weights=np.ones(192)
    fits=[];rows=[]
    for index,mechanism in enumerate(MECHANISMS):
        baseline=baselines[baseline_mapping[index]]
        parameters,current,history=visual_calibration(networks,p,target,target_full['rates'][2:],training_seeds,mechanism,baseline,warmstarts[index])
        np.testing.assert_allclose(current['mean_rates'][:2],stage_a[baseline_mapping[index]]['selected_rates'],rtol=0,atol=1e-12)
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
    for index,mechanism in enumerate(MECHANISMS):
        results=[];fine=[];curves=[];fanos=[];covariances=[]
        for graph,(network,seed) in enumerate(zip(outer_networks,test_seeds)):
            result=simulate(recruitment.current_network(network,fits[index]['parameters']),p,fit.VISUAL_PULSES,192,int(seed),mechanism)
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
            for key in ('spike_time_s','spike_step','spike_trial','spike_unit','spike_pre_reset_mv'):
                spike_arrays[f'mechanism{index}_graph{graph}_{key}']=result[key][keep]
                spike_arrays[f'mechanism{index}_graph{graph}_full_{key}']=result[key]
            trace_arrays[f'mechanism{index}_graph{graph}_final_adaptation_pa']=result['final_adaptation_pa']
            for key in ('trace_times_s','voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','visual_current_trace_pa','q_exc_trace','q_inh_trace','recruitment_trace','exc_drive_trace','inh_drive_trace','adaptation_trace_pa'):
                trace_arrays[f'mechanism{index}_graph{graph}_{key}']=result[key]
    np.savez_compressed(output_path,pair=pair,fold=fold,family='local_only',area=area,unit_labels=data['unit_labels'],
        mechanism_names=np.array([m.name for m in MECHANISMS]),mechanism_json=json.dumps([asdict(m) for m in MECHANISMS]),
        parameter_names=np.array(recruitment.PARAMETER_NAMES),parameter_bounds=recruitment.BOUNDS,
        all_mechanism_parameters=np.array([f['parameters'] for f in fits]),selected_mechanism=winner['mechanism'],selected_mechanism_index=selected,
        no_eligible_candidate=failed,frozen_noise=frozen_noise,all_sim_counts5ms=np.asarray(all_fine),sim_counts5ms=np.asarray(all_fine[selected]),parent_counts5ms=np.asarray(all_fine[0]),
        real_counts5ms=data['fine_counts5ms'][test],real_conditions=data['condition'][test],real_groups=data['group'][test],real_weights=data['weights'][test],
        sim_conditions=test_condition,sim_groups=test_group,sim_weights=test_weights,
        all_mechanism_train_counts=np.array([f['current']['counts'] for f in fits]),real_train_counts=data['binned_counts'][train],
        real_train_conditions=data['condition'][train],real_train_groups=data['group'][train],real_train_weights=data['weights'][train],
        sim_train_conditions=train_condition,sim_train_groups=train_group,sim_train_weights=train_weights,
        target_training_windows=target,target_training_moments=target,target_training_rates=target_full['rates'],moment_normalizer=np.maximum(target,5.),
        baseline_parameters=baselines,baseline_jump_pa=np.array([0.,10.,25.]),mechanism_baseline_index=baseline_mapping,
        baseline_points=np.array([r['points'] for r in stage_a]),baseline_rates=np.array([r['rates'] for r in stage_a]),
        baseline_bracketed=np.array([r['bracketed'] for r in stage_a]),baseline_closest_indices=np.array([r['closest_indices'] for r in stage_a]),
        baseline_selected_rates=np.array([r['selected_rates'] for r in stage_a]),baseline_monotonic_violation_hz=np.array([r['monotonic_violation_hz'] for r in stage_a]),
        baseline_nonmonotonic=np.array([r['nonmonotonic'] for r in stage_a]),baseline_rate_closure_pass=np.array([r['rate_closure_pass'] for r in stage_a]),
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



def checks():
    closure.checks()
    np.testing.assert_allclose(adaptation_step(np.array([10.]),np.array([True]),.1,.2,25.),10*np.exp(-.5)+25.)
    assert len(MECHANISMS)==4
    assert [m.adaptation_jump_pa for m in MECHANISMS]==[0.,0.,10.,25.]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();checks()
    paths=[Path(__file__),Path(closure.__file__),Path(recruitment.__file__),Path(lif.__file__),Path(fit.__file__),PROTOCOL,closure.OUT/'manifest.json']
    paths += [closure.OUT/f'{"_".join(names)}_fold{fold}_local_only_fit.npz' for names in fit.coarse.PAIRS for fold in range(4)]
    hashes={str(path):fit.sha(path) for path in paths};ancestor=json.loads((closure.OUT/'manifest.json').read_text())
    if ancestor['script_sha256']!=fit.sha(closure.__file__):raise AssertionError('Closure source changed')
    for path,digest in ancestor['input_sha256'].items():
        if fit.sha(path)!=digest:raise AssertionError('Ancestor dependency changed')
    for filename,digest in ancestor['output_fit_sha256'].items():
        if hashes[str(closure.OUT/filename)]!=digest:raise AssertionError('Closure artifact changed')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    provenance=dict(script_sha256=fit.sha(__file__),input_sha256=hashes)
    provenance_path=args.output_dir/'execution_provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text())!=provenance:raise AssertionError('Existing execution provenance differs')
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    jobs=[(pair,fold,args.output_dir) for pair in range(4) for fold in range(4)]
    started=time.perf_counter()
    if args.workers>1:
        with ProcessPoolExecutor(max_workers=min(args.workers,6)) as pool:results=list(pool.map(process_job,jobs))
    else:results=[process_job(job) for job in jobs]
    candidates=[r for result in results for r in result['candidates']];outer=[r for result in results for r in result['outer']];choices=[r['choice'] for r in results]
    fit.write(args.output_dir/'training_candidates.csv',candidates);fit.write(args.output_dir/'outer_metrics.csv',outer);fit.write(args.output_dir/'selection.csv',choices)
    summary=[];excluded={'pair','fold','family','mechanism','model','graph_index','graph_seed','no_eligible_candidate'}
    keys=[key for key in outer[0] if key not in excluded]
    for pair in [*('/'.join(names) for names in fit.coarse.PAIRS),'all']:
        for model in [m.name for m in MECHANISMS]+['selected']:
            rows=[r for r in outer if (pair=='all' or r['pair']==pair) and r['model']==model]
            summary.append(dict(pair=pair,model=model,no_eligible_fit_fraction=float(np.mean([r['no_eligible_candidate'] for r in rows])),**{key:float(np.mean([r[key] for r in rows])) for key in keys}))
    fit.write(args.output_dir/'summary.csv',summary)
    for path in paths:
        if hashes[str(path)]!=fit.sha(path):raise AssertionError('Frozen source/protocol/ancestor changed')
    output_hashes={path.name:fit.sha(path) for path in sorted(args.output_dir.glob('*_fit.npz'))}
    manifest=dict(script_sha256=fit.sha(__file__),input_sha256=hashes,output_fit_sha256=output_hashes,
        mat_sha256={key:value for result in results for key,value in result['sources'].items()},mechanisms=[asdict(m) for m in MECHANISMS],
        physical='FrozenlocalLIFgraphs/membrane/synapses/delay/Dale/refractory andsixinputcurrentparameters. Known50msvisualarrival withrectangularS. OriginalexactqE/qI→h dynamics. New w starts0, decays eachinterval, ENDgeneratedspike addsb toallE/Icells;STARTw subtractedfromphysicalcurrent. Noobservedspikes/PSTH/trialgain/phasefilter inputs.',
        initialization='ALLfourarmsstart−1.25s,w0,qE=qI1,h0;scorebaseline−.25..0/post0..500ms. 5tauprebaselineisnotstationarityproof. Fullouterspikeeventsfromburnin preservedpluswtraceandalltrialfinalw forindependentreconstruction. b0delegatesfrozenrecruitmentatexactSAMEnewparams/seeds.',
        stage_a='Distinctb0/10/25each11full576TRAINpoints×2graphs:0/500endpoints+9areabisections. b0controlsSHAREbaseline. Perareachooseclosestobservedpoint,savebracket/nonmonotone>.25Hz. Noextrarescue. FullTRAINbaselineexactlyconservesperbtruncatedprefix.',
        stage_b='ALLfour21full576×2graphTRAINpoints:initial+4x(4FD20pA+1proposal),SAMEfixedseedsatALLpoints/finalcounts. Baselinefrozen. RectwarmstartfromclosureTRAINrect;otherthreefromSAMEclosureTRAINrecruitment4amps;NOmeanfieldwarmstartcorrection. Boundsbase0..500/visual0..700,trust100pA. SixcoarseTRAINwindowtargets50-100/100-200/200-500ms normalizedmax(target,5Hz).',
        optimization='Exactfrozenclosureconstrained_step/lex_accept. JshapeQPwithhalfpostmeanband,max(1Hz,.1target),SLSQPanalyticgrad/constraints100iter1e-10,validity1e-7;failedQP→postmeanridgeLMwithoutadditionalcalls. lambda1halfaccept/doublereject. Actualfullsimwhileinfeasiblelexexcess→meanrelative→shape;tolerances1e-9/1e-9/1e-12;oncefeasiblemuststayfeasibleandshapeimprove. Allpoint/J/SVD/QP/accept/bounds saved.',
        selection='Actual4TRAINrateclosure≤max(1Hz,.1target),allSIMFanofinite,W1≤NEWrectW1+max(.2,.25rectW1). EligibleminimumsixwindowRMSE,tiefixedarmorder;noneeligiblelexpostviolation→fourrateerror→shapeandflag. Policyunchanged. Allfourfixedouterarms+selected retained.',
        evaluation='Samefourpairs/fourfolds/local_only/readoutN9/6,10/13,8/13,7/10. Twofixednewoutergraphs×192trialseach. Real30kHzclock/duplicaterowweights/completegroups,balanced96conditions×2simgroups,sameresidualoperator. Noarbitraryunitidentitymatch. FinePSTH/cov/lag/ISIheldoutoutcomes,butfoldspreviouslyexplored.',
        caveats='Norect+barmthereforenofactorialsynergyclaim. AllE/IadaptmeansIadaptmaydisinhibit. FixedgraphIcoverageunchanged. Newlongburnandadaptbaselinecalibrationmakehistoricalcomparisonsecondary;directincrementcompareNEWrecruitmentb0. Coarsewindowsfit;anybetterfitdoesnotidentifyrealstructure.',
        elapsed_seconds=time.perf_counter()-started,rows=dict(candidates=len(candidates),outer=len(outer),choices=len(choices),fits=len(output_hashes)))
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='complete',fits=len(output_hashes))),flush=True)


if __name__=='__main__':main()
