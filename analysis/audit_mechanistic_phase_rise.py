"""Independent paired arrival/rise cache/selection/state audit; no simulation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import math
from scipy.optimize import minimize

import mechanistic_lif as lif
from audit_mechanistic_adaptation import sha, close, exact, rates, dispersion, fano_w1, area_curve, inverse_current

ROOT = lif.ROOT
INPUT = ROOT / "results/simulation_network/mechanistic_lif_phase_rise"
PARENT = ROOT / "results/simulation_network/mechanistic_lif_rise"
CLOSURE = ROOT / "results/simulation_network/mechanistic_lif_closure"
OUT = ROOT / "results/mechanistic_phase_rise_audit"
NAMES = ("step", "rise5", "rise10", "advance5_rise5", "advance10_rise10")
TAUS=np.array([0.,.005,.01,.005,.01])
SHIFTS=np.array([0.,0.,0.,-.005,-.01])
JUMPS=(25.,25.,25.,25.,25.)
BASELINE_MAP=np.array([0,0,1,2])
BOUNDS = np.array([[0., 500.], [0., 500.], [0., 700.], [0., 700.], [0., 700.], [0., 700.]])
WINDOWS = ((0,25,.25),(28,30,.02),(30,35,.05),(35,45,.1),(45,75,.3))


def moments(counts, area, weights):
    mean = np.einsum("r,rtu->tu", weights / weights.sum(), counts)
    # Preserve the unit-then-area summation order for exact deterministic
    # optimizer replay after independently checking the window definitions.
    return np.array([(mean[left:right].sum(0)/duration)[area == a].mean()
                     for left, right, duration in WINDOWS for a in (0, 1)])


def band(target):
    return np.maximum(1., .1 * np.asarray(target))


def key(r, target, shape):
    return (float(np.max(np.maximum(abs(r-target)-band(target), 0.)/band(target))),
            float(np.mean(abs(r-target)/np.maximum(target, 1.))), float(shape))


def accepts(current, proposal):
    if current[0] <= 1e-12:
        return proposal[0] <= 1e-12 and proposal[2] < current[2] - 1e-12
    for a, b, tolerance in zip(current, proposal, (1e-9, 1e-9, 1e-12)):
        if b < a - tolerance: return True
        if b > a + tolerance: return False
    return False


def solve_qp(x, J, A, residual, mean, target, damping):
    gram = J.T@J
    ridge = np.diag(np.maximum(np.diag(gram), 1e-6))
    lower = np.maximum(-100., -x); upper = np.minimum(100., 700.-x)
    lo = target - .5*band(target) - mean
    hi = target + .5*band(target) - mean
    def objective(d): return .5*np.sum((J@d-residual)**2)+.5*damping*d@ridge@d
    def gradient(d): return J.T@(J@d-residual)+damping*ridge@d
    result = minimize(objective, np.zeros(4), jac=gradient, bounds=list(zip(lower,upper)),
                      constraints=[{'type':'ineq','fun':lambda d:A@d-lo,'jac':lambda d:A},
                                   {'type':'ineq','fun':lambda d:hi-A@d,'jac':lambda d:-A}],
                      method='SLSQP', options={'maxiter':100,'ftol':1e-10})
    valid = bool(result.success and np.all(A@result.x>=lo-1e-7) and np.all(A@result.x<=hi+1e-7)
                 and np.all(result.x>=lower-1e-7) and np.all(result.x<=upper+1e-7))
    if valid: delta = result.x
    else:
        scaled = A/band(target)[:,None]
        rhs = (target-mean)/band(target)
        g = scaled.T@scaled
        d = np.diag(np.maximum(np.diag(g),1e-6))
        delta = np.clip(np.linalg.solve(g+damping*d,scaled.T@rhs),lower,upper)
    return delta, valid, result, lo, hi


def visual_audit(a, index, target, target_mean, baseline_rates):
    points = a['visual_points'][index]
    all_moments = a['visual_moments'][index].mean(1)
    all_rates = a['visual_rates'][index].mean(1)
    assert points.shape == (21,4) and a['visual_rates'][index].shape == (21,2,4)
    scale = np.maximum(target,5.)
    computed_keys = np.array([key(r[2:],target_mean,np.mean(((m-target)/scale)**2)) for r,m in zip(all_rates,all_moments)])
    close(computed_keys, a['visual_point_keys'][index], 'actual simulation lex keys')
    close(all_rates[:,:2], np.broadcast_to(baseline_rates,(21,2)), 'all21 fixed baseline mean rates')
    x, current, damping = points[0].copy(), 0, 1.
    roles=['initial']
    for iteration in range(4):
        J=np.empty((8,4)); A=np.empty((2,4)); first=1+5*iteration
        for column in range(4):
            step=20. if x[column]+20.<=700. else -20.
            perturb=x.copy(); perturb[column]=np.clip(x[column]+step,0.,700.)
            close(perturb, points[first+column], 'visual finite-difference geometry')
            difference=perturb[column]-x[column]
            J[:,column]=(all_moments[first+column]-all_moments[current])/(scale*difference)
            A[:,column]=(all_rates[first+column,2:]-all_rates[current,2:])/difference
            roles.append(f'iteration{iteration}_parameter{column}')
        residual=(target-all_moments[current])/scale
        delta, valid, solver, lo, hi=solve_qp(x,J,A,residual,all_rates[current,2:],target_mean,damping)
        proposal=np.clip(x+delta,0.,700.); point=first+4
        close(points[point],proposal,'QP or bounded mean-ridge fallback proposal',atol=1e-7)
        close(J,a['visual_jacobians'][index,iteration],'normalized six-window Jacobian',atol=1e-13)
        close(A,a['visual_mean_jacobians'][index,iteration],'fullpost Hz Jacobian',atol=1e-13)
        close(np.linalg.svd(J,compute_uv=False),a['visual_singular_values'][index,iteration],'visual singular values',atol=1e-13)
        assert int(a['visual_jacobian_ranks'][index,iteration])==np.linalg.matrix_rank(J)
        assert bool(a['visual_qp_success'][index,iteration])==valid
        assert int(a['visual_qp_status'][index,iteration])==solver.status
        assert int(a['visual_qp_iterations'][index,iteration])==solver.nit
        assert str(a['visual_qp_messages'][index,iteration])==str(solver.message)
        close(lo,a['visual_linear_constraint_low'][index,iteration],'QP lower half-band')
        close(hi,a['visual_linear_constraint_high'][index,iteration],'QP upper half-band')
        close(all_rates[current,2:]+A@delta,a['visual_proposed_linear_means'][index,iteration],'linearized proposal means',atol=1e-7)
        better=accepts(computed_keys[current],computed_keys[point])
        assert bool(a['visual_accepted'][index,iteration])==better
        assert float(a['visual_damping'][index,iteration])==damping
        roles.append(f'iteration{iteration}_proposal')
        if better: x,current,damping=proposal,point,damping/2.
        else: damping*=2.
    exact(a['visual_roles'][index],roles,'21-point role ordering')
    assert int(a['visual_final_point_index'][index])==current
    close(a['visual_final_key'][index],computed_keys[current],'final accepted eight-target lex key')
    close(a['all_mechanism_parameters'][index,2:],x,'last accepted visual parameters')
    exact(a['visual_final_active_bounds'][index],np.isclose(x,0.)|np.isclose(x,700.),'visual active bounds')
    close(a['all_mechanism_rates'][index],a['visual_rates'][index,current],'final accepted point graph rates')
    close(a['all_mechanism_moments'][index,:,2:],a['visual_moments'][index,current],'final accepted point graph moments')
    return computed_keys[current]


def external_profile(p,arrival,tau):
    times=p.start_s+np.arange(round((p.end_s-p.start_s)/p.dt_s)+1)*p.dt_s
    command=np.zeros(len(times));first=round((arrival-p.start_s)/p.dt_s)
    stop=first+round(1.017/p.dt_s);command[first:min(stop,len(times))]=1.
    r=np.zeros(len(times));qe=np.ones(len(times));qi=np.ones(len(times));h=np.zeros(len(times));mid=np.zeros(len(times)-1)
    if tau==0.:r=command.copy()
    for k in range(len(times)-1):
        mid[k]=command[k] if tau==0. else command[k]+(r[k]-command[k])*math.exp(-p.dt_s/(2.*tau))
        m=mid[k]
        eqe=1./(1.+4.*m);ae=(1.+4.*m)/.2
        qe[k+1]=eqe+(qe[k]-eqe)*math.exp(-ae*p.dt_s)
        eqi=1./(1.+m);ai=(1.+m)/.2;be=math.exp(-p.dt_s/.025)
        coefficient=(math.exp(-ai*p.dt_s)-be)/(1.-ai*.025) if abs(1.-ai*.025)>1e-9 else p.dt_s/.025*be
        qi[k+1]=eqi+(qi[k]-eqi)*math.exp(-ai*p.dt_s)
        h[k+1]=h[k]*be+m*(eqi*(1.-be)+(qi[k]-eqi)*coefficient)
        if tau:r[k+1]=command[k]+(r[k]-command[k])*math.exp(-p.dt_s/tau)
    return dict(times=times,stimulus=command,rise=r,rise_mid=mid,q_exc=qe,q_inh=qi,recruitment=h,exc_drive=r*qe,inh_drive=h)


def peak(curve):
    window=curve[28:35]
    return 35.+10.*np.argmax(window>=window.max(0)-1e-10,axis=0)


def train_selection_stats(real_counts,generated,area,weights):
    real=area_curve(real_counts,area,weights)
    curves=np.array([area_curve(c,area,np.ones(len(c))) for c in generated])
    actual_peak=peak(real);peaks=np.array([peak(c) for c in curves]);errors=abs(peaks-actual_peak)
    return dict(curve=real,curves=curves,real_peak=actual_peak,peaks=peaks,errors=errors,
                timing=float(errors.mean()),rmse=float(np.mean(np.sqrt(np.mean((curves[:,25:]-real[None,25:])**2,axis=(1,2))))),
                heights=curves[:,28:35].max(1),real_heights=real[28:35].max(0))


def audit_file(path, parent_manifest):
    digest = sha(path)
    with np.load(path) as a, np.load(PARENT / path.name) as parent, np.load(CLOSURE/path.name) as original:
        pair, fold = str(a["pair"]), int(a["fold"])
        assert str(a["family"]) == "local_only"
        assert str(a["parent_rise_fit_sha256"]) == parent_manifest["output_fit_sha256"][path.name]
        p = lif.Parameters(**json.loads(a["parameters_json"].item()))
        parent_index=int(parent['selected_mechanism_index'])
        assert str(a['parent_rise_fit_sha256'])==parent_manifest['output_fit_sha256'][path.name]
        assert str(a['original_closure_fit_sha256'])==sha(CLOSURE/path.name)
        old_p=json.loads(parent['parameters_json'].item())
        assert json.loads(a['parameters_json'].item())==old_p
        assert p.start_s==-1.25 and p.end_s==.5 and p.dt_s==.0002
        axes={'all_mechanism_parameters','all_mechanism_train_counts','all_mechanism_rates','all_mechanism_moments','all_mechanism_fano','all_mechanism_covariance','all_sim_counts5ms','all_sim_area_psth_hz','all_sim_test_fano','all_sim_test_covariance','all_training_area_psth_hz','all_training_peak_times_ms','all_training_peak_timing_errors_ms','all_training_psth_rmse_hz','all_training_peak_timing_mae_ms','all_training_peak_heights_hz','all_input_stimulus','all_input_rise','all_input_q_exc','all_input_q_inh','all_input_recruitment','all_input_exc_drive','all_input_inh_drive','all_input_rise_mid','all_input_integrals_s','model_parameters_json','model_noise_gain','model_noise_sd_pa','arrival_s','rise_tau_s','pulses_json','input_first_step','mechanism_names'}
        modified={'mechanism_json','selected_mechanism','selected_mechanism_index','selected_arrival_s','selected_rise_tau_s','no_eligible_candidate','legacy_selected_mechanism','legacy_selected_mechanism_index','legacy_no_eligible_candidate','sim_counts5ms','legacy_sim_counts5ms','sim_area_psth_hz'}
        for field in parent.files:
            if field in axes:exact(a[field][:3],parent[field],'cached three scientific model axis '+field)
            elif field not in modified:exact(a[field],parent[field],'cached three unchanged field '+field)
        assert int(a['parent_log_model_count'])==3
        exact(a['new_model_indices'],[3,4],'new model log mapping')
        exact(a['model_origin'],['cached_three_pool']*3+['new_two_arm']*2,'explicit cached/new model context')
        for field in ('selected_mechanism_index','selected_mechanism','no_eligible_candidate',
                      'legacy_selected_mechanism_index','legacy_selected_mechanism','legacy_no_eligible_candidate'):
            exact(a['parent_three_pool_'+field],parent[field],'preserved historical selection metadata '+field)
        # Construct a five-model READ-ONLY view solely for the independently
        # implemented common21point checker. Stored parent logs stay three-model.
        fields={field:a[field] for field in a.files}
        for suffix in ('points','moments','rates','roles','jacobians','mean_jacobians','singular_values','jacobian_ranks','accepted','damping','qp_success','qp_status','qp_iterations','qp_messages','linear_constraint_low','linear_constraint_high','proposed_linear_means','point_keys','final_point_index','final_key','final_active_bounds'):
            fields['visual_'+suffix]=np.concatenate([a['visual_'+suffix],a['new_visual_'+suffix]],axis=0)
        fields['visual_warmstarts']=np.concatenate([a['visual_warmstarts'],a['new_visual_warmstarts']],axis=0)
        a=fields
        exact(a["mechanism_names"], NAMES, "four-form order")
        exact(a["parameter_bounds"], BOUNDS, "current bounds")
        for key in ("train_rows", "test_rows", "train_graph_seeds", "test_graph_seeds", "training_seeds", "test_seeds", "train_inhibitory", "test_inhibitory"):
            exact(a[key], parent[key], "ancestor graph/design mapping " + key)
        assert str(a["frozen_noise"]) == str(parent["frozen_noise"])
        assert json.loads(a["mat_sources_json"].item()) == json.loads(parent["mat_sources_json"].item())
        area = a["area"]
        for partition in ("train", "test"):
            for graph, seed in enumerate(a[partition + "_graph_seeds"]):
                network = lif.build_network(int((area == 0).sum()), int((area == 1).sum()), p, int(seed))
                exact(a[partition + "_inhibitory"][graph], network["inhibitory"], "synthetic E/I mapping")
                # The cache stores the potential graph. Simulation gates it to
                # local_only, so potential cross-area matrices may be nonzero.
                for kind in ("exc", "inh"):
                    exact(a[partition + "_weights_" + kind + "_ns"][graph], network["weights_" + kind + "_ns"], "potential graph weights")
        coverage=[]
        for partition in ('train','test'):
            for graph in range(2):
                wi=a[partition+'_weights_inh_ns'][graph,0]
                inhibitory=a[partition+'_inhibitory'][graph]
                coverage.append([np.mean(wi[(~inhibitory)&(area==j)].sum(1)==0.) for j in (0,1)])
        close(coverage,a['zero_inhibitory_afferent_fraction'],'unchanged inhibitory-afferent coverage')
        train, weights = a["real_train_counts"], a["real_train_weights"]
        target = moments(train, area, weights)
        original_target = rates(train, area, weights)
        real = dispersion(train, a["real_train_conditions"], a["real_train_groups"], weights, area)
        close(target, a["target_training_moments"], "eight training moments")
        close(target, a["target_training_windows"], "training windows alias")
        close(np.maximum(target, 5.), a["moment_normalizer"], "training-only scales")
        close(original_target, a["target_training_rates"], "baseline/full-post target")
        close(real["fano"], a["real_training_fano"], "real training Fano")
        parent_arrival=float(parent['arrival_s'][0]);arrivals=parent_arrival+SHIFTS;minimum_arrival=float(arrivals.min())
        exact(a['arrival_s'],arrivals,'fixed parent-arrival minus tau pairing')
        exact(a['arrival_shift_s'],SHIFTS,'frozen arrival shifts')
        exact(a['rise_tau_s'],TAUS,'fixed rise order')
        exact(a['model_noise_gain'],np.repeat(parent['model_noise_gain'][0],5),'conditional frozen noise gain')
        exact(a['model_noise_sd_pa'],np.repeat(old_p['noise_sd_pa'],5),'conditional frozen sigma')
        for encoded in a['model_parameters_json']:assert json.loads(encoded)==old_p
        mechanism=json.loads(parent['mechanism_json'].item())[0]
        assert mechanism['adaptation_jump_pa']==25. and mechanism['adaptation_tau_s']==.2
        assert json.loads(a['mechanism_json'].item())==[mechanism]*5
        baseline=parent['baseline_parameters']
        baseline_counts=parent['baseline_train_counts']
        exact(a['baseline_parameters'],baseline,'own conditional parent baseline')
        exact(a['baseline_train_counts'],baseline_counts,'own conditional parent TRAIN baseline counts')
        exact(a['all_mechanism_parameters'][:,:2],np.broadcast_to(baseline,(5,2)),'frozen baseline all arrivals')
        graph_baseline=np.array([rates(parent['all_mechanism_train_counts'][0,g],area,a['sim_train_weights'])[:2] for g in range(2)])
        close(a['visual_rates'][:,:,:,:2],np.broadcast_to(graph_baseline,(5,21,2,2)),'all21 pergraph baseline means')
        warm=original['all_mechanism_parameters'][1,2:]
        exact(a['visual_warmstarts'],np.tile(warm,(5,1)),'same original closure TRAIN recruitment amplitudes')
        exact(a['historical_parent_counts5ms'],parent['historical_parent_counts5ms'],'historical selected counts not a candidate')
        exact(a['historical_parent_area_psth_hz'],parent['historical_parent_area_psth_hz'],'historical selected curve')
        exact(a['readout_indices'],np.arange(len(area)),'unchanged all-cell readout')
        close(a['target_training_shape'],target[2:],'eight post targets')
        close(a['shape_normalizer'],np.maximum(target[2:],5.),'eight TRAIN-only scales')
        source_journal=json.loads((PARENT/path.name.replace('_fit.npz','_journal.json')).read_text())
        parent_rect=float(parent['guard_reference_fano_w1'])
        close(a['guard_reference_fano_w1'],parent_rect,'unchanged historical rect Fano guard')
        for index,tau in enumerate(TAUS):
            arrival=arrivals[index]
            assert json.loads(a['pulses_json'][index])==[[arrival,1.017]]
            assert int(a['input_first_step'][index])==round((arrival-p.start_s)/p.dt_s)
            for g in range(2):exact(a['all_mechanism_train_counts'][index,g,:,:25],baseline_counts[g],'raw final TRAIN baseline prefix counts')
        profiles=[external_profile(p,float(arrival),float(tau)) for arrival,tau in zip(arrivals,TAUS)]
        close(a['input_times_s'],profiles[0]['times'],'full input clock')
        for field in ('stimulus','rise','q_exc','q_inh','recruitment','exc_drive','inh_drive','rise_mid'):
            close(a['all_input_'+field],[pr[field] for pr in profiles],'independent full external-profile recurrence '+field,atol=1e-10)
        integrals=np.array([[pr[field][:-1].sum()*p.dt_s for field in ('stimulus','rise','exc_drive','inh_drive')] for pr in profiles])
        close(a['all_input_integrals_s'],integrals,'held START command/rise/E/I charge integrals')
        candidates, outer = [], []
        for index, name in enumerate(NAMES):
            arrival=float(arrivals[index])
            close(a['visual_points'][index,0],a['visual_warmstarts'][index],'per-form TRAIN warmstart')
            final_key=visual_audit(a,index,target[2:],original_target[2:],graph_baseline.mean(0))
            simulated_rates, simulated_moments, losses, valid = [], [], [], True
            for graph, counts in enumerate(a["all_mechanism_train_counts"][index]):
                w = a["sim_train_weights"]
                simulated_rates.append(rates(counts, area, w))
                simulated_moments.append(moments(counts, area, w))
                generated = dispersion(counts, a["sim_train_conditions"], a["sim_train_groups"], w, area)
                close(generated["fano"], a["all_mechanism_fano"][index, graph], "train model Fano")
                close(generated["covariance"], a["all_mechanism_covariance"][index, graph], "train covariance")
                valid &= bool(np.all(np.isfinite(generated["fano"])))
                losses.append(fano_w1(real["fano"], generated["fano"], area))
            simulated_rates, simulated_moments = np.asarray(simulated_rates), np.asarray(simulated_moments)
            close(simulated_rates, a["all_mechanism_rates"][index], "train rate arrays")
            close(simulated_moments, a["all_mechanism_moments"][index], "train eight-window arrays")
            error = abs(simulated_rates.mean(0) - original_target)
            row = dict(pair=pair, fold=fold, family="local_only", mechanism=name,arrival_s=arrival,rise_tau_s=float(TAUS[index]),conditional_parent=str(a['conditional_parent_name']),noise_gain=float(a['conditional_parent_noise_gain']),noise_sd_pa=p.noise_sd_pa,
                       baseline_closure_pass=bool(np.all(error[:2] <= band(original_target[:2]))),
                       postmean_closure_pass=bool(np.all(error[2:] <= band(original_target[2:]))),
                       rate_closure_pass=bool(np.all(error <= band(original_target))), fano_valid=valid,
                       training_fano_distance=float(np.mean(losses)),
                       training_window_rmse=float(np.sqrt(final_key[2])),
                                              postmean_violation=float(final_key[0]),
                       mean_relative_rate_error=float(np.mean(error / np.maximum(original_target, 1.))))
            tr=train_selection_stats(train,a['all_mechanism_train_counts'][index],area,weights)
            close(a['training_real_area_psth_hz'],tr['curve'],'weighted TRAIN actual curve')
            close(a['all_training_area_psth_hz'][index],tr['curves'],'TRAIN pergraph population curves')
            exact(a['training_real_peak_times_ms'],tr['real_peak'],'TRAIN actual widepeak time')
            exact(a['all_training_peak_times_ms'][index],tr['peaks'],'pergraph TRAIN widepeak times')
            exact(a['all_training_peak_timing_errors_ms'][index],tr['errors'],'pergraph/area peak absolute errors')
            close(a['all_training_psth_rmse_hz'][index],tr['rmse'],'pergraph-first TRAIN curve RMSE')
            close(a['all_training_peak_timing_mae_ms'][index],tr['timing'],'pergraph-first peak timing MAE')
            close(a['all_training_peak_heights_hz'][index],tr['heights'],'TRAIN pergraph peak heights')
            close(a['training_real_peak_heights_hz'],tr['real_heights'],'TRAIN actual peak heights')
            row['training_psth_rmse_hz']=tr['rmse'];row['training_peak_timing_mae_ms']=tr['timing']
            row['parent_three_pool_selected']=index<3 and index==parent_index
            row['parent_three_pool_legacy_selected']=index<3 and index==int(parent['legacy_selected_mechanism_index'])
            row['model_origin']='cached_three_pool' if index<3 else 'new_two_arm'
            candidates.append(row)
            for k,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):
                row['target_'+label+'_hz']=float(original_target[k]);row['fit_'+label+'_hz']=float(simulated_rates.mean(0)[k])
            for k,label in enumerate(('baseline_cip','baseline_v3a','visual_exc_cip','visual_exc_v3a','visual_inh_cip','visual_inh_v3a')):
                row['current_'+label+'_pa']=float(a['all_mechanism_parameters'][index,k])
        allowance=max(.2,.25*parent_rect)
        for row in candidates:
            row['fano_guard_pass']=row['training_fano_distance']<=parent_rect+allowance
            row['base_eligible']=row['rate_closure_pass'] and row['fano_valid'] and row['fano_guard_pass']
            row['peak_timing_guard_pass']=row['training_peak_timing_mae_ms']<=candidates[0]['training_peak_timing_mae_ms']+1e-10
            row['eligible']=row['base_eligible'] and row['peak_timing_guard_pass']
        eligible=[i for i,r in enumerate(candidates) if r['eligible']]
        legacy_eligible=[i for i,r in enumerate(candidates) if r['base_eligible']]
        fallback=lambda i:(candidates[i]['postmean_violation'],candidates[i]['mean_relative_rate_error'],candidates[i]['training_window_rmse'])
        selected=min(eligible,key=lambda i:candidates[i]['training_psth_rmse_hz']) if eligible else min(range(5),key=fallback)
        legacy=min(legacy_eligible,key=lambda i:candidates[i]['training_window_rmse']) if legacy_eligible else min(range(5),key=fallback)
        assert int(a['selected_mechanism_index'])==selected and str(a['selected_mechanism'])==NAMES[selected]
        assert int(a['legacy_selected_mechanism_index'])==legacy and str(a['legacy_selected_mechanism'])==NAMES[legacy]
        assert bool(a['no_eligible_candidate'])==(not bool(eligible))
        assert bool(a['legacy_no_eligible_candidate'])==(not bool(legacy_eligible))
        assert float(a['selected_arrival_s'])==arrivals[selected] and float(a['selected_rise_tau_s'])==TAUS[selected]
        for i,row in enumerate(candidates):row.update(selected=i==selected,legacy_selected=i==legacy,no_eligible_candidate=not bool(eligible),legacy_no_eligible_candidate=not bool(legacy_eligible))
        all_fine = a["all_sim_counts5ms"]
        exact(a["sim_counts5ms"], all_fine[selected], "selected arm map")
        exact(a["parent_counts5ms"], all_fine[0], "step arm map")
        exact(a["legacy_sim_counts5ms"],all_fine[legacy],"legacy coarse arm map")
        actual = a["real_counts5ms"].reshape(len(a["real_counts5ms"]), 75, 2, len(area)).sum(2)
        real_stats = dispersion(actual, a["real_conditions"], a["real_groups"], a["real_weights"], area)
        real_curve = area_curve(actual, area, a["real_weights"])
        actual_moments = moments(actual, area, a["real_weights"])
        close(real_curve, a["real_area_psth_hz"], "outer real curve")
        close(real_stats["fano"], a["real_test_fano"], "outer real Fano")
        close(real_stats["covariance"], a["real_test_covariance"], "outer real covariance")
        paired_noise={}
        for index, name in enumerate(NAMES):
            for graph in range(2):
                prefix = f"mechanism{index}_graph{graph}_"
                steps, trial, unit = [a[prefix + key] for key in ("spike_step", "spike_trial", "spike_unit")]
                times = a[prefix + "spike_time_s"]
                full_steps,full_trial,full_unit=[a[prefix+'full_'+k] for k in ('spike_step','spike_trial','spike_unit')]
                full_times=a[prefix+'full_spike_time_s']
                close(full_times,p.start_s+full_steps*p.dt_s,'all burn-in endpoint timestamps',atol=1e-13)
                assert np.all((full_steps>0)&(full_steps<=round((p.end_s-p.start_s)/p.dt_s)))
                assert np.all(a[prefix+'full_spike_pre_reset_mv']>=p.threshold_mv)
                score=(full_times>=-.25)&(full_times<.5)
                for kind in ('spike_step','spike_trial','spike_unit','spike_time_s','spike_pre_reset_mv'):
                    exact(a[prefix+kind],a[prefix+'full_'+kind][score],'scored event subset of full generated stream')
                ids=full_trial.astype(np.int64)*len(area)+full_unit
                order=np.argsort(ids,kind='stable');same=ids[order][1:]==ids[order][:-1]
                assert np.all(np.diff(full_steps[order])[same]>=int(np.ceil(p.refractory_s/p.dt_s-1e-12))+1)
                trace_time=a[prefix+'trace_times_s']
                trace_step=np.rint((trace_time-p.start_s)/p.dt_s).astype(int)
                reconstructed_w=np.zeros((len(trace_step),len(area)))
                for unit_id in range(len(area)):
                    emitted=full_steps[(full_trial==0)&(full_unit==unit_id)]
                    for j,tick in enumerate(trace_step):
                        prior=emitted[emitted<=tick]
                        reconstructed_w[j,unit_id]=JUMPS[index]*np.exp(-(tick-prior)*p.dt_s/.2).sum()
                close(reconstructed_w,a[prefix+'adaptation_trace_pa'],'absolute w from every generated burn-in/response event',atol=3e-4)
                final=np.zeros((192,len(area)))
                if JUMPS[index]:
                    np.add.at(final,(full_trial,full_unit),JUMPS[index]*np.exp(-(trace_step[-1]-full_steps)*p.dt_s/.2))
                close(final,a[prefix+'final_adaptation_pa'],'all192 trial terminal w from full generated events',atol=1e-8)
                close(times, p.start_s + steps * p.dt_s, "endpoint spike times", atol=1e-13)
                assert np.all((times >= -.25) & (times < .5))
                assert np.all(a[prefix + "spike_pre_reset_mv"] >= p.threshold_mv)
                identity=trial.astype(np.int64)*len(area)+unit
                ordering=np.argsort(identity,kind='stable')
                same=identity[ordering][1:]==identity[ordering][:-1]
                assert np.all(np.diff(steps[ordering])[same]>=int(np.ceil(p.refractory_s/p.dt_s-1e-12))+1)
                for kind in ('g_exc_trace_ns','g_inh_trace_ns'):
                    assert np.isfinite(a[prefix+kind]).all() and np.all(a[prefix+kind]>=0.)
                bin_index = (steps - round((-.25 - p.start_s) / p.dt_s)) // round(.005 / p.dt_s)
                rebuilt = np.zeros_like(all_fine[index, graph])
                np.add.at(rebuilt, (trial, bin_index, unit), 1)
                exact(rebuilt, all_fine[index, graph], "outer sparse-count reconstruction")
                count = rebuilt.reshape(192, 75, 2, len(area)).sum(2)
                stats = dispersion(count, a["sim_conditions"], a["sim_groups"], a["sim_weights"], area)
                close(stats["fano"], a["all_sim_test_fano"][index, graph], "outer Fano")
                close(stats["covariance"], a["all_sim_test_covariance"][index, graph], "outer covariance")
                curve = area_curve(count, area, a["sim_weights"])
                close(curve, a["all_sim_area_psth_hz"][index, graph], "outer model curve")
                generated_moments = moments(count, area, a["sim_weights"])
                outer.append(dict(pair=pair, fold=fold, family="local_only", model=name, graph_index=graph,
                    area_psth_rmse_hz=float(np.sqrt(np.mean((curve[25:] - real_curve[25:])**2))),
                    fano_distribution_w1=fano_w1(real_stats["fano"], stats["fano"], area),
                    heldout_window_rmse=float(np.sqrt(np.mean(((generated_moments - actual_moments) / np.maximum(target, 5.))**2))),
                    heldout_postwindow_rmse=float(np.sqrt(np.mean(((generated_moments[2:] - actual_moments[2:]) / np.maximum(target[2:], 5.))**2))),
                    heldout_legacy_postwindow_rmse=float(np.sqrt(np.mean(((generated_moments[4:]-actual_moments[4:])/np.maximum(target[4:],5.))**2))),
                    heldout_onset_rmse=float(np.sqrt(np.mean(((generated_moments[2:4]-actual_moments[2:4])/np.maximum(target[2:4],5.))**2))),
                    heldout_early_late_contrast_rmse=float(np.sqrt(np.mean((((generated_moments[4:6]-generated_moments[8:10])-(actual_moments[4:6]-actual_moments[8:10]))/np.maximum(original_target[2:],5.))**2)))))
                trace_time=a[prefix+'trace_times_s']
                trace_step=np.rint((trace_time-p.start_s)/p.dt_s).astype(int)
                profile=profiles[index]
                for field,stored in (('rise','rise_trace'),('q_exc','q_exc_trace'),('q_inh','q_inh_trace'),('recruitment','recruitment_trace'),('exc_drive','exc_drive_trace'),('inh_drive','inh_drive_trace')):
                    close(a[prefix+stored],profile[field][trace_step],'sampled external-state '+field,atol=7e-8)
                for field,stored in (('rise','final_rise'),('q_exc','final_q_exc'),('q_inh','final_q_inh'),('recruitment','final_recruitment')):
                    close(a[prefix+stored],profile[field][-1],'terminal external-state '+field,atol=1e-10)
                parameters=a['all_mechanism_parameters'][index]
                inhibitory=a['test_inhibitory'][graph]
                current_steps=trace_step.copy();current_steps[-1]-=1
                visual=np.where(inhibitory[None,:],parameters[4:6][area]*profile['inh_drive'][current_steps,None],
                                parameters[2:4][area]*profile['exc_drive'][current_steps,None])
                close(visual,a[prefix+'visual_current_trace_pa'],'class-specific visual current traces',atol=1e-4)
                effective_w=reconstructed_w.copy()
                if JUMPS[index]:
                    for unit_id in range(len(area)):
                        emitted=full_steps[(full_trial==0)&(full_unit==unit_id)]
                        prior=emitted[emitted<=trace_step[-1]-1]
                        effective_w[-1,unit_id]=JUMPS[index]*np.exp(-(trace_step[-1]-1-prior)*p.dt_s/.2).sum()
                noise=a[prefix+'current_trace_pa'].astype(float)-parameters[:2][area]-a[prefix+'visual_current_trace_pa']+effective_w
                if index==0: paired_noise[graph]=noise
                else: close(noise,paired_noise[graph],'same exogenous noise stream and negative adaptation current sign',atol=3e-4)
                if index>0:
                    other=f'mechanism0_graph{graph}_'
                    before=times<minimum_arrival-1e-12
                    other_before=a[other+'spike_time_s']<minimum_arrival-1e-12
                    for kind in ('spike_step','spike_trial','spike_unit'):
                        exact(a[prefix+kind][before],a[other+kind][other_before],
                              'outer fixed forms share autonomous previsual spike prefix')
                    for kind in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa','adaptation_trace_pa'):
                        exact(a[prefix+kind][trace_time<minimum_arrival-1e-12],a[other+kind][a[other+'trace_times_s']<minimum_arrival-1e-12],
                              'outer fixed forms share autonomous previsual physical prefix')
        journal = path.with_name(path.name.replace("_fit.npz", "_journal.json"))
        record = json.loads(journal.read_text())
        assert record["output_sha256"] == digest
        assert record["parent_sha256"] == parent_manifest["output_fit_sha256"][path.name]
        assert record["script_sha256"] == sha(Path(__file__).with_name("mechanistic_lif_phase_rise.py"))
        assert record["protocol_sha256"] == sha(ROOT / "simulation_network/mechanistic_phase_rise_protocol_zh.md")
        parent_record=json.loads((PARENT/path.name.replace('_fit.npz','_journal.json')).read_text())
        for i,old_row in enumerate(parent_record['result']['candidates']):
            current_row=record['result']['candidates'][i]
            for field,value in old_row.items():
                if field not in ('selected','legacy_selected','no_eligible_candidate','legacy_no_eligible_candidate'):
                    assert current_row[field]==value,('unchanged cached candidate statistic',field)
        outer_current={(r['model'],int(r['graph_index'])):r for r in record['result']['outer']}
        for old_row in parent_record['result']['outer']:
            if old_row['model'] not in NAMES[:3]:continue
            current_row=outer_current[old_row['model'],int(old_row['graph_index'])]
            for field,value in old_row.items():
                if field!='no_eligible_candidate':assert current_row[field]==value,('unchanged cached fixed-arm metric',field)
        prior_points=parent['visual_points'][0]
        positive_control=dict(cached_step_outer_counts_equal_parent=bool(np.array_equal(a['parent_counts5ms'],parent['parent_counts5ms'])),
            max_step_parameter_point_difference_pa=float(np.max(abs(a['visual_points'][0]-prior_points))))
    assert sha(path) == digest
    return dict(file=path.name, sha256=digest, pair=pair, fold=fold, selected_mechanism=NAMES[selected],
                no_eligible_candidate=not eligible,legacy_selected_mechanism=NAMES[legacy],legacy_no_eligible_candidate=not bool(legacy_eligible),positive_control=positive_control,candidates=candidates, outer=outer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    parent = json.loads((PARENT / "manifest.json").read_text())
    paths = sorted(args.input_dir.glob("*_fit.npz"))
    if args.final and (len(paths) != 16 or not (args.input_dir / "manifest.json").exists()):
        raise RuntimeError("Final audit requires all16fits and completion manifest")
    records = [audit_file(path, parent) for path in paths if path.with_name(path.name.replace("_fit.npz", "_journal.json")).exists()]
    if args.final:
        assert len(records)==16
        manifest = json.loads((args.input_dir / "manifest.json").read_text())
        assert manifest['rows']==dict(candidates=80,outer=224,choices=16,fits=16)
        assert sha(PARENT/'profile_numerics.json')==parent['profile_numerics_sha256']
        assert set(manifest['output_fit_sha256'])=={p.name for p in paths}
        for path, digest in manifest["input_sha256"].items():
            assert sha(path) == digest
        for record in records:
            assert manifest["output_fit_sha256"][record["file"]] == record["sha256"]
        with (args.input_dir / "training_candidates.csv").open() as stream:
            csv_rows = {(r["pair"], int(r["fold"]), r["mechanism"]): r for r in csv.DictReader(stream)}
        with (args.input_dir / "outer_metrics.csv").open() as stream:
            outer_rows = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in csv.DictReader(stream)}
        assert len(csv_rows) == 80 and len(outer_rows) == 224
        with (args.input_dir / 'selection.csv').open() as stream:
            selection={(r['pair'],int(r['fold'])):r for r in csv.DictReader(stream)}
        assert len(selection)==16
        for record in records:
            for row in record["candidates"]:
                actual = csv_rows[row["pair"], row["fold"], row["mechanism"]]
                for key, value in row.items():
                    if isinstance(value, bool):
                        assert (actual[key] == "True") == value
                    elif isinstance(value, (int, float)):
                        close(float(actual[key]), value, "candidate CSV " + key)
                    else:
                        assert actual[key] == value
            choice=selection[record['pair'],record['fold']]
            winner=next(r for r in record['candidates'] if r['selected'])
            assert choice['selected_mechanism']==record['selected_mechanism']
            close(float(choice['selected_arrival_s']),winner['arrival_s'],'selected arrival CSV')
            close(float(choice['selected_rise_tau_s']),winner['rise_tau_s'],'selected rise CSV')
            assert choice['legacy_selected_mechanism']==record['legacy_selected_mechanism']
            assert (choice['legacy_no_eligible_candidate']=='True')==record['legacy_no_eligible_candidate']
            parent_journal=json.loads((PARENT/record['file'].replace('_fit.npz','_journal.json')).read_text())
            assert choice['parent_three_pool_selected_mechanism']==parent_journal['result']['choice']['selected_mechanism']
            assert choice['parent_three_pool_legacy_selected_mechanism']==parent_journal['result']['choice']['legacy_selected_mechanism']
            for k in ('no_eligible_candidate','baseline_closure_pass','postmean_closure_pass',
                      'rate_closure_pass','fano_guard_pass','fano_valid','peak_timing_guard_pass'):
                assert (choice[k]=='True')==winner[k]
            for k in ('training_window_rmse','training_psth_rmse_hz','training_peak_timing_mae_ms','postmean_violation','mean_relative_rate_error'):
                close(float(choice[k]),winner[k],'selection CSV '+k)
            for row in record["outer"]:
                models = [row['model']]+(['selected'] if row['model']==record['selected_mechanism'] else [])+(['legacy_coarse'] if row['model']==record['legacy_selected_mechanism'] else [])
                for name in models:
                    actual = outer_rows[row["pair"], row["fold"], name, row["graph_index"]]
                    for key in ("area_psth_rmse_hz", "fano_distribution_w1", "heldout_window_rmse", "heldout_postwindow_rmse", "heldout_early_late_contrast_rmse", "heldout_legacy_postwindow_rmse", "heldout_onset_rmse"):
                        close(float(actual[key]), row[key], "outer CSV " + key)
        with (args.input_dir / 'summary.csv').open() as stream:
            summary=list(csv.DictReader(stream))
        assert len(summary)==35
        context={'pair','fold','family','mechanism','model','conditional_parent','graph_index','graph_seed','no_eligible_candidate'}
        for row in summary:
            selected_rows=[r for r in outer_rows.values() if r['model']==row['model']
                           and (row['pair']=='all' or r['pair']==row['pair'])]
            close(float(row['no_eligible_fit_fraction']),np.mean([r['no_eligible_candidate']=='True' for r in selected_rows]),'summary failure fraction')
            for k in selected_rows[0]:
                if k not in context:
                    close(float(row[k]),np.mean([float(r[k]) for r in selected_rows]),'summary mean '+k)
        execution=json.loads((args.input_dir/'execution_provenance.json').read_text())
        assert execution['script_sha256']==manifest['script_sha256']
        assert execution['input_sha256']==manifest['input_sha256']
        assert manifest['script_sha256']==sha(Path(__file__).with_name('mechanistic_lif_phase_rise.py'))
        resume_path=args.input_dir/'resume_provenance.json'
        if resume_path.exists():
            resume=json.loads(resume_path.read_text())
            assert resume['script_sha256']==manifest['script_sha256']
            assert resume['protocol_sha256']==sha(ROOT/'simulation_network/mechanistic_phase_rise_protocol_zh.md')
            assert resume['input_sha256']==manifest['input_sha256']
            assert len(resume['initial_output_sha256'])==12 and len(resume['initial_journal_sha256'])==12
            for filename,digest in {**resume['initial_output_sha256'],**resume['initial_journal_sha256']}.items():
                assert sha(args.input_dir/filename)==digest
            assert sha('/private/tmp/hailab_mechanistic_lif_phase_rise.log')==resume['original_log_sha256']
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage = "final" if args.final else "partial"
    result = dict(script_sha256=sha(__file__), stage=stage, all_checks_passed=True,
        fits=len(records), candidates=5 * len(records), reconstructed_outer_realizations=10 * len(records),
        baseline_points=0,new_visual_points=42*len(records),verified_visual_points=105*len(records),
        records=records, scope="Independent read-only conditional parent baseline preservation and21-point eight-target per-arrival/rise QP/J/SVD/rank/acceptance/damping reconstruction; same TRAIN rates/Fano/guards/selection and OUTER sparsecount/curve/covariance/known-input dynamics. No model simulation or parameter update.")
    (args.output_dir / f"{stage}_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("stage", "all_checks_passed", "fits", "candidates", "reconstructed_outer_realizations")}))


if __name__ == "__main__":
    main()
