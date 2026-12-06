"""Independent combined-mechanism cached QP/adaptation audit; no simulation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import mechanistic_lif as lif
from audit_mechanistic_adaptation import sha, close, exact, rates, dispersion, fano_w1, area_curve, inverse_current

ROOT = lif.ROOT
INPUT = ROOT / "results/simulation_network/mechanistic_lif_combined"
PARENT = ROOT / "results/simulation_network/mechanistic_lif_closure"
OUT = ROOT / "results/mechanistic_combined_audit"
NAMES = ("rect_EI", "recruitment_EI", "recruitment_b10", "recruitment_b25")
JUMPS=(0.,0.,10.,25.)
BASELINE_MAP=np.array([0,0,1,2])
BOUNDS = np.array([[0., 500.], [0., 500.], [0., 700.], [0., 700.], [0., 700.], [0., 700.]])
WINDOWS = ((0, 25, .25), (30, 35, .05), (35, 45, .1), (45, 75, .3))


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


def baseline_audit(a, target, baseline_index):
    points, graph_rates = a['baseline_points'][baseline_index], a['baseline_rates'][baseline_index]
    assert points.shape == (11, 2) and graph_rates.shape == (11, 2, 2)
    exact(points[:2], [[0., 0.], [500., 500.]], 'baseline endpoints')
    rates_mean = graph_rates.mean(1)
    lower, upper = np.zeros(2), np.full(2, 500.)
    for index in range(2, 11):
        middle = (lower + upper)/2.
        exact(points[index], middle, 'simultaneous baseline bisection point')
        below = rates_mean[index] < target
        lower, upper = np.where(below, middle, lower), np.where(below, upper, middle)
    bracket = (target >= np.minimum(rates_mean[0], rates_mean[1])) & (target <= np.maximum(rates_mean[0], rates_mean[1]))
    closest = np.argmin(abs(rates_mean-target), axis=0)
    selected = points[closest, np.arange(2)]
    selected_rates = rates_mean[closest, np.arange(2)]
    violations = np.array([np.maximum(-np.diff(rates_mean[np.argsort(points[:,j],kind='stable'),j]),0.).max(initial=0.) for j in (0,1)])
    exact(a['baseline_bracketed'][baseline_index], bracket, 'endpoint bracket flags')
    exact(a['baseline_closest_indices'][baseline_index], closest, 'closest measured baseline indices')
    exact(a['baseline_parameters'][baseline_index], selected, 'shared baseline parameters')
    close(a['baseline_selected_rates'][baseline_index], selected_rates, 'closest measured baseline rates')
    selected_graph_rates=np.array([[graph_rates[closest[j],g,j] for j in (0,1)] for g in (0,1)])
    members=np.flatnonzero(BASELINE_MAP==baseline_index)
    close(a['visual_rates'][members,:,:,:2],np.broadcast_to(selected_graph_rates,(len(members),21,2,2)),
          'all full visual points retain each graph baseline prefix rates')
    close(a['baseline_monotonic_violation_hz'][baseline_index], violations, 'sorted measured backsteps')
    exact(a['baseline_nonmonotonic'][baseline_index], violations>.25, 'nonmonotonic flags')
    assert bool(a['baseline_rate_closure_pass'][baseline_index]) == bool(np.all(abs(selected_rates-target)<=band(target)))
    return selected, selected_rates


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
    scale = np.maximum(target[2:],5.)
    computed_keys = np.array([key(r[2:],target_mean,np.mean(((m[2:]-target[2:])/scale)**2)) for r,m in zip(all_rates,all_moments)])
    close(computed_keys, a['visual_point_keys'][index], 'actual simulation lex keys')
    close(all_rates[:,:2], np.broadcast_to(baseline_rates,(21,2)), 'all21 fixed baseline mean rates')
    x, current, damping = points[0].copy(), 0, 1.
    roles=['initial']
    for iteration in range(4):
        J=np.empty((6,4)); A=np.empty((2,4)); first=1+5*iteration
        for column in range(4):
            step=20. if x[column]+20.<=700. else -20.
            perturb=x.copy(); perturb[column]=np.clip(x[column]+step,0.,700.)
            close(perturb, points[first+column], 'visual finite-difference geometry')
            difference=perturb[column]-x[column]
            J[:,column]=(all_moments[first+column,2:]-all_moments[current,2:])/(scale*difference)
            A[:,column]=(all_rates[first+column,2:]-all_rates[current,2:])/difference
            roles.append(f'iteration{iteration}_parameter{column}')
        residual=(target[2:]-all_moments[current,2:])/scale
        delta, valid, solver, lo, hi=solve_qp(x,J,A,residual,all_rates[current,2:],target_mean,damping)
        proposal=np.clip(x+delta,0.,700.); point=first+4
        close(points[point],proposal,'QP or bounded mean-ridge fallback proposal',atol=1e-7)
        close(J,a['visual_jacobians'][index,iteration],'normalized six-window Jacobian',atol=1e-13)
        close(A,a['visual_mean_jacobians'][index,iteration],'fullpost Hz Jacobian',atol=1e-13)
        close(np.linalg.svd(J,compute_uv=False),a['visual_singular_values'][index,iteration],'visual singular values',atol=1e-13)
        assert int(a['visual_ranks'][index,iteration])==np.linalg.matrix_rank(J)
        assert bool(a['qp_success'][index,iteration])==valid
        assert int(a['qp_status'][index,iteration])==solver.status
        assert int(a['qp_iterations'][index,iteration])==solver.nit
        assert str(a['qp_messages'][index,iteration])==str(solver.message)
        close(lo,a['qp_linear_low'][index,iteration],'QP lower half-band')
        close(hi,a['qp_linear_high'][index,iteration],'QP upper half-band')
        close(all_rates[current,2:]+A@delta,a['qp_predicted_means'][index,iteration],'linearized proposal means',atol=1e-7)
        better=accepts(computed_keys[current],computed_keys[point])
        assert bool(a['visual_accepted'][index,iteration])==better
        assert float(a['visual_damping'][index,iteration])==damping
        roles.append(f'iteration{iteration}_proposal')
        if better: x,current,damping=proposal,point,damping/2.
        else: damping*=2.
    exact(a['visual_roles'],roles,'21-point role ordering')
    assert int(a['visual_final_point_index'][index])==current
    close(a['all_mechanism_parameters'][index,2:],x,'last accepted visual parameters')
    exact(a['final_active_bounds'][index],np.isclose(x,0.)|np.isclose(x,700.),'visual active bounds')
    close(a['all_mechanism_rates'][index],a['visual_rates'][index,current],'final accepted point graph rates')
    close(a['all_mechanism_moments'][index],a['visual_moments'][index,current],'final accepted point graph moments')
    return computed_keys[current]


def audit_file(path, parent_manifest):
    digest = sha(path)
    with np.load(path) as a, np.load(PARENT / path.name) as parent:
        pair, fold = str(a["pair"]), int(a["fold"])
        assert str(a["family"]) == "local_only"
        assert str(a["parent_fit_sha256"]) == parent_manifest["output_fit_sha256"][path.name]
        p = lif.Parameters(**json.loads(a["parameters_json"].item()))
        old_p = json.loads(parent["parameters_json"].item())
        old_p["start_s"]=-1.25
        assert json.loads(a["parameters_json"].item()) == old_p
        assert p.start_s == -1.25 and p.end_s == .5 and p.dt_s == .0002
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
        exact(a['baseline_jump_pa'],[0.,10.,25.],'three distinct adapted baseline strengths')
        exact(a['mechanism_baseline_index'],BASELINE_MAP,'same-b baseline sharing')
        baseline_fits=[baseline_audit(a,target[:2],k) for k in range(3)]
        baselines=np.array([r[0] for r in baseline_fits]);baseline_rates=np.array([r[1] for r in baseline_fits])
        exact(a['baseline_seeds'],a['training_seeds'],'baseline and visual use same full TRAIN seeds')
        exact(a['visual_warmstarts'],parent['all_mechanism_parameters'][[0,1,1,1],2:],'matched prior TRAIN visual warmstarts')
        exact(a['all_mechanism_parameters'][:,:2],baselines[BASELINE_MAP],'shared frozen baseline all forms')
        exact(a['readout_indices'],np.arange(len(area)),'unchanged all-cell readout')
        candidates, outer = [], []
        for index, name in enumerate(NAMES):
            close(a['visual_points'][index,0],a['visual_warmstarts'][index],'per-form TRAIN warmstart')
            final_key=visual_audit(a,index,target,original_target[2:],baseline_rates[BASELINE_MAP[index]])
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
            row = dict(pair=pair, fold=fold, family="local_only", mechanism=name,
                       baseline_closure_pass=bool(np.all(error[:2] <= band(original_target[:2]))),
                       postmean_closure_pass=bool(np.all(error[2:] <= band(original_target[2:]))),
                       rate_closure_pass=bool(np.all(error <= band(original_target))), fano_valid=valid,
                       training_fano_distance=float(np.mean(losses)),
                       training_window_rmse=float(np.sqrt(final_key[2])),
                       training_eight_window_rmse=float(np.sqrt(np.mean(((simulated_moments.mean(0) - target) / np.maximum(target, 5.))**2))),
                       postmean_violation=float(final_key[0]),
                       mean_relative_rate_error=float(np.mean(error / np.maximum(original_target, 1.))))
            candidates.append(row)
            for k,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):
                row['target_'+label+'_hz']=float(original_target[k]);row['fit_'+label+'_hz']=float(simulated_rates.mean(0)[k])
            for k,label in enumerate(('baseline_cip','baseline_v3a','visual_exc_cip','visual_exc_v3a','visual_inh_cip','visual_inh_v3a')):
                row['current_'+label+'_pa']=float(a['all_mechanism_parameters'][index,k])
        allowance = max(.2, .25 * candidates[0]["training_fano_distance"])
        for row in candidates:
            row["fano_guard_pass"] = row["training_fano_distance"] <= candidates[0]["training_fano_distance"] + allowance
            row["eligible"] = row["rate_closure_pass"] and row["fano_valid"] and row["fano_guard_pass"]
        eligible = [index for index, row in enumerate(candidates) if row["eligible"]]
        selected = min(eligible, key=lambda index: candidates[index]["training_window_rmse"]) if eligible else min(range(4), key=lambda index: (candidates[index]["postmean_violation"],candidates[index]["mean_relative_rate_error"],candidates[index]["training_window_rmse"]))
        assert int(a["selected_mechanism_index"]) == selected and str(a["selected_mechanism"]) == NAMES[selected]
        assert bool(a["no_eligible_candidate"]) == (not eligible)
        for index, row in enumerate(candidates):
            row.update(selected=index == selected, no_eligible_candidate=not eligible)
        all_fine = a["all_sim_counts5ms"]
        exact(a["sim_counts5ms"], all_fine[selected], "selected arm map")
        exact(a["parent_counts5ms"], all_fine[0], "rectangular E/I arm map")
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
                    heldout_early_late_contrast_rmse=float(np.sqrt(np.mean((((generated_moments[2:4]-generated_moments[6:8])-(actual_moments[2:4]-actual_moments[6:8]))/np.maximum(original_target[2:],5.))**2)))))
                trace_time = a[prefix + "trace_times_s"]
                elapsed = np.maximum(trace_time - .05, 0.)
                S = (trace_time >= .05).astype(float)
                if index == 0:
                    qe, qi, h = np.ones_like(trace_time), np.ones_like(trace_time), S
                else:
                    tau_e = .2
                    qe = np.where(trace_time <= .05, 1., .2 + .8 * np.exp(-5 * elapsed / tau_e))
                    qi = np.where(trace_time <= .05, 1., .5 + .5 * np.exp(-2 * elapsed / .2))
                    h = .5 * (1 - np.exp(-elapsed / .025)) + .5 * (np.exp(-10 * elapsed) - np.exp(-40 * elapsed)) / (1 - 10 * .025)
                close(qe, a[prefix + "q_exc_trace"], "excitatory resource closed form", atol=7e-8)
                close(qi, a[prefix + "q_inh_trace"], "inhibitory resource closed form", atol=7e-8)
                close(h, a[prefix + "recruitment_trace"], "inhibitory exact-cascade closed form", atol=7e-8)
                close(S * qe, a[prefix + "exc_drive_trace"], "excitatory current profile", atol=7e-8)
                close(h, a[prefix + "inh_drive_trace"], "inhibitory current profile", atol=7e-8)
                parameters=a['all_mechanism_parameters'][index]
                inhibitory=a['test_inhibitory'][graph]
                visual=np.where(inhibitory[None,:],parameters[4:6][area]*h[:,None],
                                parameters[2:4][area]*(S*qe)[:,None])
                # The final row records terminal V/g states but retains the
                # current applied on the last integration step, as the engine
                # explicitly documents through its append-after-loop code.
                if index:
                    last_elapsed=p.end_s-p.dt_s-.05
                    last_qe=.2+.8*np.exp(-5*last_elapsed/tau_e)
                    last_h=.5*(1-np.exp(-last_elapsed/.025))+.5*(np.exp(-10*last_elapsed)-np.exp(-40*last_elapsed))/(1-10*.025)
                    visual[-1]=np.where(inhibitory,parameters[4:6][area]*last_h,parameters[2:4][area]*last_qe)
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
                if index==1:
                    other=f'mechanism0_graph{graph}_'
                    before=times<.05
                    other_before=a[other+'spike_time_s']<.05
                    for kind in ('spike_step','spike_trial','spike_unit'):
                        exact(a[prefix+kind][before],a[other+kind][other_before],
                              'outer fixed forms share autonomous previsual spike prefix')
                    for kind in ('voltage_trace_mv','g_exc_trace_ns','g_inh_trace_ns','current_trace_pa'):
                        exact(a[prefix+kind][trace_time<.05],a[other+kind][a[other+'trace_times_s']<.05],
                              'outer fixed forms share autonomous previsual physical prefix')
        journal = path.with_name(path.name.replace("_fit.npz", "_journal.json"))
        record = json.loads(journal.read_text())
        assert record["output_sha256"] == digest
        assert record["parent_sha256"] == parent_manifest["output_fit_sha256"][path.name]
        assert record["script_sha256"] == sha(Path(__file__).with_name("mechanistic_lif_combined.py"))
        assert record["protocol_sha256"] == sha(ROOT / "simulation_network/mechanistic_combined_protocol_zh.md")
    assert sha(path) == digest
    return dict(file=path.name, sha256=digest, pair=pair, fold=fold, selected_mechanism=NAMES[selected],
                no_eligible_candidate=not eligible, candidates=candidates, outer=outer)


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
        assert manifest['rows']==dict(candidates=64,outer=160,choices=16,fits=16)
        assert set(manifest['output_fit_sha256'])=={p.name for p in paths}
        for path, digest in manifest["input_sha256"].items():
            assert sha(path) == digest
        for record in records:
            assert manifest["output_fit_sha256"][record["file"]] == record["sha256"]
        with (args.input_dir / "training_candidates.csv").open() as stream:
            csv_rows = {(r["pair"], int(r["fold"]), r["mechanism"]): r for r in csv.DictReader(stream)}
        with (args.input_dir / "outer_metrics.csv").open() as stream:
            outer_rows = {(r["pair"], int(r["fold"]), r["model"], int(r["graph_index"])): r for r in csv.DictReader(stream)}
        assert len(csv_rows) == 64 and len(outer_rows) == 160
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
            for k in ('no_eligible_candidate','baseline_closure_pass','postmean_closure_pass',
                      'rate_closure_pass','fano_guard_pass','fano_valid'):
                assert (choice[k]=='True')==winner[k]
            for k in ('training_window_rmse','postmean_violation','mean_relative_rate_error'):
                close(float(choice[k]),winner[k],'selection CSV '+k)
            for row in record["outer"]:
                models = [row["model"]] + (["selected"] if row["model"] == record["selected_mechanism"] else [])
                for name in models:
                    actual = outer_rows[row["pair"], row["fold"], name, row["graph_index"]]
                    for key in ("area_psth_rmse_hz", "fano_distribution_w1", "heldout_window_rmse", "heldout_postwindow_rmse", "heldout_early_late_contrast_rmse"):
                        close(float(actual[key]), row[key], "outer CSV " + key)
        with (args.input_dir / 'summary.csv').open() as stream:
            summary=list(csv.DictReader(stream))
        assert len(summary)==25
        context={'pair','fold','family','mechanism','model','graph_index','graph_seed','no_eligible_candidate'}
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
        assert manifest['script_sha256']==sha(Path(__file__).with_name('mechanistic_lif_combined.py'))
        resume_path=args.input_dir/'resume_provenance.json'
        if resume_path.exists():
            resume=json.loads(resume_path.read_text())
            assert resume['script_sha256']==manifest['script_sha256']
            assert resume['protocol_sha256']==sha(ROOT/'simulation_network/mechanistic_combined_protocol_zh.md')
            assert resume['input_sha256']==manifest['input_sha256']
            assert len(resume['initial_output_sha256'])==6 and len(resume['initial_journal_sha256'])==6
            for name,digest in {**resume['initial_output_sha256'],**resume['initial_journal_sha256']}.items():
                assert sha(args.input_dir/name)==digest
            assert sha('/private/tmp/hailab_mechanistic_lif_combined.log')==resume['original_log_sha256']
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage = "final" if args.final else "partial"
    result = dict(script_sha256=sha(__file__), stage=stage, all_checks_passed=True,
        fits=len(records), candidates=4 * len(records), reconstructed_outer_realizations=8 * len(records),
        baseline_points=33*len(records),visual_points=84*len(records),
        records=records, scope="Independent read-only three11-point adapted baseline bisections and21-point per-form QP/J/SVD/rank/acceptance/damping reconstruction; same TRAIN rates/Fano/guards/selection and OUTER sparsecount/curve/covariance/known-input dynamics. No model simulation or parameter update.")
    (args.output_dir / f"{stage}_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("stage", "all_checks_passed", "fits", "candidates", "reconstructed_outer_realizations")}))


if __name__ == "__main__":
    main()
