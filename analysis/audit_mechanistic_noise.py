"""Independent noise sensitivity cache audit; no model fits or simulations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

import audit_mechanistic_combined as previous
from audit_mechanistic_adaptation import sha, close, exact, rates, dispersion, fano_w1, area_curve

ROOT=previous.ROOT
INPUT=ROOT/'results/simulation_network/mechanistic_lif_noise'
PARENT=ROOT/'results/simulation_network/mechanistic_lif_combined'
CLOSURE=ROOT/'results/simulation_network/mechanistic_lif_closure'
OUT=ROOT/'results/mechanistic_noise_audit'
NAMES=previous.NAMES+('recruitment_b25_noise2','recruitment_b25_noise4')
GAINS=np.array([1.,1.,1.,1.,2.,4.])
AGGREGATES=('all_mechanism_parameters','all_mechanism_train_counts','all_mechanism_rates','all_mechanism_moments',
            'all_mechanism_fano','all_mechanism_covariance','all_sim_counts5ms','all_sim_area_psth_hz','all_sim_test_fano','all_sim_test_covariance')
MODIFIED=('mechanism_names','mechanism_json','selected_mechanism','selected_mechanism_index','no_eligible_candidate','sim_counts5ms','sim_area_psth_hz')
VISUAL_MAP={'points':'points','moments':'moments','rates':'rates','point_keys':'point_keys','final_point_index':'final_point_index',
            'jacobians':'jacobians','mean_jacobians':'mean_jacobians','singular_values':'singular_values','ranks':'jacobian_ranks',
            'accepted':'accepted','damping':'damping'}
QP_MAP={'success':'qp_success','status':'qp_status','iterations':'qp_iterations','messages':'qp_messages',
        'linear_low':'linear_constraint_low','linear_high':'linear_constraint_high','predicted_means':'proposed_linear_means'}


def baseline(a,k,target):
    points=a['new_baseline_points'][k];graph=a['new_baseline_rates'][k];r=graph.mean(1)
    assert points.shape==(11,2) and graph.shape==(11,2,2)
    exact(points[:2],[[0.,0.],[500.,500.]],'new baseline endpoints')
    lo=np.zeros(2);hi=np.full(2,500.)
    for t in range(2,11):
        mid=(lo+hi)/2.;exact(mid,points[t],'new simultaneous bisection geometry')
        below=r[t]<target;lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
    nearest=np.argmin(abs(r-target),axis=0);p=points[nearest,np.arange(2)];mean=r[nearest,np.arange(2)]
    bracket=(target>=np.minimum(r[0],r[1]))&(target<=np.maximum(r[0],r[1]))
    violation=np.array([np.maximum(-np.diff(r[np.argsort(points[:,j],kind='stable'),j]),0.).max(initial=0.) for j in (0,1)])
    exact(a['new_baseline_bracketed'][k],bracket,'new bracket flags')
    exact(a['new_baseline_closest_indices'][k],nearest,'new closest measured baseline indices')
    close(a['new_baseline_selected_rates'][k],mean,'new selected baseline rates')
    close(a['new_baseline_monotonic_violation_hz'][k],violation,'new monotonicity backsteps')
    exact(a['new_baseline_nonmonotonic'][k],violation>.25,'new nonmonotone flags')
    assert bool(a['new_baseline_rate_closure_pass'][k])==bool(np.all(abs(mean-target)<=previous.band(target)))
    exact(a['all_mechanism_parameters'][k+4,:2],p,'own noise-specific frozen baseline')
    per_graph=np.array([[graph[nearest[j],g,j] for j in (0,1)] for g in (0,1)])
    close(a['new_visual_rates'][k,:,:,:2],np.broadcast_to(per_graph,(21,2,2)),'all21 full points preserve each graph baseline')
    return p,mean


def audit_file(path,parent_manifest,closure_manifest):
    digest=sha(path)
    with np.load(path) as a,np.load(PARENT/path.name) as old,np.load(CLOSURE/path.name) as original:
        pair,fold=str(a['pair']),int(a['fold']);area=a['area'];nu=len(area)
        assert str(a['family'])=='local_only'
        assert str(a['parent_combined_fit_sha256'])==parent_manifest['output_fit_sha256'][path.name]==sha(PARENT/path.name)
        assert str(a['original_closure_fit_sha256'])==closure_manifest['output_fit_sha256'][path.name]==sha(CLOSURE/path.name)
        assert int(a['parent_log_model_count'])==4
        exact(a['new_model_indices'],[4,5],'new arm indices')
        exact(a['mechanism_names'],NAMES,'fixed six-arm order')
        exact(a['model_noise_gain'],GAINS,'fixed sigma multipliers')
        base_p=json.loads(a['parameters_json'].item())
        assert base_p['start_s']==-1.25 and base_p['end_s']==.5 and base_p['dt_s']==.0002
        for i in range(6):
            expected=dict(base_p,noise_sd_pa=base_p['noise_sd_pa']*GAINS[i])
            assert json.loads(a['model_parameters_json'][i])==expected
            assert float(a['model_noise_sd_pa'][i])==expected['noise_sd_pa']
        # All original scientific caches are exact, including their calibration
        # logs, full burn-in streams and traces. Only explicit selection fields
        # and six-arm metadata are allowed to change.
        for name in old.files:
            if name in AGGREGATES:exact(a[name][:4],old[name],'cached parent four '+name)
            elif name not in MODIFIED:exact(a[name],old[name],'unchanged parent cache '+name)
        mechanisms=json.loads(a['mechanism_json'].item());parent_mechanisms=json.loads(old['mechanism_json'].item())
        assert mechanisms[:4]==parent_mechanisms
        for k,name in enumerate(NAMES[4:]):
            assert mechanisms[k+4]==dict(parent_mechanisms[3],name=name)
        train=a['real_train_counts'];w=a['real_train_weights'];target=previous.moments(train,area,w);target_rate=rates(train,area,w)
        close(target,a['target_training_windows'],'TRAIN windows independently reconstructed')
        close(target_rate,a['target_training_rates'],'TRAIN complete baseline/post rates')
        truth=dispersion(train,a['real_train_conditions'],a['real_train_groups'],w,area)
        warm=original['all_mechanism_parameters'][1,2:]
        exact(a['new_visual_warmstarts'],np.tile(warm,(2,1)),'original closure recruitment initializer both new arms')
        candidate=[]
        for i,name in enumerate(NAMES):
            counts=a['all_mechanism_train_counts'][i];sw=a['sim_train_weights']
            fit_rates=np.array([rates(c,area,sw) for c in counts]);fit_windows=np.array([previous.moments(c,area,sw) for c in counts])
            stats=[dispersion(c,a['sim_train_conditions'],a['sim_train_groups'],sw,area) for c in counts]
            close(fit_rates,a['all_mechanism_rates'][i],'TRAIN pergraph rates')
            close(fit_windows,a['all_mechanism_moments'][i],'TRAIN pergraph windows')
            close([s['fano'] for s in stats],a['all_mechanism_fano'][i],'TRAIN Fano')
            close([s['covariance'] for s in stats],a['all_mechanism_covariance'][i],'TRAIN covariance')
            if i>=4:
                k=i-4;b,baseline_rates=baseline(a,k,target[:2])
                proxy={}
                for short,stored in VISUAL_MAP.items():proxy['visual_'+short]=a['new_visual_'+stored][k:k+1]
                proxy['visual_roles']=a['new_visual_roles'][k]
                for short,stored in QP_MAP.items():proxy['qp_'+short]=a['new_visual_'+stored][k:k+1]
                proxy['final_active_bounds']=a['new_visual_final_active_bounds'][k:k+1]
                for field in ('parameters','rates','moments'):proxy['all_mechanism_'+field]=a['all_mechanism_'+field][i:i+1]
                final_key=previous.visual_audit(proxy,0,target,target_rate[2:],baseline_rates)
                close(a['new_visual_final_key'][k],final_key,'final accepted new lex key')
                close(a['new_visual_points'][k,0],warm,'fixed original TRAIN warmstart')
            error=abs(fit_rates.mean(0)-target_rate)
            shape=float(np.mean(((fit_windows.mean(0)[2:]-target[2:])/np.maximum(target[2:],5.))**2))
            row=dict(pair=pair,fold=fold,family='local_only',mechanism=name,noise_gain=float(GAINS[i]),noise_sd_pa=float(base_p['noise_sd_pa']*GAINS[i]),
                     baseline_closure_pass=bool(np.all(error[:2]<=previous.band(target_rate[:2]))),postmean_closure_pass=bool(np.all(error[2:]<=previous.band(target_rate[2:]))),
                     rate_closure_pass=bool(np.all(error<=previous.band(target_rate))),fano_valid=all(np.isfinite(s['fano']).all() for s in stats),
                     training_fano_distance=float(np.mean([fano_w1(truth['fano'],s['fano'],area) for s in stats])),training_window_rmse=float(np.sqrt(shape)),
                     training_eight_window_rmse=float(np.sqrt(np.mean(((fit_windows.mean(0)-target)/np.maximum(target,5.))**2))),postmean_violation=previous.key(fit_rates.mean(0)[2:],target_rate[2:],shape)[0],
                     mean_relative_rate_error=float(np.mean(error/np.maximum(target_rate,1.))))
            for j,label in enumerate(('baseline_cip','baseline_v3a','post_cip','post_v3a')):row['target_'+label+'_hz']=float(target_rate[j]);row['fit_'+label+'_hz']=float(fit_rates.mean(0)[j])
            for j,label in enumerate(('baseline_cip','baseline_v3a','visual_exc_cip','visual_exc_v3a','visual_inh_cip','visual_inh_v3a')):row['current_'+label+'_pa']=float(a['all_mechanism_parameters'][i,j])
            candidate.append(row)
        allowance=max(.2,.25*candidate[0]['training_fano_distance'])
        for r in candidate:
            r['fano_guard_pass']=r['training_fano_distance']<=candidate[0]['training_fano_distance']+allowance
            r['eligible']=r['rate_closure_pass'] and r['fano_valid'] and r['fano_guard_pass']
        valid=[i for i,r in enumerate(candidate) if r['eligible']]
        selected=min(valid,key=lambda i:candidate[i]['training_window_rmse']) if valid else min(range(6),key=lambda i:(candidate[i]['postmean_violation'],candidate[i]['mean_relative_rate_error'],candidate[i]['training_window_rmse']))
        assert selected==int(a['selected_mechanism_index']) and NAMES[selected]==str(a['selected_mechanism'])
        assert bool(a['no_eligible_candidate'])==(not bool(valid))
        exact(a['sim_counts5ms'],a['all_sim_counts5ms'][selected],'selected count map')
        exact(a['sim_area_psth_hz'],a['all_sim_area_psth_hz'][selected],'selected curve map')
        for i,r in enumerate(candidate):r.update(selected=i==selected,no_eligible_candidate=not bool(valid))
        actual=a['real_counts5ms'].reshape(len(a['real_counts5ms']),75,2,nu).sum(2)
        real_stats=dispersion(actual,a['real_conditions'],a['real_groups'],a['real_weights'],area)
        curve_real=area_curve(actual,area,a['real_weights']);windows_real=previous.moments(actual,area,a['real_weights'])
        outer=[]
        # All six scored streams are recounted; only the new two require new
        # physical validation, since the parent streams are byte-exact.
        for i,name in enumerate(NAMES):
            for g in range(2):
                prefix=f'mechanism{i}_graph{g}_';steps=a[prefix+'spike_step'];tr=a[prefix+'spike_trial'];unit=a[prefix+'spike_unit']
                dt=base_p['dt_s'];start=base_p['start_s'];fine=np.zeros_like(a['all_sim_counts5ms'][i,g])
                bins=(steps-round((-.25-start)/dt))//round(.005/dt)
                np.add.at(fine,(tr,bins,unit),1);exact(fine,a['all_sim_counts5ms'][i,g],'six-arm outer sparse recount')
                coarse=fine.reshape(192,75,2,nu).sum(2);stats=dispersion(coarse,a['sim_conditions'],a['sim_groups'],a['sim_weights'],area)
                curve=area_curve(coarse,area,a['sim_weights']);windows=previous.moments(coarse,area,a['sim_weights'])
                close(stats['fano'],a['all_sim_test_fano'][i,g],'outer Fano');close(stats['covariance'],a['all_sim_test_covariance'][i,g],'outer covariance');close(curve,a['all_sim_area_psth_hz'][i,g],'outer PSTH')
                metric=dict(pair=pair,fold=fold,family='local_only',model=name,graph_index=g,
                    area_psth_rmse_hz=float(np.sqrt(np.mean((curve[25:]-curve_real[25:])**2))),fano_distribution_w1=fano_w1(real_stats['fano'],stats['fano'],area),
                    heldout_window_rmse=float(np.sqrt(np.mean(((windows-windows_real)/np.maximum(target,5.))**2))),
                    heldout_postwindow_rmse=float(np.sqrt(np.mean(((windows[2:]-windows_real[2:])/np.maximum(target[2:],5.))**2))),
                    heldout_early_late_contrast_rmse=float(np.sqrt(np.mean((((windows[2:4]-windows[6:8])-(windows_real[2:4]-windows_real[6:8]))/np.maximum(target_rate[2:],5.))**2))))
                scale=np.sqrt(np.maximum(np.diag(real_stats['covariance']),.05))
                metric['covariance_error']=float(np.linalg.norm((stats['covariance']-real_stats['covariance'])/(scale[:,None]*scale[None,:])))
                for label,st in (('real',real_stats),('sim',stats)):
                    cov=st['covariance'];metric[label+'_cross_r']=float(cov[0,1]/np.sqrt(cov[0,0]*cov[1,1])) if np.all(np.diag(cov)>0) else 0.
                    metric['cross_covariance_'+label]=float(cov[0,1])
                metric['simulated_fano_valid_units']=int(np.isfinite(stats['fano']).sum());metric['real_fano_valid_units']=int(np.isfinite(real_stats['fano']).sum())
                r_real=rates(actual,area,a['real_weights']);r_sim=rates(coarse,area,a['sim_weights'])
                for j,label in enumerate(('cip','v3a')):
                    metric[label+'_psth_rmse_hz']=float(np.sqrt(np.mean((curve[25:,j]-curve_real[25:,j])**2)))
                    metric[label+'_baseline_rate_real']=float(r_real[j]);metric[label+'_baseline_rate_sim']=float(r_sim[j])
                    metric[label+'_post_rate_real']=float(r_real[j+2]);metric[label+'_post_rate_sim']=float(r_sim[j+2])
                    metric[label+'_fano_real_median']=float(np.nanmedian(real_stats['fano'][area==j]));metric[label+'_fano_sim_median']=float(np.nanmedian(stats['fano'][area==j]))
                    metric[label+'_unit_mean_rate_w1']=float(wasserstein_distance(real_stats['mean'][area==j]/.5,stats['mean'][area==j]/.5))
                    metric[label+'_population_variance_real']=float(real_stats['covariance'][j,j]);metric[label+'_population_variance_sim']=float(stats['covariance'][j,j])
                outer.append(metric)
                if i<4:continue
                full_s=a[prefix+'full_spike_step'];full_t=a[prefix+'full_spike_trial'];full_u=a[prefix+'full_spike_unit'];times=a[prefix+'trace_times_s'];ticks=np.rint((times-start)/dt).astype(int)
                close(a[prefix+'full_spike_time_s'],start+full_s*dt,'full generated timestamps')
                assert np.all((full_s>0)&(full_s<=round((.5-start)/dt)))
                take=(start+full_s*dt>=-.25)&(start+full_s*dt<.5)
                for field in ('spike_step','spike_trial','spike_unit','spike_time_s','spike_pre_reset_mv'):exact(a[prefix+field],a[prefix+'full_'+field][take],'new scored subset of full stream')
                assert np.all(a[prefix+'full_spike_pre_reset_mv']>=base_p['threshold_mv'])
                identity=full_t.astype(np.int64)*nu+full_u;order=np.argsort(identity,kind='stable');same=identity[order][1:]==identity[order][:-1]
                assert np.all(np.diff(full_s[order])[same]>=int(np.ceil(base_p['refractory_s']/dt-1e-12))+1)
                expected_w=np.zeros((len(ticks),nu));effective_w=np.zeros_like(expected_w)
                for u in range(nu):
                    spikes=full_s[(full_t==0)&(full_u==u)]
                    for j,t in enumerate(ticks):expected_w[j,u]=25.*np.exp(-(t-spikes[spikes<=t])*dt/.2).sum()
                    t=ticks[-1]-1;effective_w[-1,u]=25.*np.exp(-(t-spikes[spikes<=t])*dt/.2).sum()
                effective_w[:-1]=expected_w[:-1]
                close(expected_w,a[prefix+'adaptation_trace_pa'],'new absolute w from all generated events',atol=3e-4)
                final=np.zeros((192,nu));np.add.at(final,(full_t,full_u),25.*np.exp(-(ticks[-1]-full_s)*dt/.2));close(final,a[prefix+'final_adaptation_pa'],'new all-trial final w',atol=1e-8)
                elapsed=np.maximum(times-.05,0.);S=(times>=.05).astype(float)
                qe=.2+.8*np.exp(-25.*elapsed);qi=.5+.5*np.exp(-10.*elapsed);h=.5*(1-np.exp(-40.*elapsed))+.5*(np.exp(-10.*elapsed)-np.exp(-40.*elapsed))/.75
                close(qe,a[prefix+'q_exc_trace'],'new qE',atol=7e-8);close(qi,a[prefix+'q_inh_trace'],'new qI',atol=7e-8);close(h,a[prefix+'recruitment_trace'],'new h',atol=7e-8)
                params=a['all_mechanism_parameters'][i];inh=a['test_inhibitory'][g]
                visual=np.where(inh[None,:],params[4:6][area]*h[:,None],params[2:4][area]*(S*qe)[:,None])
                e=.5-dt-.05;last_q=.2+.8*np.exp(-25.*e);last_h=.5*(1-np.exp(-40.*e))+.5*(np.exp(-10.*e)-np.exp(-40.*e))/.75
                visual[-1]=np.where(inh,params[4:6][area]*last_h,params[2:4][area]*last_q)
                close(visual,a[prefix+'visual_current_trace_pa'],'new source-class visual currents',atol=1e-4)
                reference=f'mechanism0_graph{g}_';reference_p=a['all_mechanism_parameters'][0]
                reference_noise=a[reference+'current_trace_pa'].astype(float)-reference_p[:2][area]-a[reference+'visual_current_trace_pa']
                noise=a[prefix+'current_trace_pa'].astype(float)-params[:2][area]-a[prefix+'visual_current_trace_pa']+effective_w
                close(noise,GAINS[i]*reference_noise,'scaled identical external noise and negative w sign',atol=6e-4)
        journal=json.loads(path.with_name(path.name.replace('_fit.npz','_journal.json')).read_text())
        assert journal['output_sha256']==digest and journal['parent_sha256']==parent_manifest['output_fit_sha256'][path.name]
        assert journal['script_sha256']==sha(ROOT/'analysis/mechanistic_lif_noise.py') and journal['protocol_sha256']==sha(ROOT/'simulation_network/mechanistic_noise_protocol_zh.md')
        old_journal=json.loads((PARENT/path.name.replace('_fit.npz','_journal.json')).read_text())
        for i,old_row in enumerate(old_journal['result']['candidates']):
            new_row=journal['result']['candidates'][i]
            for field,value in old_row.items():
                if field not in ('selected','no_eligible_candidate'):
                    assert new_row[field]==value,('cached parent candidate value',field)
        new_outer={(r['model'],int(r['graph_index'])):r for r in journal['result']['outer']}
        for old_row in old_journal['result']['outer']:
            if old_row['model']=='selected':continue
            new_row=new_outer[old_row['model'],int(old_row['graph_index'])]
            for field,value in old_row.items():
                if field!='no_eligible_candidate':assert new_row[field]==value,('cached parent outer value',field)
    assert sha(path)==digest
    return dict(file=path.name,sha256=digest,pair=pair,fold=fold,selected_mechanism=NAMES[selected],no_eligible_candidate=not bool(valid),candidates=candidate,outer=outer)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input-dir',type=Path,default=INPUT);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--final',action='store_true');args=parser.parse_args()
    parent=json.loads((PARENT/'manifest.json').read_text());original=json.loads((CLOSURE/'manifest.json').read_text());paths=sorted(args.input_dir.glob('*_fit.npz'))
    if args.final:assert len(paths)==16 and (args.input_dir/'manifest.json').exists()
    records=[audit_file(p,parent,original) for p in paths if p.with_name(p.name.replace('_fit.npz','_journal.json')).exists()]
    if args.final:
        assert len(records)==16
        manifest=json.loads((args.input_dir/'manifest.json').read_text());assert manifest['rows']==dict(candidates=96,outer=224,choices=16,fits=16)
        assert manifest['script_sha256']==sha(ROOT/'analysis/mechanistic_lif_noise.py')
        for p,d in manifest['input_sha256'].items():assert sha(p)==d
        assert manifest['output_fit_sha256']=={r['file']:r['sha256'] for r in records}
        with (args.input_dir/'training_candidates.csv').open() as f:csv_rows={(r['pair'],int(r['fold']),r['mechanism']):r for r in csv.DictReader(f)}
        with (args.input_dir/'outer_metrics.csv').open() as f:outer_rows={(r['pair'],int(r['fold']),r['model'],int(r['graph_index'])):r for r in csv.DictReader(f)}
        with (args.input_dir/'selection.csv').open() as f:choices={(r['pair'],int(r['fold'])):r for r in csv.DictReader(f)}
        assert len(csv_rows)==96 and len(outer_rows)==224 and len(choices)==16
        for record in records:
            journal=json.loads((args.input_dir/record['file'].replace('_fit.npz','_journal.json')).read_text())
            for row in journal['result']['outer']:
                actual=outer_rows[row['pair'],int(row['fold']),row['model'],int(row['graph_index'])]
                for field,value in row.items():
                    if isinstance(value,bool):assert (actual[field]=='True')==value
                    elif isinstance(value,(int,float)):close(float(actual[field]),value,'all outer journal-to-CSV '+field)
                    else:assert actual[field]==value
            for row in record['candidates']:
                actual=csv_rows[row['pair'],row['fold'],row['mechanism']]
                for k,v in row.items():
                    if isinstance(v,(bool,np.bool_)):assert (actual[k]=='True')==v
                    elif isinstance(v,(int,float)):close(float(actual[k]),v,'candidate CSV '+k)
                    else:assert actual[k]==v
            winner=next(r for r in record['candidates'] if r['selected']);choice=choices[record['pair'],record['fold']]
            assert choice['selected_mechanism']==record['selected_mechanism']
            for k in ('baseline_closure_pass','postmean_closure_pass','rate_closure_pass','fano_guard_pass','fano_valid','no_eligible_candidate'):assert (choice[k]=='True')==winner[k]
            for k in ('noise_gain','noise_sd_pa','training_window_rmse','postmean_violation','mean_relative_rate_error'):close(float(choice[k]),winner[k],'selection CSV '+k)
            for row in record['outer']:
                models=[row['model']]+(['selected'] if row['model']==record['selected_mechanism'] else [])
                for name in models:
                    actual=outer_rows[row['pair'],row['fold'],name,row['graph_index']]
                    for k in row:
                        if k not in ('pair','fold','family','model','graph_index'):close(float(actual[k]),row[k],'outer CSV '+k)
        with (args.input_dir/'summary.csv').open() as f:summary=list(csv.DictReader(f))
        assert len(summary)==35
        context={'pair','fold','family','mechanism','model','graph_index','graph_seed','no_eligible_candidate'}
        for row in summary:
            take=[r for r in outer_rows.values() if r['model']==row['model'] and (row['pair']=='all' or r['pair']==row['pair'])]
            close(float(row['no_eligible_fit_fraction']),np.mean([r['no_eligible_candidate']=='True' for r in take]),'summary no-eligible fraction')
            for k in take[0]:
                if k not in context:close(float(row[k]),np.mean([float(r[k]) for r in take]),'summary '+k)
        execution=json.loads((args.input_dir/'execution_provenance.json').read_text());assert execution['script_sha256']==manifest['script_sha256'] and execution['input_sha256']==manifest['input_sha256']
    args.output_dir.mkdir(parents=True,exist_ok=True);stage='final' if args.final else 'partial'
    result=dict(script_sha256=sha(__file__),stage=stage,all_checks_passed=True,fits=len(records),candidates=6*len(records),new_baseline_points=22*len(records),new_visual_points=42*len(records),reconstructed_outer_realizations=12*len(records),records=records,
                scope='Independent read-only exact parent-four preservation; new own-baseline/21point constrained-QP/J/SVD/actual-lex replay, training Fano/rates/guards/selection, six-arm sparsecounts and new fullburnin adaptation/current/noise validation. No simulation or model parameter update.')
    (args.output_dir/f'{stage}_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result[k] for k in ('stage','all_checks_passed','fits','candidates','reconstructed_outer_realizations')}))


if __name__=='__main__':main()
